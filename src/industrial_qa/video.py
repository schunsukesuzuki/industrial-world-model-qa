"""Sequence-safe, manifest-backed IPAD clip dataset (training input only)."""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import operator
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from .core import ROOT, digest, run_dir, write_json, environment
from .dynamics import ordered_train_groups
from .ipad import selected_devices, verify_manifest
from .sampling import windows

VERSION = "0.3.0"
DEFAULT_POLICIES = ((4, 1), (4, 2), (8, 1), (8, 2), (16, 1))


class VideoClips(Dataset):
    """Lazy RGB uint8 THWC clips, compatible with the workshop raw input."""
    def __init__(self, groups, length, stride, size=112):
        if not all(type(x) is int and x > 0 for x in (length, stride, size)):
            raise ValueError("Positive integer length, stride and size required")
        self.length, self.stride, self.size = length, stride, size
        self.groups = []
        self.ends = []
        self.inventory = []
        total = 0
        seen = set()
        for key, paths in groups:
            if key in seen or key[1] != "train" or not paths:
                raise ValueError("Expected unique nonempty train sequence groups")
            seen.add(key)
            paths = tuple(paths)
            count = windows(len(paths), length, stride)
            self.inventory.append(dict(device=key[0], sequence=key[2],
                                       frames=len(paths), windows=count))
            if count:
                self.groups.append((key, paths))
                total += count
                self.ends.append(total)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def locate(self, index):
        index = operator.index(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        group = bisect.bisect_right(self.ends, index)
        start = index - (self.ends[group-1] if group else 0)
        key, paths = self.groups[group]
        positions = tuple(start + j*self.stride for j in range(self.length))
        return key, start, positions, tuple(paths[j] for j in positions)

    def __getitem__(self, index):
        key, start, positions, paths = self.locate(index)
        images = []
        for path in paths:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
                images.append(np.array(rgb, dtype=np.uint8, copy=True))
        return dict(clip=torch.from_numpy(np.stack(images)), device=key[0],
                    sequence=key[2], split=key[1], start=start,
                    positions=torch.tensor(positions, dtype=torch.int64),
                    index=int(index))


def make_loader(dataset, batch_size, seed, workers=0, shuffle=True):
    if batch_size < 1 or workers < 0 or seed < 0:
        raise ValueError("Invalid loader configuration")
    if not len(dataset):
        raise ValueError("No eligible windows")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed),
                      num_workers=workers, drop_last=False)


def audit_index(ds, groups):
    """Enumerate all metadata windows, without decoding all overlapping clips."""
    expected = 0
    h = hashlib.sha256()
    for key, paths in groups:
        for start in range(windows(len(paths), ds.length, ds.stride)):
            k, t, positions, selected = ds.locate(expected)
            reference = tuple(range(start, start + ds.length*ds.stride, ds.stride))
            if (k, t, positions, selected) != (key, start, reference, tuple(paths[j] for j in reference)):
                raise ValueError("Window index mismatch")
            h.update((json.dumps([k, t, positions], separators=(",", ":"))+"\n").encode())
            expected += 1
    if expected != len(ds):
        raise ValueError("Window count mismatch")
    return h.hexdigest()


def sample_batches(ds, batch_size, seed, workers, max_batches):
    loader = make_loader(ds, batch_size, seed, workers)
    h = hashlib.sha256()
    seen = set()
    batches = clips = 0
    started = time.perf_counter()
    for batch in loader:
        x = batch["clip"]
        b = len(batch["index"])
        if x.dtype != torch.uint8 or tuple(x.shape) != (b, ds.length, ds.size, ds.size, 3):
            raise ValueError("Unexpected batch shape or dtype")
        for i, idx in enumerate(batch["index"].tolist()):
            key, start, positions, _ = ds.locate(idx)
            if (idx in seen or batch["split"][i] != "train"
                or (batch["device"][i], batch["sequence"][i]) != (key[0], key[2])
                or int(batch["start"][i]) != start
                or tuple(batch["positions"][i].tolist()) != positions):
                raise ValueError("Batch metadata mismatch")
            seen.add(idx)
            h.update(str(idx).encode()+b":")
            h.update(x[i].contiguous().numpy().tobytes())
            h.update(b"\n")
        batches += 1
        clips += b
        if batches >= max_batches:
            break
    seconds = time.perf_counter()-started
    if not clips:
        raise ValueError("No batches decoded")
    return dict(batches=batches, clips=clips, frames=clips*ds.length,
                sha256=h.hexdigest(), seconds=seconds,
                clips_per_second=clips/max(seconds, 1e-12))


def policy_arg(value):
    try:
        length, stride = map(int, value.split("/"))
        if not 1 <= length <= 128 or not 1 <= stride <= 64:
            raise ValueError
        return length, stride
    except ValueError as exc:
        raise ValueError("Policy must be L/s with L=1..128, s=1..64") from exc


def sampling_reference(run, meta, devices, groups):
    """Check explicit v0.2.3 gate and provenance before comparing window counts."""
    run = Path(run)
    names = ("experiment.json", "gate.json", "sampling.json")
    hashes = {name:digest(run/name) for name in names}
    exp, gate, result = [json.loads((run/name).read_text()) for name in names]
    cfg = exp["config"]
    if (exp.get("version") != "0.2.3" or gate.get("version") != "0.2.3"
            or gate.get("status") != "PASS" or cfg.get("source") != meta
            or cfg.get("split") != "train" or result.get("devices") != devices
            or result.get("test_sequences_analyzed") != 0
            or result.get("train_sequences") != len(groups)
            or result.get("train_frames") != sum(len(p) for _,p in groups)
            or any(gate.get(k) != v for k,v in result.items())):
        raise ValueError("Incompatible sampling reference")
    index = {}
    for row in result["policies"]:
        key = (row["device"],row["length"],row["stride"])
        if key in index:
            raise ValueError("Duplicate sampling reference policy")
        index[key] = row
    if hashes != {name:digest(run/name) for name in names}:
        raise ValueError("Sampling artifacts changed during read")
    return index, dict(run=run.name, sha256=hashes)


def analyze(args, out):
    devices = selected_devices(args.devices)
    root = Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    meta = json.loads((root/"provenance.json").read_text())
    if not set(devices) <= set(meta["devices"]):
        raise ValueError("Requested devices missing from provenance")
    verified = verify_manifest(root, meta)
    groups = list(ordered_train_groups(root/"dataset", devices))
    reference, reference_info = sampling_reference(args.sampling_run, meta, devices, groups) if getattr(args, 'sampling_run', None) else ({}, None)
    policies = tuple(args.policies or DEFAULT_POLICIES)
    if len(set(policies)) != len(policies):
        raise ValueError("Duplicate policy")
    if not (1 <= args.size <= 512 and 1 <= args.batch_size <= 64
            and 0 <= args.workers <= 8 and 1 <= args.batches <= 10000
            and args.seed >= 0):
        raise ValueError("Invalid QA configuration")
    if max(l for l,s in policies)*args.batch_size*args.size**2*3 > 128*1024**2:
        raise ValueError("Raw batch exceeds 128 MiB QA limit")
    exp = dict(version=VERSION, devices=devices, split="train",
               manifest_sha256=meta["manifest_sha256"],
               policies=[list(p) for p in policies], size=args.size,
               batch_size=args.batch_size, workers=args.workers, seed=args.seed,
               max_batches=args.batches, pixel_contract="RGB uint8 THWC; bilinear square resize",
               normalization="none; deferred to encoder-specific view transform",
               window_start_step=1, sampling_policy_selected=False,
               sampling_reference=reference_info)
    write_json(out/"experiment.json", exp)
    rows = []
    for dev in devices:
        subset = [(key, paths) for key,paths in groups if key[0]==dev]
        for length,stride in policies:
            ds = VideoClips(subset,length,stride,args.size)
            index_sha = audit_index(ds, subset)
            row = dict(device=dev,length=length,stride=stride,windows=len(ds),
                       sequences=len(subset),eligible_sequences=len(ds.groups),
                       index_sha256=index_sha)
            if reference_info is not None:
                prior = reference.get((dev,length,stride))
                if (prior is None or prior["eligible_windows"] != len(ds)
                        or prior["eligible_sequences"] != len(ds.groups)
                        or prior["sequences"] != len(subset)):
                    raise ValueError(f"Sampling reference window mismatch: {dev}/{length}/{stride}")
            row["sampling_reference_match"] = True if reference_info is not None else None
            if len(ds):
                first=sample_batches(ds,args.batch_size,args.seed,args.workers,args.batches)
                replay=sample_batches(ds,args.batch_size,args.seed,args.workers,args.batches)
                if first["sha256"]!=replay["sha256"] or first["clips"]!=replay["clips"]:
                    raise ValueError("Seeded batch replay mismatch")
                row.update(status="verified",decoded_clips=first["clips"],
                           decoded_frames=first["frames"],batch_sha256=first["sha256"],
                           first_pass_seconds=first["seconds"],
                           clips_per_second=first["clips_per_second"],replay_match=True)
            else:
                row.update(status="no_eligible_windows",decoded_clips=0,decoded_frames=0,
                           batch_sha256=None,first_pass_seconds=None,
                           clips_per_second=None,replay_match=None)
            rows.append(row)
    if not all(any(r["device"]==d and r["status"]=="verified" for r in rows) for d in devices):
        raise ValueError("No verified policy for a requested device")
    with (out/"policies.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    # Linux ru_maxrss is KiB; macOS is bytes. Parent only, not worker RSS.
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes=int(rss if sys.platform=="darwin" else rss*1024)
    result=dict(devices=devices,manifest_verified_files=verified,
                train_sequences=len(groups),train_frames=sum(len(p) for _,p in groups),
                test_sequences_decoded=0,policy_rows=len(rows),
                index_windows_verified=sum(r["windows"] for r in rows),
                decoded_clips_first_pass=sum(r["decoded_clips"] for r in rows),
                parent_peak_rss_bytes=rss_bytes,policies=rows,
                sampling_policy_selected=False,scientific_validation="pending",
                sampling_reference=reference_info)
    write_json(out/"loader.json",result)
    lines=["# IPAD sequence-aware loader — train only","",
           "| Device | L/s | Windows | Decoded clips | Clips/s | Status |",
           "|---|---|---:|---:|---:|---|"]
    for r in rows:
        speed="NA" if r["clips_per_second"] is None else f"{r['clips_per_second']:.2f}"
        lines.append(f"| {r['device']} | {r['length']}/{r['stride']} | {r['windows']} | {r['decoded_clips']} | {speed} | {r['status']} |")
    lines+=["","All window metadata enumerated; bounded sampled pixel batches replayed.",
            "Throughput includes loader startup and validation/hash work, not training.",
            "Parent peak RSS excludes worker processes; no per-policy memory claim.",
            "No test images decoded, no policy selected, no leakage or learning claim."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    return result


def add_parser(sub):
    p=sub.add_parser("ipad-loader",help="Verify sequence-safe training clips and deterministic loader")
    p.add_argument("--devices",nargs="+",default=["S01","R01"])
    p.add_argument("--root")
    p.add_argument("--sampling-run",help="Explicit successful v0.2.3 run for window-count cross-check")
    p.add_argument("--policies",nargs="+",type=policy_arg)
    p.add_argument("--size",type=int,default=112)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--batches",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)


def execute(args):
    out=run_dir("ipad-loader")
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    try:
        write_json(out/"environment.json",environment(torch.device("cpu")))
        result=analyze(args,out)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,
                    elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,
                    error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
