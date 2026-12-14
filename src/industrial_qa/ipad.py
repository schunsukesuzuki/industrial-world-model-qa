"""IPAD acquisition and frame-sequence profiling (no model training)."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import traceback
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image
from .core import ROOT, digest, run_dir, write_json

HF_REPO = "MSherbinii/ipad-industrial-anomaly"
HF_FILE = "ipad_dataset.zip"
PROJECT = "https://ljf1113.github.io/IPAD_VAD/"
PAPER = "https://arxiv.org/abs/2404.15033"
DEVICE = re.compile(r"^(S(?:0[1-9]|1[0-2])|R0[1-4])(?:_|$)", re.I)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
SPLITS = {"training": "train", "testing": "test", "train": "train", "test": "test"}

def device_id(name):
    match = DEVICE.match(name)
    return match.group(1).upper() if match else None

def selected_devices(values):
    values = sorted(set(x.upper() for x in values))
    if not values or any(not DEVICE.fullmatch(x) for x in values):
        raise ValueError("Use device IDs S01-S12 or R01-R04.")
    return values

def safe_member(info):
    name = info.filename
    path = PurePosixPath(name)
    mode = info.external_attr >> 16
    if (not name or "\\" in name or path.is_absolute()
            or any(x in ("", ".", "..") for x in name.rstrip("/").split("/"))
            or ":" in name or stat.S_ISLNK(mode)
            or stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)
            or info.flag_bits & 1):
        raise ValueError(f"Unsupported/unsafe ZIP member: {name!r}")
    return path

def metadata_for_device(path, devices):
    # The upstream evaluator reads frame_labels_<dataset_type>.npy.
    # Retain matching global annotations and small common text metadata.
    name = path.name.lower()
    return (name.startswith("frame_labels_")
            and any(re.search(r"(?<![a-z0-9])" + d.lower() + r"(?![0-9])", name)
                    for d in devices)
            and path.suffix.lower() == ".npy") or (
                name.startswith(("readme", "license", "licence", "citation"))
                and path.suffix.lower() in {".txt", ".md", ".json", ""})

def choose_members(zf, devices):
    chosen, seen, found = [], set(), set()
    for info in zf.infolist():
        path = safe_member(info)
        if info.is_dir():
            continue
        key = str(path).casefold()
        if key in seen:
            raise ValueError(f"Duplicate/case-colliding ZIP path: {path}")
        seen.add(key)
        ids = {device_id(p) for p in path.parts[:-1]} - {None}
        if len(ids) > 1:
            raise ValueError(f"Ambiguous device path: {path}")
        if ids & set(devices):
            chosen.append((info, path))
            found.update(ids)
        elif not ids and metadata_for_device(path, devices):
            chosen.append((info, path))
    if set(devices) != found:
        raise ValueError(f"Missing requested device(s): {sorted(set(devices)-found)}")
    return chosen

def extract_subset(archive, target, devices, provenance, max_bytes=100*1024**3):
    target = Path(target)
    if target.exists():
        raise FileExistsError(f"{target} exists; use a new destination or profile existing data.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        chosen = choose_members(zf, devices)
        total = sum(i.file_size for i, _ in chosen)
        if total > max_bytes or total + 256*1024**2 > shutil.disk_usage(target.parent).free:
            raise OSError(f"Insufficient disk budget for {total} uncompressed bytes")
        temp = Path(tempfile.mkdtemp(prefix=".ipad-", dir=target.parent))
        try:
            with (temp / "files.jsonl").open("w") as manifest:
                for info, path in chosen:
                    dest = temp / "dataset" / Path(*path.parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    h = hashlib.sha256()
                    size = 0
                    with zf.open(info) as src, dest.open("xb") as dst:
                        while chunk := src.read(1024*1024):
                            size += len(chunk)
                            if size > info.file_size:
                                raise ValueError(f"ZIP size mismatch: {path}")
                            h.update(chunk)
                            dst.write(chunk)
                    if size != info.file_size:
                        raise ValueError(f"ZIP size mismatch: {path}")
                    manifest.write(json.dumps({"path": str(path), "bytes": size,
                                               "sha256": h.hexdigest()}) + "\n")
            manifest_hash = digest(temp / "files.jsonl")
            meta = {**provenance, "devices": devices, "files": len(chosen),
                    "extracted_bytes": total, "manifest_sha256": manifest_hash}
            write_json(temp / "provenance.json", meta)
            # Same-filesystem atomic rename; partial output is not published.
            if target.exists():
                raise FileExistsError(target)
            temp.rename(target)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    return meta

def acquire(args, out):
    if not args.usage_note or not args.usage_note.strip():
        raise ValueError("Review original dataset terms first; --usage-note must document your authorized use.")
    devices = selected_devices(args.devices)
    target = Path(args.dest or ROOT / "data" / "ipad" / "_".join(devices)).resolve()
    if target.exists():
        raise FileExistsError(f"{target} exists; profile it rather than overwrite.")
    if args.archive:
        archive = Path(args.archive).resolve()
        source = {"kind": "local_zip", "filename": archive.name,
                  "source_note": args.source_note}
        if not args.source_note or not args.source_note.strip():
            raise ValueError("--archive requires --source-note recording origin.")
    else:
        from huggingface_hub import HfApi, hf_hub_download
        revision = HfApi().dataset_info(HF_REPO, revision=args.revision).sha
        if not revision:
            raise RuntimeError("Could not resolve dataset revision")
        archive = Path(hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset",
                                       revision=revision))
        source = {"kind": "huggingface_third_party_mirror", "repo": HF_REPO,
                  "filename": HF_FILE, "revision": revision}
    if not archive.is_file():
        raise FileNotFoundError(archive)
    meta = {"source": source, "project": PROJECT, "paper": PAPER,
            "usage_note": args.usage_note, "license_verified_by_code": False,
            "archive_sha256": digest(archive), "archive_bytes": archive.stat().st_size}
    result = extract_subset(archive, target, devices, meta)
    write_json(out / "provenance.json", result)
    return {"destination": str(target), **result}

def verify_manifest(root, meta, verify_hashes=True):
    manifest = root / "files.jsonl"
    if digest(manifest) != meta["manifest_sha256"]:
        raise ValueError("Manifest digest mismatch")
    dataset = root / "dataset"
    expected = set()
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        rel = PurePosixPath(row["path"])
        if rel.is_absolute() or ".." in rel.parts or str(rel) in expected:
            raise ValueError(f"Invalid manifest path: {rel}")
        expected.add(str(rel))
        p = dataset / Path(*rel.parts)
        if not p.resolve().is_relative_to(dataset.resolve()) or p.is_symlink():
            raise ValueError(f"Invalid local file path: {rel}")
        if not p.is_file() or p.stat().st_size != row["bytes"]:
            raise ValueError(f"Missing or changed file: {rel}")
        if verify_hashes and digest(p) != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {rel}")
    actual = {p.relative_to(dataset).as_posix() for p in dataset.rglob("*") if p.is_file()}
    if len(expected) != meta["files"] or actual != expected:
        raise ValueError("Extracted file inventory differs from manifest")
    return len(expected)

def find_sequences(dataset, devices):
    groups = {}
    for p in sorted(dataset.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        parts = p.relative_to(dataset).parts
        matches = [i for i, x in enumerate(parts[:-1]) if device_id(x) in devices]
        if len(matches) != 1:
            continue
        i = matches[0]
        if len(parts) < i+4 or parts[i+1].lower() not in SPLITS or parts[i+2].lower() != "frames":
            continue
        # A flat frames folder is treated as one sequence, not as one video per frame.
        seq = "/".join(parts[i+3:-1]) or "."
        key = (device_id(parts[i]), SPLITS[parts[i+1].lower()], seq)
        groups.setdefault(key, []).append(p)
    if not groups:
        raise ValueError("No supported IPAD frame sequence layout found")
    for dev in devices:
        for split in ("train", "test"):
            if not any(k[:2] == (dev, split) for k in groups):
                raise ValueError(f"Missing {dev}/{split} frame sequences")
    return groups

def profile_sequence(key, paths, decode_all=False):
    paths = sorted(paths, key=lambda p: p.name)
    if len({p.name for p in paths}) != len(paths):
        raise ValueError(f"Duplicate frame names: {key}")
    sizes = Counter()
    numeric = []
    sample = set(range(len(paths))) if decode_all else {0, len(paths)//2, len(paths)-1}
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            sizes[f"{im.width}x{im.height}"] += 1
            if i in sample:
                im.load()
        match = re.search(r"(\d+)$", p.stem)
        numeric.append(int(match.group(1)) if match else None)
    numbered = all(x is not None for x in numeric)
    gaps = sum(max(0, b-a-1) for a,b in zip(numeric,numeric[1:])) if numbered else None
    ordered = all(b>a for a,b in zip(numeric,numeric[1:])) if numbered else None
    return {"device": key[0], "split": key[1], "sequence": key[2],
            "frames": len(paths), "bytes": sum(p.stat().st_size for p in paths),
            "resolutions": dict(sizes), "decoded_frames": len(sample),
            "frame_index_gaps": gaps, "numeric_order_strict": ordered,
            "fps": None, "duration_seconds": None,
            "normal_frames": len(paths) if key[1]=="train" else None,
            "anomaly_frames": 0 if key[1]=="train" else None,
            "label_status": "assumed_normal_by_official_train_split" if key[1]=="train" else "missing"}

def load_binary_labels(path, expected, context):
    y = np.load(path, allow_pickle=False)
    original_shape = list(y.shape)
    if y.ndim == 2 and 1 in y.shape:
        y = y.reshape(-1)
    if y.ndim != 1 or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
        raise ValueError(f"{context}: non-binary or unsupported label array: "
                         f"{path.name}, shape={original_shape}, dtype={y.dtype}")
    if len(y) != expected:
        raise ValueError(f"{context}: label length {len(y)} != {expected} test frames ({path.name})")
    return y.astype(np.uint8, copy=False), original_shape

def canonical_sequence_id(value):
    """Normalize only whole ASCII decimal IDs; retain other IDs verbatim."""
    if re.fullmatch(r"[0-9]+", value):
        return value.lstrip("0") or "0"
    return value

def label_tests(dataset, rows, devices, labels_dir=None):
    # Actual mirror layout: <device>/test_label/<sequence>.npy.
    # Upstream evaluator also supports device-wide frame_labels_<device>.npy.
    candidates = list(dataset.rglob("*.npy"))
    if labels_dir:
        external = Path(labels_dir)
        if not external.is_dir():
            raise ValueError(f"Labels directory not found: {external}")
        candidates += list(external.rglob("*.npy"))
    candidates = sorted({p.resolve() for p in candidates})
    details = {}
    for dev in devices:
        tests = sorted((r for r in rows if r["device"] == dev and r["split"] == "test"),
                       key=lambda r: r["sequence"])
        by_id = {}
        for p in candidates:
            if p.parent.name.lower() == "test_label" and device_id(p.parent.parent.name) == dev:
                canonical = canonical_sequence_id(p.stem)
                if canonical in by_id:
                    raise ValueError(f"Duplicate sequence label for {dev}/{canonical}: "
                                     f"{by_id[canonical].name}, {p.name}")
                by_id[canonical] = p
        sequence_by_id = {}
        for row in tests:
            seq = row["sequence"]
            canonical = canonical_sequence_id(seq)
            if canonical in sequence_by_id:
                raise ValueError(f"{dev}: test sequence ID collision after normalization: "
                                 f"{sequence_by_id[canonical]!r}, {seq!r}")
            sequence_by_id[canonical] = seq
        pattern = re.compile(r"^frame_labels_"+dev+r"(?:_.*)?\.npy$", re.I)
        matches = [p for p in candidates if pattern.fullmatch(p.name)]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous device-wide frame labels for {dev}: {matches}")
        expected = sum(r["frames"] for r in tests)
        aggregate = None
        aggregate_info = None
        if matches:
            p = matches[0]
            aggregate, shape = load_binary_labels(p, expected, dev)
            aggregate_info = {"file": p.name, "sha256": digest(p), "shape": shape}
        if not by_id and aggregate is None:
            details[dev] = {"status": "missing", "candidate_npy_count": len(candidates),
                            "missing_sequences": [r["sequence"] for r in tests]}
            continue
        sequence_ids = set(sequence_by_id)
        extra = sorted(by_id[k].stem for k in set(by_id) - sequence_ids)
        if extra:
            raise ValueError(f"{dev}: label IDs without matching test sequences: {extra}")
        missing = sorted(sequence_by_id[k] for k in sequence_ids - set(by_id)) if by_id else []
        # Do not silently fall back from an incomplete per-sequence annotation set.
        sequence_info = {}
        offset = 0
        for row in tests:
            seq, n = row["sequence"], row["frames"]
            agg_slice = aggregate[offset:offset+n] if aggregate is not None else None
            offset += n
            if by_id:
                canonical = canonical_sequence_id(seq)
                if canonical not in by_id:
                    continue
                p = by_id[canonical]
                y, shape = load_binary_labels(p, n, f"{dev}/{seq}")
                if agg_slice is not None and not np.array_equal(y, agg_slice):
                    raise ValueError(f"{dev}/{seq}: per-sequence and device-wide labels disagree")
                status = "sequence_id_binary_length_checked_order_assumed"
                sequence_info[seq] = {"file": p.name, "canonical_sequence_id": canonical,
                                      "label_id": p.stem, "sha256": digest(p), "shape": shape,
                                      "frames": n, "anomaly_frames": int(y.sum())}
            else:
                y = agg_slice
                status = "binary_length_checked_order_assumed"
            anomaly = int(y.sum())
            row.update(normal_frames=n-anomaly, anomaly_frames=anomaly, label_status=status)
        complete = not missing
        details[dev] = {
            "status": "missing" if not complete else (
                "sequence_id_binary_length_checked_order_assumed" if by_id
                else "binary_length_checked_order_assumed"),
            "format": "per_sequence_npy" if by_id else "device_wide_npy",
            "missing_sequences": missing,
            "sequence_labels": sequence_info,
            "device_wide_label": aggregate_info,
            "frames": expected,
            "anomaly_frames": sum(r["anomaly_frames"] for r in tests) if complete else None,
            "normal_frames": sum(r["normal_frames"] for r in tests) if complete else None,
            "alignment_assumption": "label index follows lexicographic frame order; semantic alignment unverified",
        }
    return details

def profile(args, out):
    devices=selected_devices(args.devices)
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    meta=json.loads((root/"provenance.json").read_text())
    if not set(devices)<=set(meta["devices"]):
        raise ValueError("Requested devices not present in provenance")
    verified=verify_manifest(root,meta,not args.size_only)
    dataset=root/"dataset"
    groups=find_sequences(dataset,devices)
    rows=[profile_sequence(k,v,args.decode_all) for k,v in sorted(groups.items())]
    annotations=label_tests(dataset,rows,devices,args.labels_dir)
    missing=[d for d,v in annotations.items() if v["status"]=="missing"]
    gaps=[f'{r["device"]}/{r["split"]}/{r["sequence"]}' for r in rows
          if r["frame_index_gaps"] or r["numeric_order_strict"] is False]
    summary={}
    for dev in devices:
        for split in ("train","test"):
            subset=[r for r in rows if r["device"]==dev and r["split"]==split]
            res=Counter()
            for r in subset: res.update(r["resolutions"])
            summary[f"{dev}/{split}"]={"sequences":len(subset),
                "frames":sum(r["frames"] for r in subset),"resolutions":dict(res),
                "anomaly_frames":sum(r["anomaly_frames"] for r in subset)
                if all(r["anomaly_frames"] is not None for r in subset) else None,
                "normal_frames":sum(r["normal_frames"] for r in subset)
                if all(r["normal_frames"] is not None for r in subset) else None}
    result={"source":meta,"devices":devices,"verified_files":verified,
            "integrity_check":"size_only" if args.size_only else "sha256",
            "decoded_frames":sum(r["decoded_frames"] for r in rows),
            "sequences":len(rows),"frames":sum(r["frames"] for r in rows),
            "summary":summary,"annotations":annotations,"missing_labels":missing,
            "frame_order_warnings":gaps,"fps_status":"unknown_from_frame_files",
            "duration_status":"unknown_without_verified_fps",
            "evaluation_ready":False,
            "scope":"structural profiling; label alignment and temporal metadata require independent verification"}
    write_json(out/"profile.json",result)
    with (out/"sequences.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows: writer.writerow({**r,"resolutions":json.dumps(r["resolutions"])})
    report=["# IPAD dataset profile","",f"Devices: {', '.join(devices)}",
            f"Verified files: {verified}; sequences: {len(rows)}; frames: {result['frames']}",
            "", "| Device/split | Sequences | Frames | Anomaly frames |",
            "|---|---:|---:|---:|"]
    for k,v in summary.items():
        report.append(f"| {k} | {v['sequences']} | {v['frames']} | {v['anomaly_frames']} |")
    report += ["","FPS and duration: unknown (frame files have no verified timestamps).",
               f"Missing test labels: {missing or 'none'}",
               "Annotation formats: " + str({d: v.get("format", "missing") for d, v in annotations.items()}),
               f"Frame ordering/gap warnings: {gaps or 'none'}",
               "Label length/binary checks do not establish semantic alignment.",
               "Evaluation readiness: pending independent alignment/temporal validation."]
    (out/"report.md").write_text("\n".join(report)+"\n")
    if args.require_labels and missing:
        raise ValueError(f"Missing test labels for {missing}; see profile.json")
    return result

def add_parsers(sub):
    a=sub.add_parser("ipad-fetch",help="Acquire and extract selected IPAD devices")
    a.add_argument("--devices",nargs="+",default=["S01","R01"])
    a.add_argument("--revision",default="main")
    a.add_argument("--archive",help="Local authorized IPAD ZIP instead of HF mirror")
    a.add_argument("--source-note")
    a.add_argument("--usage-note",required=True,help="Record reviewed usage permission/terms")
    a.add_argument("--dest")
    p=sub.add_parser("ipad-profile",help="Inspect extracted frame sequences and labels")
    p.add_argument("--devices",nargs="+",default=["S01","R01"])
    p.add_argument("--root")
    p.add_argument("--labels-dir",help="Optional authorized external per-sequence or device-wide NPY labels")
    p.add_argument("--size-only",action="store_true",help="Skip per-file SHA-256 (not default)")
    p.add_argument("--decode-all",action="store_true",help="Fully decode every image")
    p.add_argument("--require-labels",action="store_true")

def execute(args):
    out=run_dir(args.cmd)
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    version="0.2.0" if args.cmd=="ipad-fetch" else "0.2.1.1"
    try:
        result=acquire(args,out) if args.cmd=="ipad-fetch" else profile(args,out)
        write_json(out/"gate.json",{"status":"PASS","version":version,
                                   "elapsed_seconds":time.perf_counter()-start,**result})
    except Exception as exc:
        write_json(out/"gate.json",{"status":"FAIL","version":version,
                                   "error":str(exc),"traceback":traceback.format_exc()})
        raise
    print("PASS",flush=True)
