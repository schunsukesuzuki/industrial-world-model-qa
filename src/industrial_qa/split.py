"""Grouped split, exact-content audit and fit-only sampling revalidation."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import re
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .core import ROOT, digest, environment, run_dir, write_json
from .ipad import find_sequences, selected_devices, verify_manifest
from .dynamics import ordered_train_groups, motion_energy, period_diagnostics
from .sampling import compare, pareto, LENGTHS, STRIDES

VERSION = "0.3.1"
SPLIT_ALGORITHM = "exact-content-components-greedy-v1"


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def inventory(root, devices):
    """Verify every manifest file; group all selected image paths by original sequence."""
    meta = json.loads((root/"provenance.json").read_text())
    if not set(devices) <= set(meta["devices"]):
        raise ValueError("Requested devices missing from provenance")
    verified = verify_manifest(root, meta)
    dataset = root/"dataset"
    manifest = {r["path"]:r["sha256"] for r in
                (json.loads(line) for line in (root/"files.jsonl").read_text().splitlines())}
    groups = {k:tuple(sorted(v,key=lambda p:p.name)) for k,v in
              sorted(find_sequences(dataset,devices).items())}
    # Reuse established training-order contract; also verify test order without decoding.
    for key, paths in groups.items():
        indices = [re.search(r"([0-9]+)$",p.stem) for p in paths]
        if not all(indices) or any(int(b.group(1))-int(a.group(1)) != 1
                                   for a,b in zip(indices,indices[1:])):
            raise ValueError(f"Unverifiable or nonconsecutive frame order: {key}")
    train = dict(ordered_train_groups(dataset,devices))
    if set(train) != {k for k in groups if k[1]=="train"}:
        raise ValueError("Training inventory mismatch")
    owners = defaultdict(Counter)
    for key,paths in groups.items():
        for p in paths:
            owners[manifest[p.relative_to(dataset).as_posix()]][key] += 1
    return meta, verified, groups, owners


def exact_components(train_keys, owners):
    """Connected components of training videos sharing at least one exact file hash."""
    parent = {k:k for k in train_keys}
    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for counts in owners.values():
        keys = sorted(k for k in counts if k in parent)
        if len(keys)>1:
            first = keys[0]
            for k in keys[1:]:
                a,b = find(first),find(k)
                if a!=b:
                    parent[max(a,b)] = min(a,b)
    components = defaultdict(list)
    for k in sorted(parent):
        components[find(k)].append(k)
    return sorted(tuple(v) for v in components.values())


def grouped_split(groups, owners, devices, seed=42, fraction=.2):
    """Assign exact-connected train components, never use test content for assignment."""
    if not 0 < fraction < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Invalid split seed or validation fraction")
    train = sorted(k for k in groups if k[1]=="train")
    totals = Counter(k[0] for k in train)
    if any(totals[d]<2 for d in devices):
        raise ValueError("Need at least two training sequences per device")
    target = {d:max(1,min(totals[d]-1,math.floor(totals[d]*fraction+.5))) for d in devices}
    components = exact_components(train,owners)
    counts = [Counter(k[0] for k in c) for c in components]
    # Minimize normalized squared target error; stable SHA-based seeded tie-break.
    rank = [canonical_hash([seed,c]) for c in components]
    val = Counter()
    chosen = set()
    def loss(v):
        return sum(((v[d]-target[d])/target[d])**2 for d in devices)
    while True:
        choices = []
        for i,c in enumerate(counts):
            if i in chosen:
                continue
            v = val+c
            if any(v[d]>=totals[d] for d in devices):
                continue
            gain = loss(val)-loss(v)
            if gain>1e-12:
                choices.append((-gain,rank[i],i))
        if not choices:
            break
        i = min(choices)[2]
        chosen.add(i)
        val += counts[i]
    if any(not 0<val[d]<totals[d] for d in devices):
        raise ValueError("Cannot construct nonempty per-device fit/validation with greedy exact components")
    assignment = {k:"locked_test" for k in groups if k[1]=="test"}
    for i,c in enumerate(components):
        assignment.update({k:"validation" if i in chosen else "fit" for k in c})
    return assignment, components, target


def exact_audit(owners, assignment):
    """Exact file-byte equality, not decoded-pixel or semantic equivalence."""
    rows = []
    for sha, counts in sorted(owners.items()):
        parts = Counter()
        for key,n in counts.items():
            parts[assignment[key]] += n
        if len(parts)>1:
            rows.append(dict(sha256=sha, partitions=dict(sorted(parts.items())),
                             sequences=[dict(device=k[0],official_split=k[1],sequence=k[2],
                                             partition=assignment[k],frames=n)
                                        for k,n in sorted(counts.items())]))
    return rows


def dhash(path):
    """64-bit horizontal difference hash; not an identity or semantic proof."""
    with Image.open(path) as im:
        x = np.asarray(im.convert("L").resize((9,8),Image.Resampling.BILINEAR),
                       dtype=np.uint8)
    bits = (x[:,1:]>x[:,:-1]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(),"big")


def representative_positions(n, limit):
    k = min(n,limit)
    if k==1:
        return [0]
    return [i*(n-1)//(k-1) for i in range(k)]


def perceptual_audit(groups, assignment, samples=5, threshold=4, audit_test=False):
    """Bounded sequence-pair review; never alter assignments using these results."""
    if not 2<=samples<=16 or not 0<=threshold<=64:
        raise ValueError("Invalid perceptual audit configuration")
    hashes = {}
    for key,paths in sorted(groups.items()):
        if assignment[key]=="locked_test" and not audit_test:
            continue
        hashes[key] = [(i,dhash(paths[i])) for i in representative_positions(len(paths),samples)]
    rows = []
    compared = 0
    for a,b in itertools.combinations(hashes,2):
        if assignment[a]==assignment[b]:
            continue
        compared += 1
        distances = [(int((x^y).bit_count()),i,j) for i,x in hashes[a] for j,y in hashes[b]]
        best = min(distances)
        matches = [(i,j) for d,i,j in distances if d<=threshold]
        if matches:
            rows.append(dict(a=list(a),b=list(b),partition_a=assignment[a],
                             partition_b=assignment[b],min_hamming=best[0],
                             frame_a=best[1],frame_b=best[2],matching_pairs=len(matches),
                             sampled_a=len(hashes[a]),sampled_b=len(hashes[b]),
                             matched_a=len({i for i,j in matches}),
                             matched_b=len({j for i,j in matches})))
    return rows, dict(sequence_pairs_compared=compared, flagged_pairs=len(rows),
                      sampled_train_frames=sum(len(h) for k,h in hashes.items() if k[1]=="train"),
                      sampled_test_frames=sum(len(h) for k,h in hashes.items() if k[1]=="test"),
                      samples_per_sequence=samples,hamming_threshold=threshold,
                      test_perceptual_audited=audit_test,
                      scope="sampled grayscale difference hash; static scenes may match")


def fit_revalidation(groups, assignment, workshop):
    records = []
    diagnostics = []
    for key,paths in sorted(groups.items()):
        if assignment[key]!="fit":
            continue
        signal = motion_energy(paths,96,96)
        result,*_ = period_diagnostics(signal)
        records.append(dict(device=key[0],sequence=key[2],frames=len(paths),
                            period=result["period_candidate_frames"],signal=signal))
        diagnostics.append(dict(device=key[0],sequence=key[2],frames=len(paths),**result))
    rows, details = compare(records,workshop)
    fronts = {d:pareto([r for r in rows if r["device"]==d])
              for d in sorted({r["device"] for r in records})}
    return dict(fit_sequences=len(records),fit_frames=sum(r["frames"] for r in records),
                validation_sequences_used=0,test_sequences_used=0,policies=rows,
                sequence_policy_rows=len(details),pareto=fronts,
                period_config=dict(resize=[96,96],min_period_frames=4,max_period_frames=96,
                                   min_cycles=3,min_acf=.45,min_spectral_fraction=.15,
                                   min_motion_std=1e-5),
                sampling_policy_selected=False,scientific_validation="pending"),diagnostics


def split_payload(meta, devices, groups, assignment, components, target, seed, fraction):
    component_ids = {key:canonical_hash(c) for c in components for key in c}
    return dict(version=VERSION,algorithm=SPLIT_ALGORITHM,
                manifest_sha256=meta["manifest_sha256"],devices=devices,
                seed=seed,validation_fraction=fraction,target_validation_sequences=target,
                prior_exposure="v0.2.2-v0.3.0 explored all official train sequences",
                assignments=[dict(device=k[0],official_split=k[1],sequence=k[2],
                                  frames=len(groups[k]),partition=assignment[k],
                                  exact_component=component_ids.get(k))
                             for k in sorted(groups)])


def load_partition(root, run, partition, expected_sha256):
    """Return verified official-train groups for fit/validation; never expose test here.

    This is a data-access guard, not an approval of near-duplicate review or model evaluation.
    """
    if partition not in ("fit","validation"):
        raise ValueError("Only fit and validation available through training API")
    root,run = Path(root),Path(run)
    path = run/"split_manifest.json"
    gate = json.loads((run/"gate.json").read_text())
    if (gate.get("status")!="PASS" or gate.get("version")!=VERSION
        or gate.get("split_manifest_sha256")!=expected_sha256
        or digest(path)!=expected_sha256):
        raise ValueError("Split lock or gate mismatch")
    lock = json.loads(path.read_text())
    if lock.get("version")!=VERSION or lock.get("algorithm")!=SPLIT_ALGORITHM:
        raise ValueError("Unsupported split lock")
    devices = selected_devices(lock["devices"])
    meta,_,groups,owners = inventory(root,devices)
    if lock["manifest_sha256"]!=meta["manifest_sha256"]:
        raise ValueError("Split dataset mismatch")
    assignment, components, target = grouped_split(groups,owners,devices,lock["seed"],lock["validation_fraction"])
    if lock!=split_payload(meta,devices,groups,assignment,components,target,lock["seed"],lock["validation_fraction"]):
        raise ValueError("Split assignment does not replay")
    if exact_audit(owners,assignment):
        raise ValueError("Exact cross-partition overlap")
    return [(k,paths) for k,paths in sorted(groups.items()) if assignment[k]==partition]


def analyze(args,out):
    devices = selected_devices(args.devices)
    root = Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    meta,verified,groups,owners = inventory(root,devices)
    assignment,components,target = grouped_split(groups,owners,devices,args.seed,args.validation_fraction)
    payload = split_payload(meta,devices,groups,assignment,components,target,args.seed,args.validation_fraction)
    write_json(out/"split_candidate.json",payload)
    exact = exact_audit(owners,assignment)
    write_json(out/"exact_duplicates.json",exact)
    # All assignments frozen before the perceptual review or fit-only revalidation.
    near,near_info = perceptual_audit(groups,assignment,args.near_samples,args.hamming_threshold,args.audit_test_perceptual)
    write_json(out/"near_duplicates.json",dict(**near_info,pairs=near))
    summary = {d:{p:dict(sequences=sum(k[0]==d and assignment[k]==p for k in groups),
                          frames=sum(len(v) for k,v in groups.items() if k[0]==d and assignment[k]==p))
                   for p in ("fit","validation","locked_test")} for d in devices}
    cfg = dict(version=VERSION,devices=devices,seed=args.seed,validation_fraction=args.validation_fraction,
               manifest_sha256=meta["manifest_sha256"],near_samples=args.near_samples,
               hamming_threshold=args.hamming_threshold,audit_test_perceptual=args.audit_test_perceptual,
               split_algorithm=SPLIT_ALGORITHM,prior_exposure=payload["prior_exposure"],
               selection_scope="fit only; no test or validation labels/scores")
    write_json(out/"experiment.json",cfg)
    result = dict(devices=devices,manifest_verified_files=verified,summary=summary,
                  train_exact_components=len(components),target_validation_sequences=target,
                  exact_cross_partition_hashes=len(exact),near_duplicate_audit=near_info,
                  near_review_required=bool(near) or not args.audit_test_perceptual,
                  split_manifest_sha256=None,sampling_policy_selected=False,
                  model_comparison_ready=False,scientific_validation="pending",
                  fit_revalidation_completed=False)
    if not exact:
        workshop_path=ROOT/"configs/workshop.json"
        fit,diag=fit_revalidation(groups,assignment,json.loads(workshop_path.read_text()))
        fit["workshop_sha256"]=digest(workshop_path)
        write_json(out/"fit_sampling.json",fit)
        write_json(out/"fit_dynamics.json",diag)
        with (out/"fit_policies.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(fit["policies"][0]))
            writer.writeheader(); writer.writerows(fit["policies"])
        write_json(out/"split_manifest.json",payload)
        result.update(split_manifest_sha256=digest(out/"split_manifest.json"),
                      fit_revalidation_completed=True,fit_sequences=fit["fit_sequences"],
                      fit_frames=fit["fit_frames"],fit_policy_rows=len(fit["policies"]),
                      fit_sequence_policy_rows=fit["sequence_policy_rows"],fit_pareto=fit["pareto"])
    result["status"]="FAIL" if exact else "PASS"
    write_json(out/"split_audit.json",result)
    lines=["# IPAD grouped split and leakage QA","",
           "| Device | Partition | Sequences | Frames |","|---|---|---:|---:|"]
    for d,parts in summary.items():
        for p,row in parts.items():
            lines.append(f"| {d} | {p} | {row['sequences']} | {row['frames']} |")
    lines+=["",f"Exact cross-partition file hashes: {len(exact)}.",
            f"Perceptual review: {near_info['flagged_pairs']} / {near_info['sequence_pairs_compared']} pairs flagged.",
            f"Sampled test images for independent perceptual audit only: {near_info['sampled_test_frames']}.",
            f"Fit-only sampling revalidation completed: {result['fit_revalidation_completed']}.",
            "No test labels or scores used; test content never influences assignment or fit policies.",
            "Exact overlap blocks split publication. Near matches are review candidates, not proven leakage.",
            "No automatic policy selection, model comparison approval, or claim of unseen validation data."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    return result


def add_parser(sub):
    p=sub.add_parser("ipad-split",help="Grouped split, leakage audit and fit-only sampling")
    p.add_argument("--devices",nargs="+",default=["S01","R01"])
    p.add_argument("--root")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--validation-fraction",type=float,default=.2)
    p.add_argument("--near-samples",type=int,default=5)
    p.add_argument("--hamming-threshold",type=int,default=4)
    p.add_argument("--audit-test-perceptual",action="store_true",
                   help="Sample test pixels for independent duplicate audit only; never tune on them")


def execute(args):
    out=run_dir("ipad-split")
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    try:
        write_json(out/"environment.json",environment(torch.device("cpu")))
        result=analyze(args,out)
        write_json(out/"gate.json",dict(version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),
                                       traceback=traceback.format_exc()))
        raise
    print(result["status"],flush=True)
    if result["status"]!="PASS":
        raise SystemExit(1)
