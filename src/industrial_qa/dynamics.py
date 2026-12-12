"""Train-only exploratory temporal dynamics; periods are in frame intervals."""
from __future__ import annotations

import csv
import json
import re
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .core import ROOT, run_dir, write_json
from .ipad import find_sequences, selected_devices, verify_manifest

VERSION = "0.2.2"

def ordered_train_groups(dataset, devices):
    groups = find_sequences(dataset, devices)
    for key, paths in sorted(groups.items()):
        if key[1] != "train":
            continue
        paths = sorted(paths, key=lambda p: p.name)
        indices = [re.search(r"(\d+)$", p.stem) for p in paths]
        if not all(indices):
            raise ValueError(f"Unverifiable frame numbering: {key}")
        indices = [int(m.group(1)) for m in indices]
        if any(b-a != 1 for a,b in zip(indices,indices[1:])):
            raise ValueError(f"Nonconsecutive lexicographic frame order: {key}")
        yield key, paths

def motion_energy(paths, width=96, height=96):
    # Streaming, fixed-size grayscale; no frames from another sequence.
    previous = None
    values = []
    for path in paths:
        with Image.open(path) as im:
            current = np.asarray(im.convert("L").resize((width,height),
                                 Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
        if previous is not None:
            values.append(float(np.abs(current-previous).mean()))
        previous = current
    return np.asarray(values, dtype=np.float64)

def local_peaks(values, lo, hi):
    return [k for k in range(lo,hi+1)
            if k > 0 and k+1 < len(values)
            and np.isfinite(values[k])
            and values[k] > values[k-1] and values[k] >= values[k+1]]

def period_diagnostics(signal, min_period=4, max_period=96,
                       min_cycles=3, min_acf=0.45, min_spectral_fraction=0.15,
                       min_std=1e-5):
    """Agreement heuristic, not a calibrated hypothesis test or ground-truth period."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite 1-D motion signal")
    n = len(x)
    base = {"samples":n,"motion_mean":float(x.mean()) if n else None,
            "motion_std":float(x.std()) if n else None,
            "acf_period_frames":None,"acf_peak":None,"fft_period_frames":None,
            "fft_band_peak_fraction":None,"period_candidate_frames":None,
            "status":"too_short"}
    empty = np.empty(0, dtype=np.float64)
    hi = min(max_period,n//min_cycles)
    if hi < min_period or n < 8:
        return base, empty, empty, empty
    if x.std() < min_std:
        base["status"]="low_variance"
        return base, empty, empty, empty
    # Remove mean and linear trend; both diagnostics use the same signal.
    t = np.arange(n,dtype=np.float64)
    t -= t.mean()
    z = x-x.mean()
    z -= t * (np.dot(t,z)/np.dot(t,t))
    if z.std() < min_std:
        base["status"]="low_variance_after_detrend"
        return base, empty, empty, empty
    # Overlap-wise normalized correlation, include one extra lag for peak test.
    acf = np.full(hi+2,np.nan)
    acf[0]=1.0
    for lag in range(1,hi+2):
        a,b = z[:-lag],z[lag:]
        a,b = a-a.mean(),b-b.mean()
        denom = np.linalg.norm(a)*np.linalg.norm(b)
        if denom > 0:
            acf[lag]=np.clip(np.dot(a,b)/denom,-1,1)
    peaks = [k for k in local_peaks(acf,min_period,hi) if acf[k]>=min_acf]
    if peaks:
        strongest=max(acf[k] for k in peaks)
        # Prefer the earliest near-maximal peak to avoid integer multiples.
        lag=min(k for k in peaks if acf[k]>=0.90*strongest)
        base.update(acf_period_frames=lag,acf_peak=float(acf[lag]))
    # Hann-windowed FFT. No zero-padding to claim additional frequency resolution.
    freq=np.fft.rfftfreq(n,d=1.0)
    power=np.abs(np.fft.rfft(z*np.hanning(n)))**2
    valid=np.flatnonzero((freq>=1/hi)&(freq<=1/min_period)&(freq>0))
    if valid.size:
        k=int(valid[np.argmax(power[valid])])
        total=float(power[1:].sum())
        frac=float(power[k]/total) if total>0 else 0.0
        base.update(fft_period_frames=float(1/freq[k]),fft_band_peak_fraction=frac)
    p,q=base["acf_period_frames"],base["fft_period_frames"]
    if p is None:
        base["status"]="no_acf_peak"
    elif q is None or base["fft_band_peak_fraction"] < min_spectral_fraction:
        base["status"]="weak_spectrum"
    elif abs(p-q)>max(2.0,0.20*p):
        base["status"]="acf_fft_disagree"
    else:
        base.update(status="candidate",period_candidate_frames=p)
    return base,acf,freq,power

def summarize(rows, devices):
    result={}
    for dev in devices:
        r=[x for x in rows if x["device"]==dev]
        p=[x["period_candidate_frames"] for x in r if x["period_candidate_frames"] is not None]
        qs=np.quantile(p,[.25,.5,.75]).tolist() if p else [None]*3
        result[dev]={"train_sequences":len(r),"train_frames":sum(x["frames"] for x in r),
                     "candidate_sequences":len(p),"candidate_fraction":len(p)/len(r),
                     "period_q25_frames":qs[0],"period_median_frames":qs[1],
                     "period_q75_frames":qs[2],
                     "status_counts":dict(Counter(x["status"] for x in r))}
    return result

def plot_summary(rows, details, devices, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(len(devices),3,figsize=(13,3.2*len(devices)),squeeze=False)
    for i,dev in enumerate(devices):
        subset=[x for x in rows if x["device"]==dev]
        candidates=[x for x in subset if x["status"]=="candidate"]
        # Deterministic example, not an unbiased representative: first accepted ID.
        row=(candidates or subset)[0]
        x,acf,freq,power=details[(dev,row["sequence"])]
        ax=axes[i,0]; ax.plot(np.arange(1,len(x)+1),x,lw=1)
        ax.set(title=f"{dev}/{row['sequence']} ({row['status']})",xlabel="Frame interval",ylabel="Mean abs. difference")
        ax=axes[i,1]
        if len(acf): ax.plot(np.arange(len(acf)),acf,lw=1)
        if row["period_candidate_frames"] is not None: ax.axvline(row["period_candidate_frames"],ls="--")
        ax.set(title="Overlap-normalized ACF",xlabel="Lag (frames)",ylabel="Correlation",ylim=(-1.05,1.05))
        ax=axes[i,2]
        if len(freq)>1:
            total=power[1:].sum()
            ax.plot(freq[1:],power[1:]/total if total>0 else power[1:],lw=1)
        ax.set(title="Hann periodogram",xlabel="Cycles / frame",ylabel="Power fraction")
    fig.tight_layout(); fig.savefig(out/"diagnostics.png",dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for dev in devices:
        p=[r["period_candidate_frames"] for r in rows if r["device"]==dev and r["status"]=="candidate"]
        if p:
            k,c=np.unique(p,return_counts=True); ax.plot(k,c,marker="o",label=dev)
    if any(r["status"]=="candidate" for r in rows): ax.legend()
    else: ax.text(.5,.5,"No candidates passed heuristic",transform=ax.transAxes,ha="center")
    ax.set(xlabel="Candidate period (frames)",ylabel="Sequence count",title="Train-only period candidates")
    fig.tight_layout(); fig.savefig(out/"period_distribution.png",dpi=140); plt.close(fig)

def analyze(args,out):
    devices=selected_devices(args.devices)
    if not (16<=args.resize<=512 and 2<=args.min_period<=args.max_period<=10000
            and args.min_cycles>=3 and 0<args.min_acf<=1 and 0<args.min_spectral_fraction<=1):
        raise ValueError("Invalid dynamics parameters")
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    meta=json.loads((root/"provenance.json").read_text())
    if not set(devices)<=set(meta["devices"]):
        raise ValueError("Requested devices not present in provenance")
    verified=verify_manifest(root,meta,True)
    config={"resize":[args.resize,args.resize],"min_period_frames":args.min_period,
            "max_period_frames":args.max_period,"min_cycles":args.min_cycles,
            "min_acf":args.min_acf,"min_spectral_fraction":args.min_spectral_fraction,
            "min_motion_std":1e-5,"split":"train","frame_stride":1,
            "agreement_tolerance":"max(2 frames, 20% of ACF lag)",
            "spectral_fraction_denominator":"all non-DC FFT power"}
    write_json(out/"experiment.json",{"version":VERSION,"config":config,"source":meta})
    rows,details={},{}
    for key,paths in ordered_train_groups(root/"dataset",devices):
        dev,_,seq=key
        x=motion_energy(paths,args.resize,args.resize)
        metrics,acf,freq,power=period_diagnostics(x,args.min_period,args.max_period,
                            args.min_cycles,args.min_acf,args.min_spectral_fraction)
        row={"device":dev,"sequence":seq,"frames":len(paths),**metrics}
        rows[(dev,seq)]=row
        details[(dev,seq)]=(x,acf,freq,power)
        print(json.dumps(row,allow_nan=False),flush=True)
    rows=list(rows.values())
    if not rows or any(not any(r["device"]==d for r in rows) for d in devices):
        raise ValueError("No training sequences for one or more selected devices")
    summary=summarize(rows,devices)
    with (out/"sequences.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Separate arrays for each video; no artificial discontinuities across videos.
    with (out/"signals.jsonl").open("w") as f:
        for (dev,seq),(x,acf,freq,power) in details.items():
            f.write(json.dumps({"device":dev,"sequence":seq,"motion_energy":x.tolist(),
                      "acf":[float(v) if np.isfinite(v) else None for v in acf],
                      "fft_frequency_cycles_per_frame":freq.tolist(),"fft_power":power.tolist()},
                      allow_nan=False)+"\n")
    plot_summary(rows,details,devices,out)
    result={"config":config,"manifest_verified_files":verified,"devices":devices,
            "train_sequences":len(rows),"train_frames":sum(r["frames"] for r in rows),
            "motion_samples":sum(r["samples"] for r in rows),
            "test_sequences_analyzed":0,"summary":summary,
            "fps":None,"period_unit":"frame_intervals",
            "scope":"exploratory train-only motion-energy periodicity; not machine-cycle ground truth",
            "sampling_policy_selected":False,"scientific_validation":"pending"}
    write_json(out/"dynamics.json",result)
    lines=["# IPAD temporal dynamics — train only","",
           "| Device | Sequences | Frames | Candidates | Median (frames) | Q25 | Q75 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for d,s in summary.items():
        lines.append(f"| {d} | {s['train_sequences']} | {s['train_frames']} | {s['candidate_sequences']} | "
                     f"{s['period_median_frames']} | {s['period_q25_frames']} | {s['period_q75_frames']} |")
    lines+=["","## Candidate status counts",""]+[f"- {d}: {s['status_counts']}" for d,s in summary.items()]
    lines+=["","Test sequences analyzed: 0. FPS: unknown; no conversion to seconds.",
            "Candidate periods describe scalar motion energy, not necessarily full physical cycles.",
            "ACF/FFT agreement is heuristic; harmonics, lighting and camera motion may confound it.",
            "PASS means execution integrity, including when there are no accepted candidates.",
            "Clip length and frame stride are not selected in this version."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    return result

def add_parser(sub):
    p=sub.add_parser("ipad-dynamics",help="Train-only motion energy and periodicity")
    p.add_argument("--devices",nargs="+",default=["S01","R01"])
    p.add_argument("--root")
    p.add_argument("--resize",type=int,default=96)
    p.add_argument("--min-period",type=int,default=4)
    p.add_argument("--max-period",type=int,default=96)
    p.add_argument("--min-cycles",type=int,default=3)
    p.add_argument("--min-acf",type=float,default=.45)
    p.add_argument("--min-spectral-fraction",type=float,default=.15)

def execute(args):
    out=run_dir("ipad-dynamics")
    print(f"Artifacts: {out}",flush=True)
    start=time.perf_counter()
    try:
        result=analyze(args,out)
        write_json(out/"gate.json",{"status":"PASS","version":VERSION,
                                    "elapsed_seconds":time.perf_counter()-start,**result})
    except Exception as exc:
        write_json(out/"gate.json",{"status":"FAIL","version":VERSION,
                                   "error":str(exc),"traceback":traceback.format_exc()})
        raise
    print("PASS",flush=True)
