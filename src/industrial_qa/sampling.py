"""Train-only temporal sampling trade-offs from validated v0.2.2 artifacts."""
from __future__ import annotations

import csv
import itertools
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from .core import ROOT, digest, run_dir, write_json
from .dynamics import motion_energy, ordered_train_groups, period_diagnostics
from .ipad import selected_devices, verify_manifest

VERSION = "0.2.3"
LENGTHS = (4, 8, 16, 32)
STRIDES = (1, 2, 4, 8)
BASELINE = (8, 2)
EPS = 1e-10

def span(length, stride):
    return (length-1)*stride+1

def windows(n, length, stride):
    return max(0, n-span(length,stride)+1)

def load_run(run, root, devices, verify_signals=False):
    """Validate historical run structure, reconstruct period diagnostics, optionally re-decode."""
    names=("experiment.json","gate.json","dynamics.json","sequences.csv","signals.jsonl")
    hashes={name:digest(run/name) for name in names}
    exp=json.loads((run/"experiment.json").read_text())
    gate=json.loads((run/"gate.json").read_text())
    dyn=json.loads((run/"dynamics.json").read_text())
    meta=json.loads((root/"provenance.json").read_text())
    cfg=exp["config"]
    if (gate.get("status")!="PASS" or gate.get("version")!="0.2.2"
            or exp.get("version")!="0.2.2" or exp["source"]!=meta
            or cfg!=dyn["config"] or any(gate.get(k)!=v for k,v in dyn.items())
            or cfg["split"]!="train" or cfg["frame_stride"]!=1
            or dyn["test_sequences_analyzed"]!=0 or sorted(dyn["devices"])!=devices
            or not set(devices)<=set(meta["devices"])):
        raise ValueError("Incompatible dynamics gate, configuration, devices or provenance")
    if (cfg["min_motion_std"]!=1e-5 or len(cfg["resize"])!=2
            or not all(isinstance(x,int) and 16<=x<=512 for x in cfg["resize"])
            or not 2<=cfg["min_period_frames"]<=cfg["max_period_frames"]<=10000
            or cfg["min_cycles"]<3 or not 0<cfg["min_acf"]<=1
            or not 0<cfg["min_spectral_fraction"]<=1):
        raise ValueError("Unsupported dynamics configuration")
    verified=verify_manifest(root,meta,True)
    if verified!=dyn["manifest_verified_files"]:
        raise ValueError("Dynamics file count differs from verified manifest")
    expected={(d,seq):paths for (d,_,seq),paths in ordered_train_groups(root/"dataset",devices)}
    def read_index(records):
        index={}
        for row in records:
            key=(row["device"],row["sequence"])
            if key in index:
                raise ValueError(f"Duplicate dynamics sequence: {key}")
            index[key]=row
        if set(index)!=set(expected):
            raise ValueError("Dynamics sequence inventory differs from training inventory")
        return index
    with (run/"sequences.csv").open(newline="") as f:
        rows=read_index(csv.DictReader(f))
    with (run/"signals.jsonl").open() as f:
        signals=read_index(json.loads(line) for line in f)
    if (dyn["train_sequences"]!=len(expected)
            or dyn["train_frames"]!=sum(map(len,expected.values()))
            or dyn["motion_samples"]!=sum(len(p)-1 for p in expected.values())):
        raise ValueError("Dynamics frame or sequence totals disagree")
    records=[]
    for key,paths in sorted(expected.items()):
        row,signal=rows[key],signals[key]
        x=np.asarray(signal["motion_energy"],dtype=np.float64)
        n=len(paths)
        if (int(row["frames"])!=n or int(row["samples"])!=n-1
                or x.shape!=(n-1,) or not np.isfinite(x).all()
                or np.any((x<0)|(x>1))):
            raise ValueError(f"Invalid dynamics signal or frame count: {key}")
        if verify_signals:
            actual=motion_energy(paths,*cfg["resize"])
            if not np.allclose(actual,x,rtol=0,atol=1e-12):
                raise ValueError(f"Re-decoded motion signal disagrees: {key}")
        result,acf,freq,power=period_diagnostics(x,cfg["min_period_frames"],
             cfg["max_period_frames"],cfg["min_cycles"],cfg["min_acf"],
             cfg["min_spectral_fraction"],cfg["min_motion_std"])
        if (row["status"]!=result["status"]
                or (int(row["period_candidate_frames"]) if row["period_candidate_frames"] else None)
                   !=result["period_candidate_frames"]):
            raise ValueError(f"Recomputed period diagnostics disagree: {key}")
        for field,actual in (("acf",acf),("fft_frequency_cycles_per_frame",freq),("fft_power",power)):
            saved=np.asarray([float(v) if v is not None else np.nan
                              for v in signal[field]],dtype=np.float64)
            if saved.shape!=actual.shape or not np.allclose(saved,actual,rtol=1e-7,atol=1e-10,equal_nan=True):
                raise ValueError(f"Recomputed {field} disagrees: {key}")
        records.append({"device":key[0],"sequence":key[1],"frames":n,
                        "period":result["period_candidate_frames"],"signal":x})
    if hashes!={name:digest(run/name) for name in names}:
        raise ValueError("Dynamics artifacts changed during read")
    return records,{"source":meta,"dynamics_run":run.name,"artifact_sha256":hashes,
                    "dynamics_config":cfg,"manifest_verified_files":verified,
                    "signal_redecoded":verify_signals,
                    "signal_integrity_scope":"redecoded from frames" if verify_signals else
                    "historical signal consistency; v0.2.2 did not hash its outputs at creation"}

def signal_proxies(x, strides=STRIDES):
    """Phase-averaged interpolation on identical interior support for all strides."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=1 or not np.isfinite(x).all():
        raise ValueError("Expected finite 1-D signal")
    m=max(strides)-1
    # Both endpoints of every interpolant surround the same reference interior.
    ref=np.arange(m,len(x)-m)
    if len(ref)<2:
        return {s:{"status":"too_short","reference_samples":len(ref),
                   "nmse":None,"retention":None,"alias_power":None} for s in strides}
    y=x[ref]
    var=float(np.mean((y-y.mean())**2))
    if var<EPS:
        return {s:{"status":"low_variance","reference_samples":len(ref),
                   "nmse":None,"retention":None,"alias_power":None} for s in strides}
    # Separate spectral diagnostic on full signal, detrended and Hann-windowed.
    t=np.arange(len(x),dtype=np.float64); t-=t.mean()
    z=x-x.mean(); z-=t*(np.dot(t,z)/np.dot(t,t))
    power=np.abs(np.fft.rfft(z*np.hanning(len(x))))**2
    freq=np.fft.rfftfreq(len(x))
    total=float(power[1:].sum())
    result={}
    for s in strides:
        errors=[]
        for phase in range(s):
            idx=np.arange(phase,len(x),s)
            if idx[0]>ref[0] or idx[-1]<ref[-1]:
                raise RuntimeError("Common reference support is not bracketed")
            reconstructed=np.interp(ref,idx,x[idx])
            errors.append(float(np.mean((reconstructed-y)**2)))
        nmse=float(np.mean(errors)/var)
        # Exactly at Nyquist is counted separately as potentially phase-ambiguous.
        alias=float(power[(freq>=1/(2*s))&(freq>0)].sum()/total) if total>EPS else None
        result[s]={"status":"ok","reference_samples":len(ref),"nmse":nmse,
                   "retention":float(np.clip(1-nmse,0,1)),
                   "alias_power":alias}
    return result

def token_cost(length, cfg):
    """Per-clip token budgets for the current workshop recipe, including readouts."""
    sizes=(cfg["global_size"],cfg["local_size"])
    keeps=(cfg["keep_global"],cfg["keep_local"])
    locals_=cfg["num_locals"]
    if (any(not isinstance(n,int) or n<=0 or n%16 for n in sizes)
            or not isinstance(locals_,int) or locals_<1
            or any(not isinstance(k,int) or not 1<=k<=(n//16)**2 for n,k in zip(sizes,keeps))):
        raise ValueError("Unsupported workshop token budget")
    train=[length*k+1 for k in keeps]
    full=[length*(n//16)**2+1 for n in sizes]
    return {"train_global_tokens":train[0],"train_local_tokens":train[1],
            "train_total_tokens":train[0]+locals_*train[1],
            "train_attention_proxy":train[0]**2+locals_*train[1]**2,
            "full_global_tokens":full[0],"full_global_attention_proxy":full[0]**2,
            "full_multiview_tokens":full[0]+locals_*full[1],
            "full_multiview_attention_proxy":full[0]**2+locals_*full[1]**2}

def mean_or_none(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None

def quantiles(values):
    return np.quantile(values,[.25,.5,.75]).tolist() if values else [None]*3

def compare(records,cfg):
    detail=[]
    for r in records:
        proxies=signal_proxies(r["signal"])
        for l,s in itertools.product(LENGTHS,STRIDES):
            w=windows(r["frames"],l,s)
            p=r["period"]
            coverage=(l-1)*s/p if p is not None else None
            detail.append({"device":r["device"],"sequence":r["sequence"],"frames":r["frames"],
                "length":l,"stride":s,"span":span(l,s),"eligible_windows":w,
                "period_frames":p,"nominal_period_coverage":coverage,
                "eligible_cycle_covered":bool(w and coverage>=1) if p is not None else None,
                "nyquist_safe":bool(2*s<p) if p is not None else None,
                "eligible_safe_cycle":bool(w and coverage>=1 and 2*s<p) if p is not None else None,
                **proxies[s]})
    result=[]
    for dev in sorted({r["device"] for r in records}):
        for l,s in itertools.product(LENGTHS,STRIDES):
            rows=[r for r in detail if (r["device"],r["length"],r["stride"])==(dev,l,s)]
            eligible=[r for r in rows if r["eligible_windows"]]
            known=[r for r in rows if r["period_frames"] is not None]
            cov=[r["nominal_period_coverage"] for r in eligible if r["period_frames"] is not None]
            q=quantiles(cov)
            proxy=[r for r in rows if r["retention"] is not None]
            result.append({"device":dev,"length":l,"stride":s,"span":span(l,s),
                "sequences":len(rows),"eligible_sequences":len(eligible),
                "eligible_fraction":len(eligible)/len(rows),
                "eligible_windows":sum(r["eligible_windows"] for r in rows),
                "known_period_sequences":len(known),
                "eligible_known_period_sequences":len(cov),
                "period_coverage_q25":q[0],"period_coverage_median":q[1],"period_coverage_q75":q[2],
                "cycle_coverage_fraction":mean_or_none([r["eligible_cycle_covered"] for r in known]),
                "nyquist_safe_fraction":mean_or_none([r["nyquist_safe"] for r in known]),
                "safe_cycle_fraction":mean_or_none([r["eligible_safe_cycle"] for r in known]),
                "proxy_sequences":len(proxy),"proxy_eligible_sequences":sum(bool(r["eligible_windows"]) for r in proxy),
                "mean_nmse":mean_or_none([r["nmse"] for r in proxy]),
                "mean_retention":mean_or_none([r["retention"] for r in proxy]),
                "alias_sequences":sum(r["alias_power"] is not None for r in proxy),
                "mean_alias_power":mean_or_none([r["alias_power"] for r in proxy]),
                **token_cost(l,cfg)})
    return result,detail

def pareto(rows):
    """Per-device frontier. Never impute missing objectives."""
    axes={"eligible_fraction":1,"safe_cycle_fraction":1,"mean_retention":1,
          "mean_alias_power":-1,"train_attention_proxy":-1}
    active=[k for k in axes if all(r[k] is not None for r in rows)]
    excluded=[k for k in axes if k not in active]
    feasible=[r for r in rows if r["eligible_sequences"]>0]
    def dominates(a,b):
        delta=[axes[k]*(a[k]-b[k]) for k in active]
        return all(d>=-1e-12 for d in delta) and any(d>1e-12 for d in delta)
    front=[r for r in feasible if not any(dominates(other,r) for other in feasible)]
    return {"objectives":{k:"max" if axes[k]>0 else "min" for k in active},
            "excluded_missing_objectives":excluded,
            "candidates":[{"length":r["length"],"stride":r["stride"]} for r in front],
            "selection_status":"no_policy_selected",
            "reason":"exploratory proxy frontier; no predeclared utility or downstream validation"}

def plot(rows, fronts, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    devices=sorted(fronts)
    fig,axes=plt.subplots(len(devices),2,figsize=(12,4*len(devices)),squeeze=False)
    for i,dev in enumerate(devices):
        r=[x for x in rows if x["device"]==dev]
        candidates={(x["length"],x["stride"]) for x in fronts[dev]["candidates"]}
        for j,field in enumerate(("safe_cycle_fraction","mean_retention")):
            ax=axes[i,j]
            for x in r:
                if x[field] is None or not x["eligible_sequences"]: continue
                pair=(x["length"],x["stride"])
                ax.scatter(x["train_attention_proxy"],x[field],marker="o" if pair in candidates else "x",
                           color=f"C{STRIDES.index(x['stride'])}")
                ax.annotate(f"{pair[0]}/{pair[1]}",(x["train_attention_proxy"],x[field]),
                            xytext=(3,3),textcoords="offset points",fontsize=7)
            ax.set(xscale="log",xlabel="Sparse training attention proxy / clip",
                   ylabel=field,title=f"{dev} — {field}",ylim=(-.05,1.1))
            ax.grid(alpha=.2)
            if not any(x[field] is not None and x["eligible_sequences"] for x in r):
                ax.text(.5,.5,"No available evidence",transform=ax.transAxes,ha="center")
    fig.tight_layout(); fig.savefig(out/"pareto.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(len(devices),2,figsize=(10,3.5*len(devices)),squeeze=False)
    for i,dev in enumerate(devices):
        r=[x for x in rows if x["device"]==dev]
        for j,field in enumerate(("eligible_fraction","safe_cycle_fraction")):
            matrix=np.array([[next((x[field] for x in r if (x["length"],x["stride"])==(l,s)),None)
                              for s in STRIDES] for l in LENGTHS],dtype=float)
            ax=axes[i,j]; im=ax.imshow(matrix,vmin=0,vmax=1,aspect="auto")
            ax.set(xticks=range(len(STRIDES)),xticklabels=STRIDES,yticks=range(len(LENGTHS)),
                   yticklabels=LENGTHS,xlabel="Stride",ylabel="Clip length",title=f"{dev} — {field}")
            for a,b in itertools.product(range(len(LENGTHS)),range(len(STRIDES))):
                v=matrix[a,b]; ax.text(b,a,f"{v:.2f}" if np.isfinite(v) else "NA",ha="center",va="center",
                                        color="white" if not np.isfinite(v) or v<.45 else "black")
            fig.colorbar(im,ax=ax)
    fig.tight_layout(); fig.savefig(out/"coverage.png",dpi=150); plt.close(fig)

def analyze(args,out):
    devices=selected_devices(args.devices)
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    run=Path(args.dynamics_run).resolve()
    records,provenance=load_run(run,root,devices,args.verify_signals)
    workshop_path=ROOT/"configs/workshop.json"
    workshop=json.loads(workshop_path.read_text())
    cfg={**provenance,"split":"train","lengths":list(LENGTHS),"strides":list(STRIDES),
         "baseline":list(BASELINE),"workshop_config":workshop,"workshop_sha256":digest(workshop_path),
         "proxy_variance_floor":EPS,"reference_margin":max(STRIDES)-1,
         "proxy_scope":"scalar motion-energy decimation; not sampled-image or latent information"}
    write_json(out/"experiment.json",{"version":VERSION,"config":cfg})
    rows,details=compare(records,workshop)
    fronts={d:pareto([r for r in rows if r["device"]==d]) for d in devices}
    for name,data in (("policies.csv",rows),("sequences.csv",details)):
        with (out/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    plot(rows,fronts,out)
    result={"devices":devices,"train_sequences":len(records),"train_frames":sum(r["frames"] for r in records),
            "test_sequences_analyzed":0,"policies_per_device":len(LENGTHS)*len(STRIDES),
            "policy_rows":len(rows),"sequence_policy_rows":len(details),
            "period_unit":"frame_intervals","fps":None,"pareto":fronts,"policies":rows,
            "sampling_policy_selected":False,"scientific_validation":"pending",
            "dynamics_run":run.name,"source_artifact_sha256":provenance["artifact_sha256"],
            "signal_redecoded":args.verify_signals}
    write_json(out/"sampling.json",result)
    write_json(out/"decision.json",{"status":"no_policy_selected","baseline":{"length":8,"stride":2},
               "baseline_scope":"unvalidated workshop comparator, not optimum",
               "pareto":fronts,"next":"review trade-offs; freeze candidate before confirmatory validation"})
    lines=["# IPAD temporal sampling — train only","",
           f"Source dynamics run: {run.name}; {len(records)} training sequences.",
           "Policy: L/stride. Retention is a scalar motion-energy proxy; attention is a cost proxy.",""]
    def fmt(v): return "NA" if v is None else f"{v:.3f}"
    for dev in devices:
        lines += [f"## {dev}","", "| L/s | Span | Eligible videos | Windows | Safe cycle fraction | Retention | Alias power | Attention proxy | Pareto |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        front={(x["length"],x["stride"]) for x in fronts[dev]["candidates"]}
        for r in rows:
            if r["device"]!=dev: continue
            pair=(r["length"],r["stride"])
            lines.append(f"| {pair[0]}/{pair[1]} | {r['span']} | {r['eligible_sequences']}/{r['sequences']} | "
                         f"{r['eligible_windows']} | {fmt(r['safe_cycle_fraction'])} | {fmt(r['mean_retention'])} | "
                         f"{fmt(r['mean_alias_power'])} | {r['train_attention_proxy']} | {'yes' if pair in front else 'no'} |")
        lines+=["",f"Excluded missing Pareto objectives: {fronts[dev]['excluded_missing_objectives'] or 'none'}",""]
    lines+=["No policy selected. Workshop 8/2 remains an unvalidated comparator.",
            "No test images decoded, no FPS assumed, no measured inference cost or anomaly performance.",
            "PASS means successful comparison, not H2 support."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    return result

def add_parser(sub):
    p=sub.add_parser("ipad-sampling",help="Train-only clip/stride comparison from v0.2.2")
    p.add_argument("--devices",nargs="+",default=["S01","R01"])
    p.add_argument("--root")
    p.add_argument("--dynamics-run",required=True,help="Explicit successful v0.2.2 artifact directory")
    p.add_argument("--verify-signals",action="store_true",help="Re-decode training frames to verify historical motion signals")

def execute(args):
    out=run_dir("ipad-sampling")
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
