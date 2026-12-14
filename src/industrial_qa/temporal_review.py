"""Extended read-only temporal review of the sealed fit/validation candidates."""
from __future__ import annotations

import csv
import html
import re
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

VERSION="0.6.2.2"
SCHEMA="industrial-qa-temporal-review-v1"
SIZE=48
WINDOWS=(16,32)
ANCHORS=(0,.25,.5,.75,1.)
MAX_LAG=4
MOTION_FLOOR=.25/255
EPS=1e-12


def anchor_starts(na,nb,length):
    if type(length) is not int or length<2 or min(na,nb)<length:
        return []
    out=[];seen=set()
    for q in ANCHORS:
        a=int(q*(na-length)+.5);b=int(q*(nb-length)+.5)
        if (a,b) not in seen:
            out.append((q,a,b));seen.add((a,b))
    return out


def feasible_lags(b,nb,length,max_lag=MAX_LAG):
    if not 0<=b<=nb-length or max_lag<0:
        raise ValueError("Invalid lag support")
    return [l for l in range(-max_lag,max_lag+1) if 0<=b+l<=nb-length]


def decode(paths):
    frames=[]
    for path in paths:
        with Image.open(path) as im:
            frames.append(np.asarray(im.convert("L").resize((SIZE,SIZE),Image.Resampling.BILINEAR),
                                     dtype=np.float32)/255.)
    if not frames:
        raise ValueError("Empty video")
    return np.stack(frames)


def valid_video(a):
    a=np.asarray(a,dtype=np.float32)
    if (a.ndim!=3 or min(a.shape)<1 or not np.isfinite(a).all()
        or np.min(a)<0 or np.max(a)>1):
        raise ValueError("Expected finite grayscale T,H,W in [0,1]")
    return a


def _metrics(a,b,da,db):
    # Arrays already validated by compare_pair; reductions in float64.
    aa=np.abs(da);bb=np.abs(db)
    mass_a=float(aa.mean(dtype=np.float64));mass_b=float(bb.mean(dtype=np.float64))
    denom=float(aa.sum(dtype=np.float64)+bb.sum(dtype=np.float64))
    delta=float(np.abs(da-db).sum(dtype=np.float64)/denom) if denom>EPS else None
    weight=aa+bb
    weighted=float((weight*np.abs(a[1:]-b[1:])).sum(dtype=np.float64)/denom) if denom>EPS else None
    x=aa.mean(axis=(1,2),dtype=np.float64);y=bb.mean(axis=(1,2),dtype=np.float64)
    corr=None
    if len(x)>=3 and np.std(x)>EPS and np.std(y)>EPS:
        corr=float(np.clip(np.corrcoef(x,y)[0,1],-1,1))
    return dict(appearance_mae=float(np.abs(a-b).mean(dtype=np.float64)),
                initial_mae=float(np.abs(a[0]-b[0]).mean(dtype=np.float64)),
                signed_delta_ratio=None if delta is None else min(1.,max(0.,delta)),
                motion_weighted_mae=weighted,motion_a=mass_a,motion_b=mass_b,
                motion_trace_correlation=corr,
                both_motion_supported=min(mass_a,mass_b)>=MOTION_FLOOR)


def window_metrics(a,b):
    a,b=valid_video(a),valid_video(b)
    if a.shape!=b.shape or len(a)<2:
        raise ValueError("Expected matched temporal windows")
    return _metrics(a,b,np.diff(a,axis=0),np.diff(b,axis=0))


def compare_pair(a,b,windows=WINDOWS):
    a,b=valid_video(a),valid_video(b)
    if a.shape[1:]!=b.shape[1:]:
        raise ValueError("Spatial support mismatch")
    da,db=np.diff(a,axis=0),np.diff(b,axis=0)
    results=[]
    for length in windows:
        if type(length) is not int or length<2:
            raise ValueError("Invalid window length")
        anchors=[]
        for q,i,j in anchor_starts(len(a),len(b),length):
            candidates=[]
            aw=a[i:i+length];ad=da[i:i+length-1]
            for lag in feasible_lags(j,len(b),length):
                k=j+lag
                m=_metrics(aw,b[k:k+length],ad,db[k:k+length-1])
                candidates.append(dict(lag=lag,**m))
            zero=next(x for x in candidates if x["lag"]==0)
            usable=[x for x in candidates if x["both_motion_supported"] and x["signed_delta_ratio"] is not None]
            best=min(usable,key=lambda x:(x["signed_delta_ratio"],x["appearance_mae"],abs(x["lag"]),x["lag"])) if usable else None
            anchors.append(dict(fraction=q,start_a=i,start_b=j,lag_candidates=candidates,
                                zero=zero,best=best))
        results.append(dict(length=length,anchors=anchors,
                            status="available" if anchors else "insufficient_frames"))
    return results


def summary(w):
    anchors=w["anchors"]
    def stats(values):
        values=[v for v in values if v is not None]
        return dict(count=len(values),median=float(np.median(values)) if values else None,
                    minimum=float(min(values)) if values else None,maximum=float(max(values)) if values else None)
    matched=[a for a in anchors if a["zero"]["both_motion_supported"] and a["best"] is not None]
    return dict(anchors=len(anchors),zero_motion_supported=sum(a["zero"]["both_motion_supported"] for a in anchors),
                selected_motion_supported=sum(a["best"] is not None for a in anchors),
                zero_appearance=stats([a["zero"]["appearance_mae"] for a in anchors]),
                zero_weighted=stats([a["zero"]["motion_weighted_mae"] for a in anchors if a["zero"]["both_motion_supported"]]),
                zero_delta=stats([a["zero"]["signed_delta_ratio"] for a in anchors if a["zero"]["both_motion_supported"]]),
                best_delta=stats([a["best"]["signed_delta_ratio"] for a in anchors if a["best"] is not None]),
                matched_delta_improvement=stats([a["zero"]["signed_delta_ratio"]-a["best"]["signed_delta_ratio"] for a in matched]),
                nonzero_selected_lags=sum(a["best"] is not None and a["best"]["lag"]!=0 for a in anchors))


def candidate_rows(parent_rows,original,groups,partitions):
    if len(parent_rows)!=len(original):
        raise ValueError("Candidate count mismatch")
    def key(p):
        return tuple(p["a"]),tuple(p["b"])
    source={key(p):p for p in original}
    if len(source)!=len(original):
        raise ValueError("Duplicate original candidate")
    seen=set();ids=set()
    for p in parent_rows:
        a,b=key(p);i=p["id"]
        if (a==b or a not in groups or b not in groups or a[1]!="train" or b[1]!="train"
            or {partitions[a],partitions[b]}!={"fit","validation"}
            or partitions[a]!=p["partition_a"] or partitions[b]!=p["partition_b"]
            or (a,b) in seen or (a,b) not in source or i in ids
            or not re.fullmatch(r"pair_[0-9]{4,}",i)
            or any(p.get(k)!=v for k,v in source[(a,b)].items())):
            raise ValueError("Candidate lineage or partition mismatch")
        seen.add((a,b));ids.add(i)
    if seen!=set(source):
        raise ValueError("Incomplete candidate lineage")
    return parent_rows


def pair_sheet(row,groups,out):
    from .data_review import sheet
    a,b=tuple(row["a"]),tuple(row["b"])
    w=next((w for w in reversed(row["windows"]) if w["anchors"]),None)
    if w is None:
        return None
    anchors=w["anchors"];length=w["length"]
    selected=sorted(set((0,len(anchors)//2,len(anchors)-1)))
    offsets=[i*(length-1)//3 for i in range(4)]
    rows=[]
    for j in selected:
        x=anchors[j]; lag=x["best"]["lag"] if x["best"] is not None else 0
        ia=x["start_a"];ib=x["start_b"]+lag
        rows.append([(groups[a][ia+t],f"A {ia+t} q={x['fraction']:.2g}") for t in offsets])
        rows.append([(groups[b][ib+t],f"B {ib+t} lag={lag:+d}") for t in offsets])
    name=row["id"]+"_extended.png"
    sheet(rows,out/name)
    return name


def fmt(v):
    return "null" if v is None else f"{v:.5g}"


def dashboard(out,rows):
    h=html.escape
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Extended temporal review</title>',
           '<style>body{font:15px system-ui;max-width:1150px;margin:auto;padding:20px}article{border-top:1px solid #ccc;padding:15px 0}img{max-width:100%;height:auto}td,th{padding:5px;text-align:right}summary{cursor:pointer}</style>',
           '<h1>Extended temporal similarity diagnostics</h1><p>All candidates preserved in prior review order. No duplicate decision. Windows at normalized progress, native frame offsets; not known physical time. Best lag is descriptive in-window optimization, not independent validation. Null or low motion means insufficient evidence.</p>',
           '<p>For full lag curves see pairs.json. Copy review_template.csv outside the sealed run to record judgments.</p>']
    for r in rows:
        parts.append(f'<article><h2>{h(r["id"])}: {h(str(r["a"]))} vs {h(str(r["b"]))}</h2>'
                     f'<p>Prior Hamming {r["prior_hamming"]}, local MAE {fmt(r["prior_local_mae"])}</p>')
        if r["image"]:
            parts.append(f'<img loading="lazy" src="{h(r["image"])}" alt="Distributed window samples, selected lag or zero if unsupported">')
        for w in r["windows"]:
            parts.append(f'<h3>{w["length"]} frames: {h(w["status"])}</h3>')
            if not w["anchors"]:
                continue
            s=w["summary"]
            parts.append(f'<p>Motion-supported zero / selected: {s["zero_motion_supported"]}/{s["anchors"]} / {s["selected_motion_supported"]}/{s["anchors"]}; median zero / selected signed delta ratio: {fmt(s["zero_delta"]["median"])} / {fmt(s["best_delta"]["median"])}</p>')
            parts.append('<table><tr><th>Progress</th><th>A/B start</th><th>Zero image MAE</th><th>Zero motion mass A/B</th><th>Zero delta</th><th>Zero weighted MAE</th><th>Selected lag</th><th>Selected delta</th><th>Selected weighted MAE</th></tr>')
            for a in w["anchors"]:
                z=a["zero"];b=a["best"]
                parts.append(f'<tr><td>{a["fraction"]:.2g}</td><td>{a["start_a"]}/{a["start_b"]}</td>'
                             f'<td>{fmt(z["appearance_mae"])}</td><td>{fmt(z["motion_a"])}/{fmt(z["motion_b"])}</td>'
                             f'<td>{fmt(z["signed_delta_ratio"])}</td><td>{fmt(z["motion_weighted_mae"])}</td>'
                             f'<td>{b["lag"] if b else "null"}</td><td>{fmt(b["signed_delta_ratio"] if b else None)}</td>'
                             f'<td>{fmt(b["motion_weighted_mae"] if b else None)}</td></tr>')
            parts.append('</table>')
        parts.append('</article>')
    (out/"index.html").write_text("\n".join(parts)+"</html>\n",encoding="utf-8")


def packet(args,out):
    import torch
    from . import data_review, registry, quarantine
    from .core import ROOT,digest,environment,write_json

    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent:
        raise ValueError("Source and output must be siblings")
    parent=data_review.verify(run,args.record_sha256,args.model_dir)
    s=parent["spec"]
    track=run.parent/registry.safe_name(s["track_run"])
    reg=registry.verify_record(track,s["track_sha256"])
    q=run.parent/registry.safe_name(s["quarantine_run"])
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(reg["inputs"]["devices"])).resolve()
    fit=quarantine.load_partition(root,q,"fit",s["split_sha256"])
    val=quarantine.load_partition(root,q,"validation",s["split_sha256"])
    groups=dict(fit+val);partitions={k:"fit" for k,_ in fit}
    if set(partitions)&{k for k,_ in val} or len(groups)!=len(fit)+len(val):
        raise ValueError("Overlapping review groups")
    partitions.update({k:"validation" for k,_ in val})
    if (any(k[1]!="train" for k in groups) or len(fit)!=reg["inputs"]["fit_sequences"]
        or len(val)!=reg["inputs"]["validation_sequences"]):
        raise ValueError("Retained cohort mismatch")
    near=registry.read_json(q/"near_duplicates.json")
    if near["sampled_test_frames"]!=0 or near["test_perceptual_audited"] or len(near["pairs"])!=near["flagged_pairs"]:
        raise ValueError("Unexpected source audit scope")
    prior=candidate_rows(registry.read_json(run/"pairs.json"),near["pairs"],groups,partitions)
    if len(prior)!=parent["metrics"]["near_pairs"]:
        raise ValueError("Parent count mismatch")
    code=registry.code_identity()
    spec=dict(source_run=run.name,source_sha256=args.record_sha256,split_sha256=s["split_sha256"],
              windows=list(WINDOWS),anchors=list(ANCHORS),max_lag=MAX_LAG,gray_size=SIZE,
              motion_floor=MOTION_FLOOR,lag_selection="minimum signed delta ratio, appearance MAE, abs lag, lag; both motion supported",
              scope="read-only retained fit/validation candidates; no decisions",code_content_sha256=code["content_sha256"])
    write_json(out/"experiment.json",spec);write_json(out/"code.json",code)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    # Cache only candidate videos at reduced resolution, no test images.
    keys=sorted({tuple(p[side]) for p in prior for side in ("a","b")})
    videos={k:decode(groups[k]) for k in keys}
    results=[]
    for n,p in enumerate(prior,1):
        a,b=tuple(p["a"]),tuple(p["b"])
        windows=compare_pair(videos[a],videos[b])
        for w in windows:
            w["summary"]=summary(w)
        row=dict(id=p["id"],a=p["a"],b=p["b"],partition_a=p["partition_a"],partition_b=p["partition_b"],
                 prior_hamming=p["min_hamming"],prior_local_mae=p["local_mean_mae"],
                 frames_a=len(videos[a]),frames_b=len(videos[b]),windows=windows)
        row["image"]=pair_sheet(row,groups,out)
        results.append(row)
        if n%50==0 or n==len(prior):
            print(f"Temporal pairs {n}/{len(prior)}",flush=True)
    write_json(out/"pairs.json",results)
    with (out/"review_template.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["kind","id","disposition","reviewer","reviewed_at","evidence","uncertainty"])
        writer.writerows(["near_pair",p["id"],"unreviewed","","","",""] for p in results)
    dashboard(out,results)
    counts={}
    for d in sorted({p["a"][0] for p in results}|{p["b"][0] for p in results}):
        rows=[p for p in results if p["a"][0]==p["b"][0]==d]
        counts[d]={}
        for length in WINDOWS:
            ww=[w for p in rows for w in p["windows"] if w["length"]==length]
            counts[d][str(length)]=dict(pairs=len(ww),available=sum(bool(w["anchors"]) for w in ww),
                anchors=sum(len(w["anchors"]) for w in ww),
                zero_motion_supported=sum(w["summary"]["zero_motion_supported"] for w in ww),
                selected_motion_supported=sum(w["summary"]["selected_motion_supported"] for w in ww),
                nonzero_selected_lags=sum(w["summary"]["nonzero_selected_lags"] for w in ww))
    metrics=dict(near_pairs=len(results),pair_sheets=sum(p["image"] is not None for p in results),
                 candidate_videos=len(keys),candidate_frames_decoded=sum(len(v) for v in videos.values()),
                 gray_cache_bytes=sum(v.nbytes for v in videos.values()),by_device=counts,
                 cross_device_pairs=sum(p["a"][0]!=p["b"][0] for p in results),
                 fit_sequences=len(fit),validation_sequences=len(val),test_pixels_decoded=0,test_labels_used=0,
                 encoder_training=False,predictor_refitted=False,review_decisions=0,normality_verified=False,
                 near_review_required=True,model_comparison_ready=False,threshold_calibrated=False,
                 scientific_validation="pending")
    write_json(out/"metrics.json",metrics)
    (out/"report.md").write_text(f"# Extended temporal review\n\n{len(results)} preserved candidates. See index.html and pairs.json.\n"
        "No duplication or normality decisions. Best-lag estimates are exploratory and fitted within each window.\n",encoding="utf-8")
    if registry.code_identity()!=code or data_review.verify(run,args.record_sha256,args.model_dir)!=parent:
        raise ValueError("Code or parent changed")
    record=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
                input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",record)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,expected,model_dir=None):
    from . import data_review,registry
    from .core import digest
    run=Path(run);registry.checked_sha(expected)
    if run.is_symlink() or any((run/n).is_symlink() for n in ("record.json","gate.json")) or digest(run/"record.json")!=expected:
        raise ValueError("Review record digest or path mismatch")
    rec=registry.read_json(run/"record.json");gate=registry.read_json(run/"gate.json")
    if (rec["schema"]!=SCHEMA or rec["version"]!=VERSION or rec["run_id"]!=run.name
        or gate["status"]!="PASS" or gate["version"]!=VERSION or gate["record_sha256"]!=expected
        or gate["metrics"]!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Temporal review artifact mismatch")
    s=rec["spec"];p=data_review.verify(run.parent/registry.safe_name(s["source_run"]),s["source_sha256"],model_dir)
    if p["spec"]["split_sha256"]!=s["split_sha256"] or p["metrics"]["near_pairs"]!=rec["metrics"]["near_pairs"]:
        raise ValueError("Temporal review ancestry mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-temporal-review")
    p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True)
    p.add_argument("--root");p.add_argument("--model-dir")
    p=sub.add_parser("ipad-temporal-review-verify")
    p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    from .core import run_dir,write_json
    out=run_dir(args.cmd);start=time.perf_counter()
    print(f"Artifacts: {out}",flush=True)
    try:
        if args.cmd=="ipad-temporal-review":
            result=packet(args,out)
        else:
            rec=verify(args.run,args.record_sha256,args.model_dir)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,
                        artifact_integrity=True,images_recomputed=False,review_decisions=0,
                        model_comparison_ready=False,scientific_validation="pending")
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
