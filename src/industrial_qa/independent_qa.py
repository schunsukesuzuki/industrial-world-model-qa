"""Independent score-table audit and label-metric dry run. Official test remains locked.

The evaluator never imports predictor fitting code for scoring; parent verification
is a separate provenance step. Existing sealed errors are inputs, not predictions.
"""
from __future__ import annotations
import math
import time
import traceback
from pathlib import Path
import numpy as np

VERSION="0.8.0"
SCHEMA="industrial-qa-independent-evaluation-v1"
METHODS=("synthetic_only","real_only","sim_to_real","real_half","persistence","mean_displacement")
HORIZONS=(1,2,3,4)
BOOT_SEED=802
BOOT_REPS=2000
REFERENCE="k7_s17"
FULL="k15_s17"


def require_scope(mode):
    if mode!="fit-audit":
        raise ValueError("LOCKED: official validation/test evaluation not authorized; no data access")


def close(a,b):
    return (a is None and b is None) or (a is not None and b is not None
        and math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11))


def gain(a,b):
    return 1-a/b if b>0 else None


def validate_cohort(rows):
    if len(rows)!=32 or len({r["index"] for r in rows})!=32 or len({(r["device"],r["sequence"]) for r in rows})!=32 or any(
        r["partition"]!="fit" or type(r["index"]) is not int or r["index"]<0 for r in rows):
        raise ValueError("Invalid fit cohort")
    groups={d:sorted((r for r in rows if r["device"]==d),key=lambda r:(r["sequence"],r["index"])) for d in ("R01","S01")}
    if any(len(v)!=16 for v in groups.values()):
        raise ValueError("Expected 16 videos per domain")
    return groups


def audit_config(scores,folds,groups,cfg):
    real={r["index"]:r["sequence"] for r in groups["R01"]}
    syn={r["index"] for r in groups["S01"]}
    if len(scores)!=64 or len(folds)!=16:
        raise ValueError("Incomplete score or fold inventory")
    rank={r["index"]:i for i,r in enumerate(groups["R01"])}
    by={}
    for f in folds:
        q=f["clip_index"];r=f["real_train_clip_indices"];s=f["synthetic_train_clip_indices"]
        if q not in real or q in by or f["sequence"]!=real[q] or q in r or len(r)!=cfg["k"] or len(set(r))!=len(r) or not set(r)<=set(real):
            raise ValueError("Real fold leakage or inventory")
        omitted=groups["S01"][rank[q]]["index"]
        if f["omitted_synthetic_clip_index"]!=omitted or len(s)!=15 or set(s)!=syn-{omitted}:
            raise ValueError("Synthetic fold mismatch")
        if not math.isfinite(f["scale2"]) or f["scale2"]<=0:
            raise ValueError("Invalid fold scale")
        a=cfg["adapt"];k=cfg["k"]
        schedules={"synthetic_only":[("S01",32+a,15)],"real_only":[("R01",32+a,k)],
                   "sim_to_real":[("S01",32,15),("R01",a,k)],"real_half":[("R01",a,k)]}
        if set(f["phases"])!=set(schedules):
            raise ValueError("Phase inventory mismatch")
        for arm,phases in schedules.items():
            expect=[dict(domain=d,updates=n,videos=v,presentations=n*v) for d,n,v in phases]
            if f["phases"][arm]!=expect:
                raise ValueError("Budget mismatch")
        by[q]=f
    table={}
    for row in scores:
        q=row["clip_index"];h=row["horizon"];e=row["errors"]
        if q not in by or h not in HORIZONS or (q,h) in table or row["sequence"]!=real[q] or set(e)!=set(METHODS) or any(
            isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in e.values()):
            raise ValueError("Invalid score row")
        table[q,h]=e
    if set(table)!={(q,h) for q in real for h in HORIZONS}:
        raise ValueError("Incomplete horizon grid")
    return table,by


def aggregate(table):
    out={}
    for h in (*HORIZONS,"all"):
        keys=[k for k in sorted(table) if h=="all" or k[1]==h]
        means={m:math.fsum(table[k][m] for k in keys)/len(keys) for m in METHODS}
        comparisons={}
        for b in ("real_only","real_half","mean_displacement"):
            d=[math.fsum(table[k][b]-table[k]["sim_to_real"] for k in keys if k[0]==q)/
               sum(k[0]==q for k in keys) for q in sorted({k[0] for k in keys})]
            comparisons[b]=dict(relative_gain=gain(means["sim_to_real"],means[b]),video_wins=sum(v>0 for v in d),
                video_losses=sum(v<0 for v in d),video_ties=sum(v==0 for v in d),median_video_absolute_gain=float(np.median(d)))
        out[str(h)]=dict(rows=len(keys),means=means,
            relative_to_persistence={m:means[m]/means["persistence"] if means["persistence"]>0 else None for m in METHODS},
            gains=comparisons)
    return out


def compare_summary(actual,saved):
    if set(actual)!=set(saved):
        raise ValueError("Summary horizon inventory mismatch")
    def walk(a,b):
        if isinstance(a,dict):
            return isinstance(b,dict) and set(a)==set(b) and all(walk(v,b[k]) for k,v in a.items())
        if type(a) is int:
            return type(b) is int and a==b
        return close(a,b)
    if not walk(actual,saved):
        raise ValueError("Independent summary mismatch")


def paired_distribution(table,base="real_only"):
    ids=sorted({q for q,h in table})
    a=np.array([[table[q,h]["sim_to_real"] for h in HORIZONS] for q in ids]).mean(axis=1)
    b=np.array([[table[q,h][base] for h in HORIZONS] for q in ids]).mean(axis=1)
    rng=np.random.default_rng(BOOT_SEED)
    ix=rng.integers(0,len(ids),size=(BOOT_REPS,len(ids)))
    aa=a[ix].mean(axis=1);bb=b[ix].mean(axis=1)
    valid=bb>0;values=1-aa[valid]/bb[valid]
    return dict(point=gain(float(a.mean()),float(b.mean())),videos=len(ids),valid_resamples=int(valid.sum()),
        resamples=BOOT_REPS,seed=BOOT_SEED,interval=[float(x) for x in np.quantile(values,[.025,.975])] if len(values) else None,
        interpretation="descriptive paired video resampling of overlapping fit folds; not an independent confidence interval")


def failure_cases(table,seq,limit=3):
    out=[]
    for q in sorted(seq):
        a=math.fsum(table[q,h]["sim_to_real"] for h in HORIZONS)/4
        b=math.fsum(table[q,h]["real_only"] for h in HORIZONS)/4
        out.append(dict(clip_index=q,sequence=seq[q],transfer_error=a,real_only_error=b,excess=a-b,
            horizon_errors=[dict(horizon=h,transfer=table[q,h]["sim_to_real"],real_only=table[q,h]["real_only"]) for h in HORIZONS]))
    return dict(high_residual=sorted(out,key=lambda r:(-r["transfer_error"],r["clip_index"]))[:limit],
        negative_transfer=sorted((r for r in out if r["excess"]>0),key=lambda r:(-r["excess"],r["clip_index"]))[:limit])


def divide(a,b):
    return a/b if b else None


def frame_metrics(labels,scores,threshold):
    """Binary frame classification with explicit abstention (None)."""
    if not labels or len(labels)!=len(scores) or not math.isfinite(threshold):
        raise ValueError("Invalid labelled fixture")
    tp=fp=tn=fn=ap=an=0
    for y,s in zip(labels,scores):
        if type(y) is not int or y not in (0,1):
            raise ValueError("Missing/nonbinary label")
        if s is None:
            ap+=y;an+=1-y;continue
        if isinstance(s,bool) or not isinstance(s,(int,float)) or not math.isfinite(s):
            raise ValueError("Invalid frame score")
        p=s>=threshold
        tp+=int(p and y);fp+=int(p and not y);tn+=int(not p and not y);fn+=int(not p and y)
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,abstain_positive=ap,abstain_negative=an,
        coverage=(tp+fp+tn+fn)/len(labels),precision=divide(tp,tp+fp),covered_recall=divide(tp,tp+fn),
        overall_recall=divide(tp,tp+fn+ap),covered_f1=divide(2*tp,2*tp+fp+fn))


def intervals(bits):
    out=[];start=None
    for i,b in enumerate([*bits,False]):
        if b and start is None:start=i
        if not b and start is not None:out.append((start,i));start=None
    return out


def event_metrics(labels,scores,threshold,iou=.5):
    if not 0<iou<=1:
        raise ValueError("Invalid IoU")
    fm=frame_metrics(labels,scores,threshold)
    truth=intervals(labels);pred=intervals([s is not None and s>=threshold for s in scores])
    # Maximum cardinality bipartite matching at fixed IoU, deterministic order.
    edges=[]
    for a,b in pred:
        row=[]
        for j,(c,d) in enumerate(truth):
            overlap=max(0,min(b,d)-max(a,c));union=(b-a)+(d-c)-overlap
            if overlap/union>=iou:row.append(j)
        edges.append(row)
    matched={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in matched or augment(matched[j],seen):
                matched[j]=i;return True
        return False
    for i in range(len(pred)):augment(i,set())
    tp=len(matched);fp=len(pred)-tp;fn=len(truth)-tp
    return dict(true_events=len(truth),predicted_events=len(pred),tp=tp,fp=fp,fn=fn,iou_threshold=iou,
        precision=divide(tp,tp+fp),recall=divide(tp,tp+fn),f1=divide(2*tp,2*tp+fp+fn),
        coverage=fm["coverage"],matches=[dict(truth=list(truth[j]),prediction=list(pred[i])) for j,i in sorted(matched.items())])


def fixture():
    labels=[0,1,1,0,0,1,1,0,0,0]
    scores=[.1,.9,.8,.1,None,.7,None,.1,.8,.1]
    f=frame_metrics(labels,scores,.5);e=event_metrics(labels,scores,.5)
    if (f["tp"],f["fp"],f["tn"],f["fn"],f["abstain_positive"],f["abstain_negative"])!=(3,1,4,0,1,1) or (e["tp"],e["fp"],e["fn"])!=(2,1,0):
        raise ValueError("Labelled fixture mismatch")
    return dict(scope="invented binary labels and scores; no IPAD labels or threshold calibration",
        labels=labels,scores=scores,threshold=.5,frame=f,event=e)


def packet(args,out):
    require_scope(args.mode)
    import torch
    from . import registry,transfer_robustness as tr
    from .core import digest,environment,write_json
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent:raise ValueError("Source and output must be siblings")
    parent=tr.verify(run,args.record_sha256,args.model_dir);s=parent["spec"];m=parent["metrics"]
    if (not m["parent_replay"] or not m["full_budget_replay"] or m["scientific_validation"]!="pending"
        or m["normality_verified"] or not m["near_review_required"] or m["model_comparison_ready"]
        or m["threshold_calibrated"] or m["winner_selected"] or any(m[k]!=0 for k in ("validation_clips","test_clips","quarantine_clips","raw_images_decoded"))):
        raise ValueError("Unexpected scientific scope")
    rows=registry.read_json(run/"clips.json");groups=validate_cohort(rows)
    scores=registry.read_json(run/"scores.json");folds=registry.read_json(run/"folds.json")
    names=s["conditions"];configs=s["configs"];ids=[c["id"] for c in configs]
    summaries={a["condition"]:{r["config"]["id"]:r for r in a["results"]} for a in m["conditions"]}
    if len(names)!=9 or len(set(names))!=9 or len(ids)!=20 or len(set(ids))!=20:
        raise ValueError("Invalid condition inventory")
    if set(names)!=set(scores) or set(names)!=set(folds) or set(names)!=set(summaries):
        raise ValueError("Condition mismatch")
    code=registry.code_identity();results={};failures={};reference_folds={};total=0
    seq={r["index"]:r["sequence"] for r in groups["R01"]}
    for name in names:
        if any(set(a)!=set(ids) for a in (scores[name],folds[name],summaries[name])):
            raise ValueError("Configuration mismatch")
        results[name]={};failures[name]={}
        for cfg in configs:
            cid=cfg["id"];prior=summaries[name][cid]
            if prior["config"]!=cfg:raise ValueError("Configuration metadata mismatch")
            table,by=audit_config(scores[name][cid],folds[name][cid],groups,cfg)
            agg=aggregate(table);compare_summary(agg,prior["summary"]);total+=len(table)
            inventory={q:(tuple(f["real_train_clip_indices"]),tuple(f["synthetic_train_clip_indices"])) for q,f in by.items()}
            if cid in reference_folds and inventory!=reference_folds[cid]:
                raise ValueError("Unpaired representations")
            reference_folds[cid]=inventory
            results[name][cid]=dict(summary=agg,
                paired_resampling={b:paired_distribution(table,b) for b in ("real_only","real_half")} if cid in (REFERENCE,FULL) else None)
            if cid in (REFERENCE,FULL):failures[name][cid]=failure_cases(table,seq)
        # Independent cross-config replay: fixed scale, nested main subsets, sensitivity subsets.
        for seed in (17,29,43,71,101):
            a=reference_folds[f"k3_s{seed}"];b=reference_folds[f"k7_s{seed}"]
            if any(not set(a[q][0])<set(b[q][0]) for q in a):raise ValueError("Non-nested real subsets")
        for cfg in configs:
            cid=cfg["id"]
            if cfg["family"]=="sensitivity" and reference_folds[cid]!=reference_folds[REFERENCE]:
                raise ValueError("Unpaired sensitivity subset")
        scales={f["clip_index"]:f["scale2"] for f in folds[name][FULL]}
        if any(not close(f["scale2"],scales[f["clip_index"]]) for cid in ids for f in folds[name][cid]):
            raise ValueError("Inconsistent scale")
        print(f"Independent audit {name}",flush=True)
    if total!=11520 or total!=m["forecast_rows"]:raise ValueError("Forecast count mismatch")
    spec=dict(kind="independent_score_table_audit",source_run=run.name,source_sha256=args.record_sha256,
        split_sha256=s["split_sha256"],conditions=names,configs=ids,mode=args.mode,
        resampling=dict(seed=BOOT_SEED,reps=BOOT_REPS,scope="descriptive paired video; overlapping fit folds"),
        locked_test="blocked",threshold_policy="no real calibration; fixed artificial fixture only",
        code_content_sha256=code["content_sha256"])
    metrics=dict(conditions=len(names),configurations=len(ids),forecast_rows=total,method_errors=total*len(METHODS),
        summary_replay=True,fold_budget_audit=True,paired_subset_audit=True,fixture_pass=True,
        raw_images_decoded=0,predictor_refitted=False,encoder_inference_repeated=False,validation_clips=0,test_clips=0,
        quarantine_clips=0,real_labels_read=0,real_frame_metrics_available=False,real_event_metrics_available=False,
        threshold_calibrated=False,normality_verified=False,near_review_required=True,model_comparison_ready=False,
        scientific_validation="pending",locked_test_authorized=False,winner_selected=False)
    for n,v in (("experiment",spec),("code",code),("environment",environment(torch.device("cpu"))),("metrics",metrics),
                ("audit",results),("failure_cases",failures),("metric_fixture",fixture())):write_json(out/(n+".json"),v)
    lines=["# Independent QA — fit-only score audit","","Official test LOCKED. Real frame/event metrics unavailable; artificial metric fixture PASS.",
           "All 180 condition/config summaries independently recomputed from sealed error rows; no prediction recomputation.",
           "Descriptive paired video resampling, not independent confidence intervals.","",
           "| Condition | Config | Transfer/P | Gain vs R-only | Resampling 2.5–97.5% |","|---|---|---:|---:|---|"]
    for name in names:
        for cid in (REFERENCE,FULL):
            a=results[name][cid];d=a["paired_resampling"]["real_only"];p=a["summary"]["all"]["relative_to_persistence"]["sim_to_real"]
            lines.append(f"| {name} | {cid} | {p} | {d['point']} | {d['interval']} |")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if registry.code_identity()!=code or tr.verify(run,args.record_sha256,args.model_dir)!=parent:
        raise ValueError("Code or parent changed")
    record=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
        input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",record)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,pin,model_dir=None):
    from . import registry,transfer_robustness as tr
    from .core import digest
    run=Path(run);registry.checked_sha(pin)
    if run.is_symlink() or any((run/n).is_symlink() for n in ("record.json","gate.json")) or digest(run/"record.json")!=pin:
        raise ValueError("Evaluation record mismatch")
    r=registry.read_json(run/"record.json");g=registry.read_json(run/"gate.json")
    if (r["schema"]!=SCHEMA or r["version"]!=VERSION or r["run_id"]!=run.name or g["status"]!="PASS"
        or g["version"]!=VERSION or g["record_sha256"]!=pin or g["metrics"]!=r["metrics"]
        or registry.snapshot(run,("record.json","gate.json"))!=r["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=r["spec"] or registry.read_json(run/"metrics.json")!=r["metrics"]
        or registry.experiment_signature(r["spec"])!=r["input_signature"]):
        raise ValueError("Evaluation artifact mismatch")
    s=r["spec"];require_scope(s["mode"])
    p=tr.verify(run.parent/registry.safe_name(s["source_run"]),s["source_sha256"],model_dir)
    if p["spec"]["split_sha256"]!=s["split_sha256"] or p["spec"]["conditions"]!=s["conditions"]:
        raise ValueError("Evaluation ancestry mismatch")
    return r


def add_parsers(sub):
    for n in ("ipad-independent-qa","ipad-independent-qa-verify"):
        p=sub.add_parser(n);p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True)
        p.add_argument("--model-dir");p.add_argument("--mode",choices=("fit-audit","locked-test"),default="fit-audit")


def execute(args):
    from .core import run_dir,write_json
    out=run_dir(args.cmd);start=time.perf_counter()
    print(f"Artifacts: {out}",flush=True)
    try:
        require_scope(args.mode)
        if args.cmd=="ipad-independent-qa":result=packet(args,out)
        else:
            r=verify(args.run,args.record_sha256,args.model_dir)
            result=dict(verified_run=r["run_id"],record_sha256=args.record_sha256,artifact_integrity=True,
                        scientific_validation="pending",locked_test_authorized=False)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
