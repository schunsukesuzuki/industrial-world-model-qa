"""Resource and portability benchmark for sealed fit-only latent forecasts."""
from __future__ import annotations
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
import numpy as np

VERSION="0.8.1"
SCHEMA="industrial-qa-resource-v1"
CONFIG="k15_s17"
WARMUP=5
REPEATS=30
QA_REPEATS=3
PRED_RTOL=2e-5
ERROR_RTOL=2e-5
ERROR_ATOL=1e-8


def timer(fn,sync,warmup,repeats,units):
    if warmup<0 or repeats<1 or units<1:
        raise ValueError("Invalid timing policy")
    for _ in range(warmup):
        fn();sync()
    samples=[]
    for _ in range(repeats):
        sync();start=time.perf_counter_ns();fn();sync()
        dt=(time.perf_counter_ns()-start)/1e6
        if not math.isfinite(dt) or dt<=0:raise ValueError("Invalid timing")
        samples.append(dt)
    med=float(np.median(samples))
    return dict(samples_ms=samples,warmup=warmup,repeats=repeats,units_per_call=units,
        median_ms=med,p95_ms=float(np.quantile(samples,.95)),p99_ms=float(np.quantile(samples,.99)),
        min_ms=min(samples),max_ms=max(samples),units_per_second=1000*units/med)


def factors(x,y,r,s):
    """Reconstruct v0.7.1 transfer dual coefficients outside inference timing."""
    from . import sim_to_real as b
    if not r or not s or set(r)&set(s) or len(set(r+s))!=len(r+s) or any(i<0 or i>=len(x) for i in r+s):
        raise ValueError("Invalid fit inventory")
    X=x[s+r];Y=y[s+r];K=X@X.T;C=np.zeros_like(Y)
    for ix in (np.arange(len(s)),np.arange(len(s),len(s)+len(r))):
        for _ in range(32):
            residual=K[ix]@C-Y[ix]
            C*=1-b.LR*.01
            C[ix]-=b.LR*residual/len(ix)
    if not np.isfinite(C).all():raise ValueError("Nonfinite coefficients")
    return X,C


def predict_numpy(q,X,C):
    return ((q[:,None,:]@X.swapaxes(1,2))@C)[:,0,:]


def errors(p,y,scale):
    return np.sum((p.reshape(y.shape)-y)**2,axis=2)/scale[:,None]


def parity(reference,actual,y,scale):
    if reference.shape!=actual.shape or not np.isfinite(actual).all():
        raise ValueError("Invalid device output")
    diff=actual.astype(np.float64)-reference
    norm=float(np.linalg.norm(reference));absolute=float(np.linalg.norm(diff))
    relative=absolute/norm if norm>0 else None
    er=errors(reference,y,scale);ea=errors(actual.astype(np.float64),y,scale)
    if (absolute>PRED_RTOL*max(norm,1e-12) or not np.allclose(ea,er,rtol=ERROR_RTOL,atol=ERROR_ATOL)):
        raise ValueError("Device numerical parity failed")
    return dict(relative_l2=relative,max_absolute=float(np.max(np.abs(diff))),
        max_scaled_error_absolute=float(np.max(np.abs(ea-er))),passed=True)


def device_policy(torch,mode):
    if mode not in ("auto","off","required"):raise ValueError("Invalid MPS policy")
    available=bool(torch.backends.mps.is_available())
    if mode=="off":return False,"SKIPPED_BY_REQUEST"
    if not available:
        if mode=="required":raise ValueError("MPS required but unavailable")
        return False,"UNAVAILABLE"
    if sys.platform!="darwin" or platform.machine()!="arm64":
        raise ValueError("MPS requires native arm64 macOS")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0")!="0":
        raise ValueError("Disable MPS CPU fallback before benchmarking")
    return True,"MEASURED"


def workload(z,rows,folds,scores):
    from . import sim_to_real as b
    x,y,_=b.features(z);flat=y.reshape(len(y),-1)
    index={r["index"]:i for i,r in enumerate(rows)}
    queries=[];xs=[];cs=[];targets=[];scales=[];saved=[]
    lookup={(r["clip_index"],r["horizon"]):r["errors"]["sim_to_real"] for r in scores}
    for f in folds:
        q=index[f["clip_index"]];r=[index[i] for i in f["real_train_clip_indices"]];s=[index[i] for i in f["synthetic_train_clip_indices"]]
        if q in r+s or len(r)!=15 or len(s)!=15:raise ValueError("Invalid full-budget fold")
        X,C=factors(x,flat,r,s)
        queries.append(x[q]);xs.append(X);cs.append(C);targets.append(y[q]);scales.append(f["scale2"])
        saved.append([lookup[f["clip_index"],h] for h in (1,2,3,4)])
    q,X,C,y,scale=map(np.asarray,(queries,xs,cs,targets,scales))
    if len(q)!=16 or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError("Invalid workload")
    p=predict_numpy(q,X,C)
    if not np.allclose(errors(p,y,scale),saved,rtol=1e-8,atol=1e-10):
        raise ValueError("Sealed transfer error replay failed")
    return q,X,C,y,scale,p


def torch_measure(torch,q,X,C,y,scale,reference,device):
    from . import registry
    dev=torch.device(device)
    sync=torch.mps.synchronize if device=="mps" else lambda:None
    def allocation():
        return dict(tensor_bytes=int(torch.mps.current_allocated_memory()),driver_bytes=int(torch.mps.driver_allocated_memory())) if device=="mps" else None
    before=allocation();start=time.perf_counter()
    qt,xt,ct=[torch.from_numpy(np.ascontiguousarray(v,dtype=np.float32)).to(dev) for v in (q,X,C)]
    sync();setup_ms=(time.perf_counter()-start)*1000
    with torch.inference_mode():
        def call(n):
            return torch.bmm(torch.bmm(qt[:n,None,:],xt[:n].transpose(1,2)),ct[:n])[:,0,:]
        actual=call(len(q)).cpu().numpy();sync()
        agreement=parity(reference,actual,y,scale)
        resident={str(n):timer(lambda:call(n),sync,WARMUP,REPEATS,n) for n in (1,len(q))}
        host=torch.from_numpy(np.ascontiguousarray(q[:1],dtype=np.float32))
        def roundtrip():
            a=host.to(dev)
            return torch.bmm(torch.bmm(a[:,None,:],xt[:1].transpose(1,2)),ct[:1])[:,0,:].cpu()
        host_path=timer(roundtrip,sync,WARMUP,REPEATS,1)
    after=allocation()
    return dict(device=device,dtype="float32",setup_ms=setup_ms,parity=agreement,resident=resident,
        prepared_host_roundtrip=host_path,input_tensor_bytes=sum(v.numel()*v.element_size() for v in (qt,xt,ct)),
        rss_high_water_bytes=registry.rss_bytes(),mps_allocation_before=before,mps_allocation_after=after)


def qa_workload(scores,folds,rows,configs,names,summaries):
    from . import independent_qa as qa
    groups=qa.validate_cohort(rows);count=0
    for name in names:
        for cfg in configs:
            cid=cfg["id"]
            table,_=qa.audit_config(scores[name][cid],folds[name][cid],groups,cfg)
            qa.compare_summary(qa.aggregate(table),summaries[name][cid])
            count+=len(table)
    if count!=11520:raise ValueError("QA row count mismatch")
    return count


def packet(args,out):
    import torch
    from . import registry,independent_qa as qa
    from .core import digest,environment,write_json
    use_mps,mps_status=device_policy(torch,args.mps)
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent:raise ValueError("Source and output must be siblings")
    started=time.perf_counter();parent=qa.verify(run,args.record_sha256,args.model_dir);verify_seconds=time.perf_counter()-started
    s=parent["spec"];m=parent["metrics"]
    if (not m["summary_replay"] or not m["fold_budget_audit"] or not m["paired_subset_audit"] or not m["fixture_pass"]
        or m["locked_test_authorized"] or m["scientific_validation"]!="pending" or any(m[k]!=0 for k in
        ("raw_images_decoded","validation_clips","test_clips","quarantine_clips","real_labels_read"))):
        raise ValueError("Unexpected source scientific scope")
    robust=run.parent/registry.safe_name(s["source_run"])
    rr=registry.read_json(robust/"record.json");rs=rr["spec"]
    transfer=robust.parent/registry.safe_name(rs["source_run"])
    ts=registry.read_json(transfer/"record.json")["spec"]
    pred=transfer.parent/registry.safe_name(ts["prediction_run"])
    rows=registry.read_json(robust/"clips.json")
    if rows!=registry.read_json(pred/"clips.json"):raise ValueError("Cohort lineage mismatch")
    scores=registry.read_json(robust/"scores.json");folds=registry.read_json(robust/"folds.json")
    summaries={a["condition"]:{r["config"]["id"]:r["summary"] for r in a["results"]} for a in rr["metrics"]["conditions"]}
    dims={c["condition"]:c["dimension"] for c in registry.read_json(transfer/"record.json")["metrics"]["conditions"]}
    names=s["conditions"];configs=rs["configs"]
    if len(names)!=9 or len(set(names))!=9 or len(configs)!=20 or set(names)!=set(scores) or set(names)!=set(folds) or set(names)!=set(dims):
        raise ValueError("Inventory mismatch")
    code=registry.code_identity()
    spec=dict(kind="latent_resource_portability",source_run=run.name,source_sha256=args.record_sha256,
        split_sha256=s["split_sha256"],conditions=names,config=CONFIG,mps_policy=args.mps,
        benchmark=dict(warmup=WARMUP,repeats=REPEATS,qa_repeats=QA_REPEATS,batches=[1,16],
            prediction_rtol=PRED_RTOL,error_rtol=ERROR_RTOL,error_atol=ERROR_ATOL),
        scope="prepared query and dual factors; fit-only; encoder/decode excluded; 16 distinct fold-specific predictors in batch 16",
        code_content_sha256=code["content_sha256"])
    env=environment(torch.device("cpu"))
    env.update(numpy=str(np.__version__),torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
        thread_env={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")},
        cpu_count=os.cpu_count(),execution_platform=sys.platform)
    results=[];initial_rss=registry.rss_bytes()
    for name in names:
        start=time.perf_counter()
        z=np.load(pred/(registry.safe_name(name)+"_causal_frames.npy"),allow_pickle=False)
        if z.shape!=(32,8,dims[name]) or z.dtype!=np.float64 or not np.isfinite(z).all():raise ValueError("Invalid latent array")
        q,X,C,y,scale,p=workload(z,rows,folds[name][CONFIG],scores[name][CONFIG])
        setup_seconds=time.perf_counter()-start
        cpu64={str(n):timer(lambda:predict_numpy(q[:n],X[:n],C[:n]),lambda:None,WARMUP,REPEATS,n) for n in (1,16)}
        cpu32=torch_measure(torch,q,X,C,y,scale,p,"cpu")
        mps=torch_measure(torch,q,X,C,y,scale,p,"mps") if use_mps else None
        results.append(dict(condition=name,dimension=z.shape[-1],coefficient_setup_seconds=setup_seconds,
            sealed_error_replay=True,numpy_float64=dict(resident=cpu64,input_array_bytes=q.nbytes+X.nbytes+C.nbytes),
            torch_cpu_float32=cpu32,torch_mps_float32=mps))
        print(f"Resource assessed {name}",flush=True)
    qa_timing=timer(lambda:qa_workload(scores,folds,rows,configs,names,summaries),lambda:None,1,QA_REPEATS,11520)
    metrics=dict(conditions=len(names),folds_per_condition=16,sealed_error_replay=True,cpu_float32_parity=True,
        mps_status=mps_status,mps_float32_parity=True if use_mps else None,qa_rows=11520,
        qa_summary_replay=True,source_verify_seconds=verify_seconds,initial_process_peak_rss_bytes=initial_rss,
        process_peak_rss_bytes=registry.rss_bytes(),raw_images_decoded=0,encoder_inference_repeated=False,
        predictor_coefficients_refitted=True,predictor_fit_timed_separately=True,
        validation_clips=0,test_clips=0,quarantine_clips=0,real_labels_read=0,threshold_calibrated=False,
        normality_verified=False,near_review_required=True,model_comparison_ready=False,
        scientific_validation="pending",locked_test_authorized=False,winner_selected=False)
    for n,v in (("experiment",spec),("code",code),("environment",env),("metrics",metrics),("resources",results),("qa_timing",qa_timing)):
        write_json(out/(n+".json"),v)
    lines=["# Resource and portability — fit-only","","Resident prediction latency in ms (median / p95 / p99); synchronized device calls. Batch 16 uses 16 distinct fold-specific predictors.",
        "No encoder, image decode, data loading or fitting in timed inference. CPU32 and MPS32 compare the same prepared factors. MPS status: "+mps_status+".",
        "| Condition | D | NumPy64 B1 | NumPy64 B16 | Torch CPU32 B1 | Torch CPU32 B16 | Torch MPS32 B1 | Torch MPS32 B16 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(v,n):
        if v is None:return "N/A"
        a=v["resident"][str(n)];return f"{a['median_ms']:.5f} / {a['p95_ms']:.5f} / {a['p99_ms']:.5f}"
    for r in results:
        lines.append("| "+r["condition"]+" | "+str(r["dimension"])+" | "+" | ".join(fmt(v,n) for v in
            (r["numpy_float64"],r["torch_cpu_float32"],r["torch_mps_float32"]) for n in (1,16))+" |")
    lines+=["",f"QA score-table audit: {qa_timing['median_ms']:.3f} ms median, {qa_timing['units_per_second']:.1f} rows/s; excludes hashing, JSON parsing, bootstrap and artifact writes.",
        f"Process RSS high-water mark: {metrics['process_peak_rss_bytes']/2**20:.2f} MiB (cumulative, includes provenance and fitting, not device peak).",
        "MPS allocation snapshots are not peak or additive with RSS on unified memory. Prepared host roundtrip, raw timing samples, throughput, setup and parity are in resources.json.",
        "No production SLA, encoder portability or scientific evaluation claim. No backend winner selected."]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if registry.code_identity()!=code or qa.verify(run,args.record_sha256,args.model_dir)!=parent:raise ValueError("Code or parent changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
        input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,pin,model_dir=None):
    from . import registry,independent_qa as qa
    from .core import digest
    run=Path(run);registry.checked_sha(pin)
    if run.is_symlink() or any((run/n).is_symlink() for n in ("record.json","gate.json")) or digest(run/"record.json")!=pin:
        raise ValueError("Resource record mismatch")
    r=registry.read_json(run/"record.json");g=registry.read_json(run/"gate.json")
    if (r["schema"]!=SCHEMA or r["version"]!=VERSION or r["run_id"]!=run.name or g["status"]!="PASS"
        or g["version"]!=VERSION or g["record_sha256"]!=pin or g["metrics"]!=r["metrics"]
        or registry.snapshot(run,("record.json","gate.json"))!=r["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=r["spec"] or registry.read_json(run/"metrics.json")!=r["metrics"]
        or registry.experiment_signature(r["spec"])!=r["input_signature"]):raise ValueError("Resource artifact mismatch")
    s=r["spec"];p=qa.verify(run.parent/registry.safe_name(s["source_run"]),s["source_sha256"],model_dir)
    if p["spec"]["split_sha256"]!=s["split_sha256"] or p["spec"]["conditions"]!=s["conditions"]:raise ValueError("Resource ancestry mismatch")
    return r


def add_parsers(sub):
    p=sub.add_parser("ipad-resource");p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True)
    p.add_argument("--model-dir");p.add_argument("--mps",choices=("auto","off","required"),default="auto")
    p=sub.add_parser("ipad-resource-verify");p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    from .core import run_dir,write_json
    out=run_dir(args.cmd);start=time.perf_counter()
    print(f"Artifacts: {out}",flush=True)
    try:
        if args.cmd=="ipad-resource":result=packet(args,out)
        else:
            r=verify(args.run,args.record_sha256,args.model_dir)
            result=dict(verified_run=r["run_id"],record_sha256=args.record_sha256,artifact_integrity=True,
                        timing_repeated=False,scientific_validation="pending",locked_test_authorized=False)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
