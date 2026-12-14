"""Read-only offline research dashboard from verified fit-only artifacts."""
from __future__ import annotations
import base64
import json
import math
import time
import traceback
from pathlib import Path

VERSION="0.9.0"
SCHEMA="industrial-qa-offline-demo-v1"
METHODS=("persistence","mean_displacement","synthetic_only","real_only","real_half","sim_to_real")
HORIZONS=(1,2,3,4)
DEFAULT="k15_s17"
PNG=b"\x89PNG\r\n\x1a\n"
MAX_SHEET_BYTES=8*1024*1024
NOTICE="ABSTAIN — no calibrated anomaly threshold; scientific validation pending."


def scope(metrics):
    if (metrics["scientific_validation"]!="pending" or metrics["locked_test_authorized"]
        or metrics["threshold_calibrated"] or metrics["normality_verified"]
        or metrics["model_comparison_ready"] or not metrics["near_review_required"]
        or metrics["winner_selected"] or any(metrics[k]!=0 for k in
        ("raw_images_decoded","validation_clips","test_clips","quarantine_clips","real_labels_read"))):
        raise ValueError("Unexpected scientific scope")


def script_json(value):
    # JSON embedded in a script element must not terminate the element.
    return json.dumps(value,ensure_ascii=True,allow_nan=False,separators=(",",":")).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")


def clip_inventory(rows,review_rows):
    from .independent_qa import validate_cohort
    groups=validate_cohort(rows)
    if len(review_rows)!=len(rows) or len({r["index"] for r in review_rows})!=len(rows):
        raise ValueError("Review cohort mismatch")
    review={r["index"]:r for r in review_rows}
    result=[]
    for r in groups["R01"]:
        i=r["index"];a=review[i];p=r["positions"]
        if any(a.get(k)!=v for k,v in r.items()) or len(p)!=8 or any(type(v) is not int or v<0 for v in p):
            raise ValueError("Clip evidence mismatch")
        if p[0]!=r["start"] or p[1]<=p[0] or any(p[j]-p[j-1]!=p[1]-p[0] for j in range(1,8)):
            raise ValueError("Invalid causal timeline")
        if a["image"]!=f"clip_{i}.png":
            raise ValueError("Unexpected clip image")
        result.append(dict(index=i,device="R01",sequence=r["sequence"],positions=p,
            origin=p[3],stride=p[1]-p[0],image=a["image"],decision="ABSTAIN",threshold=None))
    return result


def encode_sheet(path,expected):
    from .core import digest
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=expected["bytes"] or not 0<expected["bytes"]<=MAX_SHEET_BYTES:
        raise ValueError("Invalid sheet size/path")
    raw=path.read_bytes()
    if not raw.startswith(PNG) or len(raw)!=expected["bytes"] or digest(path)!=expected["sha256"]:
        raise ValueError("Sheet digest/type mismatch")
    import hashlib
    if hashlib.sha256(raw).hexdigest()!=expected["sha256"]:
        raise ValueError("Sheet changed while reading")
    return "data:image/png;base64,"+base64.b64encode(raw).decode("ascii")


def score_inventory(scores,clips):
    idx={r["index"]:r["sequence"] for r in clips};out={}
    for r in scores:
        i,h=r["clip_index"],r["horizon"];e=r["errors"]
        if i not in idx or r["sequence"]!=idx[i] or h not in HORIZONS or (i,h) in out or set(e)!=set(METHODS) or any(
            isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in e.values()):
            raise ValueError("Invalid score evidence")
        out[i,h]=e
    if set(out)!={(i,h) for i in idx for h in HORIZONS}:
        raise ValueError("Incomplete horizon evidence")
    return {str(i):[out[i,h] for h in HORIZONS] for i in idx}


def compact_resources(rows,names):
    if len(rows)!=len(names) or {r["condition"] for r in rows}!=set(names):
        raise ValueError("Resource inventory mismatch")
    out={}
    for r in rows:
        backends={}
        for key in ("numpy_float64","torch_cpu_float32","torch_mps_float32"):
            a=r[key]
            if a is None:
                backends[key]=None;continue
            backends[key]={b:{k:a["resident"][b][k] for k in ("median_ms","p95_ms","p99_ms","units_per_second")} for b in ("1","16")}
        out[r["condition"]]=dict(dimension=r["dimension"],backends=backends)
    return out


def read_chain(run,pin,model_dir=None):
    from . import registry,resource_eval
    from .core import digest
    parent=resource_eval.verify(run,pin,model_dir)
    scope(parent["metrics"])
    root=run.parent
    records={"resource":(run,parent,pin)}
    def child(label,previous,run_key="source_run",sha_key="source_sha256"):
        s=records[previous][1]["spec"]
        p=root/registry.safe_name(s[run_key]);h=registry.checked_sha(s[sha_key])
        if p.is_symlink() or (p/"record.json").is_symlink() or digest(p/"record.json")!=h:
            raise ValueError("Ancestry changed")
        r=registry.read_json(p/"record.json")
        records[label]=(p,r,h)
    child("qa","resource");child("robustness","qa");child("transfer","robustness")
    child("temporal","transfer","temporal_run","temporal_sha256")
    child("review","temporal")
    child("prediction","transfer","prediction_run","prediction_sha256")
    for label in ("qa","robustness","transfer","temporal","review"):
        if records[label][1]["spec"]["split_sha256"]!=parent["spec"]["split_sha256"]:
            raise ValueError("Split lineage mismatch")
    if records["prediction"][1]["spec"]["source_split_sha256"]!=parent["spec"]["split_sha256"]:
        raise ValueError("Prediction split mismatch")
    return records


def payload(records):
    from . import registry,independent_qa as qa
    rp,resource,_=records["resource"];qp,qrec,_=records["qa"];bp,brec,_=records["robustness"]
    vp,vrec,_=records["review"];pp,_,_=records["prediction"]
    names=resource["spec"]["conditions"];configs=brec["spec"]["configs"];ids=[c["id"] for c in configs]
    if len(names)!=9 or len(set(names))!=9 or len(ids)!=20 or len(set(ids))!=20 or DEFAULT not in ids:
        raise ValueError("Unexpected configuration inventory")
    if any(records[k][1]["spec"]["conditions"]!=names for k in ("qa","robustness","transfer","review","prediction")):
        raise ValueError("Condition lineage mismatch")
    if qrec["spec"]["configs"]!=ids:
        raise ValueError("Configuration lineage mismatch")
    rows=registry.read_json(bp/"clips.json")
    if rows!=registry.read_json(pp/"clips.json"):
        raise ValueError("Prediction clip lineage mismatch")
    clips=clip_inventory(rows,registry.read_json(vp/"clips.json"))
    for c in clips:
        image=c["image"]
        c["image_data"]=encode_sheet(vp/image,vrec["local_artifacts"][image])
        c["evidence_sha256"]=vrec["local_artifacts"][image]["sha256"]
    scores=registry.read_json(bp/"scores.json");folds=registry.read_json(bp/"folds.json")
    audit=registry.read_json(qp/"audit.json");failure=registry.read_json(qp/"failure_cases.json")
    if any(set(x)!=set(names) for x in (scores,folds,audit,failure)):
        raise ValueError("Condition inventory mismatch")
    groups=qa.validate_cohort(rows);table={};summaries={};budget={};total=0
    for n in names:
        if any(set(x[n])!=set(ids) for x in (scores,folds,audit)):
            raise ValueError("Configuration inventory mismatch")
        table[n]={};summaries[n]={};budget[n]={}
        for cfg in configs:
            cid=cfg["id"]
            t,by=qa.audit_config(scores[n][cid],folds[n][cid],groups,cfg)
            agg=qa.aggregate(t);qa.compare_summary(agg,audit[n][cid]["summary"])
            table[n][cid]=score_inventory(scores[n][cid],clips)
            summaries[n][cid]=dict(all=agg["all"],horizons={str(h):agg[str(h)] for h in HORIZONS},
                paired_resampling=audit[n][cid]["paired_resampling"])
            budget[n][cid]={str(i):dict(real_train_clip_indices=f["real_train_clip_indices"],
                synthetic_train_clip_indices=f["synthetic_train_clip_indices"],scale2=f["scale2"],phases=f["phases"]) for i,f in by.items()}
            total+=len(t)
        if set(failure[n])!={"k7_s17",DEFAULT}:
            raise ValueError("Failure case inventory mismatch")
        for cid in failure[n]:
            t,_=qa.audit_config(scores[n][cid],folds[n][cid],groups,next(c for c in configs if c["id"]==cid))
            seq={c["index"]:c["sequence"] for c in clips}
            expected=qa.failure_cases(t,seq)
            if expected!=failure[n][cid]:
                raise ValueError("Failure case replay mismatch")
    if total!=11520 or total!=qrec["metrics"]["forecast_rows"]:
        raise ValueError("Forecast row count mismatch")
    resources=compact_resources(registry.read_json(rp/"resources.json"),names)
    return dict(version=VERSION,scope="fit-only retrospective research evidence; no live inference or anomaly decision",
        notice=NOTICE,threshold=None,decision="ABSTAIN",scientific_validation="pending",locked_test_authorized=False,
        near_review_required=True,normality_verified=False,conditions=names,configs=configs,default_config=DEFAULT,
        methods=list(METHODS),clips=clips,scores=table,summaries=summaries,folds=budget,failure_cases=failure,
        resources=resources,resource_metrics=resource["metrics"],qa_timing=registry.read_json(rp/"qa_timing.json"),
        provenance={k:dict(run=p.name,record_sha256=h,version=r["version"]) for k,(p,r,h) in records.items()},
        split_sha256=resource["spec"]["split_sha256"],forecast_rows=total)


HTML_START="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Industrial World Model QA — v0.9.0</title>
<style>
:root{color-scheme:dark;--bg:#0d1420;--panel:#162132;--edge:#2b3a50;--muted:#a9bbce;--text:#edf4fc;--cyan:#59c7cf;--amber:#f4bd72}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--text)}
main{max-width:1440px;margin:auto;padding:30px 24px 64px}h1{font-size:30px;line-height:1.15;margin:8px 0}h2{font-size:19px;margin:0 0 14px}h3{font-size:15px;margin:18px 0 8px}p{margin:6px 0 12px}.muted,small{color:var(--muted)}.eyebrow{font-size:12px;letter-spacing:.12em;color:var(--cyan);font-weight:700}
.banner{border:1px solid #765936;background:#29251f;color:var(--amber);padding:14px 16px;border-radius:10px;margin:18px 0}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:16px 0}.panel,.metric{background:var(--panel);border:1px solid var(--edge);border-radius:12px;padding:18px;min-width:0}
.metric strong{display:block;font-size:26px;font-variant-numeric:tabular-nums}.metric small{display:block}
.controls{display:grid;grid-template-columns:1.2fr 1.1fr 1.3fr;gap:12px;margin-bottom:18px}label{display:block;font-size:12px;font-weight:650;color:var(--muted);margin-bottom:5px}select{width:100%;font:inherit;background:#0e1826;color:var(--text);border:1px solid #45566b;border-radius:7px;padding:9px}
.layout{display:grid;grid-template-columns:1.05fr 1fr;gap:14px;margin:14px 0}.wide{margin:14px 0}.scroll{overflow:auto}
.timeline{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:5px;margin:14px 0}.frame{text-align:center;padding:7px 2px;background:#243449;border-radius:6px;font-size:12px}.frame.target{background:#173e49;color:#a7f3f1}.frame small{display:block;font-size:10px}.frame.origin{outline:2px solid #b8cadb}
img{max-width:100%;height:auto;border-radius:7px;background:#0a1019}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px 7px;border-bottom:1px solid var(--edge);white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:600}
svg{width:100%;height:auto;display:block}.legend{display:flex;gap:10px;flex-wrap:wrap;font-size:12px;margin:10px 0}.legend span{display:flex;align-items:center;gap:5px}.swatch{width:10px;height:10px;border-radius:2px}
button{font:inherit;font-size:12px;padding:5px 8px;background:#23344a;border:1px solid #50627a;border-radius:5px;color:var(--text);cursor:pointer}code{overflow-wrap:anywhere;font-size:12px;color:#bbd4ee}details summary{cursor:pointer;color:var(--cyan)}.notice{font-weight:700;color:var(--amber)}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:900px){.layout,.two{grid-template-columns:1fr}.grid{grid-template-columns:repeat(2,1fr)}.controls{grid-template-columns:1fr}main{padding:20px 12px}.panel{padding:13px}}
</style></head><body><main>
<header><div class="eyebrow">OFFLINE RESEARCH EVIDENCE / v0.9.0</div><h1>Industrial World Model QA</h1><p class="muted">Sealed latent forecasts · independent QA · resource evidence · no live inference</p></header>
<div class="banner"><strong>ABSTAIN — threshold not calibrated</strong><div>Fit-only retrospective research. Official test locked; normality and near-duplicate review pending. No anomaly decision, model winner or production SLA.</div></div>
<div class="grid"><div class="metric"><small>Representations</small><strong id="nrep">—</strong></div><div class="metric"><small>Configurations</small><strong id="ncfg">—</strong></div><div class="metric"><small>Forecast evidence rows</small><strong id="nrows">—</strong></div><div class="metric"><small>Scientific validation</small><strong style="font-size:20px">Pending</strong></div></div>
<section class="panel"><h2>Explore sealed results</h2><div class="controls"><div><label for="representation">Representation</label><select id="representation"></select></div><div><label for="config">Experiment configuration</label><select id="config"></select></div><div><label for="clip">R01 fit clip</label><select id="clip"></select></div></div><div id="configInfo" class="muted"></div></section>
<div class="layout"><section class="panel"><h2>Observed context and target timeline</h2><p id="clipInfo"></p><div class="timeline" id="timeline"></div><img id="evidence" alt="Sealed fit clip contact sheet: observed, target and surrounding frames"><p class="muted">Existing review contact sheet, not a generated or predicted image. Frame positions are zero-based source indices, not timestamps. One forecast origin only.</p><details><summary>Image evidence SHA-256</summary><code id="imagePin"></code></details></section>
<section class="panel"><h2>Latent forecast error by horizon</h2><p class="muted">Scaled squared error; smaller is better within the same representation and fold. No cross-representation absolute error equivalence.</p><div id="chart"></div><div class="legend" id="legend"></div><div class="scroll" id="errors"></div><p class="notice">Decision: ABSTAIN · anomaly threshold: unset</p></section></div>
<div class="layout"><section class="panel"><h2>Configuration-level comparisons</h2><div class="scroll" id="aggregate"></div><h3>Paired video resampling</h3><div id="uncertainty"></div><small>Descriptive percentile ranges of overlapping fit folds, not independent confidence intervals. Available only at k7_s17 and k15_s17.</small></section>
<section class="panel"><h2>Failure evidence</h2><div id="failures"></div><small>Largest residual or positive transfer excess is a research diagnostic, not a labelled anomaly. Click a clip to inspect its saved evidence.</small></section></div>
<section class="panel wide"><h2>Resource and portability</h2><p id="resourceInfo" class="muted"></p><div class="scroll" id="resources"></div><small>Prepared latent prediction kernel at full-budget k15_s17, irrespective of selected configuration. Batch 16 uses 16 distinct fold-specific predictors. Excludes image decode, encoder and coefficient fitting; no SLA.</small></section>
<section class="panel wide"><h2>Evidence and evaluation boundaries</h2><details><summary>Selected fold: training inventory, scale and optimizer budgets</summary><pre id="fold" style="white-space:pre-wrap;overflow-wrap:anywhere"></pre></details><details><summary>Verified ancestry and record pins</summary><div id="provenance"></div></details><p class="muted">The dashboard embeds only R01 fit clip contact sheets from the sealed review artifact. No validation/test pixels or labels, no threshold calibration, no new model training or inference. Keep this non-commercial research artifact local.</p></section>
<noscript><p class="banner">JavaScript is required to explore the embedded data; see dashboard.json for the raw evidence.</p></noscript>
<script id="dashboard-data" type="application/json">"""
HTML_END="""</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("dashboard-data").textContent);
const $=id=>document.getElementById(id);
const colors=["#aabacf","#d7ae83","#ba9ee7","#75a8ed","#e5cc75","#59c7cf"];
const fmt=v=>v===null||v===undefined?"N/A":Number(v).toPrecision(5);
const pct=v=>v===null||v===undefined?"N/A":(100*v).toFixed(4)+"%";
function node(tag,value){const e=document.createElement(tag);if(value!==undefined)e.textContent=String(value);return e}
function table(el,headers,rows){el.replaceChildren();const t=node("table"),head=node("thead"),tr=node("tr");headers.forEach(v=>tr.append(node("th",v)));head.append(tr);t.append(head);const body=node("tbody");rows.forEach(row=>{const tr=node("tr");row.forEach(v=>tr.append(node("td",v)));body.append(tr)});t.append(body);el.append(t)}
function options(el,items,selected){el.replaceChildren();for(const [v,label] of items){const o=node("option",label);o.value=v;el.append(o)}if(selected!==undefined)el.value=selected}
function svg(tag,attrs,text){const e=document.createElementNS("http://www.w3.org/2000/svg",tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));if(text!==undefined)e.textContent=text;return e}
function plot(rows){const box=$("chart");box.replaceChildren();const s=svg("svg",{viewBox:"0 0 580 250",role:"img","aria-label":"Horizon error line chart"});const max=Math.max(...rows.flatMap(r=>D.methods.map(m=>r[m])),1e-12);const X=i=>65+i*159,Y=v=>210-182*v/max;
for(let i=0;i<=4;i++){const y=Y(max*i/4);s.append(svg("line",{x1:65,y1:y,x2:542,y2:y,stroke:"#35475c"}),svg("text",{x:57,y:y+4,"text-anchor":"end",fill:"#a9bbce","font-size":11},fmt(max*i/4)))}
for(let i=0;i<4;i++)s.append(svg("text",{x:X(i),y:232,"text-anchor":"middle",fill:"#a9bbce","font-size":12},"h="+(i+1)));
D.methods.forEach((m,j)=>{s.append(svg("polyline",{points:rows.map((r,i)=>X(i)+","+Y(r[m])).join(" "),fill:"none",stroke:colors[j],"stroke-width":m==="sim_to_real"?3:1.6}));rows.forEach((r,i)=>s.append(svg("circle",{cx:X(i),cy:Y(r[m]),r:3,fill:colors[j]})))});
box.append(s);$("legend").replaceChildren();D.methods.forEach((m,j)=>{const l=node("span"),c=node("i");c.className="swatch";c.style.background=colors[j];l.append(c,document.createTextNode(m));$("legend").append(l)})}
function render(){
const n=$("representation").value,cid=$("config").value,i=$("clip").value,c=D.clips.find(a=>String(a.index)===i),cfg=D.configs.find(a=>a.id===cid),rows=D.scores[n][cid][i],summary=D.summaries[n][cid],r=D.resources[n];
$("configInfo").textContent="Real videos "+cfg.k+" · seed "+cfg.seed+" · adaptation "+cfg.adapt+" updates · regularization "+cfg.reg+" · context "+cfg.mode+" · query noise "+cfg.noise;
$("clipInfo").textContent=c.device+" / "+c.sequence+" · clip "+c.index+" · origin "+c.origin+" · stride "+c.stride;
$("timeline").replaceChildren();c.positions.forEach((p,j)=>{const f=node("div",p);f.className="frame"+(j>=4?" target":"")+(j===3?" origin":"");f.append(node("small",j<4?(j===3?"origin":"observed"):"h="+(j-3)));$("timeline").append(f)});
$("evidence").src=c.image_data;$("imagePin").textContent=c.evidence_sha256;
plot(rows);table($("errors"),["Method","h=1","h=2","h=3","h=4"],D.methods.map(m=>[m,...rows.map(a=>fmt(a[m]))]));
table($("aggregate"),["Method","Mean error","Error / persistence"],D.methods.map(m=>[m,fmt(summary.all.means[m]),fmt(summary.all.relative_to_persistence[m])]));
const u=$("uncertainty");u.replaceChildren();if(summary.paired_resampling){for(const [m,a] of Object.entries(summary.paired_resampling)){u.append(node("p",m+": "+pct(a.point)+" · ["+(a.interval?a.interval.map(pct).join(", "):"N/A")+"]"))}}else u.append(node("p","Not evaluated for this configuration."));
const f=$("failures");f.replaceChildren();const cases=D.failure_cases[n][cid];if(cases){for(const [k,items] of Object.entries(cases)){f.append(node("h3",k.replaceAll("_"," ")));if(!items.length)f.append(node("p","No positive excess in saved cases."));for(const a of items){const p=node("p"),b=node("button","Clip "+a.clip_index);b.addEventListener("click",()=>{$("clip").value=String(a.clip_index);render()});p.append(b,document.createTextNode(" "+a.sequence+" · residual "+fmt(a.transfer_error)+" · excess "+fmt(a.excess)));f.append(p)}}}else f.append(node("p","Failure ranking not evaluated for this configuration."));
$("resourceInfo").textContent="Dimension "+r.dimension+" · MPS "+D.resource_metrics.mps_status+" · process peak RSS "+(D.resource_metrics.process_peak_rss_bytes/1048576).toFixed(2)+" MiB · QA "+fmt(D.qa_timing.units_per_second)+" rows/s";
table($("resources"),["Backend","Batch","Median ms","P95 ms","P99 ms","Queries/s"],Object.entries(r.backends).flatMap(([k,a])=>a?Object.entries(a).map(([b,v])=>[k,b,fmt(v.median_ms),fmt(v.p95_ms),fmt(v.p99_ms),fmt(v.units_per_second)]):[[k,"—","N/A","N/A","N/A","N/A"]]));
$("fold").textContent=JSON.stringify(D.folds[n][cid][i],null,2);
}
$("nrep").textContent=D.conditions.length;$("ncfg").textContent=D.configs.length;$("nrows").textContent=D.forecast_rows.toLocaleString("en-US");
options($("representation"),D.conditions.map(x=>[x,x]));options($("config"),D.configs.map(x=>[x.id,x.id]),D.default_config);options($("clip"),D.clips.map(x=>[String(x.index),x.sequence+" / clip "+x.index]));
for(const id of ["representation","config","clip"])$(id).addEventListener("change",render);
for(const [k,v] of Object.entries(D.provenance)){const p=node("p",k+" · "+v.version+" · "+v.run+" ");p.append(node("code",v.record_sha256));$("provenance").append(p)}$("provenance").append(node("p","Split SHA-256: "+D.split_sha256));
render();
</script></main></body></html>
"""


def render_html(data):
    return HTML_START+script_json(data)+HTML_END


def packet(args,out):
    import torch
    from . import registry
    from .core import digest,environment,write_json
    run=Path(args.run).resolve()
    if run.parent!=out.resolve().parent:
        raise ValueError("Source and output must be siblings")
    records=read_chain(run,args.record_sha256,args.model_dir)
    code=registry.code_identity();data=payload(records)
    spec=dict(kind="offline_research_dashboard",source_run=run.name,source_sha256=args.record_sha256,
        split_sha256=data["split_sha256"],provenance=data["provenance"],conditions=data["conditions"],
        configs=[c["id"] for c in data["configs"]],scope=data["scope"],threshold=None,decision="ABSTAIN",
        code_content_sha256=code["content_sha256"])
    write_json(out/"dashboard.json",data)
    (out/"index.html").write_text(render_html(data),encoding="utf-8")
    metrics=dict(conditions=len(data["conditions"]),configurations=len(data["configs"]),fit_clips=len(data["clips"]),
        forecast_rows=data["forecast_rows"],method_errors=data["forecast_rows"]*len(METHODS),
        embedded_fit_sheets=len(data["clips"]),html_bytes=(out/"index.html").stat().st_size,
        offline=True,source_summary_replay=True,source_failure_replay=True,threshold_calibrated=False,
        threshold=None,decision="ABSTAIN",raw_images_decoded=0,encoder_inference_repeated=False,
        predictor_refitted=False,validation_clips=0,test_clips=0,quarantine_clips=0,real_labels_read=0,
        normality_verified=False,near_review_required=True,model_comparison_ready=False,
        scientific_validation="pending",locked_test_authorized=False,winner_selected=False)
    for n,v in (("experiment",spec),("code",code),("environment",environment(torch.device("cpu"))),("metrics",metrics)):
        write_json(out/(n+".json"),v)
    (out/"report.md").write_text("# Integrated research demo\n\nOpen index.html locally in a browser (no server, no network).\n"
        "9 representations, 20 configurations, 16 R01 fit clips, 11,520 forecast rows. All decisions ABSTAIN.\n"
        "Embedded sealed contact sheets, horizon errors, comparisons, failure cases, descriptive uncertainty, resource evidence and provenance.\n"
        "No live inference or anomaly threshold. Official test remains locked. Browser visual check remains separate.\n",encoding="utf-8")
    if registry.code_identity()!=code or read_chain(run,args.record_sha256,args.model_dir)!=records:
        raise ValueError("Code or ancestry changed")
    rec=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
        input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",rec)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,pin,model_dir=None):
    from . import registry
    from .core import digest
    run=Path(run);registry.checked_sha(pin)
    if run.is_symlink() or any((run/n).is_symlink() for n in ("record.json","gate.json")) or digest(run/"record.json")!=pin:
        raise ValueError("Demo record mismatch")
    r=registry.read_json(run/"record.json");g=registry.read_json(run/"gate.json")
    if (r["schema"]!=SCHEMA or r["version"]!=VERSION or r["run_id"]!=run.name or g["status"]!="PASS"
        or g["version"]!=VERSION or g["record_sha256"]!=pin or g["metrics"]!=r["metrics"]
        or registry.snapshot(run,("record.json","gate.json"))!=r["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=r["spec"] or registry.read_json(run/"metrics.json")!=r["metrics"]
        or registry.experiment_signature(r["spec"])!=r["input_signature"]):
        raise ValueError("Demo artifact mismatch")
    s=r["spec"];records=read_chain(run.parent/registry.safe_name(s["source_run"]),s["source_sha256"],model_dir)
    data=payload(records)
    if (data!=registry.read_json(run/"dashboard.json") or data["provenance"]!=s["provenance"]
        or data["split_sha256"]!=s["split_sha256"] or render_html(data)!=(run/"index.html").read_text(encoding="utf-8")):
        raise ValueError("Dashboard replay mismatch")
    return r


def add_parsers(sub):
    for n in ("ipad-research-demo","ipad-research-demo-verify"):
        p=sub.add_parser(n);p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True);p.add_argument("--model-dir")


def execute(args):
    from .core import run_dir,write_json
    out=run_dir(args.cmd);start=time.perf_counter()
    print(f"Artifacts: {out}",flush=True)
    try:
        if args.cmd=="ipad-research-demo":result=packet(args,out)
        else:
            r=verify(args.run,args.record_sha256,args.model_dir)
            result=dict(verified_run=r["run_id"],record_sha256=args.record_sha256,artifact_integrity=True,
                        dashboard_replay=True,browser_visual_check=False,scientific_validation="pending",locked_test_authorized=False)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
