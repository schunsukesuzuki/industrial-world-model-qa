"""Read-only review packet for retained fit/validation IPAD data.

Review prioritization is not a duplicate classifier, normality gate or threshold.
"""
from __future__ import annotations

import csv
import html
import json
import math
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

VERSION = "0.6.2.1"
SCHEMA = "industrial-qa-data-review-v1"
SIZE = 96
RADIUS = 2
METHODS = ("persistence", "mean_displacement", "ridge")
PRIORITY = {"R01": (5983, 2214, 4049, 4247, 5205),
            "S01": (11438, 13033, 6435, 7143, 7647, 10500, 12517)}


def positions(values, n):
    if (not isinstance(values, (list, tuple)) or not values
        or any(type(v) is not int or not 0 <= v < n for v in values)
        or any(a >= b for a, b in zip(values, values[1:]))):
        raise ValueError("Invalid frame positions")
    return list(values)


def local_pairs(a, b, na, nb, radius=RADIUS):
    positions([a], na)
    positions([b], nb)
    if type(radius) is not int or radius < 1:
        raise ValueError("Invalid radius")
    return [(a+d, b+d) for d in range(-radius, radius+1)
            if 0 <= a+d < na and 0 <= b+d < nb]


def mae(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if (a.shape != b.shape or a.ndim != 2 or not a.size
        or not np.isfinite(a).all() or not np.isfinite(b).all()
        or np.any(a < 0) or np.any(a > 1) or np.any(b < 0) or np.any(b > 1)):
        raise ValueError("Expected matched grayscale arrays in [0,1]")
    return float(np.mean(np.abs(a-b)))


def motion_correlation(a, b):
    """Correlation of adjacent image MAE traces, not a physical motion estimate."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Invalid temporal support")
    x = np.array([mae(u,v) for u,v in zip(a,a[1:])])
    y = np.array([mae(u,v) for u,v in zip(b,b[1:])])
    corr = None
    if len(x) >= 3 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
        corr = float(np.clip(np.corrcoef(x,y)[0,1], -1, 1))
    return dict(motion_a=x.tolist(), motion_b=y.tolist(), motion_correlation=corr)


@lru_cache(maxsize=512)
def read_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((SIZE,SIZE), Image.Resampling.BILINEAR),
                          dtype=np.float64)/255.


def pair_order(p):
    return (-min(p["matched_a"]/p["sampled_a"], p["matched_b"]/p["sampled_b"]),
            p["min_hamming"], p["local_mean_mae"], -p["matching_pairs"],
            tuple(p["a"]), tuple(p["b"]))


def pair_diagnostics(p, groups, partitions, read=read_gray):
    a, b = tuple(p["a"]), tuple(p["b"])
    if (a == b or a not in groups or b not in groups or a[1] != "train" or b[1] != "train"
        or partitions[a] != p["partition_a"] or partitions[b] != p["partition_b"]
        or {partitions[a],partitions[b]} != {"fit","validation"}):
        raise ValueError("Candidate outside retained cross-partition support")
    pa,pb=groups[a],groups[b]
    for side,paths in (("a",pa),("b",pb)):
        m,s=p["matched_"+side],p["sampled_"+side]
        if type(m) is not int or type(s) is not int or not 1 <= m <= s <= len(paths):
            raise ValueError("Invalid candidate coverage")
    h,k=p["min_hamming"],p["matching_pairs"]
    if (type(h) is not int or not 0 <= h <= 64 or type(k) is not int
        or not max(p["matched_a"],p["matched_b"]) <= k <= p["sampled_a"]*p["sampled_b"]):
        raise ValueError("Invalid candidate matching evidence")
    support=local_pairs(p["frame_a"],p["frame_b"],len(pa),len(pb))
    x=[read(pa[i]) for i,j in support]; y=[read(pb[j]) for i,j in support]
    distances=[mae(u,v) for u,v in zip(x,y)]
    motion=motion_correlation(x,y) if len(x)>=2 else dict(motion_a=[],motion_b=[],motion_correlation=None)
    return dict(p, local_positions=[list(q) for q in support], local_mae=distances,
                anchor_mae=distances[support.index((p["frame_a"],p["frame_b"]))],
                local_mean_mae=float(np.mean(distances)), **motion)


def clip_support(row, groups, partitions):
    key=(row["device"],"train",row["sequence"])
    if (row["partition"]!="fit" or key not in groups or partitions[key]!="fit"
        or type(row["index"]) is not int or row["index"]<0):
        raise ValueError("Residual clip outside retained fit support")
    paths=groups[key]; pos=positions(row["positions"],len(paths))
    if len(pos)!=8 or row["start"]!=pos[0] or len(set(np.diff(pos)))!=1:
        raise ValueError("Invalid causal clip mapping")
    stride=pos[1]-pos[0]
    context=[i for i in (pos[0]-2*stride,pos[0]-stride) if i>=0]
    future=[i for i in (pos[-1]+stride,pos[-1]+2*stride) if i<len(paths)]
    return key, pos, context, future


def clip_scores(rows, saved, conditions):
    if not conditions or len(set(conditions))!=len(conditions) or set(saved)!=set(conditions):
        raise ValueError("Residual conditions mismatch")
    indices={c["index"]:c for c in rows}
    if len(indices)!=len(rows):
        raise ValueError("Duplicate residual clip index")
    output={i:{} for i in indices}
    for condition in conditions:
        seen=set()
        for row in saved[condition]:
            i=row["clip_index"]
            if i in seen or i not in indices or any(row[k]!=indices[i][k] for k in ("device","sequence")):
                raise ValueError("Residual score join mismatch")
            if set(row["methods"])!=set(METHODS):
                raise ValueError("Residual method mismatch")
            seen.add(i)
            for method in METHODS:
                hs=row["methods"][method]["horizons"]
                if [h["horizon"] for h in hs]!=[1,2,3,4]:
                    raise ValueError("Residual horizon mismatch")
                for h in hs:
                    r,z,e=h["rank_score"],h["robust_z"],h["error"]
                    if (not math.isfinite(r) or not 0<=r<=1 or not math.isfinite(e) or e<0
                        or (z is not None and not math.isfinite(z))):
                        raise ValueError("Invalid residual values")
            output[i][condition]=row["methods"]
        if seen!=set(indices):
            raise ValueError("Incomplete residual score join")
    return output


def horizon_summary(scores):
    return {m:[float(np.median([c[m]["horizons"][h]["rank_score"]
                              for c in scores.values()])) for h in range(4)] for m in METHODS}


def sheet(rows, output, width=160, height=112):
    """Each row contains (path, caption); no source pixels are overwritten."""
    n=max(map(len,rows))
    canvas=Image.new("RGB",(n*width,len(rows)*(height+22)),"#f3f4f6")
    draw=ImageDraw.Draw(canvas)
    for r,row in enumerate(rows):
        for c,(path,label) in enumerate(row):
            x,y=c*width,r*(height+22)
            with Image.open(path) as image:
                thumb=image.convert("RGB")
                thumb.thumbnail((width-4,height-4),Image.Resampling.LANCZOS)
                canvas.paste(thumb,(x+(width-thumb.width)//2,y+(height-thumb.height)//2))
            draw.text((x+4,y+height),str(label),fill="#111827")
    canvas.save(output)


def safe_text(x):
    return html.escape(str(x),quote=True)


def review_template(path, pairs, clips):
    with Path(path).open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["kind","id","disposition","reviewer","reviewed_at","evidence","uncertainty"])
        for p in pairs:
            writer.writerow(["near_pair",p["id"],"unreviewed","","","",""])
        for c in clips:
            writer.writerow(["fit_clip",c["index"],"unreviewed","","","",""])


def rank_svg(summary):
    colors=("#64748b","#0d9488","#2563eb")
    parts=['<svg viewBox="0 0 340 128" width="340" role="img" aria-label="Median rank by forecast horizon">',
           '<path d="M30 8 V96 H290" fill="none" stroke="#555"/>',
           '<text x="4" y="14" font-size="10">1</text><text x="4" y="96" font-size="10">0</text>']
    for i in range(4):
        parts.append(f'<text x="{40+80*i}" y="110" font-size="10">h{i+1}</text>')
    for i,m in enumerate(METHODS):
        xy=" ".join(f"{40+80*j},{96-88*v:.3f}" for j,v in enumerate(summary[m]))
        parts.append(f'<polyline points="{xy}" fill="none" stroke="{colors[i]}" stroke-width="2"/>')
        for j,v in enumerate(summary[m]):
            parts.append(f'<circle cx="{40+80*j}" cy="{96-88*v:.3f}" r="3" fill="{colors[i]}"/>')
    return "".join(parts)+"</svg>"


def index_html(out,pairs,clips):
    head='''<!doctype html><html lang="en"><meta charset="utf-8"><title>IPAD data review</title>
<style>body{font:15px system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 12px;color:#18212d}
article{border-top:1px solid #ccc;padding:12px 0}img{max-width:100%;height:auto}table{border-collapse:collapse}
td,th{padding:4px 9px;border-bottom:1px solid #ddd;text-align:left}summary{cursor:pointer}
small{color:#465466}nav a{margin-right:18px}</style>
<h1>IPAD retained-cohort review</h1><p>All rows are unreviewed candidates. No automated duplicate, normality, anomaly, or threshold decision.
No test pixels or labels. Grayscale resizing and local frame offsets are diagnostic proxies only.</p>
<nav><a href="#clips">Fit clips</a><a href="#pairs">Near pairs</a><a href="review_template.csv">Review template</a></nav>
<h2 id="clips">Fit clip timeline</h2>'''
    parts=[head]
    for c in clips:
        i=c["index"]; summary=c["median_rank_by_horizon"]
        parts.append(f'<article><h3>{safe_text(c["device"])} clip {i} / video {safe_text(c["sequence"])}</h3>'
            f'<p>Priority: {safe_text(c["priority"])}; positions {safe_text(c["positions"])}</p>'
            f'<img loading="lazy" src="{c["image"]}" alt="Observed and target frames">'
            '<p>Median rank across conditions (descriptive; not independent observations): '
            '<span style="color:#64748b">Persistence</span> / <span style="color:#0d9488">Mean displacement</span> / '
            '<span style="color:#2563eb">Ridge</span></p>'+rank_svg(summary)+
            '<details><summary>All conditions: rank / robust z / scaled error</summary><table>'
            '<tr><th>Condition</th><th>Method</th><th>h1</th><th>h2</th><th>h3</th><th>h4</th></tr>')
        for condition,methods in c["scores"].items():
            for m in METHODS:
                vals=[]
                for h in methods[m]["horizons"]:
                    z="null" if h["robust_z"] is None else f'{h["robust_z"]:.3g}'
                    vals.append(f'<td>{h["rank_score"]:.3f} / {z} / {h["error"]:.3g}</td>')
                parts.append(f'<tr><td>{safe_text(condition)}</td><td>{m}</td>'+''.join(vals)+'</tr>')
        parts.append("</table></details></article>")
    parts.append('<h2 id="pairs">Retained fit/validation near-pair candidates</h2><p>Order: minimum sampled coverage descending, Hamming distance ascending, local MAE ascending, match count descending. No additional threshold.</p>')
    for p in pairs:
        corr="undefined" if p["motion_correlation"] is None else f'{p["motion_correlation"]:.3f}'
        parts.append(f'<article><h3>{p["id"]}: {safe_text(p["a"])} vs {safe_text(p["b"])}</h3>'
            f'<p>{safe_text(p["partition_a"])} / {safe_text(p["partition_b"])}; '
            f'Hamming {p["min_hamming"]}; sampled coverage {p["matched_a"]}/{p["sampled_a"]}, '
            f'{p["matched_b"]}/{p["sampled_b"]}; anchor MAE {p["anchor_mae"]:.4f}; '
            f'local mean MAE {p["local_mean_mae"]:.4f}; motion correlation {corr}</p>'
            f'<img loading="lazy" src="{p["image"]}" alt="Aligned local frame neighborhoods">'
            f'<small>Local frame-pair positions: {safe_text(p["local_positions"])}</small></article>')
    (out/"index.html").write_text("\n".join(parts)+"</html>\n",encoding="utf-8")


def packet(args,out):
    import torch
    from . import registry, quarantine, predictive_residual as residual, pretrained
    from .core import ROOT, digest, environment, write_json

    run,track=Path(args.residual_run).resolve(),Path(args.track_run).resolve()
    if any(p.parent!=out.resolve().parent for p in (run,track)):
        raise ValueError("Review and source runs must be siblings")
    model_dir=args.model_dir or pretrained.MODEL_DIR
    rec=residual.verify_record(run,args.residual_sha256,model_dir)
    reg=registry.verify_record(track,args.track_sha256)
    split_sha=reg["spec"]["split_manifest_sha256"]
    if rec["spec"]["source_split_sha256"]!=split_sha:
        raise ValueError("Residual/registration split mismatch")
    q=track.parent/registry.safe_name(reg["spec"]["quarantine_run"])
    devices=reg["inputs"]["devices"]
    root=Path(args.root or ROOT/"data"/"ipad"/"_".join(devices)).resolve()
    fit=quarantine.load_partition(root,q,"fit",split_sha)
    validation=quarantine.load_partition(root,q,"validation",split_sha)
    groups=dict(fit+validation)
    partitions={k:"fit" for k,p in fit}
    if set(partitions)&{k for k,p in validation}:
        raise ValueError("Overlapping review partitions")
    partitions.update({k:"validation" for k,p in validation})
    if len(fit)!=reg["inputs"]["fit_sequences"] or len(validation)!=reg["inputs"]["validation_sequences"]:
        raise ValueError("Retained inventory mismatch")
    if (len(groups)!=len(fit)+len(validation) or any(k[1]!="train" for k in groups)):
        raise ValueError("Non-training original group in review")
    near=registry.read_json(q/"near_duplicates.json")
    if (near["sampled_test_frames"]!=0 or near["test_perceptual_audited"]
        or len(near["pairs"])!=near["flagged_pairs"]
        or any(near.get(k)!=v for k,v in reg["inputs"]["near_duplicate_audit"].items())):
        raise ValueError("Unexpected near-audit scope")
    rows=registry.read_json(run/"clips.json")
    if len(rows)!=rec["metrics"]["clips"] or len({(r["device"],r["sequence"]) for r in rows})!=len(rows):
        raise ValueError("Unexpected residual review cohort")
    if rec["spec"]["prefix"]!=4 or rec["spec"]["horizons"]!=[1,2,3,4]:
        raise ValueError("Unexpected causal horizon contract")
    conditions=rec["spec"]["conditions"]
    scores=clip_scores(rows,registry.read_json(run/"scores.json"),conditions)
    code=registry.code_identity()
    spec=dict(residual_run=run.name,residual_sha256=args.residual_sha256,
              track_run=track.name,track_sha256=args.track_sha256,split_sha256=split_sha,
              quarantine_run=q.name,conditions=conditions,gray_size=SIZE,radius=RADIUS,
              order="coverage desc, hamming asc, local mean MAE asc, match count desc, key",
              scope="read-only fit/validation review; no decisions",code_content_sha256=code["content_sha256"])
    write_json(out/"experiment.json",spec)
    write_json(out/"environment.json",environment(torch.device("cpu")))
    write_json(out/"code.json",code)
    pairs=[]; seen=set()
    read_gray.cache_clear()
    try:
        for p in near["pairs"]:
            a,b=tuple(p["a"]),tuple(p["b"])
            key=tuple(sorted((a,b)))
            if key in seen or p["min_hamming"]>near["hamming_threshold"]:
                raise ValueError("Duplicate or incompatible perceptual candidate")
            seen.add(key)
            pairs.append(pair_diagnostics(p,groups,partitions))
        pairs.sort(key=pair_order)
        for rank,p in enumerate(pairs,1):
            p["id"]=f"pair_{rank:04d}";p["image"]=p["id"]+".png"
            a,b=tuple(p["a"]),tuple(p["b"])
            support=p["local_positions"]
            sheet([[(groups[a][i],f'A frame {i}') for i,j in support],
                   [(groups[b][j],f'B frame {j}') for i,j in support]],out/p["image"])
    finally:
        read_gray.cache_clear()
    clips=[]
    for row in rows:
        key,pos,context,future=clip_support(row,groups,partitions)
        i=row["index"]; device=row["device"]; names=PRIORITY.get(device,())
        priority=(names.index(i)+1) if i in names else None
        image=f"clip_{i}.png"; paths=groups[key]
        sheet([[(paths[j],f'Observed {j}') for j in pos[:4]],
               [(paths[j],f'Target {j}') for j in pos[4:]],
               [(paths[j],f'Before {j}') for j in context]+[(paths[j],f'After {j}') for j in future]],out/image)
        clips.append(dict(row,priority=priority,image=image,
                          surrounding_positions=context+future,scores=scores[i],
                          median_rank_by_horizon=horizon_summary(scores[i])))
    clips.sort(key=lambda c:(c["priority"] is None,c["priority"] or 0,c["device"],c["index"]))
    write_json(out/"pairs.json",pairs);write_json(out/"clips.json",clips)
    review_template(out/"review_template.csv",pairs,clips)
    index_html(out,pairs,clips)
    metrics=dict(near_pairs=len(pairs),fit_clips=len(clips),conditions=len(conditions),
                 pair_sheets=len(pairs),clip_sheets=len(clips),review_decisions=0,
                 fit_sequences=len(fit),validation_sequences=len(validation),
                 test_pixels_decoded=0,test_labels_used=0,encoder_training=False,predictor_refitted=False,
                 normality_verified=False,near_review_required=True,model_comparison_ready=False,
                 threshold_calibrated=False,scientific_validation="pending")
    write_json(out/"metrics.json",metrics)
    (out/"report.md").write_text("# Data quality review packet\n\n"
        f"{len(pairs)} near-pair sheets; {len(clips)} fit clip timelines. Open index.html locally.\n"
        "Copy review_template.csv outside the sealed run before entering human judgments. "
        "All candidates remain unreviewed; no threshold or model selected.\n",encoding="utf-8")
    if (registry.code_identity()!=code or residual.verify_record(run,args.residual_sha256,model_dir)!=rec
        or registry.verify_record(track,args.track_sha256)!=reg):
        raise ValueError("Code or parent record changed")
    record=dict(schema=SCHEMA,version=VERSION,run_id=out.name,spec=spec,metrics=metrics,
                input_signature=registry.experiment_signature(spec),local_artifacts=registry.snapshot(out))
    write_json(out/"record.json",record)
    return dict(record_sha256=digest(out/"record.json"),metrics=metrics)


def verify(run,expected,model_dir=None):
    from . import registry, predictive_residual as residual, pretrained
    from .core import digest
    run=Path(run);registry.checked_sha(expected)
    if run.is_symlink() or any((run/n).is_symlink() for n in ("record.json","gate.json")):
        raise ValueError("Symlink review record")
    if digest(run/"record.json")!=expected:
        raise ValueError("Review record digest mismatch")
    rec=registry.read_json(run/"record.json");gate=registry.read_json(run/"gate.json")
    if (rec["schema"]!=SCHEMA or rec["version"]!=VERSION or rec["run_id"]!=run.name
        or gate["status"]!="PASS" or gate["version"]!=VERSION or gate["record_sha256"]!=expected
        or gate["metrics"]!=rec["metrics"] or registry.snapshot(run,("record.json","gate.json"))!=rec["local_artifacts"]
        or registry.read_json(run/"experiment.json")!=rec["spec"] or registry.read_json(run/"metrics.json")!=rec["metrics"]
        or registry.experiment_signature(rec["spec"])!=rec["input_signature"]):
        raise ValueError("Review artifact mismatch")
    s=rec["spec"]
    a=residual.verify_record(run.parent/registry.safe_name(s["residual_run"]),s["residual_sha256"],
                             model_dir or pretrained.MODEL_DIR)
    b=registry.verify_record(run.parent/registry.safe_name(s["track_run"]),s["track_sha256"])
    if (a["spec"]["source_split_sha256"]!=s["split_sha256"] or b["spec"]["split_manifest_sha256"]!=s["split_sha256"]
        or a["spec"]["conditions"]!=s["conditions"] or b["spec"]["quarantine_run"]!=s["quarantine_run"]):
        raise ValueError("Review ancestry mismatch")
    return rec


def add_parsers(sub):
    p=sub.add_parser("ipad-data-review")
    for name in ("residual-run","residual-sha256","track-run","track-sha256"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--root");p.add_argument("--model-dir")
    p=sub.add_parser("ipad-data-review-verify")
    p.add_argument("--run",required=True);p.add_argument("--record-sha256",required=True)
    p.add_argument("--model-dir")


def execute(args):
    from .core import run_dir,write_json
    out=run_dir(args.cmd);start=time.perf_counter()
    print(f"Artifacts: {out}",flush=True)
    try:
        if args.cmd=="ipad-data-review":
            result=packet(args,out)
        else:
            rec=verify(args.run,args.record_sha256,args.model_dir)
            result=dict(verified_run=rec["run_id"],record_sha256=args.record_sha256,
                        artifact_integrity=True,review_decisions=0,images_recomputed=False,
                        scientific_validation="pending",model_comparison_ready=False)
            write_json(out/"verification.json",result)
        write_json(out/"gate.json",dict(status="PASS",version=VERSION,elapsed_seconds=time.perf_counter()-start,**result))
    except Exception as exc:
        write_json(out/"gate.json",dict(status="FAIL",version=VERSION,error=str(exc),traceback=traceback.format_exc()))
        raise
    print("PASS",flush=True)
