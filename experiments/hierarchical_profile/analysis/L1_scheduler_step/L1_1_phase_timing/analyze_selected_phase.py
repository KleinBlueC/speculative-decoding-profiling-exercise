#!/usr/bin/env python3
"""Summarize per-phase timings from the L1 instrumented repeats."""
from __future__ import annotations
import csv,json,os,statistics
from pathlib import Path

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["case_id"]);w.writeheader();w.writerows(rows)
def main():
    root=Path(os.environ.get("PROFILE_HIERARCHICAL_RESULTS","/results")); selected=json.loads(Path(os.environ.get("PROFILE_SELECTED_CASES","/results/selected_l1_cases.json")).read_text()); phases=[]; repeats=[]
    for case in selected["cases"]:
        ds=case["dataset"]; method=case["method"]; batch=int(case["concurrency"]); k=int(case["k"]); out=root/"L1_scheduler_step"/"runs"/ds/f"b{batch}"/case["case_id"]; manifest=json.loads((out/"case_manifest.json").read_text())
        for repeat in range(1,int(manifest["measured_repeats"])+1):
            base=out/f"{method}_k{k}"; result=json.loads(Path(f"{base}_offline_b{batch}_r{repeat}.json").read_text()); timing=json.loads(Path(f"{base}_step_timings_b{batch}_r{repeat}.json").read_text()); totals={"drafting":0.0,"target_verification":0.0,"sampling":0.0,"rejection_sampling":0.0,"system_overhead":0.0,"step":0.0}; count=0
            for step in timing.get("steps",[]):
                count+=1; event={"case_id":case["case_id"],"dataset":ds,"B":batch,"method":method,"k":k,"role":case["role"],"repeat":repeat,"step":step.get("step"),"step_ms":step.get("step_ms"),"system_overhead_ms":step.get("system_overhead_ms")}
                for phase in totals:
                    if phase in ("system_overhead","step"): value=float(step.get("system_overhead_ms" if phase=="system_overhead" else "step_ms",0) or 0)
                    else: value=sum(map(float,(step.get("phase_ms",{}) or {}).get(phase,[]) or []))
                    event[f"{phase}_ms"]=value;totals[phase]+=value
                phases.append(event)
            repeats.append({"case_id":case["case_id"],"dataset":ds,"B":batch,"method":method,"k":k,"role":case["role"],"repeat":repeat,"elapsed_s":result["elapsed_s"],"requests":len(result.get("results",[])),"output_tokens":sum(x.get("completion_tokens",0) for x in result.get("results",[])),"scheduler_steps":count,**{f"{p}_ms":v for p,v in totals.items()}})
    out=root/"L1_scheduler_step/L1_1_phase_timing";write(out/"phase_step_events.csv",phases);write(out/"phase_repeat_summary.csv",repeats)
    summary=[]
    groups={}
    for row in repeats:groups.setdefault(row["case_id"],[]).append(row)
    for cid,rows in groups.items():
        first=rows[0];summary.append({k:first[k] for k in ("case_id","dataset","B","method","k","role")} | {"repeats":len(rows),"mean_elapsed_s":statistics.mean(r["elapsed_s"] for r in rows),"mean_output_tokens":statistics.mean(r["output_tokens"] for r in rows),"mean_drafting_ms":statistics.mean(r["drafting_ms"] for r in rows),"mean_target_verification_ms":statistics.mean(r["target_verification_ms"] for r in rows),"mean_sampling_ms":statistics.mean(r["sampling_ms"] for r in rows),"mean_rejection_sampling_ms":statistics.mean(r["rejection_sampling_ms"] for r in rows),"mean_system_overhead_ms":statistics.mean(r["system_overhead_ms"] for r in rows)})
    write(out/"phase_case_summary.csv",summary);print(f"L1_1_ANALYSIS_OK cases={len(summary)} phase_steps={len(phases)}")
if __name__=="__main__":main()
