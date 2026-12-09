#!/usr/bin/env python3
"""Combine per-repeat throughput, hook timings, and acceptance for batch-scaling runs."""
from __future__ import annotations
import csv,json,os
from collections import defaultdict
from pathlib import Path

PLAN=Path(os.environ.get("ARCH_FOLLOWUP_PLAN","/experiments/hierarchical_profile/inputs/plans/batch_scaling_confirmatory_plan.json"))
RESULTS_ROOT=Path(os.environ.get("ARCH_FOLLOWUP_RESULTS","/results"))


def write_csv(path:Path,rows:list[dict],fields:list[str])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main()->None:
    plan=json.loads(PLAN.read_text()); root=RESULTS_ROOT/plan.get("results_subdir","batch_scaling"); rows=[]; case_means=[]
    for batch in plan["batch_sizes"]:
        for config in plan["methods"]:
            method,k=config["method"],int(config["k"]); cid=f"sharegpt_b{batch}_{method}_k{k}"
            cell=root/f"b{batch}"/f"{method}_k{k}"; status=json.loads((cell/"execution_status.json").read_text())
            if status.get("status")!="completed": raise RuntimeError(f"Cell incomplete: {cid}")
            out=Path(status["effective_output_dir"])
            container_results=f"/results/{plan.get('results_subdir','batch_scaling')}"
            if not out.exists() and str(out).startswith(container_results+"/"):
                out=root/Path(str(out)).relative_to(container_results)
            for rep in range(1,int(plan["measured_repeats"])+1):
                base=out/f"{method}_k{k}_offline_b{batch}_r{rep}"
                raw=json.loads(Path(str(base)+".json").read_text())
                step=json.loads((out/f"{method}_k{k}_step_timings_b{batch}_r{rep}.json").read_text())
                spec=json.loads((out/f"{method}_k{k}_spec_metrics_b{batch}_r{rep}.json").read_text())
                phase=defaultdict(float); step_ms=[]
                for event in step.get("steps",[]):
                    step_ms.append(float(event.get("step_ms",0)))
                    phase["system_overhead"]+=float(event.get("system_overhead_ms",0))
                    for key,values in event.get("phase_ms",{}).items(): phase[key]+=sum(map(float,values))
                proposed=accepted=rejected=0
                for event in spec:
                    for req in event.get("requests",[]):
                        proposed+=int(req.get("proposed_draft_tokens",0));accepted+=int(req.get("accepted_prefix_tokens",0));rejected+=int(req.get("rejected_draft_tokens",0))
                tokens=sum(int(x.get("completion_tokens",0)) for x in raw.get("results",[]));elapsed=float(raw.get("elapsed_s",0))
                row={"case_id":cid,"dataset":"sharegpt","B":batch,"method":method,"k":k,"repeat":rep,
                     "elapsed_s":elapsed,"output_tokens":tokens,"tokens_per_second":tokens/elapsed if elapsed else 0,
                     "mean_prompt_tokens":sum(int(x.get("prompt_tokens",0)) for x in raw.get("results",[]))/max(1,len(raw.get("results",[]))),
                     "mean_step_ms":sum(step_ms)/max(1,len(step_ms)),"steps":len(step_ms),
                     "drafting_ms":phase["drafting"],"target_verification_ms":phase["target_verification"],
                     "sampling_ms":phase["sampling"],"rejection_sampling_ms":phase["rejection_sampling"],
                     "system_overhead_ms":phase["system_overhead"],"proposed_tokens":proposed,"accepted_tokens":accepted,
                     "rejected_tokens":rejected,"acceptance_rate":accepted/proposed if proposed else "",
                     "prompt_ids":";".join(status["source_ids"]),"max_model_len":raw.get("max_model_len"),
                     "max_tokens":raw.get("max_tokens"),"gpu_memory_utilization":raw.get("runtime_config",{}).get("gpu_memory_utilization")}
                rows.append(row)
    # Pair every speculative repeat with AR at the same batch and fixed prompt IDs.
    ar={(int(r["B"]),int(r["repeat"])):float(r["tokens_per_second"]) for r in rows if r["method"]=="ar"}
    for r in rows:
        r["paired_speedup_vs_ar"]="" if r["method"]=="ar" else float(r["tokens_per_second"])/ar[(int(r["B"]),int(r["repeat"]))]
    fields=list(rows[0])
    write_csv(root/"per_repeat_metrics.csv",rows,fields)
    groups=defaultdict(list)
    for r in rows: groups[(r["B"],r["method"],r["k"])].append(r)
    for (batch,method,k),rs in sorted(groups.items(),key=lambda x:(int(x[0][0]),x[0][1],int(x[0][2]))):
        def mean(key):return sum(float(r[key]) for r in rs)/len(rs)
        case_means.append({"B":batch,"method":method,"k":k,"repeats":len(rs),
          "mean_tokens_per_second":mean("tokens_per_second"),"mean_paired_speedup":mean("paired_speedup_vs_ar") if method!="ar" else "",
          "mean_step_ms":mean("mean_step_ms"),"mean_acceptance_rate":mean("acceptance_rate") if method!="ar" else "",
          "mean_drafting_ms":mean("drafting_ms"),"mean_target_verification_ms":mean("target_verification_ms"),
          "mean_system_overhead_ms":mean("system_overhead_ms"),"mean_output_tokens":mean("output_tokens")})
    write_csv(root/"batch_scaling_summary.csv",case_means,list(case_means[0]))
    print(json.dumps({"cells":len(groups),"repeat_rows":len(rows),"output":str(root/"batch_scaling_summary.csv")},indent=2))

if __name__=="__main__":main()
