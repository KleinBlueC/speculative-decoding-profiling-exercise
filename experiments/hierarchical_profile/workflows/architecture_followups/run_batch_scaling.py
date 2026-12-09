#!/usr/bin/env python3
"""Run a fixed-prompt batch-scaling diagnostic with retries and per-cell provenance.

PROFILE MAP: L1_followup / phase; same stage_hooks step/phase timing and
speculative-outcome collection as L1, with no external collector.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

PLAN = Path(os.environ.get("ARCH_FOLLOWUP_PLAN", "/experiments/hierarchical_profile/inputs/plans/batch_scaling_confirmatory_plan.json"))
RESULTS_ROOT = Path(os.environ.get("ARCH_FOLLOWUP_RESULTS", "/results"))
CORE = Path(os.environ.get("PROFILE_CORE_ROOT", "/experiments/profiling_core"))
RUNNER = Path(os.environ.get("PROFILE_RUNNER", str(CORE / "runtime/run_cell.py")))
TRACE_ROOT = Path(os.environ.get("PROFILE_TRACE_ROOT", "/data"))
MODEL = os.environ.get("PROFILE_MODEL", "/models")
DRAFTER = os.environ.get("PROFILE_SPEC_MODEL", "/drafter")


def cell_id(batch: int, method: str, k: int) -> str:
    return f"sharegpt_b{batch}_{method}_k{k}"


def expected_files(out: Path, method: str, k: int, batch: int, repeats: int) -> list[Path]:
    files=[]
    for repeat in range(1, repeats + 1):
        files.extend([
            out/f"{method}_k{k}_offline_b{batch}_r{repeat}.json",
            out/f"{method}_k{k}_step_timings_b{batch}_r{repeat}.json",
            out/f"{method}_k{k}_spec_metrics_b{batch}_r{repeat}.json",
        ])
    return files


def main() -> None:
    plan=json.loads(PLAN.read_text())
    root=RESULTS_ROOT/plan.get("results_subdir","batch_scaling")
    failures=[]; completed=[]
    for batch in plan["batch_sizes"]:
        ids=plan["source_ids"][:batch]
        if len(ids)!=batch or len(set(ids))!=batch:
            raise ValueError(f"Invalid nested fixed prompt IDs for B={batch}")
        for config in plan["methods"]:
            method,k=config["method"],int(config["k"])
            cid=cell_id(batch,method,k)
            cell_dir=root/f"b{batch}"/f"{method}_k{k}"
            status_path=cell_dir/"execution_status.json"
            if status_path.is_file():
                old=json.loads(status_path.read_text())
                if old.get("status")=="completed":
                    print(f"SKIP_COMPLETE {cid}",flush=True);completed.append(cid);continue
            prior_outputs=[root/f"b{batch}"/f"{method}_k{k}"/f"attempt_{n}"
                           for n in range(int(plan["retry_limit"]),0,-1)]
            prior=next((p for p in prior_outputs if all(
                f.is_file() and f.stat().st_size>0
                for f in expected_files(p,method,k,batch,int(plan["measured_repeats"]))
            )),None)
            if prior is not None:
                status_path.parent.mkdir(parents=True,exist_ok=True)
                status_path.write_text(json.dumps({"case_id":cid,"dataset":plan["dataset"],
                    "B":batch,"method":method,"k":k,"source_ids":ids,"status":"completed",
                    "attempts_recovered_from_existing_outputs":str(prior),
                    "effective_output_dir":str(prior)},indent=2)+"\n")
                print(f"RECOVER_COMPLETE {cid} from={prior}",flush=True)
                completed.append(cid);continue
            cell_dir.mkdir(parents=True,exist_ok=True)
            tries=[]; ok=False
            effective_max_len=int(plan["max_model_len"]); effective_gpu_util=float(plan["gpu_memory_utilization"])
            for attempt in range(1,int(plan["retry_limit"])+1):
                out=cell_dir/f"attempt_{attempt}"
                out.mkdir(parents=True,exist_ok=True)
                env=os.environ.copy()
                env.update({
                    "PROFILE_CORE_ROOT":str(CORE),"PROFILE_LEVEL":"L1_followup",
                    "PROFILE_EXPERIMENT_ID":plan["experiment_id"],"PROFILE_RUN_MODE":"phase","PROFILE_CAPTURE_TOOL":"none",
                    "PROFILE_MODEL":MODEL,"PROFILE_CONCURRENCY":str(batch),"PROFILE_MEASURED_REPEATS":str(plan["measured_repeats"]),
                    "PROFILE_METHOD":method,"PROFILE_K":str(k),"PROFILE_TRACE":str(TRACE_ROOT/plan["trace"]),
                    "PROFILE_OUT":str(out),"PROFILE_PROMPT_IDS":",".join(ids),
                    "PROFILE_WARMUP_TOKENS":str(plan["warmup_tokens"]),"PROFILE_MAX_TRACE_SAMPLES":"30",
                    "PROFILE_MAX_NUM_SEQS":str(batch),"PROFILE_MAX_TOKENS":str(plan["max_tokens"]),
                    "PROFILE_MAX_LEN":str(effective_max_len),"PROFILE_MAX_BATCHED_TOKENS":str(plan["max_num_batched_tokens"]),
                    "PROFILE_IGNORE_EOS":"1" if plan["ignore_eos"] else "0",
                    "PROFILE_ENABLE_THINKING":"1" if plan["enable_thinking"] else "0",
                    "PROFILE_GPU_UTIL":str(effective_gpu_util),"PROFILE_ENFORCE_EAGER":"1",
                    "PROFILE_RANDOM_SEED":"1729","VLLM_ENABLE_V1_MULTIPROCESSING":"0",
                })
                if method=="eagle3": env["PROFILE_SPEC_MODEL"]=DRAFTER
                log_path=cell_dir/f"attempt_{attempt}.log"
                start=time.time()
                with log_path.open("w",encoding="utf-8") as log:
                    log.write(f"CELL={cid} ATTEMPT={attempt} B={batch} METHOD={method} K={k} MAX_LEN={env['PROFILE_MAX_LEN']} MAX_TOKENS={env['PROFILE_MAX_TOKENS']} IDS={','.join(ids)}\n")
                    rc=subprocess.run([sys.executable,str(RUNNER)],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                missing=[str(p) for p in expected_files(out,method,k,batch,int(plan["measured_repeats"])) if not p.is_file() or p.stat().st_size==0]
                ok=rc==0 and not missing
                tries.append({"attempt":attempt,"return_code":rc,"output_dir":str(out),"max_len":int(env["PROFILE_MAX_LEN"]),"max_tokens":int(env["PROFILE_MAX_TOKENS"]),"elapsed_s":round(time.time()-start,2),"missing":missing})
                if ok: break
                log_text=log_path.read_text(encoding="utf-8",errors="replace")
                if "larger than the available KV cache memory" in log_text:
                    effective_max_len=min(effective_max_len,384)
                if "less than desired GPU memory utilization" in log_text:
                    effective_gpu_util=max(0.80,effective_gpu_util-0.02)
                    effective_max_len=min(effective_max_len,384)
                print(f"RETRY {cid} attempt={attempt} rc={rc} missing={len(missing)}",flush=True)
            status={"case_id":cid,"dataset":plan["dataset"],"B":batch,"method":method,"k":k,
                    "source_ids":ids,"status":"completed" if ok else "failed","attempts":tries,
                    "effective_output_dir":tries[-1]["output_dir"] if tries else None}
            status_path.write_text(json.dumps(status,indent=2)+"\n")
            print(f"CELL_END {cid} status={status['status']} attempts={len(tries)}",flush=True)
            if ok: completed.append(cid)
            else: failures.append(cid)
    summary={"experiment_id":plan["experiment_id"],"planned_cells":len(plan["batch_sizes"])*len(plan["methods"]),
             "completed":completed,"failures":failures,"status":"completed" if not failures else "incomplete"}
    root.mkdir(parents=True,exist_ok=True)
    (root/"run_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    if failures: raise SystemExit(1)

if __name__=="__main__": main()
