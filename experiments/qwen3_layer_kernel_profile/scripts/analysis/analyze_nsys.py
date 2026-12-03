#!/usr/bin/env python3
"""Extract measured-window NVTX/GPU attribution from Nsys SQLite exports."""
from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
CASE_RESULTS = RESULTS / "case_study_single_prompt"
METHODS = (("ar", 0), ("eagle3", 2))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    summary_rows = []
    layer_rows = []
    child_rows = []
    hot_kernel_rows = []
    ncu_selection_rows = []
    ncu_metric_rows = []
    scheduler_rows = []
    kernel_share_rows = []
    for method, k in METHODS:
        case_dir = CASE_RESULTS / method
        db_path = case_dir / f"{method}.sqlite"
        result_path = case_dir / f"{method}_k{k}_offline_b1.json"
        if not db_path.is_file() or not result_path.is_file():
            raise FileNotFoundError(f"Missing completed Nsys case for {method}")
        case = json.loads(result_path.read_text(encoding="utf-8"))
        conn = sqlite3.connect(db_path)
        measured = conn.execute(
            "SELECT start, end FROM NVTX_EVENTS WHERE text LIKE 'measured_generate%'"
        ).fetchone()
        if measured is None:
            raise RuntimeError(f"No measured_generate NVTX range in {db_path}")
        measured_start, measured_end = measured
        measured_s = (measured_end - measured_start) / 1e9
        decode_steps = conn.execute(
            """SELECT start, end FROM NVTX_EVENTS
               WHERE text LIKE '%phase=decode_or_verify%'
                 AND start>=? AND end<=? AND end IS NOT NULL""",
            (measured_start, measured_end),
        ).fetchall()
        if not decode_steps:
            raise RuntimeError(f"No decode scheduler steps in measured window for {method}")
        decode_start = min(row[0] for row in decode_steps)
        decode_end = max(row[1] for row in decode_steps)
        # Count each CUDA kernel activity record once, using its execution start
        # to assign it to the measured decode window (NVTX parent/child sums
        # would otherwise count the same launch several times).
        kernel_activities = conn.execute(
            """SELECT k.start, k.end, s.value
               FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
               JOIN StringIds AS s ON s.id = k.demangledName
               WHERE k.start>=? AND k.start<?""",
            (decode_start, decode_end),
        ).fetchall()
        kernel_families: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for start, end, name in kernel_activities:
            if "marlin::Marlin" in name:
                family = "MARLIN linear"
            elif "cutlass::Kernel2" in name:
                family = "CUTLASS GEMM"
            elif "internal::gemvx::kernel" in name:
                family = "cuBLAS GEMV"
            elif "flash_fwd_splitkv_combine_kernel" in name:
                family = "FlashAttention combine"
            elif "flash_fwd_splitkv_kernel" in name:
                family = "FlashAttention split-KV"
            elif "fused_add_rms_norm_kernel" in name:
                family = "Fused add + RMSNorm"
            elif "rms_norm_kernel" in name:
                family = "RMSNorm"
            elif "act_and_mul_kernel" in name:
                family = "Fused MLP activation"
            elif "rotary_embedding_kernel" in name:
                family = "Rotary embedding"
            elif "reshape_and_cache_flash_kernel" in name:
                family = "KV-cache update"
            else:
                family = "Other"
            kernel_families[family][0] += end - start
            kernel_families[family][1] += 1
        total_kernel_ns = sum(value[0] for value in kernel_families.values())
        decode_window_ms = (decode_end - decode_start) / 1e6
        for family, (duration_ns, instances) in kernel_families.items():
            kernel_share_rows.append({
                "method": method,
                "kernel_family": family,
                "kernel_instances": instances,
                "kernel_sum_ms": round(duration_ns / 1e6, 6),
                "total_kernel_sum_ms": round(total_kernel_ns / 1e6, 6),
                "share_pct": round(100 * duration_ns / total_kernel_ns, 4),
                "decode_window_ms": round(decode_window_ms, 6),
            })
        completion_tokens = sum(x["completion_tokens"] for x in case["results"])
        # Use Nsight Systems' built-in NVTX/GPU correlation reports. Raw CPU
        # NVTX/kernel timestamp overlap is not valid for asynchronous CUDA work.
        def read_nsys_json(path: Path) -> list[dict]:
            raw = path.read_text(encoding="utf-8")
            return json.loads(raw[raw.index("[\n"):])

        projection = read_nsys_json(case_dir / "decode_nvtx_projection.json")
        kernel_projection = read_nsys_json(case_dir / "decode_nvtx_kernels.json")
        measured_kernels = read_nsys_json(case_dir / "measured_nvtx_kernels.json")
        layer_by_idx: dict[int, dict] = {}
        for item in projection:
            match = re.fullmatch(r":target_layer_(\d+)", item.get("Range", ""))
            if match:
                layer_by_idx[int(match.group(1))] = {
                    "ns": item["Total Proj Time (ns)"],
                    "ranges": item["Range Instances"],
                }
        if not layer_by_idx:
            raise RuntimeError(f"No correlated target layer projections for {method}")
        target_layer_ns = sum(x["ns"] for x in layer_by_idx.values())
        top_layer = max(layer_by_idx, key=lambda i: layer_by_idx[i]["ns"])
        child_projection = {
            item["Range"].lstrip(":"): item
            for item in projection
            if re.fullmatch(r":target_layer_\d+_(attention|mlp)", item.get("Range", ""))
        }
        for idx, row in sorted(layer_by_idx.items()):
            layer_rows.append({
                "method": method,
                "k": k,
                "layer": idx,
                "nvtx_gpu_projected_ms": round(row["ns"] / 1e6, 6),
                "share_of_target_layer_projection_pct": round(100 * row["ns"] / target_layer_ns, 4),
                "range_instances": row["ranges"],
            })
        hot_range = f":target_layer_{top_layer}"
        hot_rows = [x for x in kernel_projection if x.get("NVTX Range") == hot_range]
        for item in sorted(hot_rows, key=lambda x: -x["Total Time (ns)"])[:10]:
            hot_kernel_rows.append({
                "method": method,
                "layer": top_layer,
                "kernel": item["Kernel Name"],
                "nvtx_correlated_kernel_sum_ms": round(item["Total Time (ns)"] / 1e6, 6),
                "kernel_instances": item["Kern Inst"],
                "share_of_layer_kernel_sum_pct": "",
            })
        for component in ("attention", "mlp"):
            range_name = f"target_layer_{top_layer}_{component}"
            p = child_projection.get(range_name)
            if p:
                child_rows.append({
                    "method": method,
                    "layer": top_layer,
                    "component": component,
                    "nvtx_gpu_projected_ms": round(p["Total Proj Time (ns)"] / 1e6, 6),
                    "range_instances": p["Range Instances"],
                })
        scheduler_events = conn.execute(
            """SELECT text FROM NVTX_EVENTS WHERE text LIKE 'vllm_execute_step=%'
               AND start>=? AND end<=?""",
            (measured_start, measured_end),
        ).fetchall()
        scheduled_counts: dict[str, int] = defaultdict(int)
        for (event_text,) in scheduler_events:
            match = re.search(r"scheduled_tokens=([^;]+)", event_text)
            if match:
                scheduled_counts[match.group(1)] += 1
        for token_count, count in sorted(
            scheduled_counts.items(),
            key=lambda item: int(item[0]) if item[0].isdigit() else -1,
        ):
            scheduler_rows.append({"method": method, "scheduled_tokens": token_count, "steps": count})

        # For reproducible NCU selection, restrict the launch to the decode
        # window (exclude prefill), then count prior launches of that signature.
        signature_like = "%Marlin%(int)256, (int)1, (int)8, (int)8, (bool)1%"
        layer_name = f"target_layer_{top_layer}"
        decode_steps = []
        for start, end, text in conn.execute(
            """SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'vllm_execute_step=%'
               AND start>=? AND end<=?""", (measured_start, measured_end)
        ):
            match = re.search(r"scheduled_tokens=(\d+)", text)
            if "phase=decode_or_verify" in text and match and int(match.group(1)) > 0:
                decode_steps.append((start, end))
        if not decode_steps:
            raise RuntimeError(f"No decode scheduler steps in measured trace for {method}")
        decode_start = min(start for start, _ in decode_steps)
        decode_end = max(end for _, end in decode_steps)
        selected_kernel = None
        for range_start, range_end in conn.execute(
            """SELECT start,end FROM NVTX_EVENTS WHERE text=? AND start>=? AND end<=?
               ORDER BY start""",
            (layer_name, decode_start, decode_end),
        ):
            selected_kernel = conn.execute(
                """SELECT k.start,s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
                   FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
                   WHERE k.start<? AND k.end>? AND k.start<? AND k.end>? AND s.value LIKE ?
                   ORDER BY k.start LIMIT 1""",
                (range_end, range_start, decode_end, decode_start, signature_like),
            ).fetchone()
            if selected_kernel:
                break
        if selected_kernel:
            kernel_start, kernel_name, gx, gy, gz, bx, by, bz = selected_kernel
            launch_skip = conn.execute(
                """SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                   JOIN StringIds s ON s.id=k.demangledName
                   WHERE k.start<? AND s.value LIKE ?""",
                (kernel_start, signature_like),
            ).fetchone()[0]
            ncu_selection_rows.append({
                "method": method,
                "hot_layer": top_layer,
                "kernel_regex": "Marlin.*[(]int[)]256, [(]int[)]1, [(]int[)]8, [(]int[)]8, [(]bool[)]1",
                "launch_skip": launch_skip,
                "selected_kernel": kernel_name,
                "grid": f"{gx}x{gy}x{gz}",
                "block": f"{bx}x{by}x{bz}",
            })
        else:
            raise RuntimeError(f"Could not find the dominant Marlin MLP kernel for {method}")

        def stage_stats(needle: str) -> tuple[int, float, float]:
            ranges = conn.execute(
                "SELECT start,end FROM NVTX_EVENTS WHERE text LIKE ? AND start>=? AND end<=?",
                (f"%{needle}%", measured_start, measured_end),
            ).fetchall()
            cpu_ns = sum(end - start for start, end in ranges)
            prefix = f":{needle}"
            gpu_ns = sum(
                item["Total Time (ns)"] for item in measured_kernels
                if item.get("NVTX Range", "").startswith(prefix)
            )
            return len(ranges), cpu_ns / 1e6, gpu_ns / 1e6

        all_gpu_ns = conn.execute(
            """SELECT COALESCE(SUM(MIN(end, ?)-MAX(start, ?)),0)
               FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start < ? AND end > ?""",
            (measured_end, measured_start, measured_end, measured_start),
        ).fetchone()[0]
        target_count, target_cpu_ms, target_gpu_ms = stage_stats("target_model_forward")
        draft_count, draft_cpu_ms, draft_gpu_ms = stage_stats("draft_model_forward")
        sample_count, sample_cpu_ms, sample_gpu_ms = stage_stats("sample_and_commit")
        summary_rows.append({
            "method": method,
            "k": k,
            "source_id": case["results"][0]["source_id"],
            "completion_tokens": completion_tokens,
            "generation_elapsed_s": round(case["elapsed_s"], 6),
            "measured_nvtx_wall_s": round(measured_s, 6),
            "measured_gpu_kernel_sum_ms": round(all_gpu_ns / 1e6, 6),
            "target_forward_count": target_count,
            "target_forward_nvtx_cpu_sum_ms": round(target_cpu_ms, 6),
            "target_forward_nvtx_correlated_kernel_sum_ms": round(target_gpu_ms, 6),
            "draft_forward_count": draft_count,
            "draft_forward_nvtx_cpu_sum_ms": round(draft_cpu_ms, 6),
            "draft_forward_nvtx_correlated_kernel_sum_ms": round(draft_gpu_ms, 6),
            "sample_commit_count": sample_count,
            "sample_commit_nvtx_cpu_sum_ms": round(sample_cpu_ms, 6),
            "sample_commit_nvtx_correlated_kernel_sum_ms": round(sample_gpu_ms, 6),
            "target_layer_gpu_projection_sum_ms": round(target_layer_ns / 1e6, 6),
            "slowest_target_layer": top_layer,
            "slowest_layer_gpu_projected_ms": round(layer_by_idx[top_layer]["ns"] / 1e6, 6),
            "slowest_layer_share_of_target_layer_projection_pct": round(
                100 * layer_by_idx[top_layer]["ns"] / target_layer_ns, 4
            ),
            "slowest_layer_range_instances": layer_by_idx[top_layer]["ranges"],
        })
        conn.close()

        ncu_dir = CASE_RESULTS / f"ncu_{method}_layer_{top_layer}_decode_hot"
        ncu_raw = ncu_dir / "hot_kernel_raw.txt"
        if ncu_raw.is_file():
            ncu_lines = ncu_raw.read_text(encoding="utf-8", errors="replace").splitlines()
            metric_keys = (
                "gpu__time_duration.avg",
                "dram__bytes.avg.per_second",
                "sm__throughput.avg.pct_of_peak_sustained_elapsed",
                "sm__warps_active.avg.pct_of_peak_sustained_active",
                "launch__registers_per_thread",
                "launch__grid_size",
                "launch__block_size",
                "sm__inst_executed_pipe_tensor_op_hmma_v2.avg.pct_of_peak_sustained_elapsed",
                "lts__throughput.avg.pct_of_peak_sustained_elapsed",
            )
            for key in metric_keys:
                for line in ncu_lines:
                    columns = line.split()
                    if columns and columns[0] == key and len(columns) >= 3:
                        ncu_metric_rows.append({
                            "method": method,
                            "hot_layer": top_layer,
                            "metric": key,
                            "unit": columns[-2],
                            "value": columns[-1],
                            "report": str(ncu_dir.relative_to(REPO) / "hot_kernel.ncu-rep"),
                        })
                        break

    write_csv(CASE_RESULTS / "measured_summary.csv", summary_rows, list(summary_rows[0]))
    write_csv(CASE_RESULTS / "layer_gpu_breakdown.csv", layer_rows, list(layer_rows[0]))
    write_csv(CASE_RESULTS / "layer_child_gpu_breakdown.csv", child_rows, list(child_rows[0]))
    write_csv(CASE_RESULTS / "hot_layer_kernel_breakdown.csv", hot_kernel_rows, list(hot_kernel_rows[0]))
    write_csv(CASE_RESULTS / "ncu_hot_kernel_selection.csv", ncu_selection_rows, list(ncu_selection_rows[0]))
    if ncu_metric_rows:
        write_csv(CASE_RESULTS / "ncu_hot_kernel_metrics.csv", ncu_metric_rows, list(ncu_metric_rows[0]))
    write_csv(CASE_RESULTS / "scheduler_step_histogram.csv", scheduler_rows, list(scheduler_rows[0]))
    write_csv(CASE_RESULTS / "kernel_time_share.csv", kernel_share_rows, list(kernel_share_rows[0]))
    print(f"Wrote measured summary for {len(summary_rows)} cases to {CASE_RESULTS}")
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
