#!/usr/bin/env python3
"""Aggregate L0 kernels by exact implementation and launch geometry."""
from __future__ import annotations
import csv
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/repeatability/instructcoder_b2k2_warm3_nsys_20261208"
OUT = ROOT / "results/kernel_category_analysis"
METHODS = ("ar", "eagle3")

def operation_group(method: str, key: tuple) -> str:
    name, gx, gy, gz, bx, by, bz = key
    if "marlin::Marlin" in name and "(int)1, (int)8, (int)8, (bool)1" in name:
        return "Primary Marlin quantized GEMM"
    if "cutlass::Kernel2" in name and gy == 1187:
        return "Target vocabulary CUTLASS GEMM (grid 8x1187)"
    if "marlin::Marlin" in name:
        return "Other Marlin GEMM configs"
    if "gemvx::kernel" in name:
        return "cuBLAS GEMV"
    if "cutlass::Kernel2" in name and method == "eagle3":
        return "EAGLE-3-only CUTLASS GEMMs (smaller grids)"
    return "Remaining kernel signatures"

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    totals = {m: defaultdict(lambda: [0.0, 0]) for m in METHODS}
    call_count = Counter()
    for pair in range(1, 6):
        for method in METHODS:
            con = sqlite3.connect(RUN / f"p{pair}_{method}/capture.sqlite")
            ranges = con.execute(
                "SELECT start,end FROM NVTX_EVENTS "
                "WHERE text LIKE 'measured_generate_%' ORDER BY start"
            ).fetchall()
            call_count[method] += len(ranges)
            kernels = con.execute(
                "SELECT k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ,"
                "k.blockX,k.blockY,k.blockZ "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                "JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start"
            ).fetchall()
            for start, end in ranges:
                for ks, ke, name, gx, gy, gz, bx, by, bz in kernels:
                    if ks >= start and ke <= end:
                        v = totals[method][(name, gx, gy, gz, bx, by, bz)]
                        v[0] += (ke - ks) / 1e6
                        v[1] += 1
            con.close()

    with (OUT / "kernel_instance_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "demangled_kernel", "grid_xyz", "block_xyz",
                    "mean_ms_per_call", "mean_launches_per_call", "share_of_kernel_sum_pct"])
        for method in METHODS:
            total = sum(v[0] for v in totals[method].values()) / call_count[method]
            for key, (duration, launches) in sorted(
                totals[method].items(), key=lambda item: -item[1][0]
            ):
                name, gx, gy, gz, bx, by, bz = key
                mean_ms = duration / call_count[method]
                w.writerow([method, name, f"{gx}x{gy}x{gz}", f"{bx}x{by}x{bz}",
                            f"{mean_ms:.6f}", f"{launches/call_count[method]:.3f}",
                            f"{100*mean_ms/total:.4f}"])

    groups = (
        "Primary Marlin quantized GEMM",
        "Target vocabulary CUTLASS GEMM (grid 8x1187)",
        "Other Marlin GEMM configs",
        "EAGLE-3-only CUTLASS GEMMs (smaller grids)",
        "cuBLAS GEMV",
        "Remaining kernel signatures",
    )
    with (OUT / "kernel_operation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kernel_operation", "AR_mean_ms_per_call", "AR_mean_launches_per_call",
                    "EAGLE3_mean_ms_per_call", "EAGLE3_mean_launches_per_call", "aggregation_rule"])
        for group in groups:
            row = {}
            for method in METHODS:
                ms = launches = 0.0
                for key, (duration, count) in totals[method].items():
                    if operation_group(method, key) == group:
                        ms += duration / call_count[method]
                        launches += count / call_count[method]
                row[method] = (ms, launches)
            if group == groups[0]:
                rule = "One exact Marlin demangled signature; grid 24x1x1, block 256x1x1"
            elif group == groups[1]:
                rule = "CUTLASS Kernel2 with gridY=1187; 1187x128=151,936 vocabulary entries"
            elif group == groups[2]:
                rule = "All other observed Marlin demangled signatures"
            elif group == groups[3]:
                rule = "EAGLE-3 CUTLASS Kernel2 instances except the target-vocabulary grid"
            elif group == groups[4]:
                rule = "cuBLAS gemvx::kernel launches"
            else:
                rule = "All remaining observed kernel signatures and launch geometries"
            w.writerow([group, f"{row['ar'][0]:.3f}", f"{row['ar'][1]:.1f}",
                        f"{row['eagle3'][0]:.3f}", f"{row['eagle3'][1]:.1f}", rule])
    print(f"calls: {dict(call_count)}")
    print(f"wrote {OUT / 'kernel_instance_summary.csv'}")
    print(f"wrote {OUT / 'kernel_operation_summary.csv'}")

if __name__ == "__main__":
    main()