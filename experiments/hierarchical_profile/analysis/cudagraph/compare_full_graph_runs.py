#!/usr/bin/env python3
"""Compare FULL CUDA Graph profiling runs with compiled eager no-graph controls."""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
GRAPH = Path(__import__("os").environ.get("PROFILE_GRAPH_RESULTS", REPO / "output/cudagraph/FULL_L2"))
CONTROL = Path(__import__("os").environ.get("PROFILE_CONTROL_RESULTS", REPO / "output/cudagraph/COMPILED_NO_GRAPH_L2"))
GRAPH_L0 = Path(__import__("os").environ.get("PROFILE_GRAPH_L0", REPO / "output/cudagraph/FULL_L0"))
CONTROL_ROOT = Path(__import__("os").environ.get("PROFILE_CONTROL_ROOT", REPO / "output/cudagraph/control_compile_eager"))
GRAPH_L1 = Path(__import__("os").environ.get("PROFILE_GRAPH_L1", REPO / "output/cudagraph/FULL_L1"))
OUT = Path(__import__("os").environ.get("PROFILE_GRAPH_ANALYSIS", REPO / "output/cudagraph/analysis/FULL_graph"))
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    ("instructcoder_b2_pair1_ar_k0_warm3", 2, "ar", 0),
    ("instructcoder_b2_pair1_eagle3_k2_warm3", 2, "eagle3", 2),
    ("instructcoder_b8_ar_k0_warm3", 8, "ar", 0),
    ("instructcoder_b8_eagle3_k8_warm3", 8, "eagle3", 8),
]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_report_array(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(?m)^\[\s*$", text)
    end = text.rfind("]")
    if not match or end < match.start():
        raise ValueError(f"No JSON array in Nsight report {path}")
    return json.loads(text[match.start():end + 1])


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["case_id"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def result_summary(doc: dict):
    tokens = sum(int(row["completion_tokens"]) for row in doc["results"])
    return tokens, {row["source_id"]: row["token_ids"] for row in doc["results"]}


def output_match_details(graph: dict, control: dict):
    """Check paired prompts and lengths separately from greedy token trajectories."""
    g_rows = {row["source_id"]: row for row in graph["results"]}
    c_rows = {row["source_id"]: row for row in control["results"]}
    same_prompts = graph["selected_source_ids"] == control["selected_source_ids"] and g_rows.keys() == c_rows.keys()
    same_lengths = same_prompts and all(
        int(g_rows[key]["completion_tokens"]) == int(c_rows[key]["completion_tokens"])
        for key in g_rows
    )
    mismatches = sum(g_rows[key]["token_ids"] != c_rows[key]["token_ids"] for key in g_rows) if same_prompts else None
    return same_prompts, same_lengths, mismatches


def l0_comparison():
    rows = []
    for cid, batch, method, k in CASES:
        stem = f"{method}_k{k}_offline_b{batch}"
        for repeat in range(1, 6):
            graph = read_json(GRAPH_L0 / cid / f"{stem}_r{repeat}.json")
            control = read_json(CONTROL_ROOT / "L0_matched" / cid / f"{stem}_r{repeat}.json")
            gt, gmap = result_summary(graph)
            ct, cmap = result_summary(control)
            same_prompts, same_lengths, mismatch_requests = output_match_details(graph, control)
            if not same_prompts or not same_lengths or gt != ct:
                raise RuntimeError(f"L0 graph/control prompt or output-length mismatch: {cid} repeat {repeat}")
            if graph["runtime_config"]["cudagraph_mode"] != "FULL_DECODE_ONLY":
                raise RuntimeError(f"Unexpected graph mode for {cid} repeat {repeat}")
            if control["runtime_config"]["cudagraph_mode"] != "NONE":
                raise RuntimeError(f"Unexpected control graph mode for {cid} repeat {repeat}")
            rows.append({
                "case_id": cid, "B": batch, "method": method, "K": k, "repeat": repeat,
                "output_tokens": gt, "graph_wall_s": graph["elapsed_s"],
                "no_graph_wall_s": control["elapsed_s"],
                "graph_tokens_s": gt / graph["elapsed_s"],
                "no_graph_tokens_s": ct / control["elapsed_s"],
                "graph_over_control_speed_ratio": control["elapsed_s"] / graph["elapsed_s"],
                "output_token_ids_match": mismatch_requests == 0,
                "token_mismatch_request_count": mismatch_requests,
                "graph_capture_sizes": ",".join(map(str, graph["runtime_config"]["cudagraph_capture_sizes"])),
            })
    write_csv(OUT / "L0_paired_graph_vs_no_graph.csv", rows)
    return rows


def phase_summary(root: Path, cid: str, batch: int, method: str, k: int, repeat: int):
    prefix = f"{method}_k{k}"
    case_root = root / "L1_scheduler_step/runs/instructcoder" / f"b{batch}" / cid
    result = read_json(case_root / f"{prefix}_offline_b{batch}_r{repeat}.json")
    timings = read_json(case_root / f"{prefix}_step_timings_b{batch}_r{repeat}.json")
    phase = Counter()
    for step in timings["steps"]:
        for name, values in step.get("phase_ms", {}).items():
            phase[name] += sum(float(value) for value in values)
    phase["system_overhead"] = sum(float(step.get("system_overhead_ms", 0)) for step in timings["steps"])
    accepted = proposed = 0
    if method == "eagle3":
        for step in read_json(case_root / f"{prefix}_spec_metrics_b{batch}_r{repeat}.json"):
            for request in step.get("requests", []):
                proposed += int(request.get("proposed_draft_tokens", 0))
                accepted += int(request.get("accepted_prefix_tokens", 0))
    tokens, token_ids = result_summary(result)
    return {"tokens": tokens, "token_ids": token_ids, "wall_s": float(result["elapsed_s"]),
            "phases": phase, "acceptance": accepted / proposed if proposed else None,
            "runtime": result["runtime_config"]}


def l1_comparison():
    rows = []
    for cid, batch, method, k in CASES:
        for repeat in range(1, 4):
            graph = phase_summary(GRAPH_L1, cid, batch, method, k, repeat)
            control = phase_summary(CONTROL_ROOT, cid, batch, method, k, repeat)
            same_ids = graph["token_ids"] == control["token_ids"]
            same_prompts = set(graph["token_ids"]) == set(control["token_ids"])
            same_lengths = same_prompts and all(
                len(graph["token_ids"][key]) == len(control["token_ids"][key])
                for key in graph["token_ids"]
            )
            if not same_lengths or graph["tokens"] != control["tokens"]:
                raise RuntimeError(f"L1 graph/control prompt or output-length mismatch: {cid} repeat {repeat}")
            for key, expected in (("cudagraph_mode", "FULL_DECODE_ONLY"),):
                if graph["runtime"].get(key) != expected:
                    raise RuntimeError(f"Unexpected L1 graph mode for {cid}: {graph['runtime'].get(key)}")
            for phase in ("target_verification", "drafting", "sampling", "rejection_sampling", "system_overhead"):
                rows.append({"case_id": cid, "B": batch, "method": method, "K": k,
                             "repeat": repeat, "output_tokens": graph["tokens"], "phase": phase,
                             "graph_ms": graph["phases"].get(phase, 0),
                             "no_graph_ms": control["phases"].get(phase, 0),
                             "graph_wall_s": graph["wall_s"], "no_graph_wall_s": control["wall_s"],
                             "graph_acceptance": graph["acceptance"],
                             "no_graph_acceptance": control["acceptance"],
                             "output_token_ids_match": same_ids,
                             "token_mismatch_request_count": sum(
                                 graph["token_ids"][key] != control["token_ids"][key]
                                 for key in graph["token_ids"]
                             )})
    write_csv(OUT / "L1_phase_graph_vs_no_graph.csv", rows)
    return rows


def decode_window(con: sqlite3.Connection):
    measured = con.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text LIKE 'measured_generate%' ORDER BY start LIMIT 1"
    ).fetchone()
    if not measured:
        raise RuntimeError("No measured_generate NVTX range")
    a0, b0 = measured
    steps = con.execute(
        "SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'vllm_execute_step=%' AND start>=? AND end<=?",
        (a0, b0),
    ).fetchall()
    dec = []
    for start, end, text in steps:
        match = re.search(r"scheduled_tokens=(\d+)", text or "")
        if "phase=decode_or_verify" in (text or "") and match and int(match.group(1)) > 0:
            dec.append((start, end))
    if not dec:
        raise RuntimeError("No decode scheduler-step NVTX ranges")
    return min(x[0] for x in dec), max(x[1] for x in dec)


def graph_node_layer_sums(db_path: Path):
    """Attribute replay node kernels through Nsight's original-node links.

    Root CUDA graph node creation events arrive just after their Python layer
    NVTX range closes, so a strict <1 ms join labels those roots. Nsight's
    originalGraphNodeId then transfers the label to cloned replay graphs.
    """
    # Nsight-generated SQLite files are immutable after capture. Opening them
    # read-only avoids stale WAL/shared-lock artifacts from interrupted exports.
    uri = f"file:{db_path.as_posix()}?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as con:
        start, end = decode_window(con)
        layer_ranges = sorted(
            [(a, b, name) for a, b, name in con.execute(
                "SELECT start,end,text FROM NVTX_EVENTS WHERE end IS NOT NULL"
            ) if re.fullmatch(r"(?:target|draft)_layer_\d+", name or "")],
            key=lambda row: row[1],
        )
        events = con.execute(
            "SELECT start,graphNodeId,originalGraphNodeId FROM CUDA_GRAPH_NODE_EVENTS "
            "WHERE eventClass=77 ORDER BY start"
        ).fetchall()
        node_map = {}
        ambiguous = set()
        # First label root nodes while Python emits layer NVTX ranges. Cloned
        # executable graphs carry originalGraphNodeId, which links replay nodes
        # back to these instrumented roots even when replay capture itself has
        # no layer NVTX ranges.
        clones = []
        clone_keys = {((node_id >> 32), (node_id & 0xFFFFFFFF))
                      for _, node_id, original_id in events if original_id is not None}
        for timestamp, node_id, original_id in events:
            key = (node_id >> 32, node_id & 0xFFFFFFFF)
            if original_id is not None:
                clones.append((key, (original_id >> 32, original_id & 0xFFFFFFFF)))
                continue
            if key in clone_keys:
                continue
            previous = next((r for r in reversed(layer_ranges) if r[1] <= timestamp), None)
            if not previous or timestamp - previous[1] >= 1_000_000:
                continue
            match = re.fullmatch(r"(target|draft)_layer_(\d+)", previous[2])
            value = (match.group(1), int(match.group(2)))
            if key in node_map and node_map[key] != value:
                ambiguous.add(key)
            node_map[key] = value
        pending = list(clones)
        for _ in range(len(pending) + 1):
            remaining = []
            for key, original_key in pending:
                if original_key not in node_map:
                    remaining.append((key, original_key))
                    continue
                value = node_map[original_key]
                if key in node_map and node_map[key] != value:
                    ambiguous.add(key)
                node_map[key] = value
            if len(remaining) == len(pending):
                break
            pending = remaining
        if ambiguous:
            raise RuntimeError(f"Ambiguous CUDA graph node to layer mapping in {db_path}: {len(ambiguous)} nodes")
        rows = con.execute(
            "SELECT graphId,graphNodeId,end-start FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE graphId IS NOT NULL AND start>=? AND start<?", (start, end)
        ).fetchall()
    mapped = Counter()
    totals = Counter()
    graph_roles = defaultdict(set)
    for (graph_id, _), role_layer in node_map.items():
        graph_roles[graph_id].add(role_layer[0])
    all_by_role = Counter()
    mapped_by_role = Counter()
    for graph_id, node_id, duration in rows:
        roles = graph_roles.get(graph_id, set())
        for role in roles:
            all_by_role[role] += duration
        role_layer = node_map.get((graph_id, node_id & 0xFFFFFFFF))
        if role_layer is None:
            continue
        mapped[role_layer] += 1
        totals[role_layer] += duration
        mapped_by_role[role_layer[0]] += duration
    total_duration = sum(row[2] for row in rows)
    coverage = sum(mapped_by_role.values()) / total_duration if total_duration else 0.0
    role_coverage = {role: mapped_by_role[role] / duration
                     for role, duration in all_by_role.items() if duration}
    # Some graph shapes (notably the full K=8 verifier) launch additional
    # kernels outside the layer NVTX roots. Keep the case but expose coverage;
    # callers must use role coverage when interpreting layer aggregates.
    if coverage < 0.60:
        raise RuntimeError(f"Graph node layer attribution coverage too low ({coverage:.2%}; roles={role_coverage}): {db_path}")
    return totals, mapped, coverage, role_coverage


def l2_l3_comparison():
    layer_rows, kernel_rows, summary_rows, distribution_rows = [], [], [], []
    for cid, batch, method, k in CASES:
        gdir = GRAPH / "L2_layerwise/instructcoder" / f"b{batch}" / cid
        cdir = CONTROL / "L2_layerwise/instructcoder" / f"b{batch}" / cid
        gt, gc, coverage, role_coverage = graph_node_layer_sums(gdir / "capture.sqlite")
        # Ordinary launches are projected into the same target/draft layer NVTX ranges.
        proj = read_json_report_array(cdir / "decode_nvtx_projection.json")
        ct, cc = Counter(), Counter()
        for row in proj:
            match = re.fullmatch(r":(target|draft)_layer_(\d+)", row.get("Range", ""))
            if match:
                key = (match.group(1), int(match.group(2)))
                ct[key] += float(row.get("Total Proj Time (ns)", 0))
                cc[key] += int(row.get("Range Instances", 0))
        for role_layer in sorted(set(gt) | set(ct)):
            layer_rows.append({"case_id": cid, "B": batch, "method": method, "K": k,
                               "role": role_layer[0], "layer": role_layer[1],
                               "graph_node_kernel_ms": gt[role_layer] / 1e6,
                               "no_graph_nvtx_kernel_ms": ct[role_layer] / 1e6,
                               "graph_replay_kernel_launches": gc[role_layer],
                               "no_graph_range_instances": cc[role_layer],
                               "graph_node_mapping_coverage": coverage,
                               "graph_role_mapping_coverage": role_coverage.get(role_layer[0], 0.0)})
        # The final target-layer NVTX scope is only partially represented in
        # CUDA graph node metadata. Compare the fully attributed target layers
        # 0–34 and report coverage explicitly instead of treating that partial
        # final-layer row as a real performance outlier.
        for mode, values, included_layers, coverage in (
            ("graph_nodes", gt, range(35), role_coverage.get("target", 0.0)),
            ("no_graph_nvtx", ct, range(36), 1.0),
        ):
            per_layer = [float(values.get(("target", layer), 0)) / 1e6 for layer in included_layers]
            mean = statistics.mean(per_layer)
            distribution_rows.append({"case_id": cid, "B": batch, "method": method, "K": k,
                                      "mode": mode, "target_layers_included": len(per_layer),
                                      "cv_pct": statistics.pstdev(per_layer) / mean * 100 if mean else None,
                                      "min_layer_kernel_ms": min(per_layer),
                                      "max_layer_kernel_ms": max(per_layer),
                                      "target_role_kernel_time_coverage": coverage,
                                      "note": "Graph-node CV excludes partially attributed layer 35" if mode == "graph_nodes" else "All 36 layer NVTX ranges"})
        output_tokens = sum(int(r["completion_tokens"]) for r in read_json(gdir / f"{method}_k{k}_offline_b{batch}.json")["results"])
        gtotal = sum(gt.values()) / 1e6
        ctotal = sum(ct.values()) / 1e6
        summary_rows.append({"case_id": cid, "B": batch, "method": method, "K": k,
                             "output_tokens": output_tokens, "graph_target_draft_layer_kernel_ms": gtotal,
                             "no_graph_target_draft_layer_kernel_ms": ctotal,
                             "graph_layer_kernel_ms_per_output_token": gtotal / output_tokens,
                             "no_graph_layer_kernel_ms_per_output_token": ctotal / output_tokens,
                             "graph_node_mapping_coverage": coverage,
                             "target_layer_mapping_coverage": role_coverage.get("target", 0.0),
                             "draft_layer_mapping_coverage": role_coverage.get("draft", None)})

        # Exact demangled kernel name and launch geometry (not broad family labels).
        for root, label in ((GRAPH, "graph"), (CONTROL, "no_graph")):
            path = root / "L3_kernel_level/L3_1_kernel_family/kernel_instances_decode.csv"
            with path.open(encoding="utf-8", newline="") as stream:
                all_rows = [r for r in csv.DictReader(stream) if r["case_id"] == cid]
            agg = defaultdict(lambda: [0, 0])
            for row in all_rows:
                key = (row["kernel"], row["grid"], row["block"])
                agg[key][0] += int(row["duration_ns"])
                agg[key][1] += 1
            for (name, grid, block), (duration, count) in agg.items():
                kernel_rows.append({"case_id": cid, "B": batch, "method": method, "K": k,
                                    "mode": label, "kernel": name, "grid": grid, "block": block,
                                    "kernel_sum_ms": duration / 1e6, "launches": count})
    write_csv(OUT / "L2_graph_node_layer_comparison.csv", layer_rows)
    write_csv(OUT / "L2_layer_time_per_output_token.csv", summary_rows)
    write_csv(OUT / "L2_target_layer_distribution.csv", distribution_rows)
    write_csv(OUT / "L3_exact_kernel_name_geometry.csv", kernel_rows)
    return summary_rows


def ncu_comparison():
    graph_csv = GRAPH / "L4_ncu/ncu_metrics.csv"
    control_csv = CONTROL / "L4_ncu/ncu_metrics.csv"
    if not graph_csv.exists() or not control_csv.exists():
        return []
    def read(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    g, c = read(graph_csv), read(control_csv)
    key = lambda r: (r["case_id"], r["kernel"], r["metric"], r["unit"])
    gm, cm = {key(r): r for r in g}, {key(r): r for r in c}
    rows = []
    for k0 in sorted(gm.keys() & cm.keys()):
        gr, cr = gm[k0], cm[k0]
        try:
            gv = float(gr["value"].replace(",", "")); cv = float(cr["value"].replace(",", ""))
        except ValueError:
            continue
        rows.append({"case_id": k0[0], "kernel": k0[1], "metric": k0[2], "unit": k0[3],
                     "graph_value": gv, "no_graph_value": cv,
                     "graph_over_no_graph_ratio": gv / cv if cv else None})
    write_csv(OUT / "L4_ncu_graph_vs_no_graph.csv", rows)
    return rows


def main():
    l0, l1, l23, ncu = l0_comparison(), l1_comparison(), l2_l3_comparison(), ncu_comparison()
    print(f"L0 paired measurements={len(l0)}; L1 phase rows={len(l1)}; L2 cases={len(l23)}; L4 matched metrics={len(ncu)}")
    for cid, batch, method, k in CASES:
        lr = [r for r in l0 if r["case_id"] == cid]
        throughput_ratio = statistics.mean(r["graph_tokens_s"] for r in lr) / statistics.mean(r["no_graph_tokens_s"] for r in lr)
        phase = [r for r in l1 if r["case_id"] == cid and r["phase"] in ("target_verification", "drafting")]
        targets = [r for r in phase if r["phase"] == "target_verification"]
        drafts = [r for r in phase if r["phase"] == "drafting"]
        l2 = next(r for r in l23 if r["case_id"] == cid)
        print(f"{cid}: L0 mean throughput ratio={throughput_ratio:.3f}; "
              f"L1 graph target/draft={sum(r['graph_ms'] for r in targets)/3:.0f}/{sum(r['graph_ms'] for r in drafts)/3:.0f} ms; "
              f"L2 layer-kernel ms/token graph/control="
              f"{l2['graph_layer_kernel_ms_per_output_token']:.3f}/{l2['no_graph_layer_kernel_ms_per_output_token']:.3f}")


if __name__ == "__main__":
    main()
