#!/usr/bin/env python3
"""Summarize the raw hardware counters emitted for L6 NCU launches."""
from __future__ import annotations
import csv,json,os,re
from pathlib import Path

def main():
    root=Path(os.environ.get("PROFILE_HIERARCHICAL_RESULTS","/results"));selection=json.loads((root/"L3_kernel_level/L3_2_hot_kernel_selection/ncu_selection.json").read_text());rows=[]
    for item in selection["cases"]:
        case=item["case"];capture_id=item.get("selection_id",case["case_id"]);out=root/"L4_ncu"/case["dataset"]/f"b{case['concurrency']}"/capture_id;raw=out/"hot_kernel_raw.txt"
        if not raw.is_file():raise FileNotFoundError(raw)
        for line in raw.read_text(encoding="utf-8",errors="replace").splitlines():
            m=re.match(r"\s*([A-Za-z0-9_:.$]+)\s+(.+?)\s+([0-9][0-9.,]*)\s*$",line)
            if m:rows.append({"case_id":case["case_id"],"selection_id":capture_id,"dataset":case["dataset"],"method":case["method"],"B":case["concurrency"],"k":case["k"],"kernel":item["kernel_name"],"metric":m.group(1),"unit":m.group(2).strip(),"value":m.group(3)})
    out=root/"L4_ncu";out.mkdir(parents=True,exist_ok=True)
    with (out/"ncu_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["case_id","selection_id","dataset","method","B","k","kernel","metric","unit","value"];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    (out/"completion.json").write_text(json.dumps({"ncu_cases":len(selection["cases"]),"parsed_metric_rows":len(rows)},indent=2)+"\n")
    print(f"L4_ANALYSIS_OK cases={len(selection['cases'])} metrics={len(rows)}")
if __name__=="__main__":main()
