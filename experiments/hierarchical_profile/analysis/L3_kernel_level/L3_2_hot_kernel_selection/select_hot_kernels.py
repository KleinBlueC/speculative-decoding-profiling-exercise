#!/usr/bin/env python3
"""Select decode-hot kernels and preserve exact speculative/AR signature pairing."""
from __future__ import annotations
import csv,json,re,sqlite3,os
from pathlib import Path

def signatures(case,root):
    out=root/"L2_layerwise"/case["dataset"]/f"b{case['concurrency']}"/case["case_id"]
    with sqlite3.connect(out/"capture.sqlite") as con:
        measured=con.execute("SELECT start,end FROM NVTX_EVENTS WHERE text LIKE 'measured_generate%' ORDER BY start LIMIT 1").fetchone(); a0,b0=measured
        steps=con.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'vllm_execute_step=%' AND start>=? AND end<=?",(a0,b0)).fetchall()
        dec=[(a,b) for a,b,t in steps if "phase=decode_or_verify" in t and re.search(r"scheduled_tokens=(\d+)",t) and int(re.search(r"scheduled_tokens=(\d+)",t).group(1))>0]
        if not dec: raise RuntimeError(f"No decode steps for {case['case_id']}")
        start,end=min(x[0] for x in dec),max(x[1] for x in dec)
        acts=con.execute("SELECT k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName WHERE k.start>=? AND k.start<? ORDER BY k.start",(start,end)).fetchall()
        totals={}
        for t0,t1,name,gx,gy,gz,bx,by,bz in acts:
            grid=f"{gx}x{gy}x{gz}";block=f"{bx}x{by}x{bz}"
            key=(name,grid,block)
            entry=totals.setdefault(key,{"duration_ns":0,"count":0,"first_start":t0,"grid":grid,"block":block});entry["duration_ns"]+=t1-t0;entry["count"]+=1
        if not totals: raise RuntimeError(f"No kernel activities for {case['case_id']}")
        return totals

def main():
    root=Path(os.environ.get("PROFILE_HIERARCHICAL_RESULTS","/results"));selected=json.loads(Path(os.environ.get("PROFILE_SELECTED_CASES","/results/selected_l1_cases.json")).read_text())
    roles = set(os.environ.get("PROFILE_HOT_KERNEL_ROLES", "worst").split(","))
    candidates = [c for c in selected["cases"] if c["method"] != "ar" and c["role"] in roles]
    ars = [c for c in selected["cases"] if c["method"] == "ar"]
    output = []
    def add(case,name,stat,group,matched):
        out=root/"L2_layerwise"/case["dataset"]/f"b{case['concurrency']}"/case["case_id"]
        with sqlite3.connect(out/"capture.sqlite") as con:
            skip=con.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName WHERE k.start<? AND s.value=?",(stat["first_start"],name)).fetchone()[0]
        output.append({"case":case,"comparison_group_id":group,"kernel_name":name,"kernel_regex":"^"+re.escape(name)+"$","launch_skip":skip,"launch_count":1,"decode_signature_instances":stat["count"],"decode_signature_sum_ms":stat["duration_ns"]/1e6,"grid":stat["grid"],"block":stat["block"],"matched_spec_signature":matched})
    for sd in candidates:
        sd_stats=signatures(sd,root)
        group=f"{sd['dataset']}_b{sd['concurrency']}_{sd['method']}_k{sd['k']}"
        matched_ar=next((a for a in ars if a["dataset"]==sd["dataset"] and a["concurrency"]==sd["concurrency"] and a["source_ids"]==sd["source_ids"]),None)
        if matched_ar:
            ar_stats=signatures(matched_ar,root)
            shared=set(sd_stats).intersection(ar_stats)
            if shared:
                # Compare the same demangled symbol and launch geometry in both methods.
                key=max(shared,key=lambda item:sd_stats[item]["duration_ns"])
                add(sd,key[0],sd_stats[key],group,True)
                add(matched_ar,key[0],ar_stats[key],group,True)
            else:
                sd_key,sd_top=max(sd_stats.items(),key=lambda pair:pair[1]["duration_ns"])
                ar_key,ar_top=max(ar_stats.items(),key=lambda pair:pair[1]["duration_ns"])
                add(sd,sd_key[0],sd_top,group,False)
                add(matched_ar,ar_key[0],ar_top,group,False)
        else:
            sd_key,sd_top=max(sd_stats.items(),key=lambda pair:pair[1]["duration_ns"])
            add(sd,sd_key[0],sd_top,group,False)
    # Deduplicate an identical AR capture/signature selected by multiple speculative comparisons.
    unique={}
    for item in output:
        key=(item["case"]["case_id"],item["kernel_name"])
        if key not in unique: unique[key]=item
        else: unique[key]["comparison_group_id"] += ";"+item["comparison_group_id"]
    output=list(unique.values())
    # A paired AR case can be selected for two different kernel signatures; give each capture a unique path.
    seen_case_ids={}
    for item in output:
        cid=item["case"]["case_id"]
        seen_case_ids[cid]=seen_case_ids.get(cid,0)+1
        base_id=f"{cid}__matched_geometry"
        item["selection_id"]=base_id if seen_case_ids[cid]==1 else f"{base_id}__kernel{seen_case_ids[cid]}"
    dest=root/"L3_kernel_level"/"L3_2_hot_kernel_selection";dest.mkdir(parents=True,exist_ok=True)
    (dest/"ncu_selection.json").write_text(json.dumps({"selection_rule":"profile the dominant decode signature of each selected speculative cell and seek that exact signature in its prompt-paired AR control; if absent, profile and flag the AR control's own dominant signature","cases":output},indent=2)+"\n")
    fields=["case_id","dataset","method","B","k","comparison_group_id","kernel_name","launch_skip","decode_signature_instances","decode_signature_sum_ms","matched_spec_signature","grid","block"]
    with (dest/"ncu_selection.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for item in output:
            c=item["case"];w.writerow({"case_id":c["case_id"],"dataset":c["dataset"],"method":c["method"],"B":c["concurrency"],"k":c["k"],**{k:item[k] for k in fields if k in item}})
    print(f"L3_2_SELECTION_OK ncu_cases={len(output)} paired_signature_hits={sum(x['case']['method']=='ar' and bool(x['matched_spec_signature']) for x in output)}")
if __name__=="__main__":main()
