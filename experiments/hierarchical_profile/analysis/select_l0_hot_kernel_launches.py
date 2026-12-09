#!/usr/bin/env python3
"""Select a shared exact hot kernel and representative launch from the new matched L0 traces."""
import csv,json,re,sqlite3
from pathlib import Path
root=Path(__file__).resolve().parents[1]
base=root/"results/repeatability/instructcoder_b2k2_warm3_nsys_20261208"
out=base/"L3_kernel_level/L3_2_hot_kernel_selection/ncu_selection.json"
with (root/"results/kernel_category_analysis/exact_kernel_summary.csv").open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
by={m:{} for m in ("ar","eagle3")}
for r in rows: by[r["method"]][r["kernel_name"]]=float(r["mean_ms_per_call"])
common=set(by["ar"])&set(by["eagle3"])
name=max(common,key=lambda n:by["ar"][n]+by["eagle3"][n])
caseids=[]
for method in ("ar","eagle3"):
 db=base/f"p1_{method}/capture.sqlite"; c=sqlite3.connect(db); c.row_factory=sqlite3.Row
 rng=c.execute("select start,end,text from NVTX_EVENTS where text like 'measured_generate_%' order by start limit 1").fetchone()
 hits=c.execute("select k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where s.value=? and k.start>=? and k.end<=? order by k.start",(name,rng['start'],rng['end'])).fetchall()
 geoms={}
 for h in hits:
  key=(h['gridX'],h['gridY'],h['gridZ'],h['blockX'],h['blockY'],h['blockZ']); geoms[key]=geoms.get(key,0)+1
 if not hits: raise RuntimeError(f"No selected hot kernel in {method} first measured range")
 geom=max(geoms,key=geoms.get)
 same=[h for h in hits if (h['gridX'],h['gridY'],h['gridZ'],h['blockX'],h['blockY'],h['blockZ'])==geom]
 selected=same[len(same)//2]
 skip=c.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where s.value=? and k.start<?",(name,selected['start'])).fetchone()[0]
 ids=csv.DictReader((base/"kernel_repeatability.csv").open(encoding="utf-8")); idstr=next(r['prompt_ids'] for r in ids if r['pair']=='1' and r['method']==method and r['measurement_repeat']=='1')
 cid=f"instructcoder_b2_warm3_{method}_hot_marlin"
 case={"dataset":"instructcoder","concurrency":2,"source_ids":idstr.split(';'),"trace":"prompt_traces/instructcoder_30.jsonl","case_id":cid,"method":method,"k":0 if method=="ar" else 2,"role":"new_l0_hot_kernel","label":method.upper(),"gpu_memory_utilization":0.86}
 caseids.append({"case":case,"selection_id":cid,"kernel_name":name,"kernel_regex":"^"+re.escape(name)+"$","launch_skip":skip,"launch_count":1,"grid":"x".join(map(str,geom[:3])),"block":"x".join(map(str,geom[3:])),"scope":"representative matched L0 measured launch","calls_in_selected_range":len(hits),"selected_launch_within_range":len(same)//2+1,"mean_kernel_ms_per_call":by[method][name],"source_capture":str(db)})
 c.close()
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps({"selection_rule":"Select the highest cumulative exact kernel signature shared by AR and EAGLE-3 across 30 new matched L0 ranges; replay its median occurrence in the first measured range using the same 96-token prompt pair.","kernel_name":name,"cases":caseids},indent=2)+"\n",encoding="utf-8")
print(json.dumps({"kernel_name":name,"output":str(out),"cases":[{k:v for k,v in x.items() if k not in ('case','kernel_regex')}|{"case_id":x['case']['case_id']} for x in caseids]},indent=2))
