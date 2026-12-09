#!/usr/bin/env python3
"""Aggregate L3 Nsight data into layer projections and GPU kernel families."""
from __future__ import annotations
import csv,json,re,sqlite3,os,subprocess,sys
from collections import defaultdict
from pathlib import Path

def report_rows(path:Path):
    text=path.read_text(encoding="utf-8",errors="replace"); match=re.search(r"(?m)^\[\s*$",text); b=text.rfind("]")
    if not match or b<=match.start(): raise ValueError(f"No JSON report array in {path}")
    return json.loads(text[match.start():b+1])
def family(name:str)->str:
    rules=(("marlin","AWQ/Marlin GEMM"),("cutlass","CUTLASS GEMM"),("gemvx","cuBLAS GEMV"),("flash_fwd","FlashAttention"),("rms_norm","RMSNorm"),("rotary_embedding","Rotary embedding"),("reshape_and_cache","KV cache"),("act_and_mul","Fused MLP activation"),("sampling","Sampling"))
    return next((label for needle,label in rules if needle in name.lower()),"Other")
def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["case_id"]);w.writeheader();w.writerows(rows)
HERE=Path(__file__).resolve()
EXPORTER=HERE.parents[2]/"L2_layerwise"/"export_nsys_reports.py"

def main():
    root=Path(os.environ.get("PROFILE_HIERARCHICAL_RESULTS","/results")); selected=json.loads(Path(os.environ.get("PROFILE_SELECTED_CASES","/results/selected_l1_cases.json")).read_text())
    layers=[]; kernels=[]; families=[]
    for case in selected["cases"]:
        cid=case["case_id"]; ds=case["dataset"]; batch=int(case["concurrency"]); out=root/"L2_layerwise"/ds/f"b{batch}"/cid
        rep=out/"capture.nsys-rep"; db=out/"capture.sqlite"
        subprocess.run(["nsys","export","--force-overwrite=true","--type=sqlite",f"--output={db}",str(rep)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        subprocess.run([sys.executable,str(EXPORTER),str(out)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        proj=report_rows(out/"decode_nvtx_projection.json")
        for item in proj:
            m=re.fullmatch(r":(target|draft)_layer_(\d+)",item.get("Range",""))
            if m: layers.append({"case_id":cid,"dataset":ds,"B":batch,"method":case["method"],"k":case["k"],"role":m.group(1),"layer":int(m.group(2)),"gpu_projected_ms":float(item.get("Total Proj Time (ns)",0))/1e6,"range_instances":item.get("Range Instances",0)})
        db=out/"capture.sqlite"
        with sqlite3.connect(db) as con:
            measured=con.execute("SELECT start,end FROM NVTX_EVENTS WHERE text LIKE 'measured_generate%' ORDER BY start LIMIT 1").fetchone(); a0,b0=measured
            steps=con.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'vllm_execute_step=%' AND start>=? AND end<=?",(a0,b0)).fetchall()
            dec=[(a,b) for a,b,t in steps if "phase=decode_or_verify" in t and re.search(r"scheduled_tokens=(\d+)",t) and int(re.search(r"scheduled_tokens=(\d+)",t).group(1))>0]
            if not dec: raise RuntimeError(f"No decode step range in {db}")
            start,end=min(x[0] for x in dec),max(x[1] for x in dec)
            acts=con.execute("SELECT k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName WHERE k.start>=? AND k.start<? ORDER BY k.start",(start,end)).fetchall()
        grouped=defaultdict(lambda:[0,0])
        for t0,t1,name,gx,gy,gz,bx,by,bz in acts:
            fam=family(name); dur=t1-t0; grouped[fam][0]+=dur; grouped[fam][1]+=1
            kernels.append({"case_id":cid,"dataset":ds,"B":batch,"method":case["method"],"k":case["k"],"start_ns":t0,"duration_ns":dur,"kernel":name,"family":fam,"grid":f"{gx}x{gy}x{gz}","block":f"{bx}x{by}x{bz}"})
        total=sum(x[0] for x in grouped.values())
        for fam,(ns,count) in grouped.items(): families.append({"case_id":cid,"dataset":ds,"B":batch,"method":case["method"],"k":case["k"],"family":fam,"kernel_sum_ms":ns/1e6,"launches":count,"share_pct":100*ns/max(1,total)})
        write(root/"L2_layerwise/layer_gpu_projection.csv",layers);write(root/"L3_kernel_level/L3_1_kernel_family/kernel_instances_decode.csv",kernels);write(root/"L3_kernel_level/L3_1_kernel_family/kernel_family_summary.csv",families)
    print(f"L3_1_ANALYSIS_OK cases={len(selected['cases'])} kernel_launches={len(kernels)}")
if __name__=="__main__":main()
