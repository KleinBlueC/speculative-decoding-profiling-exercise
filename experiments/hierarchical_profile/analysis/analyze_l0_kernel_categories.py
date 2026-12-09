#!/usr/bin/env python3
"""Summarize exact CUDA kernel names and broad operator families in matched L0 ranges."""
from __future__ import annotations
import csv, sqlite3
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/repeatability/instructcoder_b2k2_warm3_nsys_20261208"
OUT = ROOT / "results/kernel_category_analysis"
def family(name):
    n = name.lower()
    if "marlin" in n: return "Marlin GEMM"


    if "flash_fwd" in n or "flashattention" in n: return "FlashAttention"
    if "cutlass::kernel" in n: return "CUTLASS GEMM"
    if "gemv" in n: return "cuBLAS GEMV"
    if "rms_norm" in n or "norm_kernel" in n: return "Normalization"
    if "act_and_mul" in n or "silu" in n: return "Activation"
    if any(x in n for x in ("sample", "gumbel", "topk", "argmax", "softmax")): return "Sampling / logits"
    if any(x in n for x in ("cache", "rotary", "rope", "index", "gather", "scatter", "copy")): return "KV / indexing / tensor movement"
    return "Other"
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ranges=[]; by_name=defaultdict(list); by_family=defaultdict(list)
    for pair in range(1,6):
      for method in ("ar","eagle3"):
        con=sqlite3.connect(RUN/f"p{pair}_{method}/capture.sqlite"); con.row_factory=sqlite3.Row
        measured=con.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'measured_generate_%' ORDER BY start").fetchall()
        kernels=con.execute("SELECT k.start,k.end,s.value AS name FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start").fetchall()
        for rep,r in enumerate(measured,1):
          ks=[k for k in kernels if r['start']<=k['start'] and k['end']<=r['end']]
          sums=defaultdict(float); counts=defaultdict(int)
          for k in ks:
            ms=(k['end']-k['start'])/1e6; cat=family(k['name']); sums[cat]+=ms; counts[cat]+=1; by_name[(method,k['name'])].append(ms)
          for cat,ms in sums.items(): by_family[(method,cat)].append(ms)
          ranges.append(dict(pair=pair,method=method,repeat=rep,range_s=(r['end']-r['start'])/1e9,kernel_count=len(ks),kernel_sum_ms=sum(sums.values()),family_ms=dict(sums),family_count=dict(counts)))
        con.close()
    with (OUT/"per_range.csv").open("w",newline="",encoding="utf-8") as f:
      cats=sorted({c for _,c in by_family}); fields=["pair","method","repeat","range_s","kernel_count","kernel_sum_ms"]+[f"{c} ms" for c in cats]+[f"{c} count" for c in cats]; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
      for r in ranges:
        row={k:r[k] for k in fields if k in r}
        for c in cats: row[f"{c} ms"]=r["family_ms"].get(c,0); row[f"{c} count"]=r["family_count"].get(c,0)
        w.writerow(row)
    with (OUT/"family_summary.csv").open("w",newline="",encoding="utf-8") as f:
      w=csv.writer(f); w.writerow(["method","family","mean_ms_per_96_output_tokens","mean_launches_per_call","share_of_kernel_sum_pct"])
      for method in ("ar","eagle3"):
        vals=[r for r in ranges if r['method']==method]; total=sum(r['kernel_sum_ms'] for r in vals)/len(vals); cats={c for m,c in by_family if m==method}
        for cat in sorted(cats,key=lambda c:-sum(r['family_ms'].get(c,0) for r in vals)):
          ms=sum(r['family_ms'].get(cat,0) for r in vals)/len(vals); cnt=sum(r['family_count'].get(cat,0) for r in vals)/len(vals); w.writerow([method,cat,f"{ms:.4f}",f"{cnt:.2f}",f"{100*ms/total:.2f}"])
    with (OUT/"exact_kernel_summary.csv").open("w",newline="",encoding="utf-8") as f:
      w=csv.writer(f); w.writerow(["method","kernel_name","family","mean_ms_per_call","mean_launches_per_call","share_of_kernel_sum_pct"])
      for method in ("ar","eagle3"):
        vals=[r for r in ranges if r['method']==method]; total=sum(r['kernel_sum_ms'] for r in vals)/len(vals); names=sorted((n for m,n in by_name if m==method),key=lambda n:-sum(by_name[(method,n)])/len(vals))
        for name in names:
          ts=by_name[(method,name)]; w.writerow([method,name,family(name),f"{sum(ts)/len(vals):.4f}",f"{len(ts)/len(vals):.2f}",f"{100*(sum(ts)/len(vals))/total:.3f}"])
    print(f"range_count={len(ranges)}")
    for method in ("ar","eagle3"):
      own=[r for r in ranges if r['method']==method]; print(f"{method}: mean_kernel_sum_ms={sum(r['kernel_sum_ms'] for r in own)/len(own):.3f}, mean_launch_count={sum(r['kernel_count'] for r in own)/len(own):.1f}")
      for ms,cat in sorted(((sum(r['family_ms'].get(c,0) for r in own)/len(own),c) for m,c in by_family if m==method),reverse=True): print(f"  {cat}: {ms:.3f} ms/call")
    print(f"Wrote {OUT}")
if __name__=="__main__": main()




