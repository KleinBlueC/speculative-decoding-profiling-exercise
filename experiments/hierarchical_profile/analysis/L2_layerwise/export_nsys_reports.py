#!/usr/bin/env python3
"""Export NVTX-correlated GPU projection and kernel reports for an L3 capture."""
from __future__ import annotations
import re, sqlite3, subprocess, sys
from pathlib import Path

def main() -> None:
    out = Path(sys.argv[1])
    rep, db = out / "capture.nsys-rep", out / "capture.sqlite"
    if not rep.is_file() or not db.is_file(): raise FileNotFoundError(f"Missing capture in {out}")
    with sqlite3.connect(db) as conn:
        measured = conn.execute("SELECT start,end FROM NVTX_EVENTS WHERE text LIKE 'measured_generate%' ORDER BY start LIMIT 1").fetchone()
        if not measured: raise RuntimeError("No measured_generate NVTX range")
        start, end = measured
        steps = conn.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'vllm_execute_step=%' AND start>=? AND end<=?", (start,end)).fetchall()
        decode = [(a,b) for a,b,t in steps if "phase=decode_or_verify" in t and (re.search(r"scheduled_tokens=(\d+)",t) and int(re.search(r"scheduled_tokens=(\d+)",t).group(1))>0)]
        if not decode: raise RuntimeError("No decode/verify scheduler ranges in measured range")
        decode_window=(min(a for a,b in decode),max(b for a,b in decode))
    for name,(a,b) in (("measured",(start,end)),("decode",decode_window)):
        for report,suffix in (("nvtx_gpu_proj_sum","projection"),("nvtx_kern_sum","kernels")):
            path=out/f"{name}_nvtx_{suffix}.json"
            cmd=["nsys","stats","--format","json","--report",report,"--filter-time",f"{a}/{b}",str(rep)]
            with path.open("w") as stream: subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)

if __name__ == "__main__": main()
