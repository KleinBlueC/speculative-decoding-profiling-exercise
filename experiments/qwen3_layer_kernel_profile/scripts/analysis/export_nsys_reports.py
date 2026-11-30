#!/usr/bin/env python3
"""Export Nsys GPU/NVTX summaries for measured and decode-only windows."""
from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
from pathlib import Path


def main() -> None:
    method, out_arg = sys.argv[1:3]
    out = Path(out_arg)
    rep = out / f"{method}.nsys-rep"
    db = out / f"{method}.sqlite"
    if not rep.is_file() or not db.is_file():
        raise FileNotFoundError(f"Expected Nsys report and SQLite export in {out}")
    with sqlite3.connect(db) as conn:
        measured = conn.execute(
            "SELECT start,end FROM NVTX_EVENTS WHERE text LIKE 'measured_generate%'"
        ).fetchone()
        if measured is None:
            raise RuntimeError("measured_generate NVTX range missing")
        measured_start, measured_end = measured
        decode = []
        for start, end, text in conn.execute(
            """SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'vllm_execute_step=%'
               AND start>=? AND end<=?""", (measured_start, measured_end)
        ):
            phase = "phase=decode_or_verify" in text
            token_count = re.search(r"scheduled_tokens=(\d+)", text)
            if phase and token_count and int(token_count.group(1)) > 0:
                decode.append((start, end))
        if not decode:
            raise RuntimeError("No measured decode_or_verify scheduler windows found")
        decode_start = min(start for start, _ in decode)
        decode_end = max(end for _, end in decode)

    windows = {
        "measured": (measured_start, measured_end),
        "decode": (decode_start, decode_end),
    }
    for window_name, (start, end) in windows.items():
        for report, suffix in (
            ("nvtx_gpu_proj_sum", "projection"),
            ("nvtx_kern_sum", "kernels"),
        ):
            dest = out / f"{window_name}_nvtx_{suffix}.json"
            command = [
                "nsys", "stats", "--format", "json", "--report", report,
                "--filter-time", f"{start}/{end}", str(rep),
            ]
            with dest.open("w", encoding="utf-8") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise subprocess.CalledProcessError(result.returncode, command)
            print(f"EXPORTED {dest.name} window={start}:{end}")


if __name__ == "__main__":
    main()
