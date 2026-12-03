#!/usr/bin/env python3
"""Print kernel-event schemas from one Nsight Systems SQLite export."""
import sqlite3
import sys
from pathlib import Path

db = Path(sys.argv[1])
with sqlite3.connect(db) as conn:
    tables = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    for table in tables:
        if "KERNEL" not in table.upper():
            continue
        columns = [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')]
        print(table, columns)
    if "StringIds" in tables:
        print("StringIds", [row[1] for row in conn.execute('PRAGMA table_info("StringIds")')])
    nvtx_columns = [row[1] for row in conn.execute('PRAGMA table_info("NVTX_EVENTS")')]
    print("NVTX_EVENTS", nvtx_columns)
    if "text" in nvtx_columns:
        print("target_layer_0", conn.execute(
            "SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE '%target_layer_0%' LIMIT 5"
        ).fetchall())
    kernel_table = next((t for t in tables if t == "CUPTI_ACTIVITY_KIND_KERNEL"), None)
    if kernel_table:
        print("kernel_count", conn.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone())
        print("kernel_names", conn.execute(
            "SELECT k.demangledName,s.value,k.shortName FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "LEFT JOIN StringIds s ON s.id=k.demangledName LIMIT 5"
        ).fetchall())
