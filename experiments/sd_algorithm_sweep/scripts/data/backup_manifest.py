"""Update the single consolidated experiment backup manifest."""
import json
from pathlib import Path


def merge_trace_manifest(path: Path, section: str, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    backup.setdefault("trace_build_manifests", {})[section] = payload
    path.write_text(json.dumps(backup, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
