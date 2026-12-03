#!/usr/bin/env python3
"""Create reproducible 30-prompt traces from the pinned upstream datasets.

ShareGPT contributes the standalone first user message from a multi-turn
conversation. Prompts are capped at 600 characters to fit the configured
context window. The full upstream files are not copied into the repository.
"""
import argparse
import json
import random
from pathlib import Path

from trace_utils import sha256_file, write_jsonl

SEED = 1729
SAMPLE_COUNT = 30
MAX_PROMPT_CHARS = 600


def iter_json_array(path):
    """Stream objects from a top-level JSON array without loading 673 MB at once."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as f:
        buf = ""
        pos = 0
        eof = False

        def fill():
            nonlocal buf, pos, eof
            if pos:
                buf = buf[pos:]
                pos = 0
            chunk = f.read(1024 * 1024)
            if chunk:
                buf += chunk
            else:
                eof = True

        fill()
        while pos < len(buf) and buf[pos].isspace():
            pos += 1
        if pos >= len(buf) or buf[pos] != "[":
            raise ValueError(f"Expected a JSON array in {path}")
        pos += 1
        while True:
            while True:
                while pos < len(buf) and (buf[pos].isspace() or buf[pos] == ","):
                    pos += 1
                if pos < len(buf) or eof:
                    break
                fill()
            if pos >= len(buf):
                return
            if buf[pos] == "]":
                return
            try:
                row, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                fill()
                continue
            yield row
            pos = end


def reservoir(rows, count, seed):
    rng = random.Random(seed)
    chosen = []
    seen = 0
    for row in rows:
        seen += 1
        if len(chosen) < count:
            chosen.append(row)
        else:
            j = rng.randrange(seen)
            if j < count:
                chosen[j] = row
    if len(chosen) != count:
        raise ValueError(f"Expected at least {count} eligible rows, found {seen}")
    return chosen


def instruction_prompt(row):
    instruction = str(row.get("instruction", "")).strip()
    extra = str(row.get("input", "")).strip()
    prompt = f"{instruction}\n\n{extra}" if extra else instruction
    return prompt.strip()


def first_user_message(row):
    turns = row.get("conversations") or row.get("messages") or []
    if not isinstance(turns, list):
        return None
    normalized = []
    for turn in turns:
        role = str(turn.get("from", turn.get("role", ""))).strip().lower()
        content = turn.get("value", turn.get("content", ""))
        if isinstance(content, str) and content.strip():
            normalized.append((role, content.strip()))
    if len(normalized) < 3:
        return None
    # Require user -> assistant -> user so this is a genuine multi-turn chat.
    if normalized[0][0] not in {"human", "user"}:
        return None
    if normalized[1][0] not in {"gpt", "assistant"}:
        return None
    if normalized[2][0] not in {"human", "user"}:
        return None
    return normalized[0][1]


def is_standalone_prompt(prompt):
    """Drop greetings and obvious follow-up fragments from source snapshots."""
    text = prompt.strip()
    lowered = text.casefold()
    if len(text) < 30 or len(text) > MAX_PROMPT_CHARS:
        return False
    continuation_starts = (
        "more", "add more", "the above", "all above", "as i mentioned",
        "i think you misunderstood", "continue", "and now",
        "ohh", "that output", "i want to ask more", "can you include",
        "also,", "also ",
    )
    return not lowered.startswith(continuation_starts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instructcoder", type=Path, required=True,
                        help="Upstream InstructCoder valid.json")
    parser.add_argument("--sharegpt", type=Path, required=True,
                        help="Upstream ShareGPT_V3_unfiltered_cleaned_split.json")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "inputs" / "prompt_traces")
    args = parser.parse_args()

    upstream_ic = json.loads(args.instructcoder.read_text(encoding="utf-8"))
    ic_pool = []
    for index, row in enumerate(upstream_ic):
        prompt = instruction_prompt(row)
        if prompt and len(prompt) <= MAX_PROMPT_CHARS:
            ic_pool.append((index, prompt))
    ic_selected = random.Random(SEED).sample(ic_pool, SAMPLE_COUNT)
    ic_rows = [{"id": f"instructcoder-valid-{i}", "messages": [{"role": "user", "content": prompt}],
                "source_index": i, "source_dataset": "likaixin/InstructCoder valid.json"}
               for i, prompt in ic_selected]

    sg_selected = reservoir(
        ((index, prompt) for index, row in enumerate(iter_json_array(args.sharegpt))
         if (prompt := first_user_message(row)) and is_standalone_prompt(prompt)),
        SAMPLE_COUNT, SEED)
    sg_rows = [{"id": f"sharegpt-v3-{i}", "messages": [{"role": "user", "content": prompt}],
                "source_index": i, "source_dataset": "ShareGPT_V3_unfiltered_cleaned_split.json",
                "source_turns": "first_user_message_of_multiturn_conversation"}
               for i, prompt in sg_selected]

    ic_path = args.output_dir / "instructcoder_30.jsonl"
    sg_path = args.output_dir / "sharegpt_30.jsonl"
    write_jsonl(ic_path, ic_rows)
    write_jsonl(sg_path, sg_rows)
    manifest = {
        "selection_seed": SEED,
        "samples_per_dataset": SAMPLE_COUNT,
        "instructcoder": {"source_file_sha256": sha256_file(args.instructcoder),
                          "source_rows": len(upstream_ic), "output": f"prompt_traces/{ic_path.name}",
                          "output_sha256": sha256_file(ic_path), "selected_source_indices": [r["source_index"] for r in ic_rows]},
        "sharegpt": {"source_file_sha256": sha256_file(args.sharegpt), "output": f"prompt_traces/{sg_path.name}",
                     "output_sha256": sha256_file(sg_path), "selected_source_indices": [r["source_index"] for r in sg_rows],
                     "selection": "standalone first user message; source conversation has user-assistant-user opening turns; greetings, obvious follow-up fragments, and prompts over 600 characters excluded"},
    }
    plan_path = args.output_dir.parent / "unified_matrix_plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        previous_hashes = {name: plan["datasets"][name].get("sha256") for name in ("instructcoder", "sharegpt")}
        for name, rows, path in (("instructcoder", ic_rows, ic_path), ("sharegpt", sg_rows, sg_path)):
            dataset = plan["datasets"][name]
            dataset.update({"file": f"prompt_traces/{path.name}", "samples": len(rows),
                            "sha256": sha256_file(path), "ids": [row["id"] for row in rows]})
        if any(previous_hashes[name] != plan["datasets"][name]["sha256"] for name in previous_hashes):
            plan["status"] = "inputs_changed_results_stale"
            plan.setdefault("validation", {})["note"] = "Prompt traces changed; rerun the matrix before using completed-result claims."
        plan["prompt_selection"]["pool_creation_seed"] = SEED
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
