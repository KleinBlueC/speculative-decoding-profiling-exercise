#!/usr/bin/env python3
"""Prepare long-input CNN/DailyMail and math-reasoning GSM8K traces."""
import argparse
import json
import random
from pathlib import Path

from backup_manifest import merge_trace_manifest
from trace_utils import sha256_file, summarize, token_length, write_jsonl

SEED = 1729
SAMPLE_COUNT = 30
CNN_ISL_BAND = (512, 1536)
CNN_PROMPT_PREFIX = (
    "Summarize the following news article in a concise, factual paragraph.\n\n"
    "Article:\n"
)
GSM8K_PROMPT_PREFIX = (
    "Solve this math word problem step by step. Give the final answer clearly.\n\n"
    "Problem:\n"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn-parquet", type=Path, required=True)
    parser.add_argument("--gsm8k-parquet", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "inputs" / "prompt_traces")
    args = parser.parse_args()

    try:
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise SystemExit("Install pyarrow and tokenizers to prepare these traces") from exc

    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    cnn_source = pq.read_table(args.cnn_parquet).to_pylist()
    cnn_eligible = []
    for row in cnn_source:
        prompt = CNN_PROMPT_PREFIX + row["article"].strip()
        isl = token_length(tokenizer, prompt)
        if CNN_ISL_BAND[0] <= isl <= CNN_ISL_BAND[1]:
            cnn_eligible.append((row, prompt, isl))
    if len(cnn_eligible) < SAMPLE_COUNT:
        raise ValueError(f"Only {len(cnn_eligible)} CNN/DailyMail rows fit the ISL band")
    cnn_selected = random.Random(SEED).sample(cnn_eligible, SAMPLE_COUNT)
    cnn_rows = []
    for row, prompt, isl in cnn_selected:
        cnn_rows.append({"id": f"cnndm-{row['id']}", "messages": [{"role": "user", "content": prompt}],
                         "source_id": row["id"], "source_dataset": "CNN/DailyMail 3.0.0 test",
                         "isl_tokens_qwen3": isl, "reference_summary": row["highlights"]})

    gsm_source = pq.read_table(args.gsm8k_parquet).to_pylist()
    gsm_selected = random.Random(SEED).sample(list(enumerate(gsm_source)), SAMPLE_COUNT)
    gsm_rows = []
    for source_index, row in gsm_selected:
        prompt = GSM8K_PROMPT_PREFIX + row["question"].strip()
        gsm_rows.append({"id": f"gsm8k-test-{source_index}", "messages": [{"role": "user", "content": prompt}],
                         "source_id": str(source_index), "source_index": source_index,
                         "source_dataset": "openai/gsm8k main test",
                         "isl_tokens_qwen3": token_length(tokenizer, prompt),
                         "reference_osl_tokens_qwen3": len(tokenizer.encode(row["answer"].strip(), add_special_tokens=False).ids),
                         "reference_answer": row["answer"]})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cnn_path = args.output_dir / "cnn_dailymail_30.jsonl"
    gsm_path = args.output_dir / "gsm8k_30.jsonl"
    write_jsonl(cnn_path, cnn_rows)
    write_jsonl(gsm_path, gsm_rows)
    manifest = {
        "selection_seed": SEED,
        "samples_per_dataset": SAMPLE_COUNT,
        "tokenizer": {"repo": "Qwen/Qwen3-8B-AWQ",
                      "revision": "4da05a8edb55c6046cce95858633b61da07bb79",
                      "tokenizer_json_sha256": sha256_file(args.tokenizer_json),
                      "counting": "Qwen chat template with one user message and assistant generation prefix"},
        "cnn_dailymail": {"repo": "abisee/cnn_dailymail", "revision": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
                          "file": "3.0.0/test-00000-of-00001.parquet", "source_sha256": sha256_file(args.cnn_parquet),
                          "source_rows": len(cnn_source), "eligible_rows_isl_512_1536": len(cnn_eligible),
                          "output": f"prompt_traces/{cnn_path.name}", "output_sha256": sha256_file(cnn_path),
                          "isl_tokens": summarize([r["isl_tokens_qwen3"] for r in cnn_rows]),
                          "selected_ids": [r["id"] for r in cnn_rows]},
        "gsm8k": {"repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866",
                  "config": "main", "split": "test", "file": "main/test-00000-of-00001.parquet",
                  "source_sha256": sha256_file(args.gsm8k_parquet), "source_rows": len(gsm_source),
                  "output": f"prompt_traces/{gsm_path.name}", "output_sha256": sha256_file(gsm_path),
                  "isl_tokens": summarize([r["isl_tokens_qwen3"] for r in gsm_rows]),
                  "reference_osl_tokens": summarize([r["reference_osl_tokens_qwen3"] for r in gsm_rows]),
                  "selected_source_indices": [r["source_index"] for r in gsm_rows],
                  "selected_ids": [r["id"] for r in gsm_rows]},
        "paper_qwen3_means": {
            "cnn_dailymail": {"input_tokens": 797.5, "generated_output_tokens": 727.9},
            "note": "CNN/DailyMail means from Fig. 11 of the attached paper. GSM8K lengths are measured on this fixed sample pool; no paper OSL mean is claimed."},
        "runtime_sampling": "draw B distinct prompts from each 30-row pool with the shared fixed-seed repeat policy",
    }
    merge_trace_manifest(args.output_dir.parent / "experiment_backup_manifest.json", "current_long_workloads", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
