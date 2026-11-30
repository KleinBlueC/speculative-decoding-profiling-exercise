"""Shared helpers for building reproducible prompt traces."""
import hashlib
import json
import statistics


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rendered_user_prompt(content):
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"


def token_length(tokenizer, content):
    return len(tokenizer.encode(rendered_user_prompt(content), add_special_tokens=False).ids)


def summarize(values):
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
        "sd": round(statistics.stdev(values), 2),
        "q1": round(quartiles[0], 2),
        "q3": round(quartiles[2], 2),
        "min": min(values),
        "max": max(values),
    }


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
