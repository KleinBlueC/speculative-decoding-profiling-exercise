"""Run one configured vLLM experiment cell and save its measured outputs."""
# 1. Import Python utilities and make the shared profiling hooks importable in Docker.
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

core_root = Path(os.environ.get("PROFILE_CORE_ROOT", Path(__file__).resolve().parents[1]))
profile_level = os.environ.get("PROFILE_LEVEL", "L0")
mode_registry = json.loads((core_root / "config/profile_modes.json").read_text(encoding="utf-8"))
run_mode = os.environ.get(
    "PROFILE_RUN_MODE", mode_registry["mode_by_level"].get(profile_level, "benchmark"))
mode_config = mode_registry["modes"].get(run_mode)
if mode_config is None:
    raise ValueError(f"Unsupported PROFILE_RUN_MODE={run_mode!r}")
allowed_modes = mode_registry["allowed_modes_by_level"].get(profile_level)
if allowed_modes is not None and run_mode not in allowed_modes:
    raise ValueError(
        f"PROFILE_LEVEL={profile_level!r} cannot use PROFILE_RUN_MODE={run_mode!r}; "
        f"allowed modes: {', '.join(allowed_modes)}"
    )
for name, value in mode_config["env_defaults"].items():
    os.environ.setdefault(name, value)
capture_tool = os.environ.get("PROFILE_CAPTURE_TOOL", mode_config["capture_tool"])
if capture_tool != mode_config["capture_tool"]:
    raise ValueError(
        f"PROFILE_RUN_MODE={run_mode!r} expects capture tool "
        f"{mode_config['capture_tool']!r}, got PROFILE_CAPTURE_TOOL={capture_tool!r}"
    )
os.environ["PROFILE_RUN_MODE"] = run_mode
os.environ["PROFILE_CAPTURE_TOOL"] = capture_tool
profile_map = {
    "level": profile_level,
    "run_mode": run_mode,
    "collector": capture_tool,
    "purpose": mode_config["purpose"],
    "python_hooks": mode_config["python_hooks"],
    "nvtx_sources": mode_config["nvtx_sources"],
    "effective_switches": {
        name: os.environ.get(name, "0") == "1"
        for name in (
            "PROFILE_STAGE_HOOKS",
            "PROFILE_LOG_SPEC_METRICS",
            "PROFILE_STEP_TIMING",
            "PROFILE_NVTX",
            "PROFILE_LAYERWISE_NVTX",
            "PROFILE_TIMING_MARKERS",
        )
    },
}
print("PROFILE_MAP=" + json.dumps(profile_map, sort_keys=True), flush=True)
sys.path.insert(0, str(core_root / "hooks"))

from vllm import LLM, SamplingParams
import torch

if os.environ.get("PROFILE_STAGE_HOOKS") == "1":
    import stage_hooks


def main():
    # 2. Read this cell's settings from the environment exported by run_matrix.sh.
    model = os.environ.get("PROFILE_MODEL", "/models")
    raw_concurrency = os.environ.get("PROFILE_CONCURRENCY", "1")
    if "PROFILE_BATCHES" in os.environ:
        raise ValueError("PROFILE_BATCHES is unsupported; run_cell.py accepts one PROFILE_CONCURRENCY")
    try:
        concurrency = int(raw_concurrency)
    except ValueError as exc:
        raise ValueError(
            f"PROFILE_CONCURRENCY must be one integer, got {raw_concurrency!r}"
        ) from exc
    if concurrency < 1:
        raise ValueError(f"PROFILE_CONCURRENCY must be positive, got {concurrency}")
    max_trace_samples = int(os.environ.get("PROFILE_MAX_TRACE_SAMPLES", "30"))
    max_model_len = int(os.environ.get("PROFILE_MAX_LEN", "768"))
    method = os.environ.get("PROFILE_METHOD", "ngram_gpu")
    k = int(os.environ.get("PROFILE_K", "2"))
    max_tokens = int(os.environ.get("PROFILE_MAX_TOKENS", "48"))
    max_num_seqs = int(os.environ.get("PROFILE_MAX_NUM_SEQS", "8"))
    max_num_batched_tokens = int(os.environ.get("PROFILE_MAX_BATCHED_TOKENS", "512"))
    ignore_eos = os.environ.get("PROFILE_IGNORE_EOS", "1") == "1"
    output = Path(os.environ.get("PROFILE_OUT", "/workspace/reports/nsys"))
    trace_file = os.environ.get("PROFILE_TRACE", "")

    # 3. Build the vLLM configuration for exactly one selected decoding method.
    if method == "ar":
        speculative = None
    elif method == "eagle3":
        spec_model = os.environ.get("PROFILE_SPEC_MODEL", "/models/eagle3")
        speculative = {"method": "eagle3", "model": spec_model,
                       "num_speculative_tokens": k}
    elif method == "ngram_gpu":
        speculative = {"method": "ngram_gpu", "num_speculative_tokens": k,
                       "prompt_lookup_max": 4, "prompt_lookup_min": 2}
    else:
        raise ValueError(f"Unsupported method: {method}")


    # 4. Initialize vLLM, then capture the effective runtime configuration for provenance.
    compilation_config = None
    capture_sizes_text = os.environ.get("PROFILE_CUDAGRAPH_CAPTURE_SIZES", "").strip()
    cudagraph_mode_override = os.environ.get("PROFILE_CUDAGRAPH_MODE", "").strip()
    compile_mode_override = os.environ.get("PROFILE_COMPILE_MODE", "").strip()
    compile_backend_override = os.environ.get("PROFILE_COMPILE_BACKEND", "").strip()
    if capture_sizes_text or cudagraph_mode_override or compile_mode_override or compile_backend_override:
        compilation_config = {}
        if compile_mode_override:
            compilation_config["mode"] = compile_mode_override.upper()
        if compile_backend_override:
            compilation_config["backend"] = compile_backend_override
        if cudagraph_mode_override:
            compilation_config["cudagraph_mode"] = cudagraph_mode_override.upper()
        if capture_sizes_text:
            capture_sizes = [int(value) for value in capture_sizes_text.split(",") if value.strip()]
            if not capture_sizes or any(value < 1 for value in capture_sizes):
                raise ValueError("PROFILE_CUDAGRAPH_CAPTURE_SIZES must be comma-separated positive integers")
            compilation_config["cudagraph_capture_sizes"] = capture_sizes
            compilation_config["max_cudagraph_capture_size"] = max(capture_sizes)
    attention_backend_name = os.environ.get("PROFILE_ATTENTION_BACKEND", "").strip().upper()
    attention_config = None
    if attention_backend_name:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        try:
            attention_config = {"backend": AttentionBackendEnum[attention_backend_name]}
        except KeyError as exc:
            valid = ", ".join(item.name for item in AttentionBackendEnum)
            raise ValueError(f"Unknown PROFILE_ATTENTION_BACKEND={attention_backend_name}; choose from: {valid}") from exc

    llm = LLM(model=model, served_model_name="qwen3-8b-awq", dtype="auto", seed=0,
              gpu_memory_utilization=float(os.environ.get("PROFILE_GPU_UTIL", "0.86")),
              cpu_offload_gb=float(os.environ.get("PROFILE_CPU_OFFLOAD_GB", "0")),
              kv_offloading_size=(
                  float(os.environ["PROFILE_KV_OFFLOADING_SIZE"])
                  if os.environ.get("PROFILE_KV_OFFLOADING_SIZE") else None),
              max_model_len=max_model_len, max_num_seqs=max_num_seqs,
              max_num_batched_tokens=max_num_batched_tokens,
              enable_prefix_caching=False,
              enforce_eager=os.environ.get("PROFILE_ENFORCE_EAGER", "1") == "1",
              enable_layerwise_nvtx_tracing=(
                  os.environ.get("PROFILE_LAYERWISE_NVTX", "1") == "1"),
              compilation_config=compilation_config, attention_config=attention_config,
              speculative_config=speculative)
    engine_config = getattr(llm.llm_engine, "vllm_config", None)
    cache_config = getattr(engine_config, "cache_config", None)
    scheduler_config = getattr(engine_config, "scheduler_config", None)
    spec_config = getattr(engine_config, "speculative_config", None)
    compilation_config = getattr(engine_config, "compilation_config", None)
    cudagraph_mode = getattr(compilation_config, "cudagraph_mode", None)
    cudagraph_mode_name = getattr(cudagraph_mode, "name", str(cudagraph_mode)).upper()
    if os.environ.get("PROFILE_EXPECT_CUDAGRAPH") == "1" and cudagraph_mode_name.endswith("NONE"):
        raise RuntimeError("CUDA Graphs were required but vLLM resolved cudagraph_mode=NONE")
    runtime_config = {
        "cache_block_size_tokens": getattr(cache_config, "block_size", None),
        "num_lookahead_tokens": getattr(engine_config, "num_lookahead_tokens", None),
        "max_num_new_slots_for_drafting": getattr(
            spec_config, "max_num_new_slots_for_drafting", None),
        "max_num_batched_tokens": getattr(
            scheduler_config, "max_num_batched_tokens", None),
        "enable_chunked_prefill": getattr(
            scheduler_config, "enable_chunked_prefill", None),
        "gpu_memory_utilization": getattr(cache_config, "gpu_memory_utilization", None),
        "cpu_offload_gib": float(os.environ.get("PROFILE_CPU_OFFLOAD_GB", "0")),
        "kv_offloading_size_gib": getattr(cache_config, "kv_offloading_size", None),
        "kv_offloading_backend": getattr(cache_config, "kv_offloading_backend", None),
        "dtype": str(getattr(engine_config, "dtype", "")),
        "compilation_mode": str(getattr(compilation_config, "mode", None)),
        "cudagraph_mode": cudagraph_mode_name,
        "cudagraph_capture_sizes": getattr(compilation_config, "cudagraph_capture_sizes", None),
        "cudagraph_mode_override": cudagraph_mode_override or None,
        "compile_mode_override": compile_mode_override or None,
        "compile_backend_override": compile_backend_override or None,
        "enforce_eager": os.environ.get("PROFILE_ENFORCE_EAGER", "1") == "1",
        "enable_layerwise_nvtx_tracing": (
            os.environ.get("PROFILE_LAYERWISE_NVTX", "0") == "1"),
    }

    # 5. Load trace rows, render chat prompts, tokenize them, and discard context-ineligible rows.
    tokenizer = llm.get_tokenizer()
    prompt_compact_tokens = int(os.environ.get("PROFILE_PROMPT_COMPACT_TOKENS", "0"))
    source_rows = []
    if trace_file:
        for line in Path(trace_file).read_text().splitlines():
            row = json.loads(line)
            messages = row.get("messages")
            if messages:
                if prompt_compact_tokens > 0:
                    # L6 may opt into a compact last-user-turn prompt to fit hardware-counter profiling memory.
                    last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
                    if last_user and isinstance(last_user.get("content"), str):
                        content_ids = tokenizer.encode(last_user["content"], add_special_tokens=False)
                        compact_content = tokenizer.decode(content_ids[:prompt_compact_tokens])
                        messages = [{"role": "user", "content": compact_content}]
                template_args = {"tokenize": False, "add_generation_prompt": True}
                if os.environ.get("PROFILE_ENABLE_THINKING") == "1":
                    template_args["enable_thinking"] = True
                prompt = tokenizer.apply_chat_template(messages, **template_args)
            else:
                prompt = row.get("prompt") or row.get("text")
                if prompt and prompt_compact_tokens > 0:
                    content_ids = tokenizer.encode(prompt, add_special_tokens=False)
                    prompt = tokenizer.decode(content_ids[:prompt_compact_tokens])
            if not prompt:
                continue
            token_count = len(tokenizer.encode(prompt, add_special_tokens=False))
            fits_context = (token_count + max_tokens <= max_model_len) if ignore_eos else token_count < max_model_len
            if fits_context:
                source_rows.append({"id": row.get("id") or row.get("source_id"), "prompt": prompt,
                                    "prompt_tokens": token_count})
            if len(source_rows) >= max_trace_samples:
                break
        if len(source_rows) < concurrency:
            raise RuntimeError(f"Only {len(source_rows)} prompts fit; need {concurrency} "
                               f"at max_model_len={max_model_len}, max_tokens={max_tokens}")
        if not source_rows:
            raise RuntimeError(f"No prompts fit at max_model_len={max_model_len}, max_tokens={max_tokens}")
    else:
        prompt = ("Write a short Python function that computes Fibonacci numbers. "
                  "Explain its time complexity. " * 4)
        source_rows = [{"id": i, "prompt": prompt,
                        "prompt_tokens": len(tokenizer.encode(prompt))}
                       for i in range(concurrency)]

    # 6. Build deterministic sampling parameters and prepare the output/provenance metadata.
    logprob_topk = int(os.environ.get("PROFILE_LOGPROBS", "0"))
    params = SamplingParams(max_tokens=max_tokens, temperature=0, ignore_eos=ignore_eos,
                            logprobs=logprob_topk if logprob_topk > 0 else None)
    warmup_tokens = int(os.environ.get("PROFILE_WARMUP_TOKENS", "48"))
    measured_repeats = int(os.environ.get("PROFILE_MEASURED_REPEATS", "1"))
    warmup_repeats = int(os.environ.get("PROFILE_WARMUP_REPEATS", "3"))
    if measured_repeats < 1:
        raise ValueError("PROFILE_MEASURED_REPEATS must be >= 1")
    if warmup_repeats < 1:
        raise ValueError("PROFILE_WARMUP_REPEATS must be >= 1")
    warmup_params = SamplingParams(max_tokens=warmup_tokens, temperature=0,
                                   ignore_eos=ignore_eos)
    output.mkdir(parents=True, exist_ok=True)
    trace_hash = hashlib.sha256(Path(trace_file).read_bytes()).hexdigest() if trace_file else None

    # 7. Warm up on the exact first measured batch and repeat it to settle the GPU path.
    if concurrency > len(source_rows):
        raise RuntimeError(f"Requested concurrency {concurrency} exceeds {len(source_rows)} prompts")
    base_seed = int(os.environ.get("PROFILE_RANDOM_SEED", "1729"))
    dataset_key = Path(trace_file).stem.encode("utf-8") if trace_file else b"synthetic"
    dataset_salt = sum((i + 1) * byte for i, byte in enumerate(dataset_key))
    fixed_ids = os.environ.get("PROFILE_PROMPT_IDS", "").strip()
    if fixed_ids:
        requested_ids = [item.strip() for item in fixed_ids.split(",") if item.strip()]
        if len(requested_ids) != concurrency or len(set(requested_ids)) != concurrency:
            raise ValueError("PROFILE_PROMPT_IDS must contain exactly PROFILE_CONCURRENCY unique IDs")
        rows_by_id = {str(row["id"]): row for row in source_rows}
        missing_ids = [source_id for source_id in requested_ids if source_id not in rows_by_id]
        if missing_ids:
            raise ValueError(f"PROFILE_PROMPT_IDS are absent from the eligible trace pool: {missing_ids}")
        warmup_selected = [rows_by_id[source_id] for source_id in requested_ids]
    else:
        first_sample_seed = base_seed + dataset_salt + concurrency * 1000 + 100000
        warmup_selected = random.Random(first_sample_seed).sample(source_rows, concurrency)
    warmup_prompts = [row["prompt"] for row in warmup_selected]
    for _ in range(warmup_repeats):
        llm.generate(warmup_prompts, warmup_params)
        torch.cuda.synchronize()

    for measurement_repeat in range(1, measured_repeats + 1):
        # Use a stable per-dataset/B/repeat seed. AR and SD runs therefore
        # receive the same prompt set, while repeats draw independent batches.
        sample_seed = base_seed + dataset_salt + concurrency * 1000 + measurement_repeat * 100000
        fixed_ids = os.environ.get("PROFILE_PROMPT_IDS", "").strip()
        if fixed_ids:
            requested_ids = [item.strip() for item in fixed_ids.split(",") if item.strip()]
            if len(requested_ids) != concurrency or len(set(requested_ids)) != concurrency:
                raise ValueError(
                    "PROFILE_PROMPT_IDS must contain exactly PROFILE_CONCURRENCY unique IDs"
                )
            rows_by_id = {str(row["id"]): row for row in source_rows}
            missing_ids = [source_id for source_id in requested_ids if source_id not in rows_by_id]
            if missing_ids:
                raise ValueError(f"PROFILE_PROMPT_IDS are absent from the eligible trace pool: {missing_ids}")
            selected = [rows_by_id[source_id] for source_id in requested_ids]
            prompt_reuse_policy = "fixed_source_ids"
        else:
            selected = random.Random(sample_seed).sample(source_rows, concurrency)
            prompt_reuse_policy = "random_without_replacement"
        prompts = [row["prompt"] for row in selected]

        # 8. Reset enabled profiling state, mark the measured range, and time generation.
        if os.environ.get("PROFILE_LOG_SPEC_METRICS") == "1" and "stage_hooks" in globals():
            stage_hooks.reset_spec_metrics()
        if os.environ.get("PROFILE_STEP_TIMING") == "1" and "stage_hooks" in globals():
            stage_hooks.reset_step_timings()
        nvtx_enabled = os.environ.get("PROFILE_NVTX", "1") == "1"
        if nvtx_enabled:
            nvtx_name = f"measured_generate_{method}_k{k}_b{concurrency}_r{measurement_repeat}"
            torch.cuda.nvtx.range_push(nvtx_name)
        if os.environ.get("PROFILE_TIMING_MARKERS") == "1":
            print(f"MEASURED_GENERATION_START_UTC={datetime.now(timezone.utc).isoformat()}", flush=True)
        # Use a monotonic clock for elapsed latency; wall-clock adjustments can
        # otherwise corrupt short paired measurements.
        t0 = time.perf_counter()
        results = llm.generate(prompts, params)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if os.environ.get("PROFILE_STEP_TIMING") == "1" and "stage_hooks" in globals():
            stage_hooks.flush_step_timing()
        if os.environ.get("PROFILE_TIMING_MARKERS") == "1":
            print(f"MEASURED_GENERATION_END_UTC={datetime.now(timezone.utc).isoformat()}", flush=True)
        if nvtx_enabled:
            torch.cuda.nvtx.range_pop()

        # 9. Convert vLLM outputs into per-request records, including token IDs and prompt identity.
        records = []
        for i, item in enumerate(results):
            result = item.outputs[0]
            record = {"request": i + 1, "request_id": item.request_id,
                      "completion_tokens": len(result.token_ids),
                      "source_id": selected[i]["id"],
                      "prompt_tokens": len(item.prompt_token_ids or []),
                      "prompt_sha256": hashlib.sha256(prompts[i].encode()).hexdigest(),
                      "token_ids": result.token_ids, "text": result.text}
            if logprob_topk > 0 and result.logprobs is not None:
                record["logprobs_topk"] = [
                    [{"token_id": int(token_id), "logprob": float(value.logprob)}
                     for token_id, value in sorted(step.items(),
                                                   key=lambda pair: pair[1].logprob,
                                                   reverse=True)]
                    for step in result.logprobs]
            records.append(record)

        # 10. Write the raw repeat result and any enabled profiling sidecars.
        repeat_tag = f"_r{measurement_repeat}" if measured_repeats > 1 else ""
        result_path = output / f"{method}_k{k}_offline_b{concurrency}{repeat_tag}.json"
        result_path.write_text(json.dumps(
            {"method": method, "k": k, "concurrency": concurrency,
             "measurement_repeat": measurement_repeat,
             "experiment_id": os.environ.get("PROFILE_EXPERIMENT_ID", ""),
             "profile_level": profile_level,
             "profile_run_mode": run_mode,
             "capture_tool": capture_tool,
             "profile_map": profile_map,
             "warmup_tokens": warmup_tokens,
             "warmup_repeats": warmup_repeats,
             "speculative_config": speculative,
             "runtime_config": runtime_config,
             "max_num_seqs": max_num_seqs, "max_model_len": max_model_len,
             "max_num_batched_tokens": max_num_batched_tokens,
             "prompt_reuse_policy": prompt_reuse_policy,
             "prompt_compaction": {"enabled": prompt_compact_tokens > 0, "max_content_tokens": prompt_compact_tokens},
             "requested_prompt_ids": fixed_ids.split(",") if fixed_ids else None,
             "runtime_sampling_base_seed": base_seed,
             "sample_seed": sample_seed,
             "eligible_prompt_count": len(source_rows),
             "prompt_pool_size": max_trace_samples,
              "selected_source_ids": [row.get("id") for row in selected],
              "unique_source_ids": sorted({row.get("id") for row in selected}),
             "max_tokens": max_tokens, "trace_file": trace_file,
             "ignore_eos": ignore_eos,
             "trace_sha256": trace_hash,
             "elapsed_s": elapsed, "results": records}, indent=2))
        if os.environ.get("PROFILE_LOG_SPEC_METRICS") == "1" and "stage_hooks" in globals():
            stage_hooks.write_spec_metrics(
                output / f"{method}_k{k}_spec_metrics_b{concurrency}{repeat_tag}.json")
        if os.environ.get("PROFILE_STEP_TIMING") == "1" and "stage_hooks" in globals():
            stage_hooks.write_step_timings(
                output / f"{method}_k{k}_step_timings_b{concurrency}{repeat_tag}.json")
        print(json.dumps({"method": method, "concurrency": concurrency,
                          "measurement_repeat": measurement_repeat,
                          "elapsed_s": elapsed, "requests": len(records),
                          "tokens": sum(x["completion_tokens"] for x in records)}),
              flush=True)


# 11. Invoke main only when this file is run as the experiment process entry point.
if __name__ == "__main__":
    main()
