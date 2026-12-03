"""Profile deterministic, trace-derived vLLM decode batches under Nsight Systems."""
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# The runner and shared profiling hooks are mounted under /workspace/runtime
# and /workspace/profiling in Docker.
sys.path.insert(0, "/workspace/profiling")

from vllm import LLM, SamplingParams
import torch
if os.environ.get("PROFILE_STAGE_HOOKS") == "1":
    import stage_hooks

def main():
    model = os.environ.get("PROFILE_MODEL", "/models")
    concurrency = int(os.environ.get("PROFILE_CONCURRENCY", "1"))
    batch_sizes = [int(x) for x in os.environ.get(
        "PROFILE_BATCHES", str(concurrency)).split(",") if x.strip()]
    max_batch = max(batch_sizes)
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
    speculative = ({"method": "ngram_gpu", "num_speculative_tokens": k,
                    "prompt_lookup_max": 4, "prompt_lookup_min": 2}
                   if method == "ngram_gpu" else
                   {"method": "suffix", "num_speculative_tokens": k}
                   if method == "suffix" else None)
    suffix_cache_max = os.environ.get("PROFILE_SUFFIX_CACHE_MAX")
    if method == "suffix" and suffix_cache_max is not None:
        speculative["suffix_decoding_max_cached_requests"] = int(suffix_cache_max)
    if method == "eagle3":
        spec_model = os.environ.get("PROFILE_SPEC_MODEL", "/models/eagle3")
        speculative = {"method": "eagle3", "model": spec_model,
                       "num_speculative_tokens": k}
    if method not in ("ar", "ngram_gpu", "suffix", "eagle3"):
        raise ValueError(f"Unsupported method: {method}")

    # For unprofiled cold-cache ablations, register the Suffix proposer with a
    # tiny Python wrapper instead of enabling the full NVTX stage hooks.
    _suffix_drafter_for_reset = {}
    if (method == "suffix" and os.environ.get("PROFILE_CLEAR_SUFFIX_CACHE") == "1"
            and os.environ.get("PROFILE_STAGE_HOOKS") != "1"):
        from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
        _original_suffix_propose = SuffixDecodingProposer.propose
        def _registered_suffix_propose(instance, *args, **kwargs):
            _suffix_drafter_for_reset["drafter"] = instance
            return _original_suffix_propose(instance, *args, **kwargs)
        SuffixDecodingProposer.propose = _registered_suffix_propose

    llm = LLM(model=model, served_model_name="qwen3-8b-awq", dtype="auto", seed=0,
              gpu_memory_utilization=float(os.environ.get("PROFILE_GPU_UTIL", "0.86")),
              kv_offloading_size=(
                  float(os.environ["PROFILE_KV_OFFLOADING_SIZE"])
                  if os.environ.get("PROFILE_KV_OFFLOADING_SIZE") else None),
              max_model_len=max_model_len, max_num_seqs=max_num_seqs,
              max_num_batched_tokens=max_num_batched_tokens,
              enable_prefix_caching=False,
              enforce_eager=os.environ.get("PROFILE_ENFORCE_EAGER", "1") == "1",
              enable_layerwise_nvtx_tracing=(
                  os.environ.get("PROFILE_LAYERWISE_NVTX", "1") == "1"),
              speculative_config=speculative)
    engine_config = getattr(llm.llm_engine, "vllm_config", None)
    cache_config = getattr(engine_config, "cache_config", None)
    scheduler_config = getattr(engine_config, "scheduler_config", None)
    spec_config = getattr(engine_config, "speculative_config", None)
    runtime_config = {
        "cache_block_size_tokens": getattr(cache_config, "block_size", None),
        "num_lookahead_tokens": getattr(engine_config, "num_lookahead_tokens", None),
        "max_num_new_slots_for_drafting": getattr(
            spec_config, "max_num_new_slots_for_drafting", None),
        "max_num_batched_tokens": getattr(
            scheduler_config, "max_num_batched_tokens", None),
        "gpu_memory_utilization": getattr(cache_config, "gpu_memory_utilization", None),
        "kv_offloading_size_gib": getattr(cache_config, "kv_offloading_size", None),
        "kv_offloading_backend": getattr(cache_config, "kv_offloading_backend", None),
        "dtype": str(getattr(engine_config, "dtype", "")),
    }
    tokenizer = llm.get_tokenizer()
    source_rows = []
    if trace_file:
        for line in Path(trace_file).read_text().splitlines():
            row = json.loads(line)
            messages = row.get("messages")
            if messages:
                template_args = {"tokenize": False, "add_generation_prompt": True}
                if os.environ.get("PROFILE_ENABLE_THINKING") == "1":
                    template_args["enable_thinking"] = True
                prompt = tokenizer.apply_chat_template(messages, **template_args)
            else:
                prompt = row.get("prompt") or row.get("text")
            if not prompt:
                continue
            token_count = len(tokenizer.encode(prompt, add_special_tokens=False))
            fits_context = (token_count + max_tokens <= max_model_len) if ignore_eos else token_count < max_model_len
            if fits_context:
                source_rows.append({"id": row.get("id") or row.get("source_id"), "prompt": prompt,
                                    "prompt_tokens": token_count})
            if len(source_rows) >= max_trace_samples:
                break
        if len(source_rows) < max_batch:
            raise RuntimeError(f"Only {len(source_rows)} prompts fit; need {max_batch} "
                               f"at max_model_len={max_model_len}, max_tokens={max_tokens}")
        if not source_rows:
            raise RuntimeError(f"No prompts fit at max_model_len={max_model_len}, max_tokens={max_tokens}")
    else:
        prompt = ("Write a short Python function that computes Fibonacci numbers. "
                  "Explain its time complexity. " * 4)
        source_rows = [{"id": i, "prompt": prompt,
                        "prompt_tokens": len(tokenizer.encode(prompt))}
                       for i in range(max_batch)]
    logprob_topk = int(os.environ.get("PROFILE_LOGPROBS", "0"))
    params = SamplingParams(max_tokens=max_tokens, temperature=0, ignore_eos=ignore_eos,
                            logprobs=logprob_topk if logprob_topk > 0 else None)
    warmup_tokens = int(os.environ.get("PROFILE_WARMUP_TOKENS", "8"))
    measured_repeats = int(os.environ.get("PROFILE_MEASURED_REPEATS", "1"))
    if measured_repeats < 1:
        raise ValueError("PROFILE_MEASURED_REPEATS must be >= 1")
    warmup_params = SamplingParams(max_tokens=warmup_tokens, temperature=0,
                                   ignore_eos=ignore_eos)
    output.mkdir(parents=True, exist_ok=True)
    trace_hash = hashlib.sha256(Path(trace_file).read_bytes()).hexdigest() if trace_file else None
    for concurrency in batch_sizes:
        if concurrency > len(source_rows):
            raise RuntimeError(f"Requested concurrency {concurrency} exceeds {len(source_rows)} prompts")
        warmup_selected = source_rows[:concurrency]
        warmup_prompts = [row["prompt"] for row in warmup_selected]
        llm.generate(warmup_prompts, warmup_params)
        torch.cuda.synchronize()
        for measurement_repeat in range(1, measured_repeats + 1):
            # Use a stable per-dataset/B/repeat seed. AR and SD runs therefore
            # receive the same prompt set, while repeats draw independent batches.
            base_seed = int(os.environ.get("PROFILE_RANDOM_SEED", "1729"))
            dataset_key = Path(trace_file).stem.encode("utf-8") if trace_file else b"synthetic"
            dataset_salt = sum((i + 1) * byte for i, byte in enumerate(dataset_key))
            sample_seed = base_seed + dataset_salt + concurrency * 1000 + measurement_repeat * 100000
            selected = random.Random(sample_seed).sample(source_rows, concurrency)
            prompts = [row["prompt"] for row in selected]
            suffix_cache_cleared = None
            if method == "suffix" and os.environ.get("PROFILE_CLEAR_SUFFIX_CACHE") == "1":
                if "stage_hooks" in globals():
                    suffix_cache_cleared = stage_hooks.clear_suffix_global_cache()
                else:
                    drafter = _suffix_drafter_for_reset.get("drafter")
                    cache = getattr(drafter, "suffix_cache", None)
                    if cache is None:
                        raise RuntimeError("Suffix proposer not observed; cannot clear response cache")
                    cached = list(cache.cached_requests)
                    for req_id in cached:
                        cache.evict_cached_response(req_id)
                    suffix_cache_cleared = len(cached)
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
            suffix = f"_r{measurement_repeat}" if measured_repeats > 1 else ""
            result_path = output / f"{method}_k{k}_offline_b{concurrency}{suffix}.json"
            result_path.write_text(json.dumps(
                {"method": method, "k": k, "concurrency": concurrency,
                 "measurement_repeat": measurement_repeat,
                 "warmup_tokens": warmup_tokens,
                 "speculative_config": speculative,
                 "runtime_config": runtime_config,
                 "max_num_seqs": max_num_seqs, "max_model_len": max_model_len,
                 "max_num_batched_tokens": max_num_batched_tokens,
                 "prompt_reuse_policy": "random_without_replacement",
                 "runtime_sampling_base_seed": base_seed,
                 "sample_seed": sample_seed,
                 "eligible_prompt_count": len(source_rows),
                 "prompt_pool_size": max_trace_samples,
                  "selected_source_ids": [row.get("id") for row in selected],
                  "unique_source_ids": sorted({row.get("id") for row in selected}),
                 "suffix_cache_cleared_before_measurement": suffix_cache_cleared,
                 "max_tokens": max_tokens, "trace_file": trace_file,
                 "ignore_eos": ignore_eos,
                 "trace_sha256": trace_hash,
                 "elapsed_s": elapsed, "results": records}, indent=2))
            if os.environ.get("PROFILE_LOG_SPEC_METRICS") == "1" and "stage_hooks" in globals():
                stage_hooks.write_spec_metrics(
                    output / f"{method}_k{k}_spec_metrics_b{concurrency}{suffix}.json")
            if os.environ.get("PROFILE_STEP_TIMING") == "1" and "stage_hooks" in globals():
                stage_hooks.write_step_timings(
                    output / f"{method}_k{k}_step_timings_b{concurrency}{suffix}.json")
            print(json.dumps({"method": method, "concurrency": concurrency,
                              "measurement_repeat": measurement_repeat,
                              "elapsed_s": elapsed, "requests": len(records),
                              "tokens": sum(x["completion_tokens"] for x in records)}),
                  flush=True)


if __name__ == "__main__":
    main()
