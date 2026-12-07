"""Opt-in NVTX instrumentation for the vLLM 0.32 V2 GPU runner.

Ranges are CPU launch scopes. Nsight kernel attribution must use CUDA runtime
correlation and is reported separately; nested range projections are not additive.
"""

# Imports and instrumentation switches
# Read feature flags once when this module is imported by the runner process.
import functools
import json
import os
from pathlib import Path
import time
import torch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator
from vllm.v1.worker.gpu_model_runner import GPUModelRunner as WorkerGPUModelRunner

_LOG_SPEC_METRICS = os.environ.get("PROFILE_LOG_SPEC_METRICS", "0") == "1"
_LOG_STEP_TIMINGS = os.environ.get("PROFILE_STEP_TIMING", "0") == "1"
_LOG_LAYERWISE_NVTX = os.environ.get("PROFILE_LAYERWISE_NVTX", "1") == "1"
_SPEC_METRIC_EVENTS = []
_STEP_TIMING_EVENTS = []
_PHASE_TIMING_EVENTS = []
_ACTIVE_STEP_EVENT = None
_SUFFIX_DRAFTERS = {}


# Public collection lifecycle
# The runner calls reset before measurement and write after generation completes.
def reset_spec_metrics():
    _SPEC_METRIC_EVENTS.clear()


def write_spec_metrics(path):
    Path(path).write_text(json.dumps(_SPEC_METRIC_EVENTS, indent=2), encoding="utf-8")


def reset_step_timings():
    _STEP_TIMING_EVENTS.clear()
    _PHASE_TIMING_EVENTS.clear()
    global _ACTIVE_STEP_EVENT
    _ACTIVE_STEP_EVENT = None


def flush_step_timing():
    """Close the final scheduler iteration after llm.generate has drained work."""
    global _ACTIVE_STEP_EVENT
    if not _LOG_STEP_TIMINGS or _ACTIVE_STEP_EVENT is None:
        return
    _sync_cuda()
    ended = time.perf_counter()
    event = _ACTIVE_STEP_EVENT
    event["step_ms"] = (ended - event["step_started"])*1000.0
    accounted = _accounted_phase_ms(event)
    event["system_overhead_ms"] = event["step_ms"] - accounted
    event.pop("step_started", None)
    _STEP_TIMING_EVENTS.append(event)
    _ACTIVE_STEP_EVENT = None


def write_step_timings(path):
    Path(path).write_text(json.dumps({
        "steps": _STEP_TIMING_EVENTS,
        "phase_events": _PHASE_TIMING_EVENTS,
    }, indent=2), encoding="utf-8")


# CUDA synchronization and step/phase accounting
# Synchronization makes host timers include completed GPU work, not just launches.
def _sync_cuda():
    if (torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()):
        torch.cuda.synchronize()


def _accounted_phase_ms(event):
    # Draft logits projection is nested inside the full proposal timer.
    # Keep it as a diagnostic child metric, but do not count it twice.
    phases = event.get("phase_ms", {})
    return sum(sum(phases.get(name, [])) for name in
               ("target_verification", "drafting", "sampling", "rejection_sampling"))


def _record_phase_time(name, start_time, end_time):
    if not _LOG_STEP_TIMINGS:
        return
    elapsed_ms = (end_time - start_time) * 1000.0
    _PHASE_TIMING_EVENTS.append({
        "phase": name,
        "duration_ms": elapsed_ms,
        "step": _ACTIVE_STEP_EVENT.get("step") if _ACTIVE_STEP_EVENT else None,
    })
    if _ACTIVE_STEP_EVENT is not None:
        _ACTIVE_STEP_EVENT.setdefault("phase_ms", {}).setdefault(name, []).append(elapsed_ms)


def _wrap_instance_stage(obj, method_name, range_name, phase_name):
    """Wrap an instance method with synchronized host-wall timing and NVTX."""
    original = getattr(obj, method_name, None)
    if not callable(original):
        return lambda: None

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        if _LOG_STEP_TIMINGS and _ACTIVE_STEP_EVENT is not None:
            _ACTIVE_STEP_EVENT.setdefault("hook_calls", {}).setdefault(range_name, 0)
            _ACTIVE_STEP_EVENT["hook_calls"][range_name] += 1
        if not _LOG_STEP_TIMINGS:
            torch.cuda.nvtx.range_push(range_name)
            try:
                return original(*args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()
        _sync_cuda()
        start_time = time.perf_counter()
        torch.cuda.nvtx.range_push(range_name)
        try:
            return original(*args, **kwargs)
        finally:
            _sync_cuda()
            end_time = time.perf_counter()
            torch.cuda.nvtx.range_pop()
            _record_phase_time(phase_name, start_time, end_time)

    setattr(obj, method_name, wrapped)
    return lambda: setattr(obj, method_name, original)


# Legacy suffix-cache helper
# This supports the alternate worker path; it is separate from the active sweep methods.
def clear_suffix_global_cache():
    """Clear cached cross-request suffix responses while retaining the engine."""
    cleared = 0
    for drafter in list(_SUFFIX_DRAFTERS.values()):
        cache = getattr(drafter, "suffix_cache", None)
        if cache is None:
            continue
        for req_id in list(cache.cached_requests):
            cache.evict_cached_response(req_id)
            cleared += 1
    return cleared


# Speculative decoding metric normalization and collection
# Convert device outputs into JSON-friendly per-request acceptance records.
def _as_list(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().to("cpu").reshape(-1).tolist()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        flat = []
        for item in value:
            flat.extend(item if isinstance(item, (list, tuple)) else [item])
        return flat
    return value


def _record_spec_metrics(step, req_ids, proposed, sampled, rejected, sampled_token_ids=None):
    if not _LOG_SPEC_METRICS:
        return
    req_ids = list(req_ids or [])
    proposed = _as_list(proposed)
    sampled = _as_list(sampled)
    rejected = _as_list(rejected)
    if proposed is None or sampled is None or rejected is None:
        return
    proposed = [int(x) for x in proposed]
    sampled = [int(x) for x in sampled]
    rejected = [int(x) for x in rejected]
    sampled_rows = (sampled_token_ids.detach().to("cpu").tolist()
                    if torch.is_tensor(sampled_token_ids) else (sampled_token_ids or []))
    n = min(len(req_ids), len(proposed), len(sampled), len(rejected))
    rows = []
    for i in range(n):
        p, r = proposed[i], rejected[i]
        accepted = max(0, min(p, p - r))
        rows.append({
            "request_id": str(req_ids[i]),
            "proposed_draft_tokens": p,
            "accepted_prefix_tokens": accepted,
            "rejected_draft_tokens": r,
            "sampled_output_tokens_this_step": sampled[i],
            "sampled_token_ids": [int(x) for x in sampled_rows[i][:sampled[i]] if int(x) >= 0]
                if i < len(sampled_rows) else [],
            "accepted_by_position": [j < accepted for j in range(p)],
            "target_fallback_or_bonus_tokens": max(0, sampled[i] - accepted),
        })
    _SPEC_METRIC_EVENTS.append({"step": int(step), "requests": rows})


def _record_spec_token_ids(step, req_ids, draft_counts, flat_draft_ids, sampled_ids):
    """Derive accepted prefixes by exact token comparison for runner outputs
    that do not expose num_sampled/num_rejected fields.
    """
    if not _LOG_SPEC_METRICS:
        return
    req_ids = list(req_ids or [])
    draft_counts = [int(x) for x in draft_counts]
    flat_draft_ids = _as_list(flat_draft_ids) or []
    sampled_rows = (sampled_ids.detach().to("cpu").tolist()
                    if torch.is_tensor(sampled_ids) else (sampled_ids or []))
    rows = []
    offset = 0
    n = min(len(req_ids), len(draft_counts), len(sampled_rows))
    for i in range(n):
        count = draft_counts[i]
        draft = [int(x) for x in flat_draft_ids[offset:offset + count]]
        offset += count
        sampled = [int(x) for x in sampled_rows[i] if int(x) >= 0]
        accepted = 0
        while accepted < min(len(draft), len(sampled)) and draft[accepted] == sampled[accepted]:
            accepted += 1
        rows.append({
            "request_id": str(req_ids[i]),
            "proposed_draft_tokens": len(draft),
            "accepted_prefix_tokens": accepted,
            "rejected_draft_tokens": len(draft) - accepted,
            "sampled_output_tokens_this_step": len(sampled),
            "sampled_token_ids": sampled,
            "draft_token_ids": draft,
            "accepted_by_position": [j < accepted for j in range(len(draft))],
            "target_fallback_or_bonus_tokens": max(0, len(sampled) - accepted),
            "acceptance_source": "draft_vs_sampled_token_id_prefix",
        })
    _SPEC_METRIC_EVENTS.append({"step": int(step), "requests": rows})


# Generic NVTX wrappers
# These helpers add temporary ranges around methods, callables, and bound methods.
def _range_method(obj, name, label):
    """Temporarily wrap one bound/instance method and return a restore callback."""
    if obj is None or not hasattr(obj, name):
        return lambda: None
    original = getattr(obj, name)
    if not callable(original):
        return lambda: None

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        torch.cuda.nvtx.range_push(label)
        try:
            return original(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    setattr(obj, name, wrapped)
    return lambda: setattr(obj, name, original)


def _range_call(obj, label, phase_name=None):
    """Wrap a callable object's special __call__ method for just this instance."""
    if obj is None:
        return lambda: None
    if callable(getattr(obj, "forward", None)):
        return _wrap_instance_stage(obj, "forward", label, phase_name)
    cls = type(obj)
    original = getattr(cls, "__call__", None)
    if not callable(original):
        return lambda: None
    @functools.wraps(original)
    def wrapped(instance, *args, **kwargs):
        if instance is not obj:
            return original(instance, *args, **kwargs)
        if _LOG_STEP_TIMINGS and _ACTIVE_STEP_EVENT is not None:
            _ACTIVE_STEP_EVENT.setdefault("hook_calls", {}).setdefault(label, 0)
            _ACTIVE_STEP_EVENT["hook_calls"][label] += 1
        if _LOG_STEP_TIMINGS and phase_name is not None:
            _sync_cuda()
            started = time.perf_counter()
        torch.cuda.nvtx.range_push(label)
        try:
            return original(instance, *args, **kwargs)
        finally:
            if _LOG_STEP_TIMINGS and phase_name is not None:
                _sync_cuda()
                ended = time.perf_counter()
            torch.cuda.nvtx.range_pop()
            if _LOG_STEP_TIMINGS and phase_name is not None:
                _record_phase_time(phase_name, started, ended)
    setattr(cls, "__call__", wrapped)
    return lambda: setattr(cls, "__call__", original)


# Transformer layer scopes
# Register forward hooks for decoder blocks, attention, and MLP modules.
def _register_transformer_ranges(model, prefix="target"):
    """Add module scopes for decoder block, attention, and MLP during forward."""
    if not _LOG_LAYERWISE_NVTX:
        return
    handle_attr = f"_codex_nvtx_layer_handles_{prefix}"
    if getattr(model, handle_attr, None):
        return
    handles = []
    if prefix == "draft":
        def draft_enter(_module, _inputs):
            torch.cuda.nvtx.range_push("draft_model_forward")
        def draft_exit(_module, _inputs, _output):
            torch.cuda.nvtx.range_pop()
        handles.append(model.register_forward_pre_hook(draft_enter))
        handles.append(model.register_forward_hook(draft_exit))
    for parent_name, parent in model.named_modules():
        layers = getattr(parent, "layers", None)
        if not layers or not hasattr(layers[0], "self_attn") or not hasattr(layers[0], "mlp"):
            continue
        for index, layer in enumerate(layers):
            block = f"{prefix}_layer_{index}"
            targets = [(layer, block)]
            targets.extend([
                (layer.self_attn, f"{prefix}_layer_{index}_attention"),
                (layer.mlp, f"{prefix}_layer_{index}_mlp"),
            ])
            for module, label in targets:
                def on_enter(_module, _inputs, marker=label):
                    torch.cuda.nvtx.range_push(marker)
                def on_exit(_module, _inputs, _output):
                    torch.cuda.nvtx.range_pop()
                handles.append(module.register_forward_pre_hook(on_enter))
                handles.append(module.register_forward_hook(on_exit))
        break
    setattr(model, handle_attr, handles)


def _range_class_method(obj, name, label):
    """Patch a class method temporarily, but emit a range only for one object."""
    cls = type(obj)
    if not callable(getattr(cls, name, None)):
        return lambda: None
    original_class_attr = cls.__dict__.get(name)
    original = getattr(cls, name)

    @functools.wraps(original)
    def wrapped(instance, *args, **kwargs):
        if instance is not obj:
            return original(instance, *args, **kwargs)
        torch.cuda.nvtx.range_push(label)
        try:
            return original(instance, *args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    setattr(cls, name, wrapped)
    def restore():
        if original_class_attr is None:
            delattr(cls, name)
        else:
            setattr(cls, name, original_class_attr)
    return restore


def _range_bound_method(bound_method, label, phase_name):
    """Wrap the class method that owns a bound method, including delegated drafter APIs."""
    owner = getattr(bound_method, "__self__", None)
    func = getattr(bound_method, "__func__", None)
    if owner is None or func is None:
        return lambda: None
    cls = next((base for base in type(owner).__mro__
                if base.__dict__.get("propose") is func), None)
    if cls is None:
        return lambda: None
    original_attr = cls.__dict__.get("propose")
    @functools.wraps(func)
    def wrapped(instance, *args, **kwargs):
        if instance is not owner:
            return func(instance, *args, **kwargs)
        if _LOG_STEP_TIMINGS and _ACTIVE_STEP_EVENT is not None:
            calls = _ACTIVE_STEP_EVENT.setdefault("hook_calls", {})
            calls[label] = calls.get(label, 0) + 1
        if _LOG_STEP_TIMINGS:
            _sync_cuda()
            started = time.perf_counter()
        torch.cuda.nvtx.range_push(label)
        try:
            return func(instance, *args, **kwargs)
        finally:
            if _LOG_STEP_TIMINGS:
                _sync_cuda()
                ended = time.perf_counter()
            torch.cuda.nvtx.range_pop()
            if _LOG_STEP_TIMINGS:
                _record_phase_time(phase_name, started, ended)
    setattr(cls, "propose", wrapped)
    def restore():
        if original_attr is None:
            delattr(cls, "propose")
        else:
            setattr(cls, "propose", original_attr)
    return restore


# Speculator shape labels and proposal hooks
# Patch proposal entry points so draft work is visible as NVTX and phase timing.
def _active_shape(batch):
    reqs = getattr(batch, "num_reqs", "?")
    draft = getattr(batch, "num_draft_tokens", "?")
    toks = getattr(batch, "num_tokens", "?")
    return f"reqs={reqs};draft_tokens={draft};scheduled_tokens={toks}"


_original_execute = GPUModelRunner.execute_model
_original_ngram_propose = NgramGPUSpeculator.propose


@functools.wraps(_original_ngram_propose)
def _profiled_ngram_propose(self, *args, **kwargs):
    batch = args[0] if args else kwargs.get("input_batch")
    if _LOG_STEP_TIMINGS:
        _sync_cuda()
        started = time.perf_counter()
    torch.cuda.nvtx.range_push(f"draft_proposal:ngram;{_active_shape(batch)}")
    try:
        return _original_ngram_propose(self, *args, **kwargs)
    finally:
        if _LOG_STEP_TIMINGS:
            _sync_cuda()
            ended = time.perf_counter()
        torch.cuda.nvtx.range_pop()
        if _LOG_STEP_TIMINGS:
            _record_phase_time("drafting", started, ended)


NgramGPUSpeculator.propose = _profiled_ngram_propose

_original_draft_logits = DraftModelSpeculator.compute_draft_logits


@functools.wraps(_original_draft_logits)
def _profiled_draft_logits(self, *args, **kwargs):
    torch.cuda.nvtx.range_push("draft_logits_projection")
    try:
        return _original_draft_logits(self, *args, **kwargs)
    finally:
        torch.cuda.nvtx.range_pop()


DraftModelSpeculator.compute_draft_logits = _profiled_draft_logits

# EagleSpeculator inherits propose through a TargetDependentARSpeculator
# delegate. Patch the defining base method before the engine caches bound
# methods; an execute_model-local instance wrapper misses this delegated call.
_original_target_dependent_propose = TargetDependentARSpeculator.propose


@functools.wraps(_original_target_dependent_propose)
def _profiled_target_dependent_propose(self, *args, **kwargs):
    if _LOG_STEP_TIMINGS:
        _sync_cuda()
        started = time.perf_counter()
    torch.cuda.nvtx.range_push("draft_proposal:TargetDependentARSpeculator")
    try:
        return _original_target_dependent_propose(self, *args, **kwargs)
    finally:
        if _LOG_STEP_TIMINGS:
            _sync_cuda()
            ended = time.perf_counter()
        torch.cuda.nvtx.range_pop()
        if _LOG_STEP_TIMINGS:
            _record_phase_time("drafting", started, ended)


TargetDependentARSpeculator.propose = _profiled_target_dependent_propose


# Main V2 model-runner execution hook
# Delimit scheduler iterations and target verification, and expose draft model scopes.
@functools.wraps(_original_execute)
def _profiled_execute(self, *args, **kwargs):
    global _ACTIVE_STEP_EVENT
    if _LOG_STEP_TIMINGS and _ACTIVE_STEP_EVENT is not None:
        # Proposal and rejection work may run after execute_model returns but
        # before the next scheduler iteration. Close that full iteration here.
        _sync_cuda()
        ended = time.perf_counter()
        previous = _ACTIVE_STEP_EVENT
        previous["step_ms"] = (ended - previous["step_started"])*1000.0
        accounted = _accounted_phase_ms(previous)
        previous["system_overhead_ms"] = previous["step_ms"] - accounted
        previous.pop("step_started", None)
        _STEP_TIMING_EVENTS.append(previous)
        _ACTIVE_STEP_EVENT = None
    step = getattr(self, "_profile_step", 0) + 1
    self._profile_step = step
    scheduler_output = args[0] if args else kwargs.get("scheduler_output")
    scheduled = getattr(scheduler_output, "total_num_scheduled_tokens", None)
    if scheduled is None:
        token_map = getattr(scheduler_output, "num_scheduled_tokens", None)
        if isinstance(token_map, dict):
            scheduled = sum(token_map.values())
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
    new_count = len(new_reqs) if new_reqs is not None else "?"
    phase = "prefill_or_mixed" if new_count not in (0, "?") else "decode_or_verify"
    step_label = (f"vllm_execute_step={step};phase={phase};new_reqs={new_count};"
                  f"scheduled_tokens={scheduled if scheduled is not None else '?'}")
    timing_event = None
    if _LOG_STEP_TIMINGS:
        _sync_cuda()
        step_started = time.perf_counter()
        timing_event = {
            "step": step,
            "scheduled_tokens": scheduled,
            "new_requests": new_count,
            "phase_ms": {},
            "step_started": step_started,
        }
        _ACTIVE_STEP_EVENT = timing_event

    restore = []
    model = getattr(self, "model", None)
    if model is not None:
        _register_transformer_ranges(model, "target")
        original_target_forward = model.forward

        @functools.wraps(original_target_forward)
        def wrapped_target_forward(*f_args, **f_kwargs):
            label = "draft_model_forward" if getattr(self, "_codex_draft_active", False) \
                else "target_model_forward"
            torch.cuda.nvtx.range_push(label)
            if _LOG_STEP_TIMINGS and not getattr(self, "_codex_draft_active", False):
                _sync_cuda()
                started = time.perf_counter()
            try:
                return original_target_forward(*f_args, **f_kwargs)
            finally:
                if _LOG_STEP_TIMINGS and not getattr(self, "_codex_draft_active", False):
                    _sync_cuda()
                    ended = time.perf_counter()
                torch.cuda.nvtx.range_pop()
                if _LOG_STEP_TIMINGS and not getattr(self, "_codex_draft_active", False):
                    _record_phase_time("target_verification", started, ended)

        model.forward = wrapped_target_forward
        restore.append(lambda: setattr(model, "forward", original_target_forward))
    speculator = getattr(self, "speculator", None)
    if speculator is not None and not isinstance(speculator, NgramGPUSpeculator):
        spec_name = type(speculator).__name__
        original_propose = getattr(speculator, "propose", None)
        if callable(original_propose):
            draft_model = getattr(speculator, "model", None)
            if _LOG_LAYERWISE_NVTX and draft_model is not None and draft_model is not model:
                _register_transformer_ranges(draft_model, "draft")
                restore.append(_wrap_instance_stage(
                    draft_model, "forward", "draft_model_forward", "draft_model_forward"))
            if _LOG_STEP_TIMINGS:
                timing_event["speculator_type"] = spec_name
                timing_event["propose_method"] = str(getattr(original_propose, "__func__", original_propose))
    torch.cuda.nvtx.range_push(step_label)
    try:
        return _original_execute(self, *args, **kwargs)
    finally:
        torch.cuda.nvtx.range_pop()
        for restore_method in reversed(restore):
            restore_method()


# Sampling and speculative rejection hooks
# Separate logits, token sampling, rejection sampling, and per-request metrics.
_original_sample = GPUModelRunner.sample


@functools.wraps(_original_sample)
def _profiled_sample(self, *args, **kwargs):
    batch = args[1] if len(args) > 1 else kwargs.get("input_batch")
    shape = _active_shape(batch)
    restore = [
        _range_method(getattr(self, "model", None), "compute_logits",
                      "logits_projection"),
        _range_call(getattr(self, "sampler", None), "token_sampling", "sampling"),
        _range_call(getattr(self, "rejection_sampler", None),
                    "speculative_rejection_sampling", "rejection_sampling"),
    ]
    torch.cuda.nvtx.range_push(f"sample_and_commit;{shape}")
    try:
        result = _original_sample(self, *args, **kwargs)
        if _LOG_SPEC_METRICS and isinstance(result, tuple) and len(result) >= 3:
            sampler_output, num_sampled, num_rejected = result[:3]
            input_batch = args[1] if len(args) > 1 else kwargs.get("input_batch")
            draft_counts = getattr(input_batch, "num_draft_tokens_per_req", None)
            if draft_counts is None:
                draft_counts = [0] * len(getattr(input_batch, "req_ids", []))
            _record_spec_metrics(
                getattr(self, "_profile_step", 0),
                getattr(input_batch, "req_ids", []), draft_counts,
                num_sampled, num_rejected,
                getattr(sampler_output, "sampled_token_ids", None))
        return result
    finally:
        torch.cuda.nvtx.range_pop()
        for restore_method in reversed(restore):
            restore_method()


GPUModelRunner.execute_model = _profiled_execute
GPUModelRunner.sample = _profiled_sample


# Alternate worker-runner compatibility hooks
# vLLM 0.32 has two GPU runner implementations. Suffix decoding is routed
# through vllm.v1.worker.gpu_model_runner.GPUModelRunner, while the neural
# drafters and GPU n-gram path can use gpu.model_runner.GPUModelRunner. Hook
# both explicitly so all methods expose comparable scheduler/model stages.
_worker_execute = WorkerGPUModelRunner.execute_model
_worker_sample_tokens = WorkerGPUModelRunner.sample_tokens


@functools.wraps(_worker_execute)
def _profiled_worker_execute(self, scheduler_output, *args, **kwargs):
    step = getattr(self, "_profile_step", 0) + 1
    self._profile_step = step
    scheduled = getattr(scheduler_output, "total_num_scheduled_tokens", None)
    if scheduled is None:
        token_map = getattr(scheduler_output, "num_scheduled_tokens", None)
        if isinstance(token_map, dict):
            scheduled = sum(token_map.values())
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
    new_count = len(new_reqs) if new_reqs is not None else "?"
    phase = "prefill_or_mixed" if new_count not in (0, "?") else "decode_or_verify"
    step_label = (f"vllm_execute_step={step};phase={phase};new_reqs={new_count};"
                  f"scheduled_tokens={scheduled if scheduled is not None else '?'}")
    model = getattr(self, "model", None)
    restore = []
    if model is not None:
        _register_transformer_ranges(model, "target")
        restore.append(_range_method(model, "forward", "target_model_forward"))
        restore.append(_range_method(model, "compute_logits", "logits_projection"))
    torch.cuda.nvtx.range_push(step_label)
    try:
        return _worker_execute(self, scheduler_output, *args, **kwargs)
    finally:
        torch.cuda.nvtx.range_pop()
        for restore_method in reversed(restore):
            restore_method()


@functools.wraps(_worker_sample_tokens)
def _profiled_worker_sample_tokens(self, *args, **kwargs):
    batch = getattr(self, "input_batch", None)
    shape = _active_shape(batch)
    restore = []
    sampler = getattr(self, "sampler", None)
    restore.append(_range_call(sampler, "token_sampling"))
    drafter = getattr(self, "drafter", None)
    if drafter is not None and hasattr(drafter, "suffix_cache"):
        _SUFFIX_DRAFTERS[id(drafter)] = drafter
    propose = getattr(drafter, "propose", None)
    if callable(propose):
        restore.append(_range_method(drafter, "propose", f"draft_proposal:{type(drafter).__name__}"))
    restore.append(_range_method(
        self, "propose_draft_token_ids",
        f"draft_token_bookkeeping:{type(drafter).__name__ if drafter is not None else 'none'}"))
    original_sample = getattr(self, "_sample", None)
    if callable(original_sample):
        @functools.wraps(original_sample)
        def wrapped_sample(logits, spec_decode_metadata):
            label = "speculative_rejection_sampling" if spec_decode_metadata is not None else "target_sampling"
            torch.cuda.nvtx.range_push(label)
            try:
                result = original_sample(logits, spec_decode_metadata)
                if _LOG_SPEC_METRICS and spec_decode_metadata is not None:
                    req_ids = getattr(getattr(self, "input_batch", None), "req_ids", [])
                    if hasattr(result, "num_sampled") and hasattr(result, "num_rejected"):
                        _record_spec_metrics(
                            getattr(self, "_profile_step", 0), req_ids,
                            spec_decode_metadata.num_draft_tokens,
                            result.num_sampled, result.num_rejected)
                    else:
                        _record_spec_token_ids(
                            getattr(self, "_profile_step", 0), req_ids,
                            spec_decode_metadata.num_draft_tokens,
                            spec_decode_metadata.draft_token_ids,
                            getattr(result, "sampled_token_ids", None))
                return result
            finally:
                torch.cuda.nvtx.range_pop()
        self._sample = wrapped_sample
        restore.append(lambda: setattr(self, "_sample", original_sample))
    torch.cuda.nvtx.range_push(f"sample_and_commit;{shape}")
    try:
        return _worker_sample_tokens(self, *args, **kwargs)
    finally:
        torch.cuda.nvtx.range_pop()
        for restore_method in reversed(restore):
            restore_method()


WorkerGPUModelRunner.execute_model = _profiled_worker_execute
WorkerGPUModelRunner.sample_tokens = _profiled_worker_sample_tokens
