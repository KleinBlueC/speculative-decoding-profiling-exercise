"""Optional runtime instrumentation used by L1 and L2 collection runs.

Ranges are CPU launch scopes. Nsight kernel attribution must use CUDA runtime
correlation and is reported separately; nested range projections are not additive.

Level-to-hook map:
  L0: no import for benchmark mode; optional broad NVTX wrappers in nsys mode.
  L1_1/L1_2: this module records scheduler-step phases and request token outcomes.
  L2: this module adds NVTX scopes; transformer-layer ranges are enabled as well.
  L3: offline kernel analysis; no runtime hook is installed.
  L4: NCU runner disables this module; run_cell and vLLM provide capture ranges.

"Monkey patching" below means temporarily or globally replacing a vLLM method
with a wrapper that calls the saved original method and adds measurement.
"""

# Shared imports and instrumentation switches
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

_LOG_SPEC_METRICS = os.environ.get("PROFILE_LOG_SPEC_METRICS", "0") == "1"
_LOG_STEP_TIMINGS = os.environ.get("PROFILE_STEP_TIMING", "0") == "1"
_LOG_LAYERWISE_NVTX = os.environ.get("PROFILE_LAYERWISE_NVTX", "1") == "1"
_CUDAGRAPH_MODE = os.environ.get("PROFILE_CUDAGRAPH_MODE", "").strip().upper()
_GRAPH_MODE = (os.environ.get("PROFILE_ENFORCE_EAGER", "1") == "0"
               and _CUDAGRAPH_MODE != "NONE")
_SPEC_METRIC_EVENTS = []
_STEP_TIMING_EVENTS = []
_PHASE_TIMING_EVENTS = []
_ACTIVE_STEP_EVENT = None


# Keep module-boundary markers as opaque side-effect nodes. Dynamo otherwise
# traces range_push's integer return value and rejects the hook inside a model.
@torch._dynamo.allow_in_graph
def _nvtx_range_push(label):
    torch.cuda.nvtx.range_push(label)
    return None


@torch._dynamo.allow_in_graph
def _nvtx_range_pop():
    torch.cuda.nvtx.range_pop()
    return None


# L1_1 — synchronized step and phase timing
# These host timers synchronize CUDA so durations include completed device work.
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


# L1_1/L2 — timing helpers and method wrappers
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


# L1_2 — per-request speculative decoding metrics
# Convert device outputs into JSON-friendly acceptance/rejection records.
def reset_spec_metrics():
    _SPEC_METRIC_EVENTS.clear()


def write_spec_metrics(path):
    Path(path).write_text(json.dumps(_SPEC_METRIC_EVENTS, indent=2), encoding="utf-8")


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


# L1_1/L2 — phase timers and NVTX ranges used by Nsight Systems
# Generic helpers add ranges around methods, callables, and bound methods.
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
        if _LOG_STEP_TIMINGS and phase_name is not None and not _GRAPH_MODE:
            _sync_cuda()
            started = time.perf_counter()
        torch.cuda.nvtx.range_push(label)
        try:
            return original(instance, *args, **kwargs)
        finally:
            if _LOG_STEP_TIMINGS and phase_name is not None and not _GRAPH_MODE:
                _sync_cuda()
                ended = time.perf_counter()
            torch.cuda.nvtx.range_pop()
            if _LOG_STEP_TIMINGS and phase_name is not None and not _GRAPH_MODE:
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
            _nvtx_range_push("draft_model_forward")
        def draft_exit(_module, _inputs, _output):
            _nvtx_range_pop()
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
                    _nvtx_range_push(marker)
                def on_exit(_module, _inputs, _output):
                    _nvtx_range_pop()
                handles.append(module.register_forward_pre_hook(on_enter))
                handles.append(module.register_forward_hook(on_exit))
        break
    setattr(model, handle_attr, handles)


# L1_1/L2 — proposal timing and NVTX hooks
# L1_1 records drafting duration; L2 exposes the call as an NVTX range.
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


# L1_1/L2 — main GPUModelRunner execution hook
# Delimit scheduler iterations, time target verification, and expose NVTX scopes.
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
            torch.cuda.nvtx.range_push("target_model_forward")
            if _LOG_STEP_TIMINGS and not _GRAPH_MODE:
                _sync_cuda()
                started = time.perf_counter()
            try:
                return original_target_forward(*f_args, **f_kwargs)
            finally:
                if _LOG_STEP_TIMINGS and not _GRAPH_MODE:
                    _sync_cuda()
                    ended = time.perf_counter()
                torch.cuda.nvtx.range_pop()
                if _LOG_STEP_TIMINGS and not _GRAPH_MODE:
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
    # In graph mode model.forward Python hooks run during capture, not replay.
    # Time execute_model with synchronization so the phase covers graph replay.
    graph_target_started = None
    if _LOG_STEP_TIMINGS and _GRAPH_MODE:
        _sync_cuda()
        graph_target_started = time.perf_counter()
    torch.cuda.nvtx.range_push(step_label)
    try:
        return _original_execute(self, *args, **kwargs)
    finally:
        if graph_target_started is not None:
            _sync_cuda()
            _record_phase_time("target_verification", graph_target_started, time.perf_counter())
        torch.cuda.nvtx.range_pop()
        for restore_method in reversed(restore):
            restore_method()


# L1_1/L1_2/L2 — sampling hooks
# L1_1 times sampling/rejection, L1_2 records outcomes, and L2 captures NVTX ranges.
_original_sample = GPUModelRunner.sample


@functools.wraps(_original_sample)
def _profiled_sample(self, *args, **kwargs):
    batch = args[1] if len(args) > 1 else kwargs.get("input_batch")
    shape = _active_shape(batch)
    graph_sample_started = None
    if _LOG_STEP_TIMINGS and _GRAPH_MODE:
        _sync_cuda()
        graph_sample_started = time.perf_counter()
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
        if graph_sample_started is not None:
            _sync_cuda()
            _record_phase_time("sampling", graph_sample_started, time.perf_counter())
        torch.cuda.nvtx.range_pop()
        for restore_method in reversed(restore):
            restore_method()


GPUModelRunner.execute_model = _profiled_execute
GPUModelRunner.sample = _profiled_sample


# L3/L4 intentionally do not import this module.
# L3 analyzes L2 Nsight Systems artifacts; L4 uses NCU with run_cell/vLLM ranges.


