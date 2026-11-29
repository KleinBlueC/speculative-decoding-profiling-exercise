# Standalone Linux x86-64 build using only public upstream images/packages.
# Model weights and experiment traces are mounted at runtime, not baked in.
FROM nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04 AS build

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv python3-pip ca-certificates curl \
      build-essential gcc g++ libc6-dev libnuma-dev libgl1 libglib2.0-0 \
      && rm -rf /var/lib/apt/lists/* \
      && python3.12 -m venv "$VIRTUAL_ENV"

# Pin the runtime to the same CUDA/PyTorch/vLLM versions as the archived 4060 run.
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install --index-url https://download.pytorch.org/whl/cu130 \
         torch==2.13.0 \
    && python -m pip install vllm==0.32.0 \
    && python -m pip check

WORKDIR /workspace
COPY scripts/stage_hooks.py /workspace/stage_hooks.py
COPY scripts/offline_profile_eagle3_matrix.py scripts/analyze_expansion_v3.py \
     scripts/run-matrix.sh /opt/experiment/

ENV PATH=/opt/venv/bin:/usr/local/nvidia/bin:/usr/bin:/bin \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    CUDA_MODULE_LOADING=LAZY HOME=/root LANG=C.UTF-8

ENTRYPOINT ["/bin/bash", "/opt/experiment/run-matrix.sh"]
