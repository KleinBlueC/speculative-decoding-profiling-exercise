ARG SOURCE_IMAGE=csci5540-4060:local4060
FROM ${SOURCE_IMAGE} AS measured
RUN /opt/venv/bin/python -m pip uninstall -y arctic-inference pyarrow uv cmake nanobind grpcio-tools wheel \
    && /opt/venv/bin/python -m pip check \
    && find /opt/venv -type d -name __pycache__ -prune -exec rm -rf {} +
COPY scripts/make-rootfs.sh /tmp/make-rootfs.sh
RUN /bin/bash /tmp/make-rootfs.sh

FROM scratch
COPY --from=measured /minimal-root /
COPY --from=measured /opt/venv /opt/venv
COPY --from=measured /usr/include/python3.12 /usr/include/python3.12
COPY --from=measured /usr/include/x86_64-linux-gnu/python3.12 /usr/include/x86_64-linux-gnu/python3.12
RUN ["/bin/bash", "-c", "ln -sf bash /bin/sh && /sbin/ldconfig"]
ENV PATH=/opt/venv/bin:/usr/local/nvidia/bin:/usr/bin:/bin \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 CUDA_MODULE_LOADING=LAZY HOME=/root LANG=C.UTF-8
WORKDIR /workspace
COPY scripts/stage_hooks.py /workspace/stage_hooks.py
COPY scripts/offline_profile_eagle3_matrix.py scripts/analyze_expansion_v3.py scripts/run-matrix.sh /opt/experiment/
ENTRYPOINT ["/bin/bash", "/opt/experiment/run-matrix.sh"]
