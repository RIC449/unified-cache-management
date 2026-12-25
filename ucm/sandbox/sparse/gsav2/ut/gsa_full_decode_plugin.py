# -*- coding: utf-8 -*-
"""仅供 bench_gsa_full_decode_only.py 使用的 vLLM general plugin。

通过临时 dist-info 的 vllm.general_plugins entry point 加载，不修改生产 patch。
环境变量 GSA_QSFA_BENCH_BACKEND=original|gsa 决定 QSFA 后端；
GSA_QSFA_BENCH_SAMPLES 指定纯 decode execute_model 样本的 JSONL 文件。
"""
import functools
import itertools
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)
TARGET_MODULE = "vllm_ascend.device.device_op"
VALID_BACKENDS = {"original", "gsa"}
EXECUTOR_CLASSES = {
    "vllm.v1.executor.abstract": "Executor",
    "vllm.v1.executor.uniproc_executor": "UniProcExecutor",
    "vllm.v1.executor.multiproc_executor": "MultiprocExecutor",
}
SCHEDULER_CLASSES = {
    "vllm.v1.core.sched.scheduler": "Scheduler",
    "vllm_ascend.core.recompute_scheduler": "RecomputeScheduler",
    "vllm_ascend.patch.platform.patch_balance_schedule": "BalanceScheduler",
}
NPU_WORKER_MODULE = "vllm_ascend.worker.worker"
_TIMING_STATE = threading.local()
_CALL_IDS = itertools.count()


def _call_attention(
    sfa_impl,
    ql_nope,
    q_pe,
    kv,
    block_table,
    topk_indices,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    sparse_mode,
    return_lse,
    actual_sparse_lengths,
):
    backend = os.environ["GSA_QSFA_BENCH_BACKEND"].lower()
    query = (
        ql_nope.contiguous()
        if q_pe is None
        else torch.cat([ql_nope, q_pe], dim=-1).contiguous()
    )
    kwargs = {
        "query": query,
        "key": kv,
        "value": kv,
        "sparse_indices": topk_indices,
        "scale_value": sfa_impl.scale,
        "key_quant_mode": 2,
        "value_quant_mode": 2,
        "block_table": block_table,
        "actual_seq_lengths_query": actual_seq_lengths_query,
        "actual_seq_lengths_kv": actual_seq_lengths_key,
        "sparse_block_size": 1,
        "layout_query": "TND",
        "layout_kv": "PA_BSND",
        "sparse_mode": sparse_mode,
        "attention_mode": 2,
        "quant_scale_repo_mode": 1,
        "tile_size": getattr(sfa_impl, "sfa_qsfa_tile_size", 128),
        "rope_head_dim": getattr(
            sfa_impl, "qk_rope_head_dim", 0 if q_pe is None else q_pe.shape[-1]
        ),
        "return_softmax_lse": return_lse,
    }
    if backend == "gsa":
        kwargs["actual_sparse_lengths"] = actual_sparse_lengths
        return torch.ops._C_gsa.npu_kv_quant_sparse_flash_attention_gsa(**kwargs)
    if backend == "original":
        # 原始入口没有 actual_sparse_lengths，其余张量、公共参数和调用位置相同。
        return torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention(**kwargs)
    raise RuntimeError(f"未知 GSA_QSFA_BENCH_BACKEND={backend!r}")


def _execute_v0230(
    cls,
    sfa_impl,
    ql_nope,
    q_pe,
    kv,
    block_table,
    topk_indices,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    *,
    sparse_mode=3,
    return_lse=False,
    actual_sparse_lengths=None,
):
    del cls
    result = _call_attention(
        sfa_impl,
        ql_nope,
        q_pe,
        kv,
        block_table,
        topk_indices,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        sparse_mode,
        return_lse,
        actual_sparse_lengths,
    )
    if not isinstance(result, tuple):
        if return_lse:
            raise RuntimeError("return_lse=True 时算子没有返回 softmax max/sum")
        return result

    # v0.23 的 process 层需要通过上游 helper 格式化返回值。
    from vllm_ascend.device.device_op import BaseDeviceAdaptor

    attention_out, softmax_max, softmax_sum = result
    return BaseDeviceAdaptor._format_sparse_flash_attention_output(
        attention_out, softmax_max, softmax_sum, return_lse
    )


def _execute_v0300_or_newer(
    sfa_impl,
    ql_nope,
    q_pe,
    kv,
    block_table,
    topk_indices,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    *,
    sparse_mode=3,
    return_lse=False,
    actual_sparse_lengths=None,
):
    # v0.30+ 的 process 层直接消费原始 Tensor/三元组，不做 v0.23 的格式化。
    return _call_attention(
        sfa_impl,
        ql_nope,
        q_pe,
        kv,
        block_table,
        topk_indices,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        sparse_mode,
        return_lse,
        actual_sparse_lengths,
    )


def _patch_device_op_module(module):
    backend = os.environ["GSA_QSFA_BENCH_BACKEND"].lower()
    if backend == "original" and not hasattr(
        torch.ops._C_ascend, "npu_kv_quant_sparse_flash_attention"
    ):
        raise RuntimeError(
            "original 后端要求 _C_ascend.npu_kv_quant_sparse_flash_attention；"
            "不会用 _vllm 或 torch_npu 的其他接口代替。"
        )
    if backend == "gsa" and not hasattr(
        torch.ops._C_gsa, "npu_kv_quant_sparse_flash_attention_gsa"
    ):
        raise RuntimeError(
            "gsa 后端要求 _C_gsa.npu_kv_quant_sparse_flash_attention_gsa"
        )

    patched = 0
    for class_name in ("BaseDeviceAdaptor", "A5DeviceAdaptor"):
        adaptor = getattr(module, class_name, None)
        if adaptor is None:
            continue
        if hasattr(adaptor, "execute_kv_quant_sparse_flash_attention"):
            setattr(
                adaptor,
                "execute_kv_quant_sparse_flash_attention",
                classmethod(_execute_v0230),
            )
            patched += 1
        if hasattr(adaptor, "_execute_kv_quant_sparse_flash_attention_vllm"):
            setattr(
                adaptor,
                "_execute_kv_quant_sparse_flash_attention_vllm",
                staticmethod(_execute_v0300_or_newer),
            )
            patched += 1
    if patched == 0:
        raise RuntimeError(f"{TARGET_MODULE} 中没有可替换的 QSFA 方法")
    logger.warning(
        "GSA benchmark 已切换 QSFA 后端：%s（替换 %d 个 adaptor 方法）",
        backend,
        patched,
    )


def _prefill_request_ids_before_schedule(scheduler):
    """在 schedule 修改请求状态前取快照；属性不明时 fail closed。"""
    prefill_ids = set()
    try:
        # waiting 中的请求一律保守视为 prefill；外部 KV 全命中时即便实际可直接
        # decode，丢弃该步也只会减少样本，不会污染结果。
        prefill_ids.update(request.request_id for request in scheduler.waiting)
        skipped_waiting = getattr(scheduler, "skipped_waiting", None)
        if skipped_waiting is not None:
            prefill_ids.update(request.request_id for request in skipped_waiting)
        for request in scheduler.running:
            if request.num_computed_tokens < request.num_prompt_tokens:
                prefill_ids.add(request.request_id)
    except (AttributeError, TypeError):
        return None
    return prefill_ids


def _wrap_schedule(original):
    if getattr(original, "_gsa_prefill_marker", False):
        return original

    @functools.wraps(original)
    def marked_schedule(self, *args, **kwargs):
        prefill_ids = _prefill_request_ids_before_schedule(self)
        scheduler_output = original(self, *args, **kwargs)
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", {})
        has_prefill = prefill_ids is None or any(
            request_id in prefill_ids for request_id in scheduled
        )
        # executor 端默认把缺失标记当成 prefill，绝不让未知批次进入计时。
        scheduler_output._gsa_bench_has_prefill = has_prefill
        return scheduler_output

    marked_schedule._gsa_prefill_marker = True
    return marked_schedule


def _patch_scheduler_module(module, class_name):
    scheduler_class = getattr(module, class_name, None)
    if scheduler_class is None:
        return
    original = scheduler_class.__dict__.get("schedule")
    if original is not None:
        setattr(scheduler_class, "schedule", _wrap_schedule(original))


def _pure_decode_shape(scheduler_output):
    """只接受 scheduler 明确标记无 prefill 的普通 full decode。"""
    if getattr(scheduler_output, "_gsa_bench_has_prefill", True):
        return None
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
    if not isinstance(scheduled, dict) or not scheduled:
        return None
    speculative = getattr(scheduler_output, "scheduled_spec_decode_tokens", {}) or {}
    if any(speculative.values()):
        return None
    if any(int(count) != 1 for count in scheduled.values()):
        return None
    return len(scheduled), sum(int(count) for count in scheduled.values())


def _write_decode_sample(scheduler_output, elapsed_ms):
    shape = _pure_decode_shape(scheduler_output)
    if shape is None:
        return
    batch_size, num_tokens = shape
    sample_path = os.environ.get("GSA_QSFA_BENCH_SAMPLES")
    if not sample_path:
        return
    record = {
        "call_id": next(_CALL_IDS),
        "pid": os.getpid(),
        "batch_size": batch_size,
        "num_tokens": num_tokens,
        "elapsed_ms": elapsed_ms,
    }
    # EngineCore 内每次 append 都独立打开/关闭，外部可在两轮 generate 之间清空文件。
    with Path(sample_path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, separators=(",", ":")) + "\n")


def _wrap_npu_worker_execute_model(original):
    """在真实执行设备的每个 TP rank 内同步，不在 EngineCore 进程空同步。"""
    if getattr(original, "_gsa_npu_worker_sync", False):
        return original

    @functools.wraps(original)
    def synchronized_execute_model(self, scheduler_output, *args, **kwargs):
        torch.npu.synchronize()
        try:
            return original(self, scheduler_output, *args, **kwargs)
        finally:
            torch.npu.synchronize()

    synchronized_execute_model._gsa_npu_worker_sync = True
    return synchronized_execute_model


def _patch_npu_worker_module(module):
    worker_class = getattr(module, "NPUWorker", None)
    if worker_class is None:
        return
    original = worker_class.__dict__.get("execute_model")
    if original is not None:
        setattr(
            worker_class,
            "execute_model",
            _wrap_npu_worker_execute_model(original),
        )


def _wrap_execute_model(original):
    if getattr(original, "_gsa_full_decode_timer", False):
        return original

    @functools.wraps(original)
    def timed_execute_model(self, scheduler_output, *args, **kwargs):
        # abstract Executor 与子类可能都被 hook；仅最外层记录，防止双计时。
        depth = getattr(_TIMING_STATE, "depth", 0)
        _TIMING_STATE.depth = depth + 1
        try:
            if depth or _pure_decode_shape(scheduler_output) is None:
                return original(self, scheduler_output, *args, **kwargs)

            # NPUWorker wrapper 已在每个实际执行 rank 内同步；MultiprocExecutor
            # 的 original 返回还表示所有 worker RPC 均已完成。
            start = time.perf_counter()
            try:
                return original(self, scheduler_output, *args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                _write_decode_sample(scheduler_output, elapsed_ms)
        finally:
            _TIMING_STATE.depth = depth

    timed_execute_model._gsa_full_decode_timer = True
    return timed_execute_model


def _patch_executor_module(module, class_name):
    executor_class = getattr(module, class_name, None)
    if executor_class is None:
        return
    # 子类未 override 时由 abstract.Executor 的 wrapper 覆盖，避免重复包装。
    original = executor_class.__dict__.get("execute_model")
    if original is None:
        return
    setattr(executor_class, "execute_model", _wrap_execute_model(original))


def _register_hook(when_imported, module_name, callback):
    @when_imported(module_name)
    def _apply(module):
        callback(module)

    # when_imported 在模块已加载且 _ucm_patched=True 时会跳过新 hook。
    module = sys.modules.get(module_name)
    if module is not None:
        callback(module)


def register():
    """vllm.general_plugins entry point；未设置 benchmark 环境变量时完全无操作。"""
    backend = os.getenv("GSA_QSFA_BENCH_BACKEND", "").lower()
    if not backend:
        return
    if backend not in VALID_BACKENDS:
        raise RuntimeError(
            f"GSA_QSFA_BENCH_BACKEND 必须是 original 或 gsa，实际为 {backend!r}"
        )

    # spawn worker 不会继承主进程 import 状态；每个进程都显式注册自定义算子。
    import gsa_ops  # noqa: F401
    import torch_npu  # noqa: F401
    from ucm.integration.vllm.patch.utils import when_imported

    _register_hook(when_imported, TARGET_MODULE, _patch_device_op_module)
    for module_name, class_name in SCHEDULER_CLASSES.items():
        _register_hook(
            when_imported,
            module_name,
            lambda module, name=class_name: _patch_scheduler_module(module, name),
        )
    _register_hook(when_imported, NPU_WORKER_MODULE, _patch_npu_worker_module)
    for module_name, class_name in EXECUTOR_CLASSES.items():
        _register_hook(
            when_imported,
            module_name,
            lambda module, name=class_name: _patch_executor_module(module, name),
        )
