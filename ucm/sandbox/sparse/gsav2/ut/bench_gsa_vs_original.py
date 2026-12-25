# -*- coding: utf-8 -*-
"""GSA 与原始 KV Quant Sparse Flash Attention 的逐元素无损对比。

这是真实 NPU 测试，必须直接运行，不能由 ut/pytest.ini 的 pytest 会话收集；
ut/conftest.py 会把 _C_gsa 和 _C_ascend 替换成 mock。

默认覆盖 bs=4,8,16,32,64,128，两个算子使用完全相同的输入和公共参数。
判据为 torch.equal：不设置 rtol/atol，任何元素差异都判定为失败。

示例（仅说明用法，需自行在 NPU 环境执行）：
    python ut/bench_gsa_vs_original.py
    python ut/bench_gsa_vs_original.py --dtype fp16 --random-scale
    python ut/bench_gsa_vs_original.py --output-json /tmp/gsa_accuracy.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

from bench_splitkv_gsa import make_inputs

BATCH_SIZES = (4, 8, 16, 32, 64, 128)
INT64_MAX = 9223372036854775807
OUTPUT_NAMES = ("attention_out", "softmax_max", "softmax_sum")


def parse_batch_sizes(value):
    try:
        batch_sizes = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("batch size 必须是逗号分隔的整数") from exc
    if not batch_sizes or any(bs <= 0 for bs in batch_sizes):
        raise argparse.ArgumentTypeError("batch size 必须是正整数")
    return batch_sizes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bs", type=parse_batch_sizes, default=BATCH_SIZES)
    parser.add_argument("--kv-len", type=int, default=8192)
    parser.add_argument("--sparse-count", type=int, default=2048)
    parser.add_argument(
        "--valid-count",
        type=int,
        default=0,
        help="有效稀疏索引数；0 表示全部有效，非 0 时尾部填 -1",
    )
    parser.add_argument("--gsize", type=int, default=32)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--scale-value", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--random-scale", action="store_true")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args(argv)
    if args.kv_len <= 0 or args.sparse_count <= 0 or args.gsize <= 0:
        parser.error("kv-len、sparse-count、gsize 必须为正整数")
    if args.scale_value == 0.0:
        args.scale_value = 1.0 / math.sqrt(576)
    return args


def load_operators():
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise RuntimeError("torch.npu 不可用；本程序只执行真实 NPU 算子")

    # gsa_ops 注册 _C_gsa；vllm-ascend 注册题目指定的 _C_ascend 原始入口。
    import gsa_ops  # noqa: F401
    import vllm_ascend  # noqa: F401

    if not hasattr(torch.ops._C_gsa, "npu_kv_quant_sparse_flash_attention_gsa"):
        raise RuntimeError("未注册 _C_gsa.npu_kv_quant_sparse_flash_attention_gsa")
    if not hasattr(torch.ops._C_ascend, "npu_kv_quant_sparse_flash_attention"):
        raise RuntimeError(
            "未注册 _C_ascend.npu_kv_quant_sparse_flash_attention。"
            "本测试不会静默改用 _vllm 或 torch_npu 的其他版本。"
        )
    return (
        torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention,
        torch.ops._C_gsa.npu_kv_quant_sparse_flash_attention_gsa,
    )


def make_common_kwargs(args, inputs):
    query, kv, indices, seq_q, seq_kv, block_table = inputs
    return {
        "query": query,
        "key": kv,
        "value": kv,
        "sparse_indices": indices,
        "scale_value": args.scale_value,
        "key_quant_mode": 2,
        "value_quant_mode": 2,
        "key_dequant_scale": None,
        "value_dequant_scale": None,
        "block_table": block_table,
        "actual_seq_lengths_query": seq_q,
        "actual_seq_lengths_kv": seq_kv,
        "sparse_block_size": 1,
        "layout_query": "TND",
        "layout_kv": "PA_BSND",
        "sparse_mode": 3,
        "pre_tokens": INT64_MAX,
        "next_tokens": INT64_MAX,
        "attention_mode": 2,
        "quant_scale_repo_mode": 1,
        "tile_size": 128,
        "rope_head_dim": 64,
        "return_softmax_lse": False,
    }


def normalize_outputs(result, operator_name):
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise RuntimeError(f"{operator_name} 应返回三个 Tensor，实际为 {type(result)!r}")
    if any(not isinstance(tensor, torch.Tensor) for tensor in result):
        raise RuntimeError(f"{operator_name} 的返回值中包含非 Tensor 对象")
    return tuple(tensor.detach().cpu() for tensor in result)


def compare_tensor(original, gsa):
    result = {
        "original_shape": list(original.shape),
        "gsa_shape": list(gsa.shape),
        "original_dtype": str(original.dtype),
        "gsa_dtype": str(gsa.dtype),
        "equal": False,
        "mismatches": None,
        "max_abs_diff": None,
    }
    if original.shape != gsa.shape or original.dtype != gsa.dtype:
        return result

    result["equal"] = torch.equal(original, gsa)
    if original.numel() == 0:
        result["mismatches"] = 0
        result["max_abs_diff"] = 0.0
        return result

    # NaN 在 != 下仍为 True，因此不会被漏计。
    result["mismatches"] = int((original != gsa).sum().item())
    result["max_abs_diff"] = float(
        (original.float() - gsa.float()).abs().max().item()
    )
    return result


def check_one_batch(args, batch_size, original_op, gsa_op):
    inputs = make_inputs(args, batch_size, args.device)
    kwargs = make_common_kwargs(args, inputs)

    original = normalize_outputs(original_op(**kwargs), "原始算子")
    gsa = normalize_outputs(gsa_op(**kwargs), "GSA 算子")
    torch.npu.synchronize()

    output_results = {
        name: compare_tensor(original_tensor, gsa_tensor)
        for name, original_tensor, gsa_tensor in zip(OUTPUT_NAMES, original, gsa)
    }
    passed = all(item["equal"] for item in output_results.values())
    row = {"bs": batch_size, "pass": passed, "outputs": output_results}

    attention = output_results["attention_out"]
    print(
        "[check] bs=%-3d %s mismatches=%s max_abs=%s"
        % (
            batch_size,
            "PASS" if passed else "FAIL",
            attention["mismatches"],
            attention["max_abs_diff"],
        )
    )
    for name in OUTPUT_NAMES[1:]:
        item = output_results[name]
        if not item["equal"]:
            print(
                "[check] bs=%d %s mismatch: original=%s/%s gsa=%s/%s"
                % (
                    batch_size,
                    name,
                    item["original_shape"],
                    item["original_dtype"],
                    item["gsa_shape"],
                    item["gsa_dtype"],
                )
            )
    return row


def main(argv=None):
    args = parse_args(argv)
    original_op, gsa_op = load_operators()
    print(
        "[config] bs=%s dtype=%s gsize=%d kv_len=%d sparse=%d valid=%d seed=%d"
        % (
            ",".join(str(bs) for bs in args.bs),
            args.dtype,
            args.gsize,
            args.kv_len,
            args.sparse_count,
            args.valid_count if args.valid_count > 0 else args.sparse_count,
            args.seed,
        )
    )
    print("[criterion] torch.equal；rtol=0、atol=0；三个输出均参与比较")

    rows = []
    for batch_size in args.bs:
        rows.append(check_one_batch(args, batch_size, original_op, gsa_op))

    failures = [row["bs"] for row in rows if not row["pass"]]
    report = {
        "criterion": "torch.equal",
        "batch_sizes": list(args.bs),
        "failures": failures,
        "results": rows,
    }
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[report] {output_path}")

    if failures:
        print("[result] FAIL，未通过 batch size: " + ",".join(map(str, failures)))
        return 1
    print("[result] PASS：所有 batch size 的三个输出均逐元素一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
