# -*- coding: utf-8 -*-
"""真实 vLLM FULL_DECODE_ONLY 下比较 original/GSA 的纯 decode 性能。

直接运行，不能由 pytest 收集。父进程顺序启动两个独立 worker，分别运行
original 和 GSA，避免引擎/NPU 状态相互污染。每个 worker 复用一个引擎，依次测试
bs=4,8,16,32,64,128，通过公开 llm.generate() 驱动 V1 EngineCore。

测试 plugin 在 executor 层读取 scheduler_output，仅当目标 BS 的请求各调度一个普通
decode token 时记录 execute_model 时延；prefill、混合 step、spec decode 和较小尾
batch 均不进入结果。

示例（仅说明用法，需自行在 NPU 环境执行）：
    python ut/bench_gsa_full_decode_only.py --model /path/to/model
    python ut/bench_gsa_full_decode_only.py --model /path/to/model \
        --tensor-parallel-size 2 --prompt-tokens 65530 --max-model-len 131072 \
        --rounds 5 --decode-steps 64 --output-json /tmp/gsa_decode_perf.json

依赖：已安装 gsa_ops、vllm-ascend 和本仓库对应版本的 GSA/UCM 补丁。
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

BATCH_SIZES = (4, 8, 16, 32, 64, 128)
UT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_UCM_CONFIG = (
    REPO_ROOT / "ucm/sandbox/sparse/gsav2/script/ucm_config_example.yaml"
)


def parse_batch_sizes(value):
    try:
        batch_sizes = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("batch size 必须是逗号分隔的整数") from exc
    if not batch_sizes or any(bs <= 0 for bs in batch_sizes):
        raise argparse.ArgumentTypeError("batch size 必须是正整数")
    return batch_sizes


def generation_token_budget(args, batch_size, decode_steps):
    """给混合 prefill 期间的提前 decode 留余量，之后只选 full-BS decode 样本。"""
    chunks_per_request = math.ceil(args.prompt_tokens / args.max_num_batched_tokens)
    prefill_slack = 2 * (batch_size * chunks_per_request + batch_size) + 16
    return decode_steps + prefill_slack


def required_max_model_len(args):
    decode_steps = max(args.decode_steps, args.warmup_decode_steps)
    generation = max(
        generation_token_budget(args, batch_size, decode_steps)
        for batch_size in args.bs
    )
    return args.prompt_tokens + generation + 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--bs", type=parse_batch_sizes, default=BATCH_SIZES)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=0)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--warmup-decode-steps", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--distributed-executor-backend", default="mp")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--quantization", default="ascend")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--ucm-config", default=str(DEFAULT_UCM_CONFIG))
    parser.add_argument("--output-json", default="")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--backend", choices=("original", "gsa"), default="gsa", help=argparse.SUPPRESS
    )
    parser.add_argument("--worker-output", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    positive_fields = (
        "prompt_tokens",
        "rounds",
        "decode_steps",
        "warmup_decode_steps",
        "tensor_parallel_size",
        "max_num_batched_tokens",
        "block_size",
    )
    if any(getattr(args, name) <= 0 for name in positive_fields):
        parser.error("prompt/decode/rounds/并行度等数量参数必须为正整数")
    if args.prompt_tokens < 2:
        parser.error("prompt-tokens 至少为 2，避免把单 token prefill 误判为 decode")
    if args.warmup_rounds < 0:
        parser.error("warmup-rounds 不能为负数")
    required_length = required_max_model_len(args)
    if args.max_model_len == 0:
        args.max_model_len = required_length
    elif args.max_model_len < required_length:
        parser.error(
            f"max-model-len 至少为 {required_length}，需包含 prompt、测量 decode "
            "以及混合 prefill 期间的生成余量"
        )
    return args


def configure_benchmark_environment(env=None):
    """必须赶在 worker 内任何 vllm/UCM import 之前设置。"""
    target = os.environ if env is None else env
    target.update(
        {
            "ENABLE_SPARSE": "true",
            "ENABLE_UCM_PATCH": "1",
            "ENABLE_GSA_PATCH": "1",
            "UCM_SPARSE_GSA_ENABLE": "1",
        }
    )


def create_plugin_distribution(parent):
    """运行时创建临时 entry point，benchmark 结束后整个目录自动删除。"""
    distribution = Path(parent) / "gsa_full_decode_bench-0.0.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text(
        "Metadata-Version: 2.1\n"
        "Name: gsa-full-decode-bench\n"
        "Version: 0.0.0\n",
        encoding="utf-8",
    )
    (distribution / "entry_points.txt").write_text(
        "[vllm.general_plugins]\n"
        "gsa_full_decode_bench = gsa_full_decode_plugin:register\n",
        encoding="utf-8",
    )


def build_llm(args):
    import torch  # noqa: F401
    import torch_npu  # noqa: F401
    from vllm import LLM
    from vllm.config import KVTransferConfig

    ucm_config = Path(args.ucm_config).resolve()
    if not ucm_config.is_file():
        raise FileNotFoundError(f"UCM 配置不存在：{ucm_config}")

    kv_transfer_config = KVTransferConfig(
        kv_connector="UCMConnector",
        kv_connector_module_path="ucm.integration.vllm.ucm_connector",
        kv_role="kv_both",
        kv_connector_extra_config={"UCM_CONFIG_FILE": str(ucm_config)},
    )
    engine_kwargs = {
        "model": args.model,
        "kv_transfer_config": kv_transfer_config,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "block_size": args.block_size,
        "max_num_seqs": max(args.bs),
        "seed": args.seed,
        "distributed_executor_backend": args.distributed_executor_backend,
        "tensor_parallel_size": args.tensor_parallel_size,
        "trust_remote_code": True,
        "async_scheduling": False,
        "enable_prefix_caching": False,
        "compilation_config": {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": list(args.bs),
            "pass_config": {"fuse_minimax_qk_norm": False},
        },
        "additional_config": {
            "pa_shape_list": [48, 64, 72, 80],
            "fuse_muls_add": True,
            "multistream_overlap_shared_expert": True,
            "ascend_compilation_config": {"enable_npugraph_ex": True},
            "enable_mlapo": True,
            "enable_sparse_sfa_c8": True,
            "enable_sparse_li_c8": True,
            "ascend_fusion_config": {"fusion_ops_gmmswigluquant": False},
        },
        "enable_expert_parallel": True,
        # 不启用 MTP/投机解码，plugin 也会拒绝含 speculative token 的样本。
    }
    if args.quantization and args.quantization.lower() != "none":
        engine_kwargs["quantization"] = args.quantization
    return LLM(**engine_kwargs)


def read_decode_samples(sample_path):
    if not sample_path.is_file():
        raise RuntimeError(
            f"没有 decode 样本文件 {sample_path}；请检查 general plugin 是否在 EngineCore 加载"
        )
    samples = []
    for line_number, line in enumerate(
        sample_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"样本文件损坏：{sample_path}:{line_number}"
            ) from exc
        if record.get("elapsed_ms", 0) <= 0:
            raise RuntimeError(f"样本时延非正数：{sample_path}:{line_number}")
        samples.append(record)
    return samples


def run_one_case(llm, args, sample_path, batch_size, decode_steps):
    from vllm import SamplingParams

    max_tokens = generation_token_budget(args, batch_size, decode_steps)
    token_ids = [1] * args.prompt_tokens
    prompts = [
        {"prompt_token_ids": token_ids.copy()} for _ in range(batch_size)
    ]
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        ignore_eos=True,
        seed=args.seed,
    )

    # EngineCore plugin 按 append 写 JSONL；generate 返回后本轮写入已全部完成。
    sample_path.write_text("", encoding="utf-8")
    llm.generate(prompts, sampling_params, use_tqdm=False)
    all_samples = read_decode_samples(sample_path)
    full_batch_samples = [
        record
        for record in all_samples
        if record.get("batch_size") == batch_size
        and record.get("num_tokens") == batch_size
    ]
    if len(full_batch_samples) < decode_steps:
        raise RuntimeError(
            f"BS={batch_size} 仅获得 {len(full_batch_samples)}/{decode_steps} 个 "
            "full-BS 纯 decode 样本；不会使用混合 prefill 或较小尾 batch 补齐。"
            "请检查调度配置或增大 max-model-len/生成余量。"
        )

    selected = full_batch_samples[:decode_steps]
    step_ms = [float(record["elapsed_ms"]) for record in selected]
    elapsed_ms = sum(step_ms)
    total_tokens = sum(int(record["num_tokens"]) for record in selected)
    return {
        "generation_max_tokens": max_tokens,
        "decode_samples_seen": len(all_samples),
        "full_batch_samples_seen": len(full_batch_samples),
        "discarded_full_batch_samples": len(full_batch_samples) - len(selected),
        "call_ids": [record["call_id"] for record in selected],
        "step_ms": step_ms,
        "mean_step_ms": statistics.fmean(step_ms),
        "tokens": total_tokens,
        "decode_tokens_per_s": total_tokens / (elapsed_ms / 1000.0),
    }


def aggregate_rounds(batch_size, rounds):
    samples = [sample for row in rounds for sample in row["step_ms"]]
    elapsed_s = sum(samples) / 1000.0
    total_tokens = sum(row["tokens"] for row in rounds)
    return {
        "bs": batch_size,
        "rounds": len(rounds),
        "samples": len(samples),
        "mean_step_ms": statistics.fmean(samples),
        "min_step_ms": min(samples),
        "max_step_ms": max(samples),
        "decode_tokens_per_s": total_tokens / elapsed_s,
    }


def run_worker(args):
    if not args.worker_output:
        raise ValueError("worker 模式必须提供 --worker-output")
    configure_benchmark_environment()
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    worker_output = Path(args.worker_output)
    sample_path = worker_output.with_suffix(".samples.jsonl")
    os.environ["GSA_QSFA_BENCH_SAMPLES"] = str(sample_path)

    print(
        f"[worker] backend={args.backend} bs={args.bs} rounds={args.rounds} "
        f"decode_steps={args.decode_steps}",
        flush=True,
    )
    llm = build_llm(args)
    results = []
    try:
        for batch_size in args.bs:
            for _ in range(args.warmup_rounds):
                run_one_case(
                    llm,
                    args,
                    sample_path,
                    batch_size,
                    args.warmup_decode_steps,
                )
            rounds = []
            for round_index in range(args.rounds):
                row = run_one_case(
                    llm, args, sample_path, batch_size, args.decode_steps
                )
                rounds.append(row)
                print(
                    "[sample] backend=%s bs=%d round=%d mean_step=%.3f ms "
                    "throughput=%.1f tok/s"
                    % (
                        args.backend,
                        batch_size,
                        round_index,
                        row["mean_step_ms"],
                        row["decode_tokens_per_s"],
                    ),
                    flush=True,
                )
            results.append(
                {
                    **aggregate_rounds(batch_size, rounds),
                    "raw_rounds": rounds,
                }
            )
    finally:
        # worker 随即退出，由进程销毁释放引擎及全部 NPU 资源。
        del llm

    report = {
        "backend": args.backend,
        "config": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in vars(args).items()
        },
        "results": results,
    }
    worker_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def print_comparison(original_report, gsa_report):
    original_rows = {row["bs"]: row for row in original_report["results"]}
    gsa_rows = {row["bs"]: row for row in gsa_report["results"]}
    if original_rows.keys() != gsa_rows.keys():
        raise RuntimeError("original/GSA 的 batch size 集合不一致")
    comparisons = []
    print("\n===== FULL_DECODE_ONLY 纯 decode（多轮全部 step 汇总） =====")
    print("BS   original ms   GSA ms   加速比   original tok/s   GSA tok/s")
    for batch_size in original_rows:
        original = original_rows[batch_size]
        gsa = gsa_rows[batch_size]
        speedup = original["mean_step_ms"] / gsa["mean_step_ms"]
        print(
            "%-4d %12.3f %8.3f %8.3f %16.1f %12.1f"
            % (
                batch_size,
                original["mean_step_ms"],
                gsa["mean_step_ms"],
                speedup,
                original["decode_tokens_per_s"],
                gsa["decode_tokens_per_s"],
            )
        )
        comparisons.append(
            {
                "bs": batch_size,
                "original_mean_step_ms": original["mean_step_ms"],
                "gsa_mean_step_ms": gsa["mean_step_ms"],
                "speedup_original_over_gsa": speedup,
                "original_decode_tokens_per_s": original["decode_tokens_per_s"],
                "gsa_decode_tokens_per_s": gsa["decode_tokens_per_s"],
            }
        )
    return comparisons


def run_parent(args, raw_argv):
    with tempfile.TemporaryDirectory(prefix="gsa-full-decode-bench-") as temp_dir:
        create_plugin_distribution(temp_dir)
        reports = {}
        for backend in ("original", "gsa"):
            worker_output = Path(temp_dir) / f"{backend}.json"
            env = os.environ.copy()
            configure_benchmark_environment(env)
            env["PYTHONHASHSEED"] = str(args.seed)
            python_paths = [temp_dir, str(UT_DIR)]
            if env.get("PYTHONPATH"):
                python_paths.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = os.pathsep.join(python_paths)
            env["GSA_QSFA_BENCH_BACKEND"] = backend
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                *raw_argv,
                "--worker",
                "--backend",
                backend,
                "--worker-output",
                str(worker_output),
            ]
            completed = subprocess.run(command, cwd=REPO_ROOT, env=env, check=False)
            if completed.returncode != 0:
                raise RuntimeError(
                    f"{backend} worker 失败，退出码 {completed.returncode}；不生成误导性对比"
                )
            reports[backend] = json.loads(worker_output.read_text(encoding="utf-8"))

    comparisons = print_comparison(reports["original"], reports["gsa"])
    final_report = {
        "mode": "FULL_DECODE_ONLY",
        "timing_scope": (
            "executor.execute_model；目标 BS 全部请求各调度一个普通 decode token，"
            "排除 prefill、混合 step、spec decode 和较小尾 batch"
        ),
        "original": reports["original"],
        "gsa": reports["gsa"],
        "comparison": comparisons,
    }
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[report] {output_path}")
    return 0


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    if args.worker:
        run_worker(args)
        return 0
    return run_parent(args, raw_argv)


if __name__ == "__main__":
    sys.exit(main())
