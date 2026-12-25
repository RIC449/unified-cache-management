# GSA KV Quant Sparse Flash Attention 使用手册

## 1. 适用范围

本文说明独立 GSA 算子的构建、调用和测试方法：

```text
torch.ops._C_gsa.npu_kv_quant_sparse_flash_attention_gsa
```

用于无损对比的原始算子入口是：

```text
torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention
```

本文重点覆盖生产使用的 **MLA-absorb + 量化 packed KV + 稀疏 TopK** 路径，而不是通用 dense attention。接口定义以 `ops/torch_binding.cpp` 为准，平台校验以对应 `op_host/*tiling.cpp` 为准。

> 当前生产配置为 `TND query + PA_BSND KV + sparse_mode=3 + attention_mode=2 + COMBINE scale`。schema 中出现某个参数，不代表所有取值都已经在生产环境验证。本文新增的对比与性能程序尚未在 NPU 上运行，不能预先宣称无损或给出实测加速比。

## 2. 组成与平台

构建过程包含两部分，二者缺一不可：

1. AscendC kernel 和 ACLNN 接口，安装为 GSA vendor custom ops；
2. `gsa_ops` Python wheel，负责注册 `torch.ops._C_gsa` binding。

| 平台 | SoC 构建参数 | Query/输出 | 生产 KV 类型 | 说明 |
|---|---|---|---|---|
| A2 | `ascend910b` | FP16/BF16 | INT8 | 源码目标平台 |
| A3 | `ascend910_93` | FP16/BF16 | INT8 | kernel 构建已验证 |
| A5 | `ascend950` | FP16/BF16 | INT8、FP8 E4M3、HiFloat8 | kernel 构建已验证；原始对照入口是否可用取决于运行环境 |

共同约束和推荐值：

- 稀疏索引宽度 `K = sparse_indices.shape[-1] <= 8192`，这里包含尾部 padding，不只是有效索引数；
- 生产 MLA-absorb 使用 `query D=576 = 512 nope + 64 rope`，输出 `D=512`；
- `key_quant_mode=value_quant_mode=2`，即 per-tile 量化；
- 生产固定 `quant_scale_repo_mode=1`、`tile_size=128`、`rope_head_dim=64`；
- 生产固定 `sparse_block_size=1`。源码中 A2/A3 INT8 还允许 `{1,2,4,8,16}`，A5 路径按 `1` 使用；非 1 配置不属于本文测试覆盖范围；
- NoPE/`rope_head_dim=0` 不作为本文已验证能力。

## 3. 构建与安装

准备与目标设备匹配的 CANN、torch/torch_npu、vllm-ascend 和编译环境，并从仓库根目录执行：

```bash
cd ucm/sandbox/sparse/gsav2/ops

# A3：编译并安装 .run 和 wheel
bash build.sh a3 install

# A2
bash build.sh a2 install

# A5
bash build.sh a5 install
```

其他常用命令：

```bash
# 仅编译，不安装
bash build.sh a3

# 已安装匹配平台的 .run，仅重新构建并安装 Python wheel
bash build.sh whl install
```

完整构建会依次执行：

```text
ascend/build_ops.sh
  -> ascend/output/GSA-custom_ops*.run
  -> ascend/install.sh
  -> setup_wheel.py
  -> dist/gsa_ops*.whl
  -> pip install
```

只安装 wheel 不会安装自定义 kernel/aclnn；只安装 `.run` 也不会注册 Python `torch.ops._C_gsa` 入口。

安装后可由用户自行检查注册状态：

```python
import torch
import torch_npu
import gsa_ops  # noqa: F401，导入即执行 TORCH_LIBRARY 注册

assert torch.npu.is_available()
assert hasattr(torch.ops._C_gsa, "npu_kv_quant_sparse_flash_attention_gsa")
```

## 4. Python 接口

推荐使用关键字参数，避免 optional 参数顺序造成误调用：

```python
attention_out, softmax_max, softmax_sum = (
    torch.ops._C_gsa.npu_kv_quant_sparse_flash_attention_gsa(
        query=query,
        key=key,
        value=value,
        sparse_indices=sparse_indices,
        scale_value=scale_value,
        key_quant_mode=2,
        value_quant_mode=2,
        key_dequant_scale=None,
        value_dequant_scale=None,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        sinks=None,
        actual_sparse_lengths=None,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        pre_tokens=9223372036854775807,
        next_tokens=9223372036854775807,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        return_softmax_lse=False,
    )
)
```

返回值为三元组：

| 返回值 | 类型 | 说明 |
|---|---|---|
| `attention_out` | 与 query 相同的 FP16/BF16 | MLA-absorb 输出，最后一维为 512 |
| `softmax_max` | FLOAT | 当前 `return_softmax_lse=False` 时为空占位 Tensor |
| `softmax_sum` | FLOAT | 当前 `return_softmax_lse=False` 时为空占位 Tensor |

**当前 Python binding 不支持把 `return_softmax_lse=True` 当作可用功能。** binding 固定把后两个输出创建为空 Tensor；生产路径也只使用 `False`。需要 LSE 时必须先补齐 binding 的输出分配并重新做数值验证。

## 5. 输入 Tensor 与布局

### 5.1 Query

生产 decode 的 TND 输入为：

```text
query: [T, G, 576]
```

- `T` 是本批所有 query token 数；每请求一个 decode token 时 `T=B`；
- `G` 是每个 KV group 对应的 query head 数，现有测试默认 `G=32`；
- 前 512 维是 nope，后 64 维是 rope；
- `actual_seq_lengths_query` 是长度为 `B` 的 INT32 **前缀和**，不是每请求长度数组；decode 每请求一个 token 时为 `[1, 2, ..., B]`，最后一个元素必须等于 `T`。

vLLM 生产 patch 中的 query 构造方式是：

```python
query = torch.cat([ql_nope, q_pe], dim=-1).contiguous()
```

### 5.2 Packed KV 与 Page Attention

生产 INT8 COMBINE 模式下，`key` 和 `value` 指向同一个 packed Tensor：

```text
key = value: [numBlocks, 128, 1, 656]
```

每个 token 的 656 字节布局为：

| 字节区间 | 内容 |
|---|---|
| `[0, 512)` | 512 维 INT8 nope KV |
| `[512, 640)` | 64 维 FP16/BF16 rope，共 128 字节 |
| `[640, 656)` | 4 个 FP32 per-tile dequant scale，共 16 字节 |

4 个 scale 各对应 nope 的 128 维。`tile_size=128` 与 packed scale 粒度及 PA block 大小配套使用。

`block_table` 为 INT32：

```text
block_table: [B, maxBlocksPerRequest]
```

逻辑 token `i` 通过 `block_table[b, i // 128]` 找到物理块，再使用 `i % 128` 找到块内行。所有会被索引访问的 block id 必须有效，`actual_seq_lengths_kv[b]` 不能超过该请求可寻址的逻辑 KV 长度。

FP8/HiFloat8 的具体 packed 表示应以 A5 生产 cache 构造和对应 tiling 校验为准，不能直接套用上述 INT8 示例。

### 5.3 Sparse Indices

TND decode 下：

```text
sparse_indices: INT32 [T, 1, K]
```

- 有效项是逻辑 KV token index；
- 有效索引必须构成从 0 开始的**稠密前缀**；
- 无效尾部使用 `-1` padding；
- 不能把有效索引穿插在 `-1` 后面；
- `K <= 8192`，并且有效索引必须落在对应请求的 KV 范围内。

### 5.4 可选长度和 scale

| 参数 | 类型/形状 | 使用说明 |
|---|---|---|
| `actual_seq_lengths_query` | INT32 `[B]` | TND 前缀和 |
| `actual_seq_lengths_kv` | INT32 `[B]` | 每请求逻辑 KV 长度 |
| `actual_sparse_lengths` | INT32 `[B]` | 每请求有效稀疏前缀长度；`0` 可表示 padding 请求跳过，正数表示有效前缀长度 |
| `key_dequant_scale` | 可选 Tensor | COMBINE 生产路径传 `None` |
| `value_dequant_scale` | 可选 Tensor | COMBINE 生产路径传 `None` |
| `sinks` | 可选 FLOAT Tensor | schema/kernel 暴露该输入，但本文生产配置和对比测试均传 `None` |

`actual_sparse_lengths=None` 表示不启用额外的每请求有效长度裁剪。传入时必须与 batch 行号严格对应；不能在请求已重排而长度数组未同步重排时复用。直接 original/GSA 无损对比默认传 `None`，保证两边执行相同的稀疏索引语义。

## 6. 属性说明

| 参数 | 生产值 | 含义 |
|---|---:|---|
| `scale_value` | 通常为 `1/sqrt(576)` | QK 点积缩放 |
| `key_quant_mode` | `2` | key per-tile 量化 |
| `value_quant_mode` | `2` | value per-tile 量化 |
| `sparse_block_size` | `1` | 稀疏索引粒度 |
| `layout_query` | `"TND"` | query 布局 |
| `layout_kv` | `"PA_BSND"` | paged KV 布局 |
| `sparse_mode` | `3` | 稀疏 TopK/因果模式 |
| `pre_tokens` | `INT64_MAX` | mode 3 下由内核语义处理 |
| `next_tokens` | `INT64_MAX` | mode 3 下由内核语义处理 |
| `attention_mode` | `2` | MLA-absorb；虽然 schema 默认值是 0，当前 host 强校验要求显式使用 2 |
| `quant_scale_repo_mode` | `1` | COMBINE，scale 位于 packed KV 内 |
| `tile_size` | `128` | packed per-tile scale 粒度 |
| `rope_head_dim` | `64` | rope 维度 |
| `return_softmax_lse` | `False` | 当前唯一推荐的生产设置 |

独立 `key_dequant_scale/value_dequant_scale` 不等于 COMBINE packed scale。本文不覆盖独立 scale 路径，调用时不要同时假定两套 scale 会叠加生效。

## 7. 无损对比程序

文件：

```text
ut/bench_gsa_vs_original.py
```

从仓库根目录由用户自行运行：

```bash
python ucm/sandbox/sparse/gsav2/ut/bench_gsa_vs_original.py
```

默认覆盖：

```text
BS = 4, 8, 16, 32, 64, 128
```

两个算子共享完全相同的输入和公共参数：TND decode query、PA_BSND INT8 packed KV、`sparse_mode=3`、`attention_mode=2`、per-tile COMBINE scale、`tile_size=128`、`rope_head_dim=64`。为了隔离接口差异，直接算子对比不向 GSA 传 `actual_sparse_lengths`。

严格判据：

- shape 和 dtype 必须一致；
- `attention_out`、`softmax_max`、`softmax_sum` 均参与检查；
- 使用 `torch.equal`，不设置 `rtol/atol`；
- 任一元素不同即该 BS 失败，同时报告 mismatch 数和最大绝对误差；
- 某个 BS 失败后仍继续扫描其他 BS，最终以非零退出码汇总失败。

其他示例：

```bash
# FP16 + 随机 packed scale
python ucm/sandbox/sparse/gsav2/ut/bench_gsa_vs_original.py \
  --dtype fp16 --random-scale

# 尾部 -1 padding：K=5120，有效前缀 2048
python ucm/sandbox/sparse/gsav2/ut/bench_gsa_vs_original.py \
  --sparse-count 5120 --valid-count 2048

# 保存逐 BS、逐输出 JSON
python ucm/sandbox/sparse/gsav2/ut/bench_gsa_vs_original.py \
  --output-json /tmp/gsa_accuracy.json
```

注意：

- 这是真实 NPU 程序，不能用 pytest 收集；`ut/conftest.py` 会 mock 两个算子命名空间；
- 程序要求题目指定的原始入口真实存在，不会改用 `_vllm` 或 `torch_npu` 的其他版本；
- 默认检验生产自动 kernel 路径。如果浮点归约顺序不同，即使数学结果接近，也不能称为逐元素无损；可在额外诊断中固定 splitKV 等配置，但不能用宽松容差替代本测试结论。

## 8. FULL_DECODE_ONLY 性能程序

文件：

```text
ut/bench_gsa_full_decode_only.py
ut/gsa_full_decode_plugin.py
```

前置条件：

- 已安装 `gsa_ops`；
- 已安装本仓库与运行版本匹配的 GSA/UCM vLLM 补丁；
- 模型支持该 GSA sparse 路径；
- UCM 配置文件有效；
- original worker 必须能注册并执行精确的 `_C_ascend.npu_kv_quant_sparse_flash_attention` 入口。

基本用法：

```bash
python ucm/sandbox/sparse/gsav2/ut/bench_gsa_full_decode_only.py \
  --model /path/to/model
```

长上下文、多卡示例：

```bash
python ucm/sandbox/sparse/gsav2/ut/bench_gsa_full_decode_only.py \
  --model /path/to/model \
  --tensor-parallel-size 2 \
  --prompt-tokens 65530 \
  --max-model-len 131072 \
  --rounds 5 \
  --decode-steps 64 \
  --output-json /tmp/gsa_decode_perf.json
```

### 8.1 测量方法

- 图模式为 vLLM `FULL_DECODE_ONLY`，不是 TorchAir `reduce-overhead`；
- 默认 `cudagraph_capture_sizes=[4,8,16,32,64,128]`，与测试 BS 一致；
- original 和 GSA 分别在独立 worker 进程中运行，顺序执行；
- worker 在任何 `vllm` 导入前自动设置 `ENABLE_SPARSE=true`、`ENABLE_UCM_PATCH=1`、`ENABLE_GSA_PATCH=1` 和 `UCM_SPARSE_GSA_ENABLE=1`，并传递给 EngineCore/子进程；
- 每个 worker 复用一个真实 `LLM`，通过公开 `llm.generate()` 驱动 V1 EngineCore，依次扫描 BS，不使用 V0 的手动 `LLMEngine.step()` 接口；
- 每个 BS 先执行完整预热轮，再执行默认 3 个测量轮；
- 测试 plugin 在 scheduler 调用前按 `num_computed_tokens < num_prompt_tokens` 标记含 prefill 的请求，再在 EngineCore 的 executor 层检查真实 `scheduler_output`：仅当已调度请求数等于目标 BS、每请求恰好调度 1 个 token、明确不含 prefill、且没有 speculative token 时，才记录 `execute_model` 时延；标记缺失时按 prefill 拒绝；
- prefill、最后一个 chunk 只有 1 token 的 mixed prefill、部分请求已结束的较小尾 batch 和其他 BS 的 decode step 全部排除；每个实际 `NPUWorker` rank 内同步 NPU，executor 外层还等待 MultiprocExecutor 的所有 worker RPC 返回；
- 固定 prompt 长度并设置 `ignore_eos=True`。生成预算包含混合 prefill 期间提前 decode 的余量，程序完成整轮请求后只选取足量 full-BS 纯 decode 样本；样本不足会直接失败，不会用其他 batch 补齐；
- 禁用 prefix caching，不启用 MTP/投机解码；
- 每轮原始 step 样本、实际 token 数、被丢弃样本数、均值、min/max 和吞吐都会写入 JSON。

这里的 `decode_tokens_per_s` 是纯 decode `execute_model` 的实际调度 token 吞吐，包含模型 executor 和同步开销，不包含 scheduler/前端请求处理，也不是单独 QSFA kernel 的算子吞吐。

### 8.2 后端一致性

测试专用 plugin 通过临时 `vllm.general_plugins` entry point 注入，benchmark 结束后临时目录自动删除，不修改生产 patch。

两个后端只替换 adaptor 中的 QSFA 方法：

- 相同的 query 拼接、packed KV、公共属性和模型配置；
- GSA 调用 `_C_gsa.npu_kv_quant_sparse_flash_attention_gsa`，并传 `actual_sparse_lengths`；
- original 调用 `_C_ascend.npu_kv_quant_sparse_flash_attention`，该接口没有 `actual_sparse_lengths`；
- 其他 GSA/UCM 算法、Indexer、cache 和调度路径保持一致。

因此性能对比包含 GSA 有效稀疏长度优化的收益，而直接精度对比不传该参数，两项测试的目的不同。

### 8.3 结果判读

输出的加速比定义为：

```text
speedup = original mean decode step latency / GSA mean decode step latency
```

- `>1`：GSA 时延更低；
- `<1`：GSA 更慢；
- 必须结合每轮原始样本和 min/max 检查稳定性，不能只看单个均值；
- worker 失败时程序直接终止，不生成误导性对比；
- v0.30/v0.32 等环境若没有指定原始入口，应视为环境不满足对照条件，不能替换成其他 API 后仍称为同一 original 对比。

## 9. 常见问题

### `torch.ops._C_gsa` 不存在

确认当前 Python 环境安装了本次构建的 wheel，并在调用前执行 `import gsa_ops`。

### 找不到 GSA aclnn 符号或 custom op library

确认与 SoC 匹配的 `.run` 已安装，且当前 CANN vendor 配置能加载 GSA custom ops。只执行 `build.sh whl install` 不会安装 kernel。

### host 报 `attention_mode` 不合法

显式设置 `attention_mode=2`，不要依赖 schema 的默认值 0。

### TND 长度或输出形状异常

检查 `actual_seq_lengths_query` 是否为前缀和、末项是否等于 `T`，以及 query 最后一维是否为 576、rope 是否为 64。

### 稀疏结果异常或越界

检查有效索引是否全部位于稠密前缀、尾部是否仅含 `-1`、索引是否小于对应 KV 长度，以及 block table 是否覆盖所有被访问 token。

### `actual_sparse_lengths` 导致 batch 对不上

确认数组按当前算子输入 batch 行号排列。请求 swap/reorder 后必须同步重排；prefill 或无法保证对应关系时传 `None`。

### 原始对照入口不存在

检查 vllm-ascend 版本及其 C++ 扩展注册。测试程序会明确失败，不会静默更换原始算子。

## 10. 相关源码

```text
ops/torch_binding.cpp                         Python schema 和输出分配
ops/ascend/kv_quant_sparse_flash_attention_gsa/  GSA host/kernel
ops/build.sh                                  kernel + wheel 构建安装
ut/bench_splitkv_gsa.py                       生产 packed 输入生成与 splitKV 基准
ut/bench_gsa_vs_original.py                   六种 BS 的逐元素无损对比
ut/bench_gsa_full_decode_only.py              FULL_DECODE_ONLY 纯 decode 性能对比
ut/gsa_full_decode_plugin.py                  测试专用 original/GSA 后端切换
```
