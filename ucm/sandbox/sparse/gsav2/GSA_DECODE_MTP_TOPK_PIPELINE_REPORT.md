# GSA decode + MTP topk/prefetch/swap 链路分析报告

> 分析基线：当前工作区 v0.32 代码。
>
> 重点路径：正常 decode、固定 MTP 宽度、LRU 窗口。固定 Q 已作为入口契约校验；动态 Q、indexer-offload、异步失败等作为不支持场景或剩余风险单独讨论。

## ① 链路分析

### 1. 核心结论：这是跨轮流水线，不是同轮 a→f

实际时间顺序为：

```text
第 N−1 轮异步 prefetch 完成
        ↓
第 N 轮 forward 前：交换双 buffer、PreSwapTokens 追加最近 token   e
        ↓
第 N 轮 forward：保存当前原生 topk，并合并上一轮宽表供本轮 SFA   a/f
        ↓
第 N 轮采样后：按 rec_result 选列并提交异步 prefetch              b/c
        ↓
C++ worker 发布 topk 结果并加载/scatter KV                       d
        ↓
第 N+1 轮重复 e
```

即：**第 N 轮 SFA 消费的是第 N−1 轮预取结果；第 N 轮原生 topk 用于生成第 N+1 轮的预取结果。**不能理解为“同轮先提交 prefetch，再由同轮 SFA 立即消费”。

### 2. 下标域和关键张量

设：

- `B`：原 batch 请求数，包含非 GSA 请求。
- `R`：参与 GSA 的紧凑请求数。
- `q = num_spec_tokens`：每个请求的 MTP token 数。
- `T`：flatten 后的原 batch token 行数。
- `K = topk_layer_num`：独立 topk buffer 层数。
- `S = SPA_TOKENS_LEN`：默认 5120。
- 原生 topk 宽度为 `DEFAULT_TOPK_LEN=2048`。

| 下标 | 语义 | 使用位置 |
|---|---|---|
| `index_in_batch` | 请求在原 batch 中的位置，包含短请求和非 GSA 请求 | `rec_result`、block table、`actual_sparse_lengths` |
| `compact_req` | 仅包含 GSA 请求的紧凑下标 | `select_gsa_prefetch_topk`、C++ batch |
| `query_locals` | 原 token 行前缀和，长度 `B+1` | 求每个请求的原 token 行范围 |
| `swapRange/swap_pairs` | 紧凑 swap 行的半开区间 | C++ `PreSwapTokens` |
| `gsa_swap_index` | 紧凑 swap 行对应的原 token 行 | `gsa_topk_expand_tmp` 散射回 SFA |
| `cur_topk_index` | 完整模型层到独立 topk 层槽位的映射 | 各层 SFA forward |

关键张量：

| 张量 | 逻辑形状 | 用途 |
|---|---|---|
| `topk_indices` | `[T,2048]` | 当前轮原生 topk |
| `gsa_prefetch_topk` | `[K,G,1,2048]` | 保存当前轮 GSA token 的原生 topk |
| `select_gsa_prefetch_topk` | `[K,max_bs,1,2048]` | 每个请求按 `rec_result` 选中一列，作为 submit 输入 |
| `use_tokens` | `[K,S]` | 当前 begin 消费的上一轮预取结果 |
| `prefetch_use_token` | `[K,S]` | 注册给 C++ 的下一次 worker 输出 buffer |
| `gsa_swap_topk` | `[K,G+2,1,S]` | 上一轮宽表加最近 token，按紧凑行排列 |
| `topk_indices_out` | `[T,1,S]` | 当前轮 SFA 最终输入 |

### 3. 正常链路流程图

```mermaid
flowchart TD
    P0["第 N−1 轮 worker 完成<br/>mAllTopkIndicesTensor + HBM KV"] --> A0

    A0["第 N 轮 NPUModelRunner.execute_model"] --> A1
    A1["maybe_execute_ucm_sparse_begin"] --> A2
    A2["GSAV2.execute_begin<br/>get_model_input_all"] --> A3
    A3["_update_prefetch_status_all"] --> Q0{"上一轮 prefetch 是否完成"}

    Q0 -- "否" --> N0["不交换双 buffer<br/>本轮不提交新的 decode prefetch"]
    Q0 -- "是" --> B0["_collect_and_swap_tokens_all"]

    B0 --> B1["_collect_gsa_tokens<br/>逐 GSA 请求处理"]
    B1 --> B2["交换 use_tokens / prefetch_use_token"]
    B2 --> B3["set_topk_indices<br/>将旧 use buffer 注册为下一次输出"]
    B1 --> B4["构造 prefetch_topk、swap_pairs<br/>gsa_swap_index、select_block_index"]
    B3 --> C0
    B4 --> C0

    C0["_pre_swap_tokens_all<br/>C++ PreSwapTokens"] --> C1["SwapOneBsTokens<br/>计算最近 token 区间"]
    C1 --> C2["CopyPreSwapTokens<br/>复制宽表并按 MTP 相位追加"]
    C2 --> C3["_copy_gsa_buffers_to_npu<br/>_update_attn_gsa_lens"]

    C3 --> D0["逐 topk 层执行 SFA forward"]
    N0 --> D0
    D0 --> D1["gsa_gather_copy<br/>当前原生 topk → gsa_prefetch_topk"]
    D1 --> D2["gsa_topk_expand_tmp<br/>原生 2048 padding 到 S"]
    D2 --> D3["按 gsa_swap_index<br/>将上一轮宽表散射到原 token 行"]
    D3 --> D4["_execute_sparse_flash_attention_process<br/>本轮 SFA"]

    D4 --> E0["采样及 speculative bookkeeping<br/>生成 rec_result"]
    E0 --> E1["GSAV2.execute_finished"]
    E1 --> E2["_prepare_prefetch_requests<br/>rec_result + 紧凑行号选列"]
    E2 --> E3["_submit_prefetch_task<br/>select_gsa_prefetch_topk"]
    E3 --> F0["C++ SubmitTask<br/>TaskManager 非阻塞入队"]
    F0 --> F1["MultiBSThreadFun<br/>CallPrefetchProcess"]
    F1 --> F2["PreparePrefetchResults<br/>发布 mAllTopkIndicesTensor"]
    F2 --> F3["MergeAndCopyPrefetchLayer<br/>UCM/non-UCM 合并、H2D、scatter"]
    F3 --> F4["MarkPrefetchStatus<br/>清除 running"]
    F4 --> P1["供第 N+1 轮 begin 消费"]
```

### 4. 详细时序图与函数对应

```mermaid
sequenceDiagram
    autonumber
    participant R as NPUModelRunner
    participant G as GSAV2
    participant S as SFA forward
    participant O as torch.ops._C_gsa
    participant C as GSAPrefetchEngineC
    participant W as TaskManager Worker
    participant H as UCM/HBM

    Note over R,H: 第 N 轮 forward 前，消费第 N−1 轮预取结果

    R->>G: execute_begin() → get_model_input_all()
    G->>G: _update_prefetch_status_all()

    alt 上一轮 prefetch 已完成
        G->>G: _collect_and_swap_tokens_all()

        loop 每个 eligible GSA 请求
            G->>G: _collect_gsa_tokens()
            Note over G: use_tokens ↔ prefetch_use_token<br/>记录原 token 行和紧凑 swap 行
            G->>C: set_topk_indices(req_id,<br/>prefetch_use_token.cpu)
            Note over C: mAllTopkIndicesTensor[req]<br/>持有下一次 worker 输出 tensor
        end

        G->>C: _pre_swap_tokens_all() → PreSwapTokens()
        loop 每个请求
            C->>C: SwapOneBsTokens()
            Note over C: 计算 maxID、start、end、changeLen
            C->>C: CopyPreSwapTokens()
            Note over C: 每层复制 use_tokens，<br/>按紧凑 row 的 MTP 相位追加最近 token
        end

        G->>G: _copy_gsa_buffers_to_npu()
        G->>G: _update_attn_gsa_lens()
    end

    Note over R,S: 第 N 轮逐层 forward

    loop 每个独立 topk 层
        R->>S: forward(topk_indices[T,2048])
        S->>O: gsa_gather_copy(gsa_prefetch_topk,<br/>topk_indices, gsa_prefetch_index)
        Note over O: 保存当前轮原生 topk，供本轮末尾 submit

        S->>O: gsa_topk_expand_tmp(topk_indices,<br/>gsa_swap_topk, gsa_swap_index, ...)
        Note over O: 原生 topk 右侧补 −1 到 S，<br/>再将紧凑 swap 行写回原 token 行
        O-->>S: topk_indices_out[T,1,S]
        S->>S: _execute_sparse_flash_attention_process()
    end

    Note over R,C: 第 N 轮采样结束，生成下一轮预取输入

    R->>R: sampling / draft bookkeeping<br/>计算 rec_result
    R->>G: execute_finished(logits, rec_result)
    G->>G: _submit_prefetch_with_timing()
    G->>G: _prepare_prefetch_requests()

    loop 每个紧凑 GSA 请求 r
        Note over G: rec = rec_result[index_in_batch]<br/>topk_col = r*q + max(rec,0)
        G->>G: gsa_prefetch_topk[:,topk_col]<br/>→ select_gsa_prefetch_topk[:,r]
    end

    G->>C: _submit_prefetch_task() →<br/>submit_prefetch_task()/SubmitTask()
    C->>W: TaskManager.SubmitTask(MultiBSThreadFun)

    W->>C: CallPrefetchProcess()
    C->>C: PreparePrefetchResults()
    Note over C: rank0 计算并发布；其他 rank<br/>通过共享内存同步 topk 结果
    C->>C: 写 mAllTopkIndicesTensor[req][layer]

    loop 每个完整 KV layer
        C->>H: MergeAndCopyPrefetchLayer()
        Note over C,H: UCM miss + non-UCM KV 合并<br/>H2D → KVCacheInplaceScatter
    end

    C->>C: Synchronize()
    C-->>G: MarkPrefetchStatus(1)<br/>mIsPrefetchRunning=false

    Note over G,H: 第 N+1 轮 begin 再交换 buffer，<br/>消费本次发布的 topk 和 KV
```

### 5. a–f 与函数对应关系

| 阶段 | 主要函数 | 输入与输出 |
|---|---|---|
| a. 原生 topk 保存 | `sfa_kv_transfer_patch.py` decode 分支 → `gsa_gather_copy` | 从原 token 行 gather 到 `gsa_prefetch_topk` |
| b. `rec_result` 选列 | `GSAV2.execute_finished` → `_prepare_prefetch_requests` | `rec_result[index_in_batch]` 选择紧凑 topk 行 |
| c. 提交 | `_submit_prefetch_with_timing` → `_submit_prefetch_task` → C++ `SubmitTask` | 提交 `select_gsa_prefetch_topk`、req IDs、seq lens |
| d. 异步预取 | `MultiBSThreadFun` → `CallPrefetchProcess` → `PreparePrefetchResults` / `MergeAndCopyPrefetchLayer` | 发布 `mAllTopkIndicesTensor`，KV 加载并 scatter 到 HBM |
| e. 下一轮 pre-swap | `_collect_gsa_tokens` → `_pre_swap_tokens_all` → `PreSwapTokens` / `CopyPreSwapTokens` | 双 buffer 交换、最近 token 追加、紧凑 swap 行生成 |
| f. SFA 合并 | `gsa_topk_expand_tmp` | 原生 topk padding，并将 swap 行散射回原 token 行 |

### 6. 最近 token 追加算法

`kvcache_pre_scatter.cpp:1751-1884`：

```text
maxID     = max(use_tokens 的所有 layer、所有 token)
start     = maxID + 1
end       = seqLen + q - 1
changeLen = end - start
```

若 `changeLen <= q-1`，当前代码记录错误并强制：

```text
changeLen = q
```

生成：

```text
needAppend = [start, start+1, ..., start+changeLen-1]
```

对于每个紧凑 swap 行 `row`：

```text
phase = row % q
count = changeLen - q + 1 + phase
```

LRU 正常路径：

1. 将 `use_tokens[layer]` 复制到 `gsa_swap_topk[layer,row,0]`。
2. 将最近 `count` 个 token 写到行尾 `[S-count,S)`。
3. 若 `count>S`，丢弃最旧部分，仅保留最新 `S` 个。

decay 路径将追加边界从 `S` 换成分层窗口 `W`，并把 `[W,S)` 显式填为 `-1`。

**注意：**当前 `row % q` 是全局紧凑行号取模。只有所有请求均按固定 q 对齐时，它才等价于请求内 phase。

### 7. 混合 batch 示例

测试场景：

```text
原 batch：      long-a / short / long-b
q：            3
query_locals： [0,3,6,9]
rec_result：   [2,1,0]
GSA 请求：     long-a、long-b
```

得到：

```text
gsa_prefetch_index = [0,1,2,6,7,8]
gsa_swap_index     = [0,1,2,6,7,8]
select_block_index = [0,2]
紧凑 swap ranges   = [0,3)、[3,6)
```

选列：

| 请求 | 原 batch 下标 | rec | 紧凑 topk 行 | 对应原 token 行 | submit seq len |
|---|---:|---:|---:|---:|---:|
| long-a | 0 | 2 | `0*3+2=2` | 2 | 203 |
| long-b | 2 | 0 | `1*3+0=3` | 6 | 201 |

短请求虽然 `rec=1`，但不进入 GSA compact 域，不会影响两个长请求的行号。

### 8. 端到端缩小维度示例：每一步的输入与输出

下面给出一个可手工核对的完整数值例子。为展示所有元素，令原生 topk 宽度 `D=4`、稀疏宽度 `S=12`；它们分别对应生产中的 `DEFAULT_TOPK_LEN=2048` 和 `SPA_TOKENS_LEN`，**不是修改后的生产默认值**。

#### 8.1 配置、请求和下标域

```text
B=3                  原 batch 请求数
R=2                  GSA 紧凑请求数
K=2                  独立 topk 层数
q=3                  固定 MTP 宽度，三个请求的 num_scheduled_tokens 均为 3
D=4                  示例原生 topk 宽度
S=12                 示例稀疏窗口宽度
T=B*q=9              原 token 行数
G=R*q=6              GSA 紧凑 token 行数
query_locals=[0,3,6,9]
rec_result=[2,1,0]   采样后才生成，此处先列出便于对照
```

| 请求 | 原 batch 下标 | 原 token 行 | GSA compact 请求 | 紧凑 swap 行 | rec |
|---|---:|---|---:|---|---:|
| long-a | 0 | `[0,1,2]` | 0 | `[0,1,2]` | 2 |
| short | 1 | `[3,4,5]` | 不参与 | 不参与 | 1 |
| long-b | 2 | `[6,7,8]` | 1 | `[3,4,5]` | 0 |

因此，逻辑上使用的主要张量形状为：

```text
topk_indices                  [T,D]       = [9,4]
gsa_prefetch_topk             [K,G,1,D]   = [2,6,1,4]
select_gsa_prefetch_topk      [K,R,1,D]   = [2,2,1,4]（本例仅列已用部分）
每个请求的 use_tokens         [K,S]       = [2,12]
gsa_swap_topk                 [K,G+2,1,S] = [2,8,1,12]（本例只用前 6 行）
topk_indices_out              [T,1,S]     = [9,1,12]
```

#### 8.2 第 N 轮 begin：双 buffer 交换和元数据输出

假设第 N−1 轮 worker 已经把下列结果写入 `prefetch_use_token`。层 1 故意使用层 0 的逆序，以便发现层间或拷贝方向错误；各层 token ID 仍处于同一数值域，符合 C++ 跨层求 `maxID` 的实现。

```text
long-a / layer 0:
[10,11,12,20,21,22,30,31,32,40,41,42]
long-a / layer 1:
[42,41,40,32,31,30,22,21,20,12,11,10]

long-b / layer 0:
[50,51,52,60,61,62,70,71,72,80,81,82]
long-b / layer 1:
[82,81,80,72,71,70,62,61,60,52,51,50]
```

对每个 GSA 请求，交换前用 `U_old` 表示旧 `use_tokens`，用 `W_prev` 表示保存上述结果的 `prefetch_use_token`：

```text
交换前：use_tokens=U_old，prefetch_use_token=W_prev
交换后：use_tokens=W_prev，prefetch_use_token=U_old
注册：  set_topk_indices(req_id, U_old.cpu)
```

也就是说，**本轮 PreSwap/SFA 读取 `W_prev`，下一轮 worker 将写入 `U_old`**，二者不是同一个 buffer。

`_collect_gsa_tokens()` 及等价 scheduler-collect 路径产生：

```text
prefetch_topk = [
    [[0,1,2], "long-a"],
    [[6,7,8], "long-b"]
]
swap_pairs       = [[0,3], [3,6]]       # 仅含整数 start/end
gsa_swap_index   = [0,1,2,6,7,8]        # scheduler-collect 中名为 swap_tokens
gsa_prefetch_index = [0,1,2,6,7,8]
select_block_index = [0,2]              # compact req -> 原 batch req
use_req_ids      = ["long-a", "long-b"]
seq_lens         = [47,88]              # 为便于演示最近 token 追加而设定
```

若任一已初始化 GSA decode 请求的 `num_scheduled_tokens != 3`，`validate_fixed_q(3)` 会在继续收集前抛出固定 Q 契约错误，不再带着错位行号进入 C++。

#### 8.3 PreSwapTokens：最近 token 计算及完整输出

C++ 对两层所有 token 一起求最大值：

```text
long-a: maxID=42，start=43，end=47+3-1=49，changeLen=49-43=6
        needAppend=[43,44,45,46,47,48]
long-b: maxID=82，start=83，end=88+3-1=90，changeLen=90-83=7
        needAppend=[83,84,85,86,87,88,89]
```

每行追加数量为 `count=changeLen-q+1+global_row%q`：

| 请求 | 全局紧凑行 | phase | count | 实际写入行尾的 token |
|---|---|---:|---:|---|
| long-a | 0 | 0 | 4 | `[45,46,47,48]` |
| long-a | 1 | 1 | 5 | `[44,45,46,47,48]` |
| long-a | 2 | 2 | 6 | `[43,44,45,46,47,48]` |
| long-b | 3 | 0 | 5 | `[85,86,87,88,89]` |
| long-b | 4 | 1 | 6 | `[84,85,86,87,88,89]` |
| long-b | 5 | 2 | 7 | `[83,84,85,86,87,88,89]` |

复制整段 `use_tokens[layer]` 后，仅覆盖行尾，得到 `gsa_swap_topk` 前 6 个逻辑行。层 0 输出：

```text
row 0 = [10,11,12,20,21,22,30,31,45,46,47,48]
row 1 = [10,11,12,20,21,22,30,44,45,46,47,48]
row 2 = [10,11,12,20,21,22,43,44,45,46,47,48]
row 3 = [50,51,52,60,61,62,70,85,86,87,88,89]
row 4 = [50,51,52,60,61,62,84,85,86,87,88,89]
row 5 = [50,51,52,60,61,83,84,85,86,87,88,89]
```

层 1 使用相同的追加后缀，但保留各自逆序前缀：

```text
row 0 = [42,41,40,32,31,30,22,21,45,46,47,48]
row 1 = [42,41,40,32,31,30,22,44,45,46,47,48]
row 2 = [42,41,40,32,31,30,43,44,45,46,47,48]
row 3 = [82,81,80,72,71,70,62,85,86,87,88,89]
row 4 = [82,81,80,72,71,70,84,85,86,87,88,89]
row 5 = [82,81,80,72,71,83,84,85,86,87,88,89]
```

#### 8.4 SFA forward 前半步：保存本轮原生 topk

定义层 0 的原生 topk 为 `N(t,j)=100*t+j`，则完整输入为：

```text
row 0 = [0,1,2,3]
row 1 = [100,101,102,103]
row 2 = [200,201,202,203]
row 3 = [300,301,302,303]       # short
row 4 = [400,401,402,403]       # short
row 5 = [500,501,502,503]       # short
row 6 = [600,601,602,603]
row 7 = [700,701,702,703]
row 8 = [800,801,802,803]
```

`gsa_gather_copy` 按 `gsa_prefetch_index=[0,1,2,6,7,8]` 收集，所以层 0 的输出为：

```text
gsa_prefetch_topk[0,:,0,:] = [
    [0,1,2,3],
    [100,101,102,103],
    [200,201,202,203],
    [600,601,602,603],
    [700,701,702,703],
    [800,801,802,803]
]
```

层 1 使用自己的原生 topk；本例令其等于层 0 数值加 1000，因此上述 gather 输出的每个元素也加 1000。short 的原 token 行不在 gather 下标中，不占用紧凑 GSA 行。

#### 8.5 SFA forward 后半步：原生 padding 与上一轮宽表合并

`gsa_topk_expand_tmp` 首先把每行原生 topk 从 `D=4` 右侧补 `-1` 到 `S=12`，再按 `gsa_swap_index` 将 PreSwap 的 6 行写回原 token 行。层 0 最终输出为：

```text
topk_indices_out[:,0,:] = [
    [10,11,12,20,21,22,30,31,45,46,47,48],       # 原 row 0 <- swap row 0
    [10,11,12,20,21,22,30,44,45,46,47,48],       # 原 row 1 <- swap row 1
    [10,11,12,20,21,22,43,44,45,46,47,48],       # 原 row 2 <- swap row 2
    [300,301,302,303,-1,-1,-1,-1,-1,-1,-1,-1], # short，保留原生 padding
    [400,401,402,403,-1,-1,-1,-1,-1,-1,-1,-1],
    [500,501,502,503,-1,-1,-1,-1,-1,-1,-1,-1],
    [50,51,52,60,61,62,70,85,86,87,88,89],       # 原 row 6 <- swap row 3
    [50,51,52,60,61,62,84,85,86,87,88,89],       # 原 row 7 <- swap row 4
    [50,51,52,60,61,83,84,85,86,87,88,89]        # 原 row 8 <- swap row 5
]
```

层 1 的 6 个 GSA 行取 8.3 节层 1 输出；short 三行分别由 `[1300,1301,1302,1303]`、`[1400,1401,1402,1403]`、`[1500,1501,1502,1503]` 右侧补 8 个 `-1`。这清楚地区分了：**上一轮预取宽表服务本轮 SFA，本轮刚 gather 的原生 topk 不会同轮覆盖这些 GSA 行。**

#### 8.6 采样后：rec_result 选列与 submit 输入

采样得到 `rec_result=[2,1,0]`。short 的 `rec=1` 被忽略，两个 GSA 请求使用紧凑请求下标而非原 batch 下标选列：

```text
long-a: topk_col=0*3+max(2,0)=2
long-b: topk_col=1*3+max(0,0)=3
```

得到：

```text
select_gsa_prefetch_topk[0,:,0,:] = [
    [200,201,202,203],   # gather compact row 2，即原 token row 2
    [600,601,602,603]    # gather compact row 3，即原 token row 6
]
select_gsa_prefetch_topk[1,:,0,:] = [
    [1200,1201,1202,1203],
    [1600,1601,1602,1603]
]
```

若两个请求本步 `get_seq_len()` 都为 203，则提交参数为：

```text
topk_len_list   = [4,4]                 # 生产中为 [2048,2048]
req_id_list     = ["long-a", "long-b"]
compact_req_ids = [0,1]                 # submit 时由 range(R) 生成
is_index_offload = [False,False]
req_seq_len = [
    203-3+2+1,                         # 203
    203-3+0+1                          # 201
] = [203,201]
```

#### 8.7 worker 输出及第 N+1 轮消费位置

worker 的 topk/KV 查找结果不是把上述 `D=4` 输入简单补零。为说明 buffer 去向，假设 manager 查找和 KV 加载成功后，发布到已注册 `U_old` 的结果为：

```text
next_A0=[900,901,902,903,904,905,906,907,908,909,910,911]
next_A1=[911,910,909,908,907,906,905,904,903,902,901,900]
next_B0=[920,921,922,923,924,925,926,927,928,929,930,931]
next_B1=[931,930,929,928,927,926,925,924,923,922,921,920]
```

正常完成时的输出语义为：

```text
mAllTopkIndicesTensor["long-a"][layer] -> U_old_A[layer] = next_A{layer}
mAllTopkIndicesTensor["long-b"][layer] -> U_old_B[layer] = next_B{layer}
各 KV layer：加载结果 H2D，并 scatter 到对应 HBM cache slot
prefetch_status=1，mIsPrefetchRunning=false
```

这些 `next_*` **不会反向改写 8.5 节已经完成的第 N 轮 SFA 输入**。第 N+1 轮 begin 再次交换后才变为：

```text
long-a.use_tokens[0]=next_A0，long-a.use_tokens[1]=next_A1
long-b.use_tokens[0]=next_B0，long-b.use_tokens[1]=next_B1
```

随后第 N+1 轮对 `next_*` 再执行 PreSwap 和 SFA merge；原来的 `W_prev` 则成为新的 worker 输出注册 buffer。至此形成闭环：`W_prev → 第 N 轮 SFA`，`rec/native topk_N → next_* → 第 N+1 轮 SFA`。

## ② 分析、用例编写及代码问题报告

### 1. 分析和测试编写中发现、并已修复的问题

以下主要是**测试自身的问题**，不是生产代码修复：

| 问题 | 影响 | 当前处理 |
|---|---|---|
| 初始容易把链路理解为同轮 a→f | 会错误安排 prefetch 和 SFA 的先后关系 | 已明确为跨轮 `e→a/f→b/c→d` |
| C++ 将第二个请求的 slot 错写为 `{27,26,25,24}` | 忽略每请求独立 LRU manager | 已修正为两请求均 `{31,30,29,28}` |
| Python fake 忽略 `use_ptrs`，直接读可变的 `stat.use_tokens` | buffer 未交换也可能误通过 | 已通过指针找回 live tensor，并使用独立快照生成预期 |
| 第二轮注册覆盖 `registered_outputs` | 无法证明消费的是第一轮 worker 输出 | 已单独保存 `worker_outputs/worker_snapshots` 并校验对象身份 |
| C++ 初始仅检查 scatter 次数和常量 staging | 无法发现 HBM 地址、K/V、req/layer 错位 | 已启用 `realScatter`，检查逐层 HBM 内容和精确 load index |
| non-UCM 测试源只分配一层 | 生产按 `[layer][block]...` 加层偏移，layer 1 会越界读 | 已修正为完整多层 slab，K/V 分别计算字节偏移 |
| 各 req/layer 输出完全相同，后续预期又引用实际输出 | pre-swap 用错请求或层也可能通过 | 每路加入不同 resident hit，独立构造完整 32 项 expected |
| `FakeSharedTensorVersion` 缺少异步状态共享内存接口 | 测试初始化或状态读取失败 | 已补齐共享内存 buffer、状态写入和版本聚合接口，定向测试覆盖 worker 默认实时聚合路径 |
| `DeviceInfo` stub 缺失 | UT 收集阶段失败 | 已在 `ut/conftest.py` 补齐 |
| 本机缺少 CMake/C++20 | 新增 C++ MST 无法编译运行 | 属于验证环境限制，未宣称 C++ 测试通过 |

### 2. 生产代码问题：本轮修复状态与剩余风险

#### P0：固定 Q 契约已增加防御校验；动态 Q 仍不支持

**状态：业务不变量已确认，本轮已修复“入口缺少校验、错位数据仍继续执行”的问题。**

当前契约是：**已初始化的 GSA decode 请求必须由 scheduler 调度完整的 `q=num_spec_tokens` 行。**这不是动态 Q 支持，也没有修改 scheduler 的 token 分配算法；scheduler 必须维持该不变量，GSA 入口负责 fail-fast。

`GSAReqStat.validate_fixed_q()` 位于 `gsa.py:303-317`，并已在以下路径调用：

- `_collect_gsa_tokens()`：worker begin 收集前；
- `_prepare_prefetch_requests()`：rec 选列和 submit 前；
- `sync_scheduler_stats()`：scheduler 状态同步后；
- `build_gsa_collect_meta()`：scheduler-collect 元数据生成时。

例如静态 `q=3`，实际只调度 2 行，现在会明确报错：

```text
GSA fixed-Q contract violated: req=<req_id> scheduled=2 expected=3
```

这样不会再生成错误的 swap range，也不会让 C++ 的 `global_row%q`、topk 选列和 seq len 在错位输入上继续运行。`q=1`、warmup、未初始化及非 decode 请求不受该校验限制。

如果未来允许动态 Q，仍需单独重构，不能把本轮校验误认为动态 Q 已支持：

```python
# 当前固定 Q
topk_col = compact_req * q + rec
seq_len = get_seq_len() - q + rec + 1

# 动态 Q 需要每请求 actual_q 及其实际前缀和，并同步修改 swap/prefill/C++ 相位
topk_col = actual_q_prefix[compact_req] + rec
seq_len = get_seq_len() - actual_q + rec + 1
```

相关静态 Q 假设仍存在于 C++ `row % mtpToken` 和 prefill 静态除法中，因此动态 Q 仍是明确的非支持场景。

#### P1：`IS_PERFORMANCE_LOG=False` 时的 `start` 未定义问题已修复

**状态：已修复生产代码并增加回归测试。**

原代码只在 `IS_PERFORMANCE_LOG=True` 时初始化 `start`，但 rank0 在非空任务路径无条件读取它，导致 `UnboundLocalError`。现在 `execute_finished()` 的 rank0 计时与日志整体受同一开关保护：

```python
if IS_PERFORMANCE_LOG and self.rank == 0:
    elapsed = (time.perf_counter() - start) * 1_000_000
    # 后续性能日志
```

因此“性能日志关闭 + rank0 + 非空 prefetch/warmup”不再读取未定义变量。`test_prefetch_token_branch_perf_off_nonempty` 覆盖该路径，不再通过强制打开性能日志绕过问题。

#### P1：稀疏长度环境变量的布尔解析问题已修复

**状态：已修复生产代码并增加解析及范围测试。**

`ucm/sparse/utils.py` 新增 `_env_int()`，以下配置不再经过 `_env_bool`：

```python
GSA_SPARSE_LEN = _env_int("UCM_GSA_SPARSE_LEN", 8192)
SPA_TOKENS_LEN = _env_int("UCM_GSA_SFA_LEN", 5120)
```

例如 `UCM_GSA_SFA_LEN=4096` 现在解析为整数 4096，不再变成 `False/0`。非整数会抛出包含变量名和原始值的 `ValueError`，模块加载时还检查：

```text
GSA_SPARSE_LEN > 0
0 < SPA_TOKENS_LEN <= GSA_SPARSE_LEN
```

默认值 8192/5120 保持不变。测试覆盖默认解析、自定义整数及非法值；真实 NPU 下不同窗口大小的端到端效果仍需单独验证。

#### P0：prefetch 完成状态统一由 worker 实时聚合

**状态：已删除 scheduler 侧完成状态快照与决策链路。**

async scheduling 下，scheduler 可能在当前 worker 尚未提交或启动新任务时读到上一轮的共享 `done=1`。若该过期快照直接控制下一步，可能重复交换双缓冲、改写 topk 映射或提前提交下一任务。

现在只有 worker 在 `execute_begin()` 中决定本轮是否消费预取结果：`need_prefetch_index` 的既有 idle 等待保持不变；`gsa_index` 路径由每个 rank 实时读取本地 running 状态，写入本 rank 的完成状态和当前版本，再通过共享版本聚合得到全 TP 一致结果。v0.23/v0.30 的普通及 balance scheduler 不再生成该状态，v0.23/v0.30/v0.32 的 `SchedulerOutput` 也不再传递该状态；未引入额外任务计数或 lease 协议。

回归测试覆盖本地 busy 时写入未完成状态、worker 得到未完成聚合结果，以及共享内存中任一 rank 未完成时全局结果保持未完成。

#### P1：异步失败仍发布“完成”，下游无法区分成功和失败

位置：

- `kvcache_pre.cpp:307-318`
- `kvcache_pre_scatter.cpp` 的 `PreparePrefetchResults` / `CallPrefetchProcess` 路径

**状态：本轮未改变该成功/失败语义，仍是剩余 P1 风险。**当前顺序：

```cpp
int ret = engine->CallPrefetchProcess(...);
engine->MarkPrefetchStatus(1);  // 不看 ret
if (ret != 0) {
    // 只记录错误
}
```

即使 `CallPrefetchProcess` 返回失败，仍发布状态 1。RAII guard 只负责本地 running/条件变量清理，没有把失败转换为成功，也没有解决这里的共享状态协议。

此外，`PreparePrefetchResults` 失败后仍继续逐层 merge。代码注释假设“空结果自然走零加载”，但 rank0 本地 `mMissGlobalToken/mLoadSlot` 若仍保留旧值，未必与其他 rank 的共享零结果一致。

**影响：**

- 下一轮可能消费旧 topk、部分 topk 或不完整 KV；
- 多 rank 可能出现加载集合不一致；
- Python 侧只能看到“完成”，无法实施失败降级。

**建议：**

1. 明确状态枚举：`RUNNING/SUCCESS/FAILED`，不要仅使用 0/1。
2. 失败时统一清理输出及本地 miss/load 状态，或明确禁止本轮消费。
3. 所有 rank 采用相同的失败协议。
4. 增加 `PreparePrefetchResults`、H2D、scatter、Synchronize 失败注入。

#### P1：C++ 本地 running 异常清理已修复；共享失败协议仍待统一

**状态：`RunningFlagGuard` 已加入，本地永久 running 问题已修复；异常后的跨 rank 完成状态仍是剩余风险。**

`kvcache_pre.cpp:72-96` 的 guard 在析构时持锁执行 `running=false`，随后 `notify_all()`。`MultiBSThreadFun` 和 `MultiBSThreadFunIndexer` 均在入口创建 guard，因此正常返回、错误返回及异常展开都会释放对应的：

```text
mIsPrefetchRunning + mPrefetchDoneCv
mIsIndexerLoadRunning + mIndexerDoneCv
```

这覆盖了原先 `TaskManager.ExecuteTask` 外层 catch 捕获异常、但 worker 正常尾部清理被跳过的问题。

需要明确边界：若 `CallPrefetchProcess` 抛异常，控制流会跳过 `MarkPrefetchStatus(1)`。guard 虽会清除本地 running，却不会伪造共享成功状态；共享状态可能保持 0，使 worker 的全 TP 聚合完成状态一直为 False。因此还不能宣称“异常后流水线可继续运行”。应与上一节的 `ret!=0` 问题一起设计 `RUNNING/SUCCESS/FAILED`、输出清理、超时/降级及所有 rank 一致的失败协议，并增加真实 worker 异常注入测试。

#### P2：indexer-offload 的 `rec_result=None` 回退索引可疑

位置：

- 原 batch 下标收集：`gsa.py:1737-1761`
- 查询选择：`gsa.py:2420-2445`

当前回退：

```python
index_list = list(range(len(self.need_indexer_sparse_bs)))
```

但 `need_indexer_sparse_bs` 保存的是**原 batch 下标**，而 `indexer_last_query` 又按原 token 行 gather。在混合 batch、部分请求被排除或 `rec_result=None` 时，紧凑 `range(bs)` 不一定对应正确的原 query 行。

**分类：条件性索引缺陷；默认 `IS_INDEXER_OFFLOAD=False`，正常默认路径不受影响。**

建议根据实际 buffer 布局使用原 token 行前缀、`indexer_last_q_index_fb` 或明确的原 batch 下标，并补充“offload + 混合 batch + rec_result=None”测试。

#### P2：scheduler-collect 数据结构已修复；v0.32 接线仍需确认

**状态：生产端/消费端结构不一致已修复并增加直接消费测试；完整集成接线仍是独立事项。**

`build_gsa_collect_meta()` 现在与正常 worker 路径统一输出：

```python
prefetch_topk.append([indices, req_id])
swap_pairs.append([len(swap_tokens), len(swap_tokens) + self.num_spec_tokens])
```

其中 `prefetch_topk` 的第二个元素保证是 req_id，`swap_pairs` 保证是二元整数 `[start,end]`，不再把字符串 req_id 混入 C++ `vector<vector<int>>` 参数。回归测试先调用 `build_gsa_collect_meta()`，再把其 `prefetch_topk` 直接交给 `_prepare_prefetch_requests()`，验证 req_id 和 seq len 可被消费。

仍需区分数据结构修复和特性接线：当前 v0.32 scheduler patch 中未见与 v0.30 对应的完整 GSA 字段生产接线，worker 又有本地回退。因此不能把“快路径已可做单元级消费”宣称为“scheduler-collect 已完成端到端集成”。后续仍需在实际接线启用后验证 scheduler/worker 两条路径结果一致性。

### 3. 不应误报为 bug 的项目

- `rec_result=-1` 时使用 `max(rec,0)`：可以避免 Python 负下标回绕，保护本身合理。
- `rec_result=-1` 保留在 seq len 公式中：当前注释将其定义为“本步接受 0 个 token”，与公式一致。
- `query_locals` 前缀和带初始 0：这是正确设计，不是多一项导致的偏移 bug。
- v0.32 scheduler 未接线：不能直接推导为 hash 必然为空、slot 必然泄漏或 worker 功能全部失效。

仍需业务确认的一点：对完全未被接受的请求 `rec=-1`，应该继续使用候选 0 的 topk 做 prefetch，还是直接跳过该请求？当前实现选择前者，代码能运行，但是否符合资源利用和业务意图需要确认。

### 4. 当前验证结论与边界

本轮定向回归合计 **23 passed**，包括：

- 8 个固定 Q、性能日志关闭、环境变量及 scheduler-collect 定向回归；
- 1 个 Python 混合 batch/MTP 跨轮 MST；
- 8 个 KVCache MST；
- 6 个 binding contract。

同时执行了相关 Python 文件的 `py_compile`、`git diff --check` 和新增文件 whitespace 检查。

但上述通过不代表：

- 真实 `gsa_gather_copy` / `gsa_topk_expand_tmp` NPU kernel 已验证；
- 新增 C++ MST 或 `RunningFlagGuard` 修改已编译、链接或运行；
- 真实 ACL scatter、异步完成时序和多 rank 已验证；
- 动态 Q 已支持；它仍是明确不支持的输入；
- indexer-offload 的 `rec_result=None`、worker 失败返回、C++ 异常共享状态或 scheduler-collect 端到端接线已验证。

新增 C++ MST 当前主要覆盖：

- 两请求、两层；
- 每路四个 non-UCM miss 加一个不同 resident hit；
- 完整 topk 输出、HBM K/V 落点、load index；
- 正常最近 token 追加及 compact row 写入。

本新增 MST **不覆盖**异步 UCM miss、worker 失败返回、C++ 异常共享状态和动态 Q。

本次删除 scheduler 状态决策后的聚焦回归为 **7 passed**，覆盖 worker idle/busy、本地状态写入、版本聚合及 scheduler-collect 消费契约。完整 Python UT（`pytest -q --no-cov --tb=short`）为 **381 passed、12 failed**；12 项失败与既有基线一致，分别是 1 项 `kv_cache_dtype_str_to_dtype` stub 缺失、5 项旧 DSA/model-input 接口调用失配和 6 项 `FakeRequest.num_output_placeholders` 缺失，没有新增失败。11 个修改后 Python 文件均通过 AST 解析，`git diff --check`、`git diff --cached --check` 通过，已删除符号的全仓 grep 无残留。`test_gsa_worker.py` 按 `ut/pytest.ini` 的既有配置被排除，其独立运行仍有 `make_worker`/`set_gsa_const` fixture 缺失，因此不能宣称所有测试文件均可独立运行或全绿。

### 5. 建议处理顺序

1. **维持固定 Q 调度不变量**并保留入口校验；若业务未来需要动态 Q，再统一重构所有静态 Q 下标和相位计算。
2. **统一异步失败协议**：区分 `RUNNING/SUCCESS/FAILED`，处理 `ret!=0` 与异常，清理输出/本地 miss/load，并保证所有 rank 一致；本地 RAII 清理不能替代该协议。
3. 修复 indexer-offload 的 `rec_result=None` 回退索引，并补充 offload + 混合 batch 测试。
4. 确认并完成 v0.32 scheduler-collect 接线后，再验证 scheduler/worker 两条路径的端到端一致性。
5. 在 CMake/C++20 环境编译运行新增 C++ MST 和异常路径测试，再执行真实 NPU、多 rank 和故障注入验证。

## 相关测试文件

- `ucm/sandbox/sparse/gsav2/ut/test_gsa_topk_pipeline_mst.py`
- `ucm/sandbox/sparse/gsav2/prefetch/tests/mst/mst_topk_swap_flow.cpp`
- `ucm/sandbox/sparse/gsav2/ut/test_gsa.py`
- `ucm/sandbox/sparse/gsav2/ut/test_binding_contract.py`

本报告标记为“已修复”的项目均有对应生产代码修改；可执行的 Python 路径已加入定向回归，C++ guard 仍需真实编译及异常注入验证。标记为“剩余风险”或“仍需确认”的项目未被宣称为已解决。真实 NPU、多 rank 和故障注入仍是后续验证边界。
