# -*- coding: utf-8 -*-
"""GSA decode + MTP topk/prefetch/swap 跨模块 MST。

正常场景：long-a / short / long-b 混合 batch，两个长请求开启 GSA，短请求不开启。
覆盖原生 topk gather、rec_result 选列、异步预取输出注册、最近 token 追加、
以及 swap topk 到 SFA 原始 token 行的合并。C++ worker 的数据搬运由 prefetch MST
覆盖；这里用确定性 fake 对接其公开输入输出契约。
"""
from types import SimpleNamespace

import fakes
import pytest
import torch

import ucm.sandbox.sparse.gsav2.gsa as gsa_mod
from ucm.sparse.utils import DEFAULT_TOPK_LEN, SPA_TOKENS_LEN


@pytest.mark.mst
def test_mixed_batch_mtp_topk_prefetch_swap_chain(make_gsa, monkeypatch):
    """a-f 链路中每个 req/token/layer 下标都必须保持一一对应。"""
    monkeypatch.setattr(gsa_mod, "SEG_PREFILL_THRESHOLD", 64)
    monkeypatch.setattr(gsa_mod, "IS_PERFORMANCE_LOG", True)
    monkeypatch.setattr(gsa_mod, "IS_INDEXER_OFFLOAD", False)
    g = make_gsa(speculative=fakes.FakeSpeculativeConfig(2))
    q = g.num_spec_tokens
    assert q == 3

    # 原 batch 顺序故意让非 GSA 请求位于两个 GSA 请求之间。
    req_ids = ["long-a", "short", "long-b"]
    rec_result = [2, 1, 0]  # short 的 rec=1 不得影响两个长请求的选列。
    query_locals = [0, 3, 6, 9]
    md = gsa_mod.GSAMetaData(g._vllm_config, 2)
    previous_max = {"long-a": 8188, "long-b": 8185}
    initial_outputs = {}
    initial_snapshots = {}
    for index, req_id in enumerate(req_ids):
        stat = gsa_mod.GSAReqStat(req_id, g._vllm_config, 2)
        stat.index_in_batch = index
        stat.num_prompt_tokens = 200 if req_id != "short" else 10
        stat.num_computed_tokens = stat.num_prompt_tokens
        stat.num_scheduled_tokens = q
        stat.num_output_tokens = 4 if req_id == "long-a" else 6
        stat.blocks = [1, 2]
        stat.topk_buf_tmp = torch.zeros((2, 4), dtype=torch.float16)
        stat.is_gsa_init = req_id != "short"
        md.gsa_stats[req_id] = stat

        if req_id in previous_max:
            # 模拟上一轮异步 worker 已发布的 [layer, SPA_TOKENS_LEN] 结果。
            # layer 1 逆序，确保测试能发现 layer 维地址偏移错误。
            max_id = previous_max[req_id]
            ids = torch.arange(
                max_id - SPA_TOKENS_LEN + 1, max_id + 1, dtype=torch.int32
            )
            for layer in range(g.topk_layer_num):
                stat.prefetch_use_token.cpu[layer].copy_(
                    ids if layer == 0 else ids.flip(0)
                )
            initial_outputs[req_id] = stat.prefetch_use_token.cpu
            initial_snapshots[req_id] = stat.prefetch_use_token.cpu.clone()

    g.gsa_metadata = md
    g.gsa_stats = md.gsa_stats
    g.req_ids_bs = req_ids
    g.model_input = {"query_locals": query_locals}
    g.num_padding_reqs = query_locals[-1]
    g.num_reqs_padded = len(req_ids)
    g.need_prefetch_index = [0]
    g.gsa_index = []

    engine = g.prefetch_engine.prefetch_engine_c
    registered_outputs = {}
    pre_swap_contract = {}

    def set_topk_indices(req_id, tensor):
        engine.calls.append(("set_topk_indices", (req_id, tensor), {}))
        # 对应 C++ mAllTopkIndicesTensor[reqID] = topIndices（引用注册）。
        registered_outputs[req_id] = tensor

    def pre_swap_tokens(
        use_ptrs, seq_lens, swap_ranges, spa_ptrs, use_req_ids, sparse_len, spa_bs, mtp
    ):
        engine.calls.append(
            (
                "pre_swap_tokens",
                (
                    use_ptrs,
                    seq_lens,
                    swap_ranges,
                    spa_ptrs,
                    use_req_ids,
                    sparse_len,
                    spa_bs,
                    mtp,
                ),
                {},
            )
        )
        # 模拟 C++ 正常 LRU 路径；真实 CopyPreSwapTokens 由 C++ MST 校验。
        assert sparse_len == SPA_TOKENS_LEN
        assert spa_bs == g.gsa_swap_topk_bs
        assert mtp == q
        assert seq_lens == pre_swap_contract["seq_lens"]
        # 必须真正消费 use_ptrs：指针先解析到注册的 live tensor，再读取其内容。
        # 内容预期来自调用前独立保存的快照，而非随后可能被交换的 stat.use_tokens。
        outputs_by_ptr = {
            output.data_ptr(): output
            for output in pre_swap_contract["outputs"].values()
        }
        for compact_req, req_id in enumerate(use_req_ids):
            source_tensor = outputs_by_ptr[use_ptrs[compact_req]]
            expected_output = pre_swap_contract["outputs"][req_id]
            source_snapshot = pre_swap_contract["snapshots"][req_id]
            assert source_tensor is expected_output
            assert torch.equal(source_tensor, source_snapshot)
            start = int(source_snapshot.max()) + 1
            end = seq_lens[compact_req] + mtp - 1
            change_len = end - start
            if change_len <= mtp - 1:
                change_len = mtp
            appended = torch.arange(start, start + change_len, dtype=torch.int32)
            for layer in range(g.topk_layer_num):
                source = source_tensor[layer]
                for row in range(*swap_ranges[compact_req]):
                    dst = g.gsa_swap_topk.cpu[layer, row, 0]
                    dst.copy_(source)
                    count = change_len - mtp + 1 + row % mtp
                    if count > sparse_len:
                        append_src = appended[count - sparse_len :]
                        count = sparse_len
                    else:
                        append_src = appended
                    dst[sparse_len - count :].copy_(append_src[:count])

    monkeypatch.setattr(engine, "set_topk_indices", set_topk_indices)
    monkeypatch.setattr(engine, "pre_swap_tokens", pre_swap_tokens)

    def gather_copy(dst, src, index):
        dst.copy_(torch.gather(src, 0, index))

    merge_calls = []

    def topk_expand(native, swap, swap_index, tmp, pad, pad_value, expand_len):
        # 与 torch_binding.cpp 的 ConstantPadNd + InplaceScatter 语义一致。
        assert pad == [0, expand_len - DEFAULT_TOPK_LEN, 0, 0]
        assert pad_value == -1
        padded = native.new_full((native.shape[0], expand_len), pad_value)
        padded[:, : native.shape[1]].copy_(native)
        tmp[: native.shape[0]].copy_(padded)
        tmp.index_copy_(0, swap_index[:, 0], swap)
        merge_calls.append((native, swap, swap_index.clone()))
        return tmp.view(tmp.shape[0], 1, expand_len)[: native.shape[0]]

    monkeypatch.setattr(torch.ops._C_gsa, "gsa_gather_copy", gather_copy)
    monkeypatch.setattr(torch.ops._C_gsa, "gsa_topk_expand_tmp", topk_expand)

    def expected_swap_row(snapshots, req_id, layer, row, seq_len):
        source_snapshot = snapshots[req_id]
        expected = source_snapshot[layer].clone()
        start = int(source_snapshot.max()) + 1
        end = seq_len + q - 1
        change_len = end - start
        if change_len <= q - 1:
            change_len = q
        appended = torch.arange(start, start + change_len, dtype=torch.int32)
        count = change_len - q + 1 + row % q
        if count > SPA_TOKENS_LEN:
            appended = appended[count - SPA_TOKENS_LEN :]
            count = SPA_TOKENS_LEN
        expected[SPA_TOKENS_LEN - count :].copy_(appended[:count])
        return expected

    def begin_step(outputs, snapshots, seq_lens):
        pre_swap_contract.update(
            outputs=outputs, snapshots=snapshots, seq_lens=seq_lens
        )
        attn = SimpleNamespace(has_prefill=False)
        g.get_model_input_all({"attn": attn})
        assert engine.called("pre_swap_tokens")[-1][1][1] == seq_lens
        assert attn.gsa_prefetch_len == 6
        assert attn.gsa_swap_len == 6
        assert attn.gsa_warmup_len == 0
        assert g.prefetch_topk == [
            [[0, 1, 2], "long-a"],
            [[6, 7, 8], "long-b"],
        ]
        assert g.swap_index == [0, 1, 2, 6, 7, 8]
        assert g.select_block_index.npu[:2].tolist() == [0, 2]
        assert g.gsa_prefetch_index.npu[:6].tolist() == [0, 1, 2, 6, 7, 8]
        assert g.gsa_swap_index.npu[:6].tolist() == [0, 1, 2, 6, 7, 8]
        assert attn.actual_sparse_lengths[:, 0].tolist() == [SPA_TOKENS_LEN] * 2
        assert attn.actual_sparse_lengths[:, 1].tolist() == [DEFAULT_TOPK_LEN] * 2
        assert attn.actual_sparse_lengths[:, 2].tolist() == [SPA_TOKENS_LEN] * 2

        # e) 检查最近 token 的值、尾部位置和 layer/req/compact-row 地址。
        for compact_req, req_id in enumerate(("long-a", "long-b")):
            assert md.gsa_stats[req_id].use_tokens.cpu is outputs[req_id]
            for layer in range(g.topk_layer_num):
                for phase in range(q):
                    row = compact_req * q + phase
                    actual = g.gsa_swap_topk.npu[layer, row, 0]
                    assert torch.equal(
                        actual,
                        expected_swap_row(
                            snapshots, req_id, layer, row, seq_lens[compact_req]
                        ),
                    )
        # 非 GSA 请求没有对应的 compact swap 行。
        return attn

    def forward_step(step):
        native = torch.arange(
            q * len(req_ids) * DEFAULT_TOPK_LEN, dtype=torch.int32
        ).reshape(q * len(req_ids), DEFAULT_TOPK_LEN)
        native = native + step * 1000000
        native_by_layer = [native, native + 100000]
        for layer in range(g.topk_layer_num):
            # a) SFA decode 路径先把 GSA 原生 topk gather 到 prefetch 缓存。
            torch.ops._C_gsa.gsa_gather_copy(
                g.gsa_prefetch_topk.npu[layer][:6].view(-1, DEFAULT_TOPK_LEN),
                native_by_layer[layer],
                g.gsa_prefetch_index.npu[:6]
                .view(-1, 1)
                .expand(-1, DEFAULT_TOPK_LEN),
            )
            assert torch.equal(
                g.gsa_prefetch_topk.npu[layer, :6, 0],
                native_by_layer[layer][[0, 1, 2, 6, 7, 8]],
            )

            # f) 将 6 个 compact swap 行散射回原 token 行，短请求保持原生 topk。
            output = torch.ops._C_gsa.gsa_topk_expand_tmp(
                native_by_layer[layer],
                g.gsa_swap_topk.npu[layer, :6].view(-1, SPA_TOKENS_LEN),
                g.gsa_swap_index.npu[:6].view(-1, 1).expand(-1, SPA_TOKENS_LEN),
                g.gsa_topk_win_tmp,
                [0, SPA_TOKENS_LEN - DEFAULT_TOPK_LEN, 0, 0],
                -1,
                SPA_TOKENS_LEN,
            )[:, 0]
            expected = native_by_layer[layer].new_full((9, SPA_TOKENS_LEN), -1)
            expected[:, :DEFAULT_TOPK_LEN].copy_(native_by_layer[layer])
            expected[[0, 1, 2, 6, 7, 8]] = g.gsa_swap_topk.npu[layer, :6, 0]
            assert torch.equal(output, expected)
            assert torch.equal(
                output[3:6, :DEFAULT_TOPK_LEN], native_by_layer[layer][3:6]
            )
            assert (output[3:6, DEFAULT_TOPK_LEN:] == -1).all()

    # 第 N 轮：e -> a/f；上一轮 prefetch 已完成，当前生成原生 topk 并合并。
    swap_seq_lens = [4 + gsa_mod.GSA_SPARSE_LEN, 6 + gsa_mod.GSA_SPARSE_LEN]
    begin_step(initial_outputs, initial_snapshots, swap_seq_lens)
    forward_step(step=1)
    assert len(engine.called("pre_swap_tokens")) == 1
    for req_id in ("long-a", "long-b"):
        stat = md.gsa_stats[req_id]
        assert registered_outputs[req_id] is stat.prefetch_use_token.cpu

    # b/c) rec_result 使用原 batch 下标；prefetch topk 使用紧凑 GSA 行下标。
    logits = torch.arange(9)
    assert g.execute_finished(logits, rec_result=rec_result) is logits
    submit = engine.called("submit_prefetch_task")
    assert len(submit) == 1
    args = submit[0][1]
    assert args[0] == [DEFAULT_TOPK_LEN, DEFAULT_TOPK_LEN]
    assert args[1] == [0, 1]
    assert args[2] == ["long-a", "long-b"]
    assert args[3] is g.select_gsa_prefetch_topk
    assert args[4] == [False, False]
    # get_seq_len=203；long-a rec=2 -> 203，long-b rec=0 -> 201。
    assert args[5] == [203, 201]
    for layer in range(g.topk_layer_num):
        # long-a: compact row 0*3+2=2（原 token 行 2）。
        # long-b: compact row 1*3+0=3（原 token 行 6）。
        assert torch.equal(
            g.select_gsa_prefetch_topk[layer, 0, 0],
            g.gsa_prefetch_topk.cpu[layer, 2, 0],
        )
        assert torch.equal(
            g.select_gsa_prefetch_topk[layer, 1, 0],
            g.gsa_prefetch_topk.cpu[layer, 3, 0],
        )
        assert torch.equal(
            g.select_gsa_prefetch_topk[layer, 0, 0],
            (torch.arange(DEFAULT_TOPK_LEN, dtype=torch.int32) + 1000000)
            + 2 * DEFAULT_TOPK_LEN
            + layer * 100000,
        )
        assert torch.equal(
            g.select_gsa_prefetch_topk[layer, 1, 0],
            (torch.arange(DEFAULT_TOPK_LEN, dtype=torch.int32) + 1000000)
            + 6 * DEFAULT_TOPK_LEN
            + layer * 100000,
        )

    # d) 模拟异步 worker：写入提交时注册的 mAllTopkIndicesTensor，而非旧 use buffer。
    # 真实 HBM KV scatter 由配套 C++ prefetch MST 覆盖。
    worker_outputs = {req_id: registered_outputs[req_id] for req_id in args[2]}
    for compact_req, req_id in enumerate(args[2]):
        output = worker_outputs[req_id]
        for layer in range(g.topk_layer_num):
            mapped_slots = args[3][layer, compact_req, 0] % 4096
            output[layer].fill_(-1)
            output[layer, :DEFAULT_TOPK_LEN].copy_(mapped_slots)
        assert md.gsa_stats[req_id].prefetch_use_token.cpu is output
    worker_snapshots = {
        req_id: output.clone() for req_id, output in worker_outputs.items()
    }

    # 第 N+1 轮：确认新 token 来自 d) 的注册 buffer，并落入相同请求/相位行。
    # 新一轮注册会覆盖 registered_outputs，但 pre-swap 必须仍读取 worker_outputs。
    begin_step(worker_outputs, worker_snapshots, swap_seq_lens)
    for req_id in args[2]:
        assert registered_outputs[req_id] is not worker_outputs[req_id]
    forward_step(step=2)
    assert len(engine.called("pre_swap_tokens")) == 2
    assert len(merge_calls) == 2 * g.topk_layer_num

    # 异常场景仅标识：scheduler 缩短 Q、rec_result=-1、错误/缺失映射由专门用例覆盖，
    # 不与本正常混合 batch MST 耦合。
