/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 *
 * MST: two-request decode + MTP prefetch/topk-swap flow.
 *
 * Drives the real asynchronous SubmitTask worker and then PreSwapTokens:
 *   selected native topk -> SubmitTask -> mAllTopkIndicesTensor + KV H2D/scatter
 *   -> recent-token append -> per-layer compact gsa_swap_topk rows.
 * The companion Python MST (ut/test_gsa_topk_pipeline_mst.py) verifies the
 * original-batch rec_result and native/SFA row mapping that feeds this flow.
 */
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <numeric>
#include <thread>
#include <vector>
#include "../common/mock_store_v1.h"
#include "../common/test_fixture.h"
#include "kvcache_pre.h"
#include "kvcache_trans_ascend.h"

using ucmprefetch::BlockId;
using ucmprefetch::GSAPrefetchEngineC;
using ucmprefetch_test::CleanupShmFor;
using ucmprefetch_test::MakeModelInfo;
using ucmprefetch_test::MakeSizeInfo;
using ucmprefetch_test::MockStoreV1;
using ucmprefetch_test::TempLogFile;
using ucmprefetch_test::UniqueDpRank;

namespace {

BlockId MakeBlock(uint8_t v)
{
    BlockId b{};
    for (auto& x : b) { x = std::byte{v}; }
    return b;
}

struct TopkSwapFixture {
    static constexpr int kLayerNum = 2;
    static constexpr int kBlockSize = 4;
    static constexpr int kKDim = 2;
    static constexpr int kVDim = 2;
    static constexpr int kElemSize = 2;
    static constexpr int kTokenBytes = kElemSize * kKDim;
    static constexpr int kVTokenBytes = kElemSize * kVDim;
    static constexpr int kKBlockBytes = kBlockSize * kTokenBytes;
    static constexpr int kVBlockBytes = kBlockSize * kVTokenBytes;
    static constexpr int kSpaTopkLen = 32;
    static constexpr int kSparseLen = 32;
    static constexpr int kDramTensorCount = 64;
    static constexpr int kUcmBlockCount = 7;
    static constexpr int kNonUcmBlock = 8;
    static constexpr int kKVHBMBlocks = 96;
    static constexpr int kBufferTokens = 64;
    static constexpr int kMtpToken = 3;
    static constexpr int kSpaMaxBs = 8;

    int dpRank;
    std::unique_ptr<TempLogFile> logFile;
    std::unique_ptr<MockStoreV1> store;
    std::unique_ptr<GSAPrefetchEngineC> engine;
    const std::vector<int> blockTableA = {10, 20, 30, 40, 50, 60, 70, 80};
    const std::vector<int> blockTableB = {11, 21, 31, 41, 51, 61, 71, 81};
    std::vector<uint8_t> nonUcmLastK;
    std::vector<uint8_t> nonUcmLastV;
    std::vector<std::vector<uint8_t>> nonUcmPrefetchK;
    std::vector<std::vector<uint8_t>> nonUcmPrefetchV;

    void Setup()
    {
        acl_stub::Stub().Reset();
        acl_stub::Stub().realScatter = true;
        dpRank = UniqueDpRank();
        CleanupShmFor(dpRank);
        logFile = std::make_unique<TempLogFile>();
        store = std::make_unique<MockStoreV1>();
        auto model = MakeModelInfo(kLayerNum, /*maxBlockLen=*/4096, kSpaTopkLen,
                                   /*streamNum=*/1, kSparseLen, /*prefetchType=*/1,
                                   dpRank, /*tpSize=*/1, /*indexerOffload=*/0,
                                   /*isSfaC8=*/0, /*maxBs=*/2);
        auto size = MakeSizeInfo(kBlockSize, /*numHead=*/1, kKDim, kVDim, kElemSize);
        std::vector<int> topkLayerMap(kLayerNum);
        std::iota(topkLayerMap.begin(), topkLayerMap.end(), 0);
        engine = std::make_unique<GSAPrefetchEngineC>(
            model, size, /*isLog=*/false, /*rank=*/0, /*threadNum=*/1,
            std::vector<int>{0}, topkLayerMap, logFile->Path());
        engine->SetStoreV1(store.get());

        for (int layer = 0; layer < kLayerNum; ++layer) {
            auto kCache = torch::zeros({kKVHBMBlocks, kBlockSize, kKDim},
                                       torch::dtype(torch::kBFloat16));
            auto vCache = torch::zeros({kKVHBMBlocks, kBlockSize, kVDim},
                                       torch::dtype(torch::kBFloat16));
            auto lastK = torch::zeros({kSparseLen / kBlockSize, kBlockSize, kKDim},
                                      torch::dtype(torch::kBFloat16));
            auto lastV = torch::zeros({kSparseLen / kBlockSize, kBlockSize, kVDim},
                                      torch::dtype(torch::kBFloat16));
            engine->SetKvTensor(kCache, vCache, lastK, lastV, layer);
        }
        auto kHost = torch::zeros({1, kBufferTokens, kKDim}, torch::dtype(torch::kBFloat16));
        auto vHost = torch::zeros({1, kBufferTokens, kVDim}, torch::dtype(torch::kBFloat16));
        auto kDev = torch::zeros({1, kBufferTokens, kKDim}, torch::dtype(torch::kBFloat16));
        auto vDev = torch::zeros({1, kBufferTokens, kVDim}, torch::dtype(torch::kBFloat16));
        auto idxHost = torch::zeros({1, kBufferTokens}, torch::dtype(torch::kInt64));
        auto idxDev = torch::zeros({1, kBufferTokens}, torch::dtype(torch::kInt64));
        engine->SetKvBuffer(kHost, vHost, kDev, vDev, idxHost, idxDev);
        ASSERT_NE(engine->mKVPackControl, nullptr);
        // SetBlocksMap 接收的是 pool-slot slab 基址，布局为 [layer][block][token][dim]。
        nonUcmLastK.resize(kLayerNum * kKBlockBytes);
        nonUcmLastV.resize(kLayerNum * kVBlockBytes);
        nonUcmPrefetchK.resize(2);
        nonUcmPrefetchV.resize(2);
        for (int layer = 0; layer < kLayerNum; ++layer) {
            std::fill(nonUcmLastK.begin() + layer * kKBlockBytes,
                      nonUcmLastK.begin() + (layer + 1) * kKBlockBytes,
                      static_cast<uint8_t>(0xA0 + layer));
            std::fill(nonUcmLastV.begin() + layer * kVBlockBytes,
                      nonUcmLastV.begin() + (layer + 1) * kVBlockBytes,
                      static_cast<uint8_t>(0xD0 + layer));
        }
        for (int req = 0; req < 2; ++req) {
            nonUcmPrefetchK[req].resize(kLayerNum * kKBlockBytes);
            nonUcmPrefetchV[req].resize(kLayerNum * kVBlockBytes);
            for (int layer = 0; layer < kLayerNum; ++layer) {
                for (int token = 0; token < kBlockSize; ++token) {
                    for (int byte = 0; byte < kTokenBytes; ++byte) {
                        nonUcmPrefetchK[req][layer * kKBlockBytes +
                                             token * kTokenBytes + byte] =
                            static_cast<uint8_t>(1 + req * 64 + layer * 16 + token * 4 + byte);
                    }
                    for (int byte = 0; byte < kVTokenBytes; ++byte) {
                        nonUcmPrefetchV[req][layer * kVBlockBytes +
                                             token * kVTokenBytes + byte] =
                            static_cast<uint8_t>(129 + req * 64 + layer * 16 + token * 4 + byte);
                    }
                }
            }
        }
    }

    void TearDown()
    {
        engine.reset();
        store.reset();
        acl_stub::Stub().Reset();
        CleanupShmFor(dpRank);
    }

    void SetupRequest(const std::string& reqID, int req)
    {
        const auto& blockTable = req == 0 ? blockTableA : blockTableB;
        auto output = torch::zeros({kLayerNum, kSpaTopkLen}, torch::dtype(torch::kInt32));
        engine->SetTopkIndices(reqID, output);

        std::vector<BlockId> hashes;
        std::vector<int> blockIdxs;
        std::vector<uintptr_t> kAddrs;
        std::vector<uintptr_t> vAddrs;
        for (int b = 0; b < kUcmBlockCount; ++b) {
            hashes.push_back(MakeBlock(static_cast<uint8_t>(b + 1)));
            blockIdxs.push_back(b);
            kAddrs.push_back(0x1000 + static_cast<uintptr_t>(b) * 0x100);
            vAddrs.push_back(0x2000 + static_cast<uintptr_t>(b) * 0x100);
        }
        // block 7 供 last-chunk 初始化，block 8 供下一轮 non-UCM prefetch miss。
        blockIdxs.push_back(kUcmBlockCount);
        kAddrs.push_back(reinterpret_cast<uintptr_t>(nonUcmLastK.data()));
        vAddrs.push_back(reinterpret_cast<uintptr_t>(nonUcmLastV.data()));
        blockIdxs.push_back(kNonUcmBlock);
        kAddrs.push_back(reinterpret_cast<uintptr_t>(nonUcmPrefetchK[req].data()));
        vAddrs.push_back(reinterpret_cast<uintptr_t>(nonUcmPrefetchV[req].data()));
        engine->SetBlocksMap(reqID, hashes, kDramTensorCount, blockIdxs, kAddrs, vAddrs);

        auto initTopk = torch::zeros({1, 1, 1}, torch::dtype(torch::kInt32));
        std::vector<int> slots;
        for (int layer = 0; layer < kLayerNum; ++layer) {
            engine->SetTokensMap(layer, reqID, initTopk, blockTable,
                                 kDramTensorCount, slots, /*isNeedInit=*/true);
        }
    }

    bool WaitForPrefetchDone(int timeoutMs = 10000)
    {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (engine->mIsPrefetchRunning.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    }
};

}  // namespace

TEST(TopkSwapFlowMst, AsyncTwoRequestMtpTokensLandInCorrectLayersAndRows)
{
    TopkSwapFixture f;
    ASSERT_NO_FATAL_FAILURE(f.Setup());
    f.SetupRequest("long-a", 0);
    f.SetupRequest("long-b", 1);

    // c) 每路包含四个 block 8 non-UCM miss，以及一个 req/layer 特定的 resident hit。
    // 两层采用不同 miss 顺序，避免 layer 维地址错误被相同数据掩盖。
    auto topkLists = torch::zeros({f.kLayerNum, 2, f.kSpaTopkLen},
                                  torch::dtype(torch::kInt32));
    const std::vector<std::vector<int>> selectedByLayer = {
        {32, 33, 34, 35},
        {35, 34, 33, 32},
    };
    std::vector<std::vector<std::vector<int>>> expectedOutputs(
        2, std::vector<std::vector<int>>(f.kLayerNum));
    for (int layer = 0; layer < f.kLayerNum; ++layer) {
        for (int req = 0; req < 2; ++req) {
            auto* row = topkLists[layer][req].data_ptr<int>();
            std::copy(selectedByLayer[layer].begin(), selectedByLayer[layer].end(), row);
            const int hit = req * f.kLayerNum + layer;
            row[4] = hit;
            auto& expected = expectedOutputs[req][layer];
            expected = {31, 30, 29, 28, hit};
            for (int slot = 0; slot <= 27; ++slot) {
                if (slot != hit) { expected.push_back(slot); }
            }
        }
    }
    std::vector<int> topkLens = {5, 5};
    std::vector<int> bsIndex = {0, 1};
    std::vector<std::string> reqIDs = {"long-a", "long-b"};
    std::vector<bool> indexerOffload = {false, false};
    std::vector<int> submitSeqLens = {f.kDramTensorCount, f.kDramTensorCount};
    const int scatterBefore = acl_stub::Stub().inplaceScatterCount.load();
    f.engine->SubmitTask(topkLens, bsIndex, reqIDs, topkLists, indexerOffload,
                         submitSeqLens, /*stepTime=*/17);
    ASSERT_TRUE(f.WaitForPrefetchDone()) << "asynchronous prefetch timed out";
    EXPECT_EQ(f.engine->mDecodeStep, 17u);

    // d) 两请求的 manager 独立，均从各自 LRU 尾部分配 {31,30,29,28}。
    // 不同 block table、请求数据源和层内 miss 顺序共同检查 req/layer/KV 目标地址。
    for (int layer = 0; layer < f.kLayerNum; ++layer) {
        ASSERT_EQ(f.engine->mLoadNum[layer], 8u);
    }
    for (size_t req = 0; req < reqIDs.size(); ++req) {
        auto& output = f.engine->mAllTopkIndicesTensor.at(reqIDs[req]);
        ASSERT_TRUE(output.defined());
        ASSERT_EQ(output.size(0), f.kLayerNum);
        ASSERT_EQ(output.size(1), f.kSpaTopkLen);
        const auto& blockTable = req == 0 ? f.blockTableA : f.blockTableB;
        for (int layer = 0; layer < f.kLayerNum; ++layer) {
            const int* row = output[layer].data_ptr<int>();
            const auto* cacheK =
                static_cast<const uint8_t*>(f.engine->mKcacheTensor[layer].data_ptr());
            const auto* cacheV =
                static_cast<const uint8_t*>(f.engine->mVcacheTensor[layer].data_ptr());
            for (int token = 0; token < f.kSpaTopkLen; ++token) {
                EXPECT_EQ(row[token], expectedOutputs[req][layer][token])
                    << reqIDs[req] << " layer=" << layer << " topk=" << token;
            }
            for (int i = 0; i < 4; ++i) {
                const int expectedSlot = 31 - i;
                const int sourceToken = selectedByLayer[layer][i] - 4 * f.kNonUcmBlock;
                const int64_t flatDst =
                    static_cast<int64_t>(blockTable[expectedSlot / f.kBlockSize]) *
                        f.kBlockSize +
                    expectedSlot % f.kBlockSize;
                EXPECT_EQ(std::memcmp(cacheK + flatDst * f.kTokenBytes,
                                      f.nonUcmPrefetchK[req].data() +
                                          layer * f.kKBlockBytes +
                                          sourceToken * f.kTokenBytes,
                                      f.kTokenBytes),
                          0)
                    << reqIDs[req] << " cache K layer=" << layer << " slot=" << expectedSlot;
                EXPECT_EQ(std::memcmp(cacheV + flatDst * f.kVTokenBytes,
                                      f.nonUcmPrefetchV[req].data() +
                                          layer * f.kVBlockBytes +
                                          sourceToken * f.kVTokenBytes,
                                      f.kVTokenBytes),
                          0)
                    << reqIDs[req] << " cache V layer=" << layer << " slot=" << expectedSlot;
            }
        }
    }

    // 每次 miss 都须精确执行 K/V scatter；最终 load index 对应最后一层。
    EXPECT_EQ(acl_stub::Stub().inplaceScatterCount.load() - scatterBefore,
              2 * f.kLayerNum);
    const auto* loadIndexHost =
        static_cast<const int64_t*>(f.engine->mLoadIndexHost[0].data_ptr());
    const auto* loadIndexDevice =
        static_cast<const int64_t*>(f.engine->mLoadIndexDevice[0].data_ptr());
    const auto* kDevice = static_cast<const uint8_t*>(f.engine->mKBufferDevice[0].data_ptr());
    const auto* vDevice = static_cast<const uint8_t*>(f.engine->mVBufferDevice[0].data_ptr());
    for (size_t req = 0; req < reqIDs.size(); ++req) {
        const auto& blockTable = req == 0 ? f.blockTableA : f.blockTableB;
        for (int i = 0; i < 4; ++i) {
            const int slot = 31 - i;
            const int64_t flatDst =
                static_cast<int64_t>(blockTable[slot / f.kBlockSize]) * f.kBlockSize +
                slot % f.kBlockSize;
            const size_t stagingRow = req * 4 + i;
            const int sourceToken = selectedByLayer.back()[i] - 4 * f.kNonUcmBlock;
            EXPECT_EQ(loadIndexHost[stagingRow], flatDst);
            EXPECT_EQ(loadIndexDevice[stagingRow], flatDst);
            EXPECT_EQ(std::memcmp(kDevice + stagingRow * f.kTokenBytes,
                                  f.nonUcmPrefetchK[req].data() +
                                      (f.kLayerNum - 1) * f.kKBlockBytes +
                                      sourceToken * f.kTokenBytes,
                                  f.kTokenBytes),
                      0)
                << "staging K req=" << req << " row=" << i;
            EXPECT_EQ(std::memcmp(vDevice + stagingRow * f.kVTokenBytes,
                                  f.nonUcmPrefetchV[req].data() +
                                      (f.kLayerNum - 1) * f.kVBlockBytes +
                                      sourceToken * f.kVTokenBytes,
                                  f.kVTokenBytes),
                      0)
                << "staging V req=" << req << " row=" << i;
        }
    }

    // e) 下一步 pre-swap：A 占 compact rows [0,3)，B 占 [3,6)。
    // MTP 各相位追加数量不同，目标偏移由绝对 compact row % 3 决定。
    std::vector<uintptr_t> useTokenPtrs;
    std::vector<int> maxIDs;
    for (const auto& reqID : reqIDs) {
        auto& output = f.engine->mAllTopkIndicesTensor.at(reqID);
        useTokenPtrs.push_back(reinterpret_cast<uintptr_t>(output.data_ptr()));
        const int* values = output.data_ptr<int>();
        maxIDs.push_back(*std::max_element(values, values + f.kLayerNum * f.kSpaTopkLen));
    }
    ASSERT_EQ(maxIDs, (std::vector<int>{31, 31}));
    // A: start=32,end=35,changeLen=3；B: end=36,changeLen=4，均不触发异常截断。
    std::vector<int32_t> seqLens = {33, 34};
    std::vector<std::vector<int>> swapRanges = {{0, 3}, {3, 6}};
    std::vector<int32_t> swapTopk(f.kLayerNum * f.kSpaMaxBs * f.kSpaTopkLen, -1);
    std::vector<uintptr_t> spaTokensPtr = {reinterpret_cast<uintptr_t>(swapTopk.data())};
    f.engine->PreSwapTokens(useTokenPtrs, seqLens, swapRanges, spaTokensPtr, reqIDs,
                            f.kSpaTopkLen, f.kSpaMaxBs, f.kMtpToken);

    for (size_t req = 0; req < reqIDs.size(); ++req) {
        const int start = maxIDs[req] + 1;
        const int end = seqLens[req] + f.kMtpToken - 1;
        int changeLen = end - start;
        if (changeLen <= f.kMtpToken - 1) { changeLen = f.kMtpToken; }
        std::vector<int> appended(changeLen);
        std::iota(appended.begin(), appended.end(), start);
        for (int layer = 0; layer < f.kLayerNum; ++layer) {
            for (int phase = 0; phase < f.kMtpToken; ++phase) {
                const int row = static_cast<int>(req) * f.kMtpToken + phase;
                int count = changeLen - f.kMtpToken + 1 + row % f.kMtpToken;
                int appendOffset = 0;
                if (count > f.kSpaTopkLen) {
                    appendOffset = count - f.kSpaTopkLen;
                    count = f.kSpaTopkLen;
                }
                const int rowOffset = (layer * f.kSpaMaxBs + row) * f.kSpaTopkLen;
                for (int token = 0; token < f.kSpaTopkLen; ++token) {
                    int expected = expectedOutputs[req][layer][token];
                    if (token >= f.kSpaTopkLen - count) {
                        expected = appended[appendOffset + token - (f.kSpaTopkLen - count)];
                    }
                    EXPECT_EQ(swapTopk[rowOffset + token], expected)
                        << reqIDs[req] << " layer=" << layer << " row=" << row
                        << " token=" << token << " appendStart=" << start;
                }
            }
        }
    }

    // 未参与 GSA 的 compact rows 不得被任一请求或 layer 越界写入。
    for (int layer = 0; layer < f.kLayerNum; ++layer) {
        for (int row = 6; row < f.kSpaMaxBs; ++row) {
            const int rowOffset = (layer * f.kSpaMaxBs + row) * f.kSpaTopkLen;
            for (int token = 0; token < f.kSpaTopkLen; ++token) {
                EXPECT_EQ(swapTopk[rowOffset + token], -1)
                    << "untouched layer=" << layer << " row=" << row;
            }
        }
    }

    // 异常场景仅标识：rec=-1、scheduler 缩短 MTP 行数、异步失败由异常用例覆盖。
    f.TearDown();
}
