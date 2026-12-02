# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of one TP8 + EP8 rank's routed experts (32 of 256 experts local, bf16 tokens, top 8): this package's
two launches against the vLLM ROCm path it replaces (AITER sorts and CK-Tile stages, the route map, the Triton
per-expert-norm finalize; ``--baseline`` needs the patched vLLM image). Median us per call over ``--reps`` replays."""
import argparse
import statistics

import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, mxfp4_experts

from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import EPS, make_experts, make_norm_scale

H, E_LOCAL, E_GLOBAL, TOPK, RANK = 8192, 32, 256, 8, 3


def routes(n, dist, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.zeros(E_GLOBAL, device="cuda")
    if dist == "skew":
        order = torch.randperm(E_GLOBAL, device="cuda", generator=g)
        logits[order] = -torch.log(torch.arange(1, E_GLOBAL + 1, device="cuda").float())
    gumbel = -torch.log(-torch.log(torch.rand((n, E_GLOBAL), device="cuda", generator=g).clamp_min(1e-20)))
    glob = (logits + gumbel).topk(TOPK, dim=1).indices.int()
    local = glob - RANK * E_LOCAL
    local = torch.where((local >= 0) & (local < E_LOCAL), local, torch.full_like(local, -1))
    return glob, local, torch.rand((n, TOPK), device="cuda", generator=g) * 2


def replay_us(fn, reps):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / reps)
    return statistics.median(times)


def baseline_fn(x, glob, wt, w, ns):
    """The vLLM ROCm path: per-route rows from AITER (MXFP8 activations from 512 to 16K routes), the route map, the
    Ergo finalize."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        _RELU2_MXFP8_ROUTES,
        UnfinalizedMoEOutput,
        rocm_aiter_relu2_mxfp4_routes,
        route_major_permute_map,
    )
    from vllm.models.ergo.nvidia.ops.moe import expert_rmsnorm_weighted_sum

    fp4, e8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    w1, w2 = w.w1.view(fp4).view(E_LOCAL, 4096, H // 2), w.w2.view(fp4).view(E_LOCAL, H, 2048)
    w1.is_shuffled = w2.is_shuffled = True
    s1, s2 = w.w1_scale.view(e8), w.w2_scale.view(e8)
    mask = torch.zeros(E_GLOBAL + 1, dtype=torch.int32, device="cuda")
    mask[RANK * E_LOCAL:(RANK + 1) * E_LOCAL] = 1
    emap = torch.full((E_GLOBAL,), -1, dtype=torch.int32, device="cuda")
    emap[RANK * E_LOCAL:(RANK + 1) * E_LOCAL] = torch.arange(E_LOCAL, dtype=torch.int32, device="cuda")
    n = x.shape[0]
    lo, hi = _RELU2_MXFP8_ROUTES
    out = torch.empty((n, H), dtype=torch.bfloat16, device="cuda")

    def run():
        rows = rocm_aiter_relu2_mxfp4_routes(x, w1, w2, s1, s2, glob, mask, mxfp8=lo <= n * TOPK < hi)
        unf = UnfinalizedMoEOutput(gemm2_permuted=rows.view(n * TOPK, H), expert_weights=wt,
                                   expanded_idx_to_permuted_idx=route_major_permute_map(glob, mask),
                                   route_major=True, topk_ids=glob)
        expert_rmsnorm_weighted_sum(unf, ns, emap, EPS, out)
        return out

    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="1,8,64,128,256,448,1024")
    p.add_argument("--dist", default="uniform")
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--baseline", action="store_true")
    a = p.parse_args()
    raw = make_experts()
    w = ExpertWeights.from_row_major(*raw)
    del raw
    ns = make_norm_scale()
    print(f"{'T':>5} {'this us':>9}" + (f" {'baseline us':>12} {'change':>8}" if a.baseline else ""))
    for n in [int(t) for t in a.tokens.split(",")]:
        g = torch.Generator(device="cuda").manual_seed(n)
        x = torch.randn((n, H), device="cuda", generator=g).bfloat16()
        glob, local, wt = routes(n, a.dist, n)
        ours = replay_us(lambda: mxfp4_experts(x, None, w, wt, local, ns, EPS), a.reps)
        line = f"{n:5d} {ours:9.1f}"
        if a.baseline:
            base = replay_us(baseline_fn(x, glob, wt, w, ns), a.reps)
            line += f" {base:12.1f} {(ours / base - 1) * 100:7.1f}%"
        print(line, flush=True)


if __name__ == "__main__":
    main()
