"""Benchmark Eager PyTorch, torch.compile (CUDA Graphs), and NVIDIA TensorRT
(with and without CUDA Graphs) inference latency and numerical accuracy on the
32-ray geometry-constrained causal Transformer (Table 5).

Scenarios benchmarked (50 warm-up + 500 timed iterations):
  1. stream_512_b1 : B=1, L=512 full-window recomputation
  2. kvstep_512_b1 : B=1, L_q=1, L_kv=512 incremental KV-cache step
  3. block_1024_b16: B=16, L=1024 batched offline replay

Precisions evaluated: FP32, FP16, BF16.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time
import traceback

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.artifact import load_artifact, model_config_of
from src.model.context import context_level, layer_attention_mask
from src.model.data import ContextDataset
from src.model.geometry import lcfs_contour
from src.model.metrics import point_to_closed_polyline
from src.model.model import build_model

DEFAULT_ARTIFACT = REPO_ROOT / "ProjDB/runs/wreg_13ch_ft_huber/s1/artifact.pt"
DEFAULT_NPZ = REPO_ROOT / "ProjDB/datasets/NpzGeom"
DEFAULT_OUT = REPO_ROOT / "ProjDB/analysis/inference_latency_trt_h200.json"

WARMUP_ITERS = 50
BENCH_ITERS = 500
MASK_NEG = -1e4  # finite in FP16, BF16, and FP32 (exp(-1e4) == 0)


def functional_apply_rope(x: torch.Tensor, pos: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Pure functional RoPE without in-place slice assignment."""
    ang = pos[:, None, :, None].float() * freqs[None, None, None, :].float()
    cos = torch.cos(ang).to(x.dtype)
    sin = torch.sin(ang).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class TrtContactRegionHead(nn.Module):
    """TensorRT-compatible equivalent of ``ContactRegionHead``."""

    def __init__(self, orig_head: nn.Module):
        super().__init__()
        self.n_regions = int(orig_head.n_regions)
        self.col = int(orig_head.col)
        self.region_logits = copy.deepcopy(orig_head.region_logits)
        self.region_arc = copy.deepcopy(orig_head.region_arc)
        self.region_lengths = tuple(int(m) for m in orig_head.region_lengths)
        for r, m in enumerate(self.region_lengths):
            self.register_buffer(f"arc_{r}", orig_head.reg_arc[r, :m].detach().clone().float())
            self.register_buffer(f"pts_{r}", orig_head.reg_pts[r, :m].detach().clone().float())
        self.register_buffer("target_mean", orig_head.target_mean.detach().clone().float())
        self.register_buffer("target_std", orig_head.target_std.detach().clone().float())
        self.register_buffer("shift_mean", orig_head.shift_mean.detach().clone().float())
        self.register_buffer("shift_std", orig_head.shift_std.detach().clone().float())

    def points_from_arc(self, s: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        outs = []
        for r, m in enumerate(self.region_lengths):
            sr = s[..., r]
            arc_r = getattr(self, f"arc_{r}")
            pts_r = getattr(self, f"pts_{r}")
            j = (sr[..., None] >= arc_r).to(torch.int64).sum(dim=-1).clamp(1, m - 1) - 1
            c0 = arc_r[j]
            c1 = arc_r[j + 1]
            u = ((sr - c0) / (c1 - c0).clamp_min(1e-12)).clamp(0.0, 1.0)
            v0 = pts_r[j]
            v1 = pts_r[j + 1]
            q = v0 + u[..., None] * (v1 - v0)
            if r == 0:
                q = torch.stack([q[..., 0] + shift, q[..., 1]], dim=-1)
            outs.append(q)
        return torch.stack(outs, dim=-2)

    def forward(self, h_norm: torch.Tensor, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        shift = x[..., -1].float() * self.shift_std + self.shift_mean
        logits = self.region_logits(h_norm).float()
        s = torch.sigmoid(self.region_arc(h_norm).float())
        region_pts = self.points_from_arc(s, shift)
        r_pred = logits.argmax(dim=-1)
        idx = r_pred[..., None, None].expand(*r_pred.shape, 1, 2)
        chosen = torch.take_along_dim(region_pts, idx, dim=-2)[..., 0, :]
        norm = ((chosen - self.target_mean) / self.target_std).to(out.dtype)
        return torch.cat([out[..., :self.col], norm, out[..., self.col + 2:]], dim=-1)


class TrtFullWindowWrapper(nn.Module):
    """Full-window wrapper accepting additive float ``attn_bias`` (B, 1, L, L)."""

    def __init__(self, orig_model: nn.Module):
        super().__init__()
        self.in_proj = copy.deepcopy(orig_model.in_proj)
        self.attn = copy.deepcopy(orig_model.attn)
        self.ln_a = copy.deepcopy(orig_model.ln_a)
        self.ln_f = copy.deepcopy(orig_model.ln_f)
        self.ff = copy.deepcopy(orig_model.ff)
        self.norm = copy.deepcopy(orig_model.norm)
        self.out = copy.deepcopy(orig_model.out)
        self.register_buffer("rope_freqs", orig_model.rope_freqs.detach().clone().float())
        self.contact_head = (
            TrtContactRegionHead(orig_model.contact_head)
            if orig_model.contact_head is not None else None
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.in_proj(x)
        for at, na, ff, nf in zip(self.attn, self.ln_a, self.ff, self.ln_f):
            hn = na(h)
            q, k, v = at.qkv(hn).chunk(3, dim=-1)
            q = q.view(B, L, at.h, at.dh).transpose(1, 2)
            k = k.view(B, L, at.h, at.dh).transpose(1, 2)
            v = v.view(B, L, at.h, at.dh).transpose(1, 2)
            q = functional_apply_rope(q, pos, self.rope_freqs)
            k = functional_apply_rope(k, pos, self.rope_freqs)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, is_causal=False, dropout_p=0.0
            )
            h = h + at.proj(attn_out.transpose(1, 2).reshape(B, L, at.h * at.dh))
            h = h + ff(nf(h))
        h_norm = self.norm(h)
        out = self.out(h_norm)
        if self.contact_head is not None:
            out = self.contact_head(h_norm, out, x)
        return out

    @torch.no_grad()
    def extract_kv_prefix(
        self, x: torch.Tensor, pos: torch.Tensor, attn_bias: torch.Tensor, prefix_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        h = self.in_proj(x)
        ks, vs = [], []
        for at, na, ff, nf in zip(self.attn, self.ln_a, self.ff, self.ln_f):
            hn = na(h)
            q, k, v = at.qkv(hn).chunk(3, dim=-1)
            q = q.view(B, L, at.h, at.dh).transpose(1, 2)
            k = k.view(B, L, at.h, at.dh).transpose(1, 2)
            v = v.view(B, L, at.h, at.dh).transpose(1, 2)
            q = functional_apply_rope(q, pos, self.rope_freqs)
            k = functional_apply_rope(k, pos, self.rope_freqs)
            ks.append(k[:, :, :prefix_len, :])
            vs.append(v[:, :, :prefix_len, :])
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, is_causal=False, dropout_p=0.0
            )
            h = h + at.proj(attn_out.transpose(1, 2).reshape(B, L, at.h * at.dh))
            h = h + ff(nf(h))
        return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


class TrtKVCacheStepWrapper(nn.Module):
    """Exact 1-step incremental KV-cache wrapper for L_kv=512 sliding context."""

    def __init__(self, orig_model: nn.Module):
        super().__init__()
        self.in_proj = copy.deepcopy(orig_model.in_proj)
        self.attn = copy.deepcopy(orig_model.attn)
        self.ln_a = copy.deepcopy(orig_model.ln_a)
        self.ln_f = copy.deepcopy(orig_model.ln_f)
        self.ff = copy.deepcopy(orig_model.ff)
        self.norm = copy.deepcopy(orig_model.norm)
        self.out = copy.deepcopy(orig_model.out)
        self.register_buffer("rope_freqs", orig_model.rope_freqs.detach().clone().float())
        self.contact_head = (
            TrtContactRegionHead(orig_head=orig_model.contact_head)
            if orig_model.contact_head is not None else None
        )

    def forward(
        self,
        x_new: torch.Tensor,
        pos_new: torch.Tensor,
        attn_bias_row: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_new.shape[0]
        h = self.in_proj(x_new)
        k_next_list = []
        v_next_list = []
        for idx, (at, na, ff, nf) in enumerate(zip(self.attn, self.ln_a, self.ff, self.ln_f)):
            hn = na(h)
            q, k, v = at.qkv(hn).chunk(3, dim=-1)
            q = q.view(B, 1, at.h, at.dh).transpose(1, 2)
            k = k.view(B, 1, at.h, at.dh).transpose(1, 2)
            v = v.view(B, 1, at.h, at.dh).transpose(1, 2)
            q = functional_apply_rope(q, pos_new, self.rope_freqs)
            k = functional_apply_rope(k, pos_new, self.rope_freqs)

            k_all = torch.cat([k_cache[idx], k], dim=-2)
            v_all = torch.cat([v_cache[idx], v], dim=-2)
            k_next_list.append(k_all[:, :, 1:, :])
            v_next_list.append(v_all[:, :, 1:, :])

            attn_out = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=attn_bias_row, is_causal=False, dropout_p=0.0
            )
            h = h + at.proj(attn_out.transpose(1, 2).reshape(B, 1, at.h * at.dh))
            h = h + ff(nf(h))

        h_norm = self.norm(h)
        out = self.out(h_norm)
        if self.contact_head is not None:
            out = self.contact_head(h_norm, out, x_new)
        return out, torch.stack(k_next_list, dim=0), torch.stack(v_next_list, dim=0)


def cast_wrapper_precision(wrapper: nn.Module, dtype: torch.dtype) -> nn.Module:
    wrapper = wrapper.to(dtype)
    wrapper.rope_freqs.data = wrapper.rope_freqs.data.float()
    if getattr(wrapper, "contact_head", None) is not None:
        ch = wrapper.contact_head
        for _name, buf in ch.named_buffers():
            buf.data = buf.data.float()
    return wrapper.eval()


def bool_mask_to_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.where(mask, torch.zeros((), device=mask.device, dtype=dtype),
                       torch.full((), MASK_NEG, device=mask.device, dtype=dtype))


def lcfs_error_vs_ref(
    pred_std: np.ndarray, ref_std: np.ndarray, norm_cfg: dict, n_rho: int, layout: str
) -> dict:
    t_mean = np.asarray(norm_cfg["target_mean"], dtype=np.float64)
    t_std = np.asarray(norm_cfg["target_std"], dtype=np.float64)
    p_flat = pred_std.reshape(-1, pred_std.shape[-1]).astype(np.float64) * t_std + t_mean
    r_flat = ref_std.reshape(-1, ref_std.shape[-1]).astype(np.float64) * t_std + t_mean

    bnd_p = lcfs_contour(p_flat, n_rho, layout=layout)
    bnd_r = lcfs_contour(r_flat, n_rho, layout=layout)
    sym_mm = np.empty(len(bnd_p), dtype=np.float64)
    for i in range(len(bnd_p)):
        d_pr = point_to_closed_polyline(bnd_p[i], bnd_r[i]).mean()
        d_rp = point_to_closed_polyline(bnd_r[i], bnd_p[i]).mean()
        sym_mm[i] = 0.5 * (d_pr + d_rp) * 1e3

    vtx_mm = np.linalg.norm(bnd_p - bnd_r, axis=-1) * 1e3
    anc_match = (p_flat[:, -3:].argmax(1) == r_flat[:, -3:].argmax(1)).mean() * 100.0
    max_abs = float(np.max(np.abs(pred_std.astype(np.float64) - ref_std.astype(np.float64))))
    return {
        "max_abs_diff": max_abs,
        "lcfs_sym_mean_mm": float(np.mean(sym_mm)),
        "lcfs_sym_max_mm": float(np.max(sym_mm)),
        "lcfs_vtx_max_mm": float(np.max(vtx_mm)),
        "anchor_match_pct": float(anc_match),
    }


def load_real_inputs(art, cfg, npz_dir: pathlib.Path, device: str):
    ctx = context_level(cfg.context)
    norm = art["normalization"]
    ds = ContextDataset(
        npz_dir, [58317], ctx, norm["feature_mean"], norm["feature_std"],
        norm["target_mean"], norm["target_std"], n_rho=cfg.n_rho,
        score_block=cfg.score_block, points=cfg.points,
        antenna_input=cfg.antenna_input, layout=cfg.lcfs_layout,
        beli_input=cfg.beli_input,
    )
    _shot, s = ds.series[0]
    cadence = ds.cadences[0]
    f_mean = ds.feature_mean
    f_std = ds.feature_std

    def slice_batch(starts: list[int], length: int):
        xs, ps, ts, hvs, reals = [], [], [], [], []
        for st in starts:
            sl = slice(st, st + length)
            feat = ((s.features[sl] - f_mean) / f_std).astype(np.float32)
            t_loc = (s.time[sl] - s.time[st]).astype(np.float64)
            pos = (t_loc / cadence).astype(np.float32)
            hv = s.history_valid[sl].astype(bool)
            xs.append(torch.from_numpy(feat))
            ps.append(torch.from_numpy(pos))
            ts.append(torch.from_numpy(t_loc))
            hvs.append(torch.from_numpy(hv))
            reals.append(torch.ones(length, dtype=torch.bool))
        x_b = torch.stack(xs, dim=0).to(device)
        p_b = torch.stack(ps, dim=0).to(device)
        t_b = torch.stack(ts, dim=0).to(device)
        hv_b = torch.stack(hvs, dim=0).to(device)
        r_b = torch.stack(reals, dim=0).to(device)
        m_b = layer_attention_mask(t_b, hv_b, r_b, ctx.seconds, int(cfg.arch.depth))
        return x_b, p_b, m_b

    n_total = len(s.time)
    st_512 = min(1000, max(0, n_total - 512))
    starts_1024 = np.linspace(500, max(500, n_total - 1024), 16, dtype=int).tolist()
    return slice_batch([st_512], 512), slice_batch(starts_1024, 1024)


def stats_ms(arr: np.ndarray, prefix: str) -> dict:
    return {
        f"{prefix}_median_ms": float(np.median(arr)),
        f"{prefix}_mean_ms": float(np.mean(arr)),
        f"{prefix}_p95_ms": float(np.percentile(arr, 95)),
        f"{prefix}_p99_ms": float(np.percentile(arr, 99)),
    }


def measure_fn(fn, warmup: int = WARMUP_ITERS, iters: int = BENCH_ITERS, mark_cudagraph: bool = False) -> dict:
    with torch.no_grad():
        for _ in range(warmup):
            if mark_cudagraph:
                torch.compiler.cudagraph_mark_step_begin()
            out = fn()
        torch.cuda.synchronize()

        wall_ms = np.empty(iters, dtype=np.float64)
        evt_ms = np.empty(iters, dtype=np.float64)
        s_evt = torch.cuda.Event(enable_timing=True)
        e_evt = torch.cuda.Event(enable_timing=True)
        for i in range(iters):
            if mark_cudagraph:
                torch.compiler.cudagraph_mark_step_begin()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            s_evt.record()
            out = fn()
            e_evt.record()
            torch.cuda.synchronize()
            wall_ms[i] = (time.perf_counter() - t0) * 1e3
            evt_ms[i] = float(s_evt.elapsed_time(e_evt))
    res = {}
    res.update(stats_ms(wall_ms, "wall"))
    res.update(stats_ms(evt_ms, "gpu"))
    res["_last_out"] = out
    return res


def inspect_trt_module(mod) -> tuple[int, int, list[str]]:
    trt_cnt = 0
    fallback_names = []
    if hasattr(mod, "graph"):
        for node in mod.graph.nodes:
            if node.op == "call_module":
                name = str(node.target)
                sub = mod.get_submodule(name)
                cls_name = type(sub).__name__
                if "TensorRT" in cls_name or name.startswith("_run_on_acc_"):
                    trt_cnt += 1
                else:
                    fallback_names.append(f"{name}({cls_name})")
            elif node.op == "call_function" and "_run_on_" in str(node.target):
                fallback_names.append(str(node.target))
    return trt_cnt, len(fallback_names), fallback_names[:10]


def compile_trt(wrapper: nn.Module, inputs: tuple):
    import torch_tensorrt

    trt_inputs = [
        torch_tensorrt.Input(shape=tuple(t.shape), dtype=t.dtype) for t in inputs
    ]
    t0 = time.perf_counter()
    trt_mod = torch_tensorrt.compile(
        wrapper,
        ir="dynamo",
        inputs=trt_inputs,
        min_block_size=1,
        truncate_double=True,
        pass_through_build_failures=True,
        attn_bias_is_causal=False,
    )
    compile_s = time.perf_counter() - t0
    trt_cnt, fb_cnt, fb_names = inspect_trt_module(trt_mod)
    return trt_mod, compile_s, trt_cnt, fb_cnt, fb_names


def capture_cudagraph(fn, inputs: tuple):
    static_inputs = tuple(t.detach().clone() for t in inputs)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(5):
            _ = fn(*static_inputs)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        static_out = fn(*static_inputs)

    def replay():
        g.replay()
        return static_out

    return replay, g


def verify_wrappers(base_model, x512, p512, m512, norm, cfg, device):
    full_w = TrtFullWindowWrapper(base_model).to(device).eval()
    kv_w = TrtKVCacheStepWrapper(base_model).to(device).eval()
    bias512 = bool_mask_to_bias(m512, torch.float32)

    with torch.no_grad():
        ref_orig = base_model(x512, p512, attn_mask=m512)
        ref_full = full_w(x512, p512, bias512)
        k_pref, v_pref = full_w.extract_kv_prefix(x512, p512, bias512, 511)
        out_kv, k_next, v_next = kv_w(
            x512[:, 511:512, :],
            p512[:, 511:512],
            bias512[:, :, 511:512, :],
            k_pref,
            v_pref,
        )

    full_diff = float((ref_full - ref_orig).abs().max().item())
    kv_diff = float((out_kv - ref_orig[:, 511:512, :]).abs().max().item())
    full_acc = lcfs_error_vs_ref(ref_full.cpu().numpy(), ref_orig.cpu().numpy(), norm, cfg.n_rho, cfg.lcfs_layout)
    kv_acc = lcfs_error_vs_ref(out_kv.cpu().numpy(), ref_orig[:, 511:512, :].cpu().numpy(), norm, cfg.n_rho, cfg.lcfs_layout)
    print(f"[Verify] TrtFullWindowWrapper max_abs={full_diff:.3e}, lcfs_mean_mm={full_acc['lcfs_sym_mean_mm']:.5f}")
    print(f"[Verify] TrtKVCacheStepWrapper max_abs={kv_diff:.3e}, lcfs_mean_mm={kv_acc['lcfs_sym_mean_mm']:.5f}")
    assert full_diff < 1e-4, f"FullWindowWrapper mismatch: {full_diff}"
    assert kv_diff < 1e-4, f"KVCacheStepWrapper mismatch: {kv_diff}"
    assert k_next.shape == k_pref.shape and v_next.shape == v_pref.shape
    return ref_orig.cpu().numpy(), (k_pref, v_pref)


def run_benchmark_entry(
    scenario: str,
    backend: str,
    prec_name: str,
    base_model: nn.Module,
    build_wrapper_fn,
    make_inputs_fn,
    ref_out_np: np.ndarray,
    norm: dict,
    cfg,
    compiled_trt_cache: dict | None = None,
) -> dict:
    dtype_obj = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[prec_name]
    wrapper = build_wrapper_fn(base_model).cuda().eval()
    cast_wrapper_precision(wrapper, dtype_obj)
    inputs = make_inputs_fn(dtype_obj)

    meta = {"scenario": scenario, "backend": backend, "precision": prec_name, "status": "ok"}
    try:
        if backend == "eager":
            res = measure_fn(lambda: wrapper(*inputs))
            meta["compile_s"] = 0.0
            meta["trt_submodules"] = 0
            meta["fallback_submodules"] = 0
            last_out = res.pop("_last_out")
            meta.update(res)
        elif backend == "torch_compile_cudagraph":
            t0 = time.perf_counter()
            compiled = torch.compile(wrapper, mode="reduce-overhead", fullgraph=False)
            with torch.no_grad():
                torch.compiler.cudagraph_mark_step_begin()
                _ = compiled(*inputs)
            torch.cuda.synchronize()
            meta["compile_s"] = time.perf_counter() - t0
            meta["trt_submodules"] = 0
            meta["fallback_submodules"] = 0
            res = measure_fn(lambda: compiled(*inputs), mark_cudagraph=True)
            last_out = res.pop("_last_out")
            if isinstance(last_out, tuple):
                last_out = last_out[0]
            last_out = last_out.clone()
            meta.update(res)
        elif backend in ("tensorrt", "tensorrt_cudagraph"):
            cache_key = (scenario, prec_name)
            if compiled_trt_cache is not None and cache_key in compiled_trt_cache:
                trt_mod, compile_s, trt_cnt, fb_cnt, fb_names = compiled_trt_cache[cache_key]
            else:
                trt_mod, compile_s, trt_cnt, fb_cnt, fb_names = compile_trt(wrapper, inputs)
                if compiled_trt_cache is not None:
                    compiled_trt_cache[cache_key] = (trt_mod, compile_s, trt_cnt, fb_cnt, fb_names)
            meta["compile_s"] = compile_s
            meta["trt_submodules"] = trt_cnt
            meta["fallback_submodules"] = fb_cnt
            if fb_names:
                meta["fallback_names"] = fb_names
            if backend == "tensorrt":
                res = measure_fn(lambda: trt_mod(*inputs))
                last_out = res.pop("_last_out")
            else:
                replay_fn, _graph = capture_cudagraph(trt_mod, inputs)
                res = measure_fn(replay_fn)
                last_out = res.pop("_last_out")
                if isinstance(last_out, tuple):
                    last_out = last_out[0]
                last_out = last_out.clone()
            meta.update(res)
        else:
            raise ValueError(f"Unknown backend {backend}")

        if isinstance(last_out, tuple):
            last_out = last_out[0]
        pred_np = last_out.detach().float().cpu().numpy()
        meta.update(lcfs_error_vs_ref(pred_np, ref_out_np, norm, cfg.n_rho, cfg.lcfs_layout))
        print(
            f"[{scenario:14s} | {backend:23s} | {prec_name:4s}] "
            f"wall_med={meta['wall_median_ms']:.4f} ms (p99={meta['wall_p99_ms']:.4f}) | "
            f"gpu_med={meta['gpu_median_ms']:.4f} ms | "
            f"lcfs_mean={meta['lcfs_sym_mean_mm']:.4f} mm | "
            f"trt={meta['trt_submodules']}/fb={meta['fallback_submodules']} | "
            f"compile={meta['compile_s']:.1f}s"
        )
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[{scenario:14s} | {backend:23s} | {prec_name:4s}] FAILED: {meta['error']}")
        traceback.print_exc()
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    ap.add_argument("--npz", default=str(DEFAULT_NPZ))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required for TensorRT benchmark"
    device = "cuda"
    import tensorrt
    import torch_tensorrt

    torch.backends.cuda.matmul.allow_tf32 = False
    art = load_artifact(args.artifact)
    cfg = model_config_of(art)
    norm = art["normalization"]
    base_model = build_model(cfg).to(device).eval()
    base_model.load_state_dict(art["weights"])

    print(f"Device      : {torch.cuda.get_device_name(0)}")
    print(f"PyTorch     : {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"TensorRT    : {tensorrt.__version__}")
    print(f"Torch-TRT   : {torch_tensorrt.__version__}")
    print(f"Params      : {sum(p.numel() for p in base_model.parameters()):,}")

    (x512, p512, m512), (x1024, p1024, m1024) = load_real_inputs(
        art, cfg, pathlib.Path(args.npz), device
    )
    ref512_np, (k_pref_f32, v_pref_f32) = verify_wrappers(base_model, x512, p512, m512, norm, cfg, device)
    with torch.no_grad():
        ref1024_np = base_model(x1024, p1024, attn_mask=m1024).cpu().numpy()

    def make_512_inputs(dtype: torch.dtype):
        return (x512.to(dtype), p512.float(), bool_mask_to_bias(m512, dtype))

    def make_kv_inputs(dtype: torch.dtype):
        return (
            x512[:, 511:512, :].to(dtype),
            p512[:, 511:512].float(),
            bool_mask_to_bias(m512[:, :, 511:512, :], dtype),
            k_pref_f32.to(dtype),
            v_pref_f32.to(dtype),
        )

    def make_1024_inputs(dtype: torch.dtype):
        return (x1024.to(dtype), p1024.float(), bool_mask_to_bias(m1024, dtype))

    entries = []
    trt_cache = {}
    for backend in ("eager", "torch_compile_cudagraph", "tensorrt", "tensorrt_cudagraph"):
        for prec in ("fp32", "fp16", "bf16"):
            entries.append(run_benchmark_entry(
                "stream_512_b1", backend, prec, base_model,
                TrtFullWindowWrapper, make_512_inputs, ref512_np, norm, cfg,
                compiled_trt_cache=trt_cache,
            ))

    ref_kv_np = ref512_np[:, 511:512, :]
    for backend in ("eager", "torch_compile_cudagraph", "tensorrt", "tensorrt_cudagraph"):
        for prec in ("fp32", "fp16", "bf16"):
            entries.append(run_benchmark_entry(
                "kvstep_512_b1", backend, prec, base_model,
                TrtKVCacheStepWrapper, make_kv_inputs, ref_kv_np, norm, cfg,
                compiled_trt_cache=trt_cache,
            ))

    for backend in ("eager", "tensorrt"):
        for prec in ("fp32", "fp16", "bf16"):
            entries.append(run_benchmark_entry(
                "block_1024_b16", backend, prec, base_model,
                TrtFullWindowWrapper, make_1024_inputs, ref1024_np, norm, cfg,
                compiled_trt_cache=trt_cache,
            ))

    payload = {
        "device": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tensorrt_version": tensorrt.__version__,
        "torch_tensorrt_version": torch_tensorrt.__version__,
        "params": int(sum(p.numel() for p in base_model.parameters())),
        "warmup_iters": WARMUP_ITERS,
        "bench_iters": BENCH_ITERS,
        "results": entries,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
