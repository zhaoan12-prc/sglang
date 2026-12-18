# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""DeepSeek-V4 MoE block on aiter MegaMoEV2 (gfx950, a8w4), SGLANG_HIP_DSV4_MEGA_MOE_BLOCK.

Decode / verify / draft (fixed-slot capacity): the shared expert runs inside MegaMoE.
  The fused router (mega_moe_dsv4_router) writes the MXFP8 MoE input into fixed per-instance
  buffers; Stage1 (sglang.kernels.ops.moe.dsv4_mega_moe_gfx950) also runs the shared
  expert's gate_up GEMM + clamp-SiLU + MXFP8 requant on this rank's own rows while it waits
  for the cross-rank dispatch, Stage2 runs its down projection in blocks past the routed
  grid, and one add folds the routed scaling factor:
      out = shared + routed_scaling_factor * routed
  aiter's MegaMoEV2._run_joint drives the launches (same order, same stream); only its
  Stage1 / Stage2 launchers are swapped for the duration of the call. Each token bucket
  also gets a tuned launch config (_DECODE_CONFIGS).

Prefill (compact capacity): the same launches with a per-call config: a rank with few local
  tokens selects at least the 2048-token bucket (its GEMMs still see every row the other
  ranks route to it; not on hash layers), Stage2 double-buffers B at >= 8192 tokens, and a
  shared expert with >= 2048 rows runs on aiter's 8-wave MXFP8 FlyDSL GEMMs.

Every entry point returns None when it does not apply; the caller then runs the stock path.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.moe.mega_moe_dsv4_router import (
    dsv4_mega_route,
    mega_prequant_inputs,
)

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

logger = logging.getLogger(__name__)

# Fixed-slot launch config per token bucket: {key: (stage1 fields, stage2 fields)}; key is
# the bucket, or (max_tok_per_rank, bucket) for one capacity only (wins). Measured on
# DEP8 MI355X decode/verify steps: bucket 64 (c128, mtpr 512), 128 (c256), 256 and
# (1024, 128) (c384, mtpr 1024).
_DECODE_CONFIGS = {
    64: (
        dict(
            tile_n=256,
            num_waves=8,
            async_a_copy=True,
            mfma_amajor=True,
            num_dispatch_cu=192,
        ),
        dict(block_n=128),
    ),
    128: (dict(tile_n=256, async_a_copy=True, num_dispatch_cu=160), {}),
    256: (
        dict(tile_n=256, async_a_copy=True, b_nt=0),
        dict(block_n=256, use_nt=False),
    ),
    (1024, 128): (
        dict(tile_n=256, async_a_copy=True, num_dispatch_cu=128, b_nt=0),
        dict(block_n=256, use_nt=False),
    ),
}

# Prefill: smallest bucket a non-hash layer selects; Stage2 b2stage from this many tokens.
_PREFILL_MIN_BUCKET = 2048
_PREFILL_B2STAGE_TOKENS = 8192
# Prefill shared expert on the 8-wave MXFP8 GEMMs from this many rows.
_PREFILL_SHARED_MIN_ROWS = 2048


@functools.cache
def _kernels():
    from sglang.kernels.ops.moe.dsv4_mega_moe_gfx950 import load

    return load()


@functools.cache
def _log_once(msg: str) -> None:
    logger.info(msg)


# ------------------------------- shared weights -------------------------------


def _e8m0_block_scales(lin) -> Optional[torch.Tensor]:
    """uint8 e8m0 exponents [N/128, K/128] of a (16, 16)-bpreshuffled 128x128 block-fp8
    linear whose block scales are powers of two, else None."""
    w = lin.weight
    scale = getattr(lin, "weight_scale_inv", None)
    if not (
        getattr(lin, "aiter_bpreshuffled", False) or getattr(w, "is_shuffled", False)
    ):
        return None
    if scale is None or w.element_size() != 1 or w.dim() != 2:
        return None
    n, k = w.shape
    s = scale.data.float().contiguous()
    if tuple(s.shape) != (n // 128, k // 128) or n % 128 or k % 256:
        return None
    bits = s.view(torch.int32)
    e = (bits >> 23) & 0xFF
    if not bool(((s > 0) & ((bits & 0x7FFFFF) == 0) & (e > 0) & (e < 0xFF)).all()):
        return None
    return e.to(torch.uint8)


def _cached(lin, name, build):
    # computed once per linear, eagerly (the checks synchronize the device)
    if name not in lin.__dict__:
        if torch.cuda.is_current_stream_capturing():
            _log_once("DSv4 MegaMoE block: weights not prepared before capture")
            return None
        lin.__dict__[name] = build(lin)
    return lin.__dict__[name]


def _fused_shared_weights(moe: DeepseekV2MoE):
    """((gate_up u8, its 1x32 scale), (down u8, its 1x32 scale)) in the layouts the fused
    Stage1 / Stage2 read in place, or None."""

    def build(lin, gate_up):
        e8 = _e8m0_block_scales(lin)
        if e8 is None:
            return None
        from aiter.ops.shuffle import shuffle_scale_a16w4

        n, k = lin.weight.shape
        full = e8.repeat_interleave(128, dim=0).repeat_interleave(4, dim=1)
        full = full[:n, : k // 32].contiguous()
        scale = shuffle_scale_a16w4(full, 1, gate_up).contiguous().view(torch.uint8)
        return lin.weight.view(torch.uint8), scale

    se = moe.shared_experts
    w1 = _cached(se.gate_up_proj, "_dsv4_mega_w", lambda lin: build(lin, True))
    w2 = _cached(se.down_proj, "_dsv4_mega_w", lambda lin: build(lin, False))
    if w1 is None or w2 is None:
        return None
    return w1, w2


def _mxfp8_shared_weights(moe: DeepseekV2MoE):
    """(gate_up 128x128 e8m0 scale, down e8m0 scale expanded to 1x32) for the 8-wave GEMM."""

    def build(lin, expand32):
        e8 = _e8m0_block_scales(lin)
        if e8 is None:
            return None
        if expand32:
            e8 = e8.repeat_interleave(128, dim=0).repeat_interleave(4, dim=1)
        return e8.contiguous().view(torch.float8_e8m0fnu)

    se = moe.shared_experts
    s1 = _cached(se.gate_up_proj, "_dsv4_mxfp8_s", lambda lin: build(lin, False))
    s2 = _cached(se.down_proj, "_dsv4_mxfp8_s", lambda lin: build(lin, True))
    if s1 is None or s2 is None:
        return None
    return s1, s2


# ---------------------------------- decode -----------------------------------


def _decode_buffers(mega) -> dict:
    """Fixed per-instance buffers the fused launches bind (rows = capacity rounded to 32)."""
    bufs = mega.__dict__.get("_dsv4_block_bufs")
    if bufs is None:
        rows = (int(mega.mtpr) + 31) // 32 * 32
        rows256 = (rows + 255) // 256 * 256
        hidden, inter = int(mega.model_dim), int(mega.inter_dim)
        dev = mega.dev
        scale_cols = (inter // 32 + 7) // 8 * 8
        bufs = dict(
            xs=torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn, device=dev),
            xs_scale=torch.full(
                (rows, hidden // 32), 127, dtype=torch.uint8, device=dev
            ),
            sh_out=torch.zeros((rows, inter), dtype=torch.float8_e4m3fn, device=dev),
            sh_out_scale=torch.full(
                (rows256 * scale_cols + inter,), 127, dtype=torch.uint8, device=dev
            ),
            sh_mcap=rows256 // 32,
            sh_down=torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev),
        )
        mega.__dict__["_dsv4_block_bufs"] = bufs
    return bufs


def _decode_config(mega, num_tokens: int):
    base = mega._select_config(num_tokens)
    entry = getattr(mega, "_active_bundle_entry", None)
    bucket = entry.token_bucket if entry is not None else None
    patch = _DECODE_CONFIGS.get((int(mega.mtpr), bucket), _DECODE_CONFIGS.get(bucket))
    if patch is None:
        return base
    cache = mega.__dict__.setdefault("_dsv4_block_configs", {})
    key = (base, bucket)
    if key not in cache:
        s1, s2 = patch
        try:
            cache[key] = dataclasses.replace(
                base,
                stage1=dataclasses.replace(base.stage1, **s1),
                stage2=dataclasses.replace(base.stage2, **s2),
            )
        except TypeError as exc:  # an aiter without these config fields
            _log_once(f"DSv4 MegaMoE block: keeping aiter's decode config ({exc})")
            cache[key] = base
    return cache[key]


def _run_joint_fused(
    mega, kernels, x_q, scales, wts, topk_ids, num_tokens, config, sh1, sh2
):
    """mega._run_joint with Stage1 / Stage2 launched from the fused copies."""
    stage1, stage2 = kernels.stage1, kernels.stage2

    def s1_launch(*args, **kw):
        return stage1(*args, **kw, shared_args=sh1, sh_tile0=0)

    def s1_bundle(*args, **kw):
        # run the selected bundle variant through the single-config launcher
        *head, variant_id, stream = args
        c = kw.pop("variants")[int(variant_id)]
        return s1_launch(
            *head,
            stream,
            **kw,
            sort_block_m=c.sort_block_m,
            tile_n=c.tile_n,
            tile_k=c.tile_k,
            num_waves=c.num_waves,
            grid_mult=c.grid_mult,
            pipe_weights=c.pipe_weights,
            mfma_amajor=c.mfma_amajor,
            swizzle_a=c.swizzle_a,
            async_a_copy=c.async_a_copy,
            num_dispatch_cu=c.num_dispatch_cu,
            use_tile_resource=c.use_tile_resource,
            waves_per_eu_hint=c.waves_per_eu_hint,
            b_nt=c.b_nt,
            work_shards=c.work_shards,
            payload_chunk_rows=c.payload_chunk_rows,
        )

    def s2_launch(*args, **kw):
        return stage2(*args, **kw, shared_args=sh2)

    saved = (mega._s1_mega, mega._s1_mega_bundle, mega._g2_run)
    mega._s1_mega, mega._s1_mega_bundle, mega._g2_run = s1_launch, s1_bundle, s2_launch
    try:
        return mega._run_joint(
            x_q, scales, wts, topk_ids, num_tokens, None, False, config=config
        )
    finally:
        mega._s1_mega, mega._s1_mega_bundle, mega._g2_run = saved


def forward_fused_decode(
    moe: DeepseekV2MoE,
    mega,
    hidden_states: torch.Tensor,
    input_ids_global: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """shared + routed MoE output on the fixed-slot instance ``mega``, or None."""
    num_tokens = hidden_states.shape[0]
    if (
        num_tokens == 0
        or moe.num_fused_shared_experts != 0
        or getattr(moe, "shared_experts", None) is None
        or not mega._s1_fixed_slot
        or mega._a_dtype != "fp8"
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or float(moe.shared_experts.swiglu_limit or 0.0) != float(mega.swiglu_limit)
    ):
        return None
    kernels = _kernels()
    if kernels is None:
        return None
    weights = _fused_shared_weights(moe)
    if weights is None:
        _log_once("DSv4 MegaMoE block: shared expert layout not supported, stock path")
        return None
    bufs = _decode_buffers(mega)
    route = dsv4_mega_route(
        moe,
        hidden_states,
        input_ids_global,
        quantize=True,
        quant_out=(bufs["xs"], bufs["xs_scale"]),
    )
    if route is None or route.a1 is None:
        return None
    x_q, scales = mega_prequant_inputs(mega, route, num_tokens)

    (w1, w1_scale), (w2, w2_scale) = weights
    assert w1.shape == (2 * mega.inter_dim, mega.model_dim)
    assert w2.shape == (mega.model_dim, mega.inter_dim)
    sh1 = (
        bufs["xs"],
        bufs["xs_scale"],
        w1,
        w1_scale,
        bufs["sh_out"],
        bufs["sh_out_scale"],
    )
    sh2 = (
        bufs["sh_out"].data_ptr(),
        bufs["sh_out_scale"].data_ptr(),
        w2.data_ptr(),
        w2_scale.data_ptr(),
        bufs["sh_down"].data_ptr(),
        (num_tokens + 31) // 32,
        bufs["sh_mcap"],
    )
    routed = _run_joint_fused(
        mega,
        kernels,
        x_q,
        scales,
        route.topk_weights,
        route.topk_ids,
        num_tokens,
        _decode_config(mega, num_tokens),
        sh1,
        sh2,
    )[:num_tokens]
    _log_once("DSv4 MegaMoE block: decode shared expert fused into MegaMoE")
    scale = (
        1.0 if moe.routed_scaling_factor_fused_in_topk else moe.routed_scaling_factor
    )
    return torch.add(bufs["sh_down"][:num_tokens], routed, alpha=scale, out=routed)


# ---------------------------------- prefill ----------------------------------


class _ConfigView:
    """MegaMoEV2 seen through a per-call config: aiter's forward runs unchanged on the view
    (reads and calls go to the instance; the view never writes to it)."""

    __slots__ = ("_mega", "_tokens", "_config")

    def __init__(self, mega, tokens, config):
        object.__setattr__(self, "_mega", mega)
        object.__setattr__(self, "_tokens", tokens)
        object.__setattr__(self, "_config", config)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_mega"), name)

    def __setattr__(self, name, value):
        raise AttributeError("read-only MegaMoEV2 view")

    def _select_config(self, tokens):
        # the instance's bookkeeping (active bundle entry) for the selected bucket
        self._mega._select_config(self._tokens)
        return self._config


def _prefill_config(mega, num_tokens: int, is_hash: bool):
    """(tokens to select the bucket with, config), or None for aiter's own choice."""
    tokens = num_tokens
    if not is_hash:
        tokens = max(num_tokens, min(_PREFILL_MIN_BUCKET, int(mega.mtpr)))
    config = mega._select_config(tokens)
    if config.stage2.aligned_pair:
        # its Stage2 forks a residual stream inside aiter; leave it to aiter
        return None
    changed = tokens != num_tokens
    if tokens >= _PREFILL_B2STAGE_TOKENS:
        cache = mega.__dict__.setdefault("_dsv4_block_configs", {})
        key = (config, "b2stage")
        if key not in cache:
            try:
                cache[key] = dataclasses.replace(
                    config, stage2=dataclasses.replace(config.stage2, b2stage=1)
                )
            except TypeError:
                cache[key] = config
        changed = changed or cache[key] != config
        config = cache[key]
    return (tokens, config) if changed else None


def prefill_mega_forward(
    mega,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    is_hash: bool,
) -> Optional[torch.Tensor]:
    """MegaMoEV2.forward on the compact instance with the prefill config, or None."""
    if mega._s1_fixed_slot or x.shape[0] == 0:
        return None
    plan = _prefill_config(mega, int(x.shape[0]), is_hash)
    if plan is None:
        return None
    _log_once("DSv4 MegaMoE block: prefill launch configs on")
    view = _ConfigView(mega, *plan)
    return type(mega).forward(view, x, topk_weights, topk_ids, slice_output=False)


@functools.cache
def _mxfp8_ops():
    try:
        from aiter import dtypes
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import flydsl_mxfp8_8wave_gemm
        from aiter.ops.quant import per_group_quant_hip
        from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul
    except Exception as exc:
        logger.info("DSv4 MegaMoE block: no MXFP8 prefill shared expert (%r)", exc)
        return None
    return dtypes.fp8, per_group_quant_hip, flydsl_mxfp8_8wave_gemm, fused_clamp_act_mul


def prefill_shared_experts(
    moe: DeepseekV2MoE, x: torch.Tensor
) -> Optional[torch.Tensor]:
    """moe._forward_shared_experts(x) on MXFP8 8-wave GEMMs for a large prefill, or None."""
    se = getattr(moe, "shared_experts", None)
    if (
        se is None
        or moe.num_fused_shared_experts != 0
        or x.shape[0] < _PREFILL_SHARED_MIN_ROWS
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or se.swiglu_limit is None
    ):
        return None
    ops = _mxfp8_ops()
    if ops is None:
        return None
    scales = _mxfp8_shared_weights(moe)
    if scales is None:
        return None
    fp8, per_group_quant_hip, mxfp8_gemm, fused_clamp_act_mul = ops
    w13_scale, w2_scale = scales
    m = x.shape[0]
    q, s = per_group_quant_hip(
        x.contiguous(),
        quant_dtype=fp8,
        group_size=128,
        transpose_scale=True,
        scale_type=torch.float8_e8m0fnu,
    )
    w13 = se.gate_up_proj.weight
    gate_up = torch.empty((m, w13.shape[0]), dtype=torch.bfloat16, device=x.device)
    mxfp8_gemm(
        q,
        w13,
        s.contiguous(),
        w13_scale,
        gate_up,
        waves_per_eu=2,
        xcd_swizzle=0,
        w_scale_block="128x128",
    )
    a_q, a_s = fused_clamp_act_mul(
        gate_up,
        swiglu_limit=float(se.swiglu_limit),
        activation="silu",
        dtype_quant=fp8,
        quant_block_size=32,
        scale_dtype_fmt="ue8m0",
    )
    w2 = se.down_proj.weight
    out = torch.empty((m, w2.shape[0]), dtype=torch.bfloat16, device=x.device)
    mxfp8_gemm(
        a_q,
        w2,
        a_s.contiguous().view(torch.float8_e8m0fnu),
        w2_scale,
        out,
        waves_per_eu=2,
        xcd_swizzle=0,
        w_scale_block="1x32",
    )
    _log_once("DSv4 MegaMoE block: prefill MXFP8 shared expert on")
    return out
