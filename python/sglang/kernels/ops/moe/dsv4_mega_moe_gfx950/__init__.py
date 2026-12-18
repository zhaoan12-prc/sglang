"""DeepSeek-V4 MegaMoE Stage1/Stage2 for gfx950 with the shared expert fused in (FlyDSL).

Copies of aiter's FlyDSL MegaMoE kernels (``aiter/ops/flydsl/kernels/mega_moe``, aiter 285579b62,
FlyDSL 0.4) with one addition: an extra tile queue for the shared expert on the fixed-slot (decode)
instance.

- Stage1 runs the shared expert's gate_up GEMM, clamp-SiLU and MXFP8 requant on this rank's own
  rows while it waits for the cross-rank dispatch (``shared_args`` of ``run_mega_moe_stage1``).
- Stage2 runs the shared expert's down projection in blocks past the routed grid
  (``shared_args`` of ``run_mega_moe_stage2``).

The launchers keep aiter's ABI, so aiter's ``MegaMoEV2._run_joint`` drives them unchanged
(same launch order, same stream). The routed math is aiter's; with ``shared_args=None`` they
compute exactly what aiter's kernels compute.

These copies target the FlyDSL/aiter of the ROCm 7.2 image. ``load()`` returns ``None`` when they
cannot be imported or when the installed aiter launchers have a different ABI (for example FlyDSL
0.5); callers then keep aiter's kernels.
"""

from __future__ import annotations

import functools
import inspect
import logging
from types import SimpleNamespace

logger = logging.getLogger(__name__)


def _params(fn) -> list[str]:
    return [
        name
        for name, p in inspect.signature(fn).parameters.items()
        if p.kind is not inspect.Parameter.VAR_KEYWORD
    ]


@functools.cache
def load():
    """The fused Stage1/Stage2 launchers, or None if this aiter/FlyDSL cannot run them."""
    try:
        from aiter.ops.flydsl.kernels.mega_moe import mega_moe_stage1 as aiter_s1
        from aiter.ops.flydsl.kernels.mega_moe import mega_moe_stage2 as aiter_s2

        from . import mega_moe_stage1 as s1
        from . import mega_moe_stage2 as s2
    except Exception as exc:  # FlyDSL / aiter without the APIs these copies use
        logger.info("DSv4 fused MegaMoE kernels unavailable: %r", exc)
        return None
    extra = {"shared_args", "sh_tile0"}
    for ours, theirs in (
        (s1.run_mega_moe_stage1, aiter_s1.run_mega_moe_stage1),
        (s1.run_mega_moe_stage1_bundle, aiter_s1.run_mega_moe_stage1_bundle),
        (s2.run_mega_moe_stage2, aiter_s2.run_mega_moe_stage2),
    ):
        if [p for p in _params(ours) if p not in extra] != _params(theirs):
            logger.info(
                "DSv4 fused MegaMoE kernels off: aiter %s has a different ABI",
                theirs.__qualname__,
            )
            return None
    return SimpleNamespace(
        stage1=s1.run_mega_moe_stage1,
        stage1_bundle=s1.run_mega_moe_stage1_bundle,
        stage2=s2.run_mega_moe_stage2,
    )
