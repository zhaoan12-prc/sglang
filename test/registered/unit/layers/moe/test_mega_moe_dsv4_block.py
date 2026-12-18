"""DeepSeek-V4 MegaMoE block (SGLANG_HIP_DSV4_MEGA_MOE_BLOCK) on CPU: kernel loading and
its fallback, the decode / prefill launch configs, the shared-weight scale conversion and
when each path hands back to the stock one (kernels and MegaMoEV2 are stubbed)."""

import dataclasses
import inspect
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.layers.moe.mega_moe_dsv4_block as block
import sglang.srt.layers.moe.mega_moe_flydsl as mega_flydsl
from sglang.kernels.ops.moe import dsv4_mega_moe_gfx950 as kernels
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@dataclasses.dataclass(frozen=True)
class _Stage1:
    tile_n: int = 128
    num_waves: int = 4
    async_a_copy: bool = False
    mfma_amajor: bool = False
    num_dispatch_cu: int = 64
    b_nt: int = 2


@dataclasses.dataclass(frozen=True)
class _Stage2:
    block_n: int = 64
    use_nt: bool = True
    b2stage: int = 0
    aligned_pair: bool = False


@dataclasses.dataclass(frozen=True)
class _Config:
    stage1: _Stage1 = _Stage1()
    stage2: _Stage2 = _Stage2()


class _Mega:
    """MegaMoEV2 stand-in: buckets are powers of two from 64 up to mtpr."""

    def __init__(self, mtpr, *, fixed_slot, aligned_pair_from=None):
        self.mtpr = mtpr
        self._s1_fixed_slot = fixed_slot
        self._a_dtype = "fp8"
        self.selected = []
        self._aligned_pair_from = aligned_pair_from

    def _bucket(self, tokens):
        bucket = 64
        while bucket < tokens:
            bucket *= 2
        return bucket

    def _select_config(self, tokens):
        bucket = self._bucket(tokens)
        self.selected.append(tokens)
        self._active_bundle_entry = SimpleNamespace(token_bucket=bucket)
        aligned = (
            self._aligned_pair_from is not None and bucket >= self._aligned_pair_from
        )
        return _Config(stage2=_Stage2(aligned_pair=aligned))

    def forward(self, x, wts, ids, *, slice_output=True):
        # what aiter's forward does with the config it selects
        return self._select_config(x.shape[0])


def _launcher(*, extra=()):
    def launcher(a, b, stream, *, tile_n=128, **kw):
        pass

    if not extra:
        return launcher
    sig = inspect.signature(launcher)
    params = list(sig.parameters.values())
    params[-1:-1] = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
        for name in extra
    ]
    launcher.__signature__ = sig.replace(parameters=params)
    return launcher


class TestKernelLoad(CustomTestCase):
    def _modules(self, ours_extra=("shared_args", "sh_tile0"), theirs=None):
        pkg = "aiter.ops.flydsl.kernels.mega_moe"
        ours_pkg = "sglang.kernels.ops.moe.dsv4_mega_moe_gfx950"
        theirs = theirs or _launcher()
        mods = {}
        for prefix, launcher in (
            (pkg, theirs),
            (ours_pkg, _launcher(extra=ours_extra)),
        ):
            for stage, names in (
                (
                    "mega_moe_stage1",
                    ("run_mega_moe_stage1", "run_mega_moe_stage1_bundle"),
                ),
                ("mega_moe_stage2", ("run_mega_moe_stage2",)),
            ):
                mod = ModuleType(f"{prefix}.{stage}")
                for name in names:
                    setattr(mod, name, launcher)
                mods[f"{prefix}.{stage}"] = mod
        for parent in (
            "aiter",
            "aiter.ops",
            "aiter.ops.flydsl",
            "aiter.ops.flydsl.kernels",
            pkg,
        ):
            mods.setdefault(parent, ModuleType(parent))
        mods[pkg].mega_moe_stage1 = mods[f"{pkg}.mega_moe_stage1"]
        mods[pkg].mega_moe_stage2 = mods[f"{pkg}.mega_moe_stage2"]
        return mods

    def _load(self, mods):
        kernels.load.cache_clear()
        try:
            with patch.dict(sys.modules, mods):
                saved = {
                    name: getattr(kernels, name, None)
                    for name in ("mega_moe_stage1", "mega_moe_stage2")
                }
                for name in saved:
                    module = mods.get(f"{kernels.__name__}.{name}")
                    if module is None:
                        # a None sys.modules entry makes the import raise
                        kernels.__dict__.pop(name, None)
                    else:
                        setattr(kernels, name, module)
                try:
                    return kernels.load()
                finally:
                    for name, value in saved.items():
                        if value is None:
                            kernels.__dict__.pop(name, None)
                        else:
                            setattr(kernels, name, value)
        finally:
            kernels.load.cache_clear()

    def test_matching_abi_loads(self):
        loaded = self._load(self._modules())
        self.assertIsNotNone(loaded)
        self.assertTrue(callable(loaded.stage1) and callable(loaded.stage2))

    def test_abi_mismatch_disables(self):
        def other(a, b, stream, *, tile_n=128, new_knob=0, **kw):
            pass

        self.assertIsNone(self._load(self._modules(theirs=other)))

    def test_import_failure_disables(self):
        mods = self._modules()
        mods["sglang.kernels.ops.moe.dsv4_mega_moe_gfx950.mega_moe_stage1"] = None
        self.assertIsNone(self._load(mods))


class TestDecodeConfig(CustomTestCase):
    def test_bucket_override(self):
        mega = _Mega(512, fixed_slot=True)
        config = block._decode_config(mega, 40)
        self.assertEqual(config.stage1.tile_n, 256)
        self.assertEqual(config.stage1.num_waves, 8)
        self.assertEqual(config.stage1.num_dispatch_cu, 192)
        self.assertEqual(config.stage2.block_n, 128)
        self.assertIs(block._decode_config(mega, 50), config)

    def test_capacity_specific_entry_wins(self):
        config = block._decode_config(_Mega(1024, fixed_slot=True), 100)
        self.assertEqual(config.stage1.num_dispatch_cu, 128)
        self.assertEqual(config.stage1.b_nt, 0)
        self.assertEqual(config.stage2.block_n, 256)
        config = block._decode_config(_Mega(512, fixed_slot=True), 100)
        self.assertEqual(config.stage1.num_dispatch_cu, 160)
        self.assertEqual(config.stage2, _Stage2())

    def test_untuned_bucket_keeps_aiter_config(self):
        self.assertEqual(
            block._decode_config(_Mega(1024, fixed_slot=True), 600), _Config()
        )


class TestPrefillConfig(CustomTestCase):
    def _forward(self, mega, tokens, is_hash=False):
        x = torch.zeros(tokens, 8, dtype=torch.bfloat16)
        return block.prefill_mega_forward(mega, x, None, None, is_hash=is_hash)

    def test_bucket_floor(self):
        mega = _Mega(16384, fixed_slot=False)
        config = self._forward(mega, 100)
        self.assertEqual(mega.selected[-1], 2048)
        self.assertEqual(config.stage2.b2stage, 0)

    def test_hash_layer_keeps_its_bucket(self):
        mega = _Mega(16384, fixed_slot=False)
        self.assertIsNone(self._forward(mega, 100, is_hash=True))

    def test_large_prefill_double_buffers_stage2(self):
        mega = _Mega(16384, fixed_slot=False)
        config = self._forward(mega, 9000, is_hash=True)
        self.assertEqual(config.stage2.b2stage, 1)
        self.assertEqual(mega.selected[-1], 9000)

    def test_unchanged_config_is_stock(self):
        self.assertIsNone(self._forward(_Mega(16384, fixed_slot=False), 4096))

    def test_aligned_pair_and_fixed_slot_are_stock(self):
        mega = _Mega(16384, fixed_slot=False, aligned_pair_from=2048)
        self.assertIsNone(self._forward(mega, 100))
        self.assertIsNone(self._forward(_Mega(512, fixed_slot=True), 100))

    def test_view_is_read_only(self):
        view = block._ConfigView(_Mega(64, fixed_slot=False), 64, _Config())
        self.assertEqual(view.mtpr, 64)
        with self.assertRaises(AttributeError):
            view.mtpr = 1


def _linear(scale, *, shuffled=True, n=256, k=512):
    return SimpleNamespace(
        weight=torch.zeros(n, k, dtype=torch.uint8),
        weight_scale_inv=torch.nn.Parameter(scale, requires_grad=False),
        aiter_bpreshuffled=shuffled,
    )


class TestSharedScales(CustomTestCase):
    def test_power_of_two_scales(self):
        scale = torch.tensor([[2.0**-8, 1.0, 4.0, 0.5]] * 2)
        e8 = block._e8m0_block_scales(_linear(scale))
        self.assertTrue(
            torch.equal(e8[0], torch.tensor([119, 127, 129, 126], dtype=torch.uint8))
        )

    def test_rejected_layouts(self):
        pow2 = torch.ones(2, 4)
        self.assertIsNone(block._e8m0_block_scales(_linear(pow2 * 3)))
        self.assertIsNone(block._e8m0_block_scales(_linear(pow2, shuffled=False)))
        self.assertIsNone(block._e8m0_block_scales(_linear(torch.ones(2, 3))))
        self.assertIsNone(block._e8m0_block_scales(_linear(pow2 * 0)))


def _moe(*, shared=True, fused_shared=0, swiglu_limit=10.0):
    return SimpleNamespace(
        num_fused_shared_experts=fused_shared,
        shared_experts=SimpleNamespace(swiglu_limit=swiglu_limit) if shared else None,
    )


class TestDecodeFallback(CustomTestCase):
    def _mega(self, *, fixed_slot=True, a_dtype="fp8"):
        mega = _Mega(512, fixed_slot=fixed_slot)
        mega._a_dtype = a_dtype
        mega.swiglu_limit = 10.0
        return mega

    def _run(self, moe, mega, x=None):
        x = torch.zeros(4, 8, dtype=torch.bfloat16) if x is None else x
        return block.forward_fused_decode(moe, mega, x, None)

    def test_unsupported_inputs_take_the_stock_path(self):
        with patch.object(block, "_kernels", side_effect=AssertionError):
            self.assertIsNone(self._run(_moe(shared=False), self._mega()))
            self.assertIsNone(self._run(_moe(fused_shared=1), self._mega()))
            self.assertIsNone(self._run(_moe(), self._mega(fixed_slot=False)))
            self.assertIsNone(self._run(_moe(), self._mega(a_dtype="fp4")))
            self.assertIsNone(self._run(_moe(swiglu_limit=7.0), self._mega()))
            self.assertIsNone(
                self._run(_moe(), self._mega(), torch.zeros(4, 8, dtype=torch.float16))
            )
            self.assertIsNone(
                self._run(_moe(), self._mega(), torch.zeros(0, 8, dtype=torch.bfloat16))
            )

    def test_missing_kernels_take_the_stock_path(self):
        with (
            patch.object(block, "_kernels", return_value=None),
            patch.object(block, "dsv4_mega_route", side_effect=AssertionError),
        ):
            self.assertIsNone(self._run(_moe(), self._mega()))


class TestFlag(CustomTestCase):
    def test_block_implies_router(self):
        with (
            envs.SGLANG_HIP_DSV4_MEGA_MOE_BLOCK.override(True),
            envs.SGLANG_HIP_DSV4_MEGA_MOE_ROUTER.override(False),
            patch.object(mega_flydsl, "_is_gfx1250", False),
        ):
            self.assertTrue(mega_flydsl._use_dsv4_mega_block())
            self.assertTrue(mega_flydsl._use_dsv4_mega_router())

    def test_prefill_step_skips_the_decode_block(self):
        with (
            patch.object(mega_flydsl, "_select_mtpr", return_value=16384),
            patch.object(mega_flydsl, "_decode_mtpr", return_value=512),
            patch.object(
                mega_flydsl, "_get_or_build_mega_moe", side_effect=AssertionError
            ),
        ):
            self.assertIsNone(
                mega_flydsl._forward_dsv4_block_decode(Mock(), None, None, None)
            )


if __name__ == "__main__":
    unittest.main()
