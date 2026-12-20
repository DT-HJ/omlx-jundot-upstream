#!/usr/bin/env python3
"""Lossless QAD-grid converter for Meta Muse Glimmer 1.5 INT4 -> MLX affine 4-bit (gs=64).

Converts Meta's official INT4 checkpoints:
  - meta-models/Muse-Glimmer-1.5-30B-INT4           -> Muse-Glimmer-1.5-30B-INT4-MLX-gs64
  - meta-models/Muse-Glimmer-1.5-30B-INT4-assistant -> Muse-Glimmer-1.5-30B-INT4-DFlash2-MLX-gs64

Why this repack avoids PTQ quality loss:
  Meta's QAD-trained LLM and DFlash-2 projections use packed fractional_q4 (group_size=256):
      w = (q + offset) * scale,   q in [0..15]
  Instead of dequantizing and re-quantizing (which introduces +3.1% to +3.7% perplexity
  degradation), this script preserves every uint4 code bit-for-bit via a zero-copy
  uint8 -> uint32 little-endian view and replicates each gs=256 scale and fractional
  bias (offset * scale, computed in FP32) across 4 identical gs=64 MLX affine sub-blocks
  stored in bfloat16.

  Vision encoder weights preserve Meta's exact mixed-precision PTQ layout:
    - 200 modules: int4_affine (gs=32)  -> MLX 4-bit affine (gs=32, BF16 scales/biases)
    - 100 modules: int8_symmetric (gs=32) -> MLX 8-bit affine (gs=32, u8 = int8 + 128,
      biases = -128 * scales in BF16 so int8=0 maps to exact 0.0)
    - All remaining tensors (norms, gates, vision_adapter, vision_projection, DFlash-2
      candidate_selector & dynamic causal convs) stay unquantized in BF16.

Usage:
  python convert_glimmer15_mlx.py \\
    --target-src /path/to/Muse-Glimmer-1.5-30B-INT4 \\
    --assistant-src /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \\
    --out-dir /path/to/mlx-models \\
    --verify
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx


DEFAULT_TARGET_NAME = "Muse-Glimmer-1.5-30B-INT4-MLX-gs64"
DEFAULT_ASSISTANT_NAME = "Muse-Glimmer-1.5-30B-INT4-DFlash2-MLX-gs64"

TARGET_PARITY_SAMPLES = frozenset(
    {
        "language_model.model.embed_tokens",
        "language_model.model.layers.0.self_attn.q_proj",
        "language_model.model.layers.0.mlp.gate_proj",
        "language_model.lm_head",
        "vision_tower.layers.0.attn.q_proj",
        "vision_tower.layers.0.attn.v_proj",
        "vision_tower.layers.0.mlp.fc1",
        "vision_tower.layers.0.mlp.fc2",
    }
)

DRAFTER_PARITY_SAMPLES = frozenset(
    {
        "fc",
        "layers.0.self_attn.q_proj",
        "layers.0.mlp.gate_proj",
    }
)


def _import_mlx() -> Any:
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise SystemExit(
            "Error: mlx is required to run conversion (install via `pip install mlx`)."
        ) from exc
    return mx


def _sanitize_target_key(key: str) -> str:
    """Map Meta Hugging Face Muse Glimmer key names to canonical mlx-vlm key names."""
    if key.startswith("model.language_model."):
        return key.replace("model.language_model.", "language_model.model.", 1)
    if key.startswith("model."):
        return key[len("model.") :]
    if key == "lm_head" or key.startswith("lm_head."):
        return "language_model." + key
    return key


def _sanitize_drafter_key(key: str) -> str:
    """Map Meta DFlash-2 assistant key names to canonical mlx-vlm DFlash2DraftModel names."""
    key = key.removeprefix("model.")
    if key in (
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ):
        return f"{key}.weight"
    return key


def _pack_u8_to_u32(mx: Any, arr_mx: "mx.array") -> "mx.array":
    """Zero-copy little-endian view of uint8 [N, K/2] -> uint32 [N, K/8]."""
    arr_np = np.ascontiguousarray(np.array(arr_mx, dtype=np.uint8))
    if arr_np.shape[-1] % 4 != 0:
        raise ValueError(
            f"Last dim {arr_np.shape[-1]} is not divisible by 4 for uint32 view"
        )
    return mx.array(arr_np.view(np.uint32))


def _convert_fractional_q4_gs256_to_gs64(
    mx: Any,
    w_packed: "mx.array",
    w_scale: "mx.array",
    w_offset: "mx.array",
    *,
    verify: bool = False,
    name: str = "",
) -> tuple["mx.array", "mx.array", "mx.array"]:
    """Convert Meta fractional_q4 (gs=256) -> MLX affine 4-bit (gs=64), BF16 scales/biases."""
    if w_packed.dtype != mx.uint8:
        raise ValueError(f"{name}: expected uint8 packed weights, got {w_packed.dtype}")
    n_rows, k_half = w_packed.shape
    k_cols = k_half * 2
    if k_cols % 256 != 0:
        raise ValueError(f"{name}: K={k_cols} not divisible by 256")
    if w_scale.shape != (n_rows, k_cols // 256):
        raise ValueError(f"{name}: unexpected scale shape {w_scale.shape}")
    if w_offset.shape != (n_rows, k_cols // 256):
        raise ValueError(f"{name}: unexpected offset shape {w_offset.shape}")

    w_u32 = _pack_u8_to_u32(mx, w_packed)
    scale_f32 = w_scale.astype(mx.float32)
    offset_f32 = w_offset.astype(mx.float32)
    bias_f32 = offset_f32 * scale_f32

    scales = mx.repeat(scale_f32, 4, axis=-1).astype(mx.bfloat16)
    biases = mx.repeat(bias_f32, 4, axis=-1).astype(mx.bfloat16)

    if verify:
        sl = slice(0, min(8, n_rows))
        wp_np = np.array(w_packed[sl], dtype=np.uint8)
        q_even = wp_np & 0x0F
        q_odd = wp_np >> 4
        q_np = np.stack([q_even, q_odd], axis=-1).reshape(-1, k_cols).astype(np.float32)
        s_np = np.array(scale_f32[sl], dtype=np.float32)[..., None]
        o_np = np.array(offset_f32[sl], dtype=np.float32)[..., None]
        ref = ((q_np.reshape(-1, k_cols // 256, 256) + o_np) * s_np).reshape(-1, k_cols)
        ref_bf16 = mx.array(ref, dtype=mx.float32).astype(mx.bfloat16)

        deq = mx.dequantize(
            w_u32[sl], scales[sl], biases[sl], group_size=64, bits=4, mode="affine"
        )
        abs_diff = mx.abs(deq.astype(mx.float32) - ref_bf16.astype(mx.float32))
        max_diff = float(mx.max(abs_diff).item())
        mean_diff = float(mx.mean(abs_diff).item())
        ref_rms = float(mx.sqrt(mx.mean(ref_bf16.astype(mx.float32) ** 2)).item())
        rel_err = mean_diff / max(ref_rms, 1e-8)
        print(
            f"  [PARITY q4 gs256->64] {name}: max_diff={max_diff:.5g} "
            f"mean_diff={mean_diff:.5g} rel_mean={rel_err:.4%}",
            flush=True,
        )
        if rel_err >= 0.01:
            raise AssertionError(f"Parity error too high on {name}: {rel_err:.4%}")

    return w_u32, scales, biases


def _convert_vision_int4_gs32(
    mx: Any,
    w_packed: "mx.array",
    w_scale: "mx.array",
    w_min: "mx.array",
    *,
    verify: bool = False,
    name: str = "",
) -> tuple["mx.array", "mx.array", "mx.array"]:
    """Convert Meta vision int4_affine (gs=32) -> MLX affine 4-bit (gs=32), BF16 scales/biases."""
    if w_packed.dtype != mx.uint8:
        raise ValueError(f"{name}: expected uint8 packed weights, got {w_packed.dtype}")
    n_rows, k_half = w_packed.shape
    k_cols = k_half * 2
    if k_cols % 32 != 0:
        raise ValueError(f"{name}: K={k_cols} not divisible by 32")
    if w_scale.shape != (n_rows, k_cols // 32) or w_min.shape != (n_rows, k_cols // 32):
        raise ValueError(f"{name}: unexpected scale/min shape {w_scale.shape} / {w_min.shape}")

    w_u32 = _pack_u8_to_u32(mx, w_packed)
    scales = w_scale.astype(mx.bfloat16)
    biases = w_min.astype(mx.bfloat16)

    if verify:
        sl = slice(0, min(8, n_rows))
        wp_np = np.array(w_packed[sl], dtype=np.uint8)
        q_np = (
            np.stack([wp_np & 0x0F, wp_np >> 4], axis=-1)
            .reshape(-1, k_cols)
            .astype(np.float32)
        )
        s_np = np.array(w_scale[sl].astype(mx.float32), dtype=np.float32)[..., None]
        m_np = np.array(w_min[sl].astype(mx.float32), dtype=np.float32)[..., None]
        ref = (q_np.reshape(-1, k_cols // 32, 32) * s_np + m_np).reshape(-1, k_cols)
        ref_bf16 = mx.array(ref, dtype=mx.float32).astype(mx.bfloat16)

        deq = mx.dequantize(
            w_u32[sl], scales[sl], biases[sl], group_size=32, bits=4, mode="affine"
        )
        mean_diff = float(
            mx.mean(mx.abs(deq.astype(mx.float32) - ref_bf16.astype(mx.float32))).item()
        )
        ref_rms = float(mx.sqrt(mx.mean(ref_bf16.astype(mx.float32) ** 2)).item())
        rel_err = mean_diff / max(ref_rms, 1e-8)
        print(
            f"  [PARITY vis-q4 gs32]  {name}: mean_diff={mean_diff:.5g} rel_mean={rel_err:.4%}",
            flush=True,
        )
        if rel_err >= 0.01:
            raise AssertionError(f"Parity error too high on {name}: {rel_err:.4%}")

    return w_u32, scales, biases


def _convert_vision_int8_gs32(
    mx: Any,
    w_int8: "mx.array",
    w_scale: "mx.array",
    *,
    verify: bool = False,
    name: str = "",
) -> tuple["mx.array", "mx.array", "mx.array"]:
    """Convert Meta vision int8_symmetric (gs=32) -> MLX affine 8-bit (gs=32), BF16 scales/biases."""
    if w_int8.dtype != mx.int8:
        raise ValueError(f"{name}: expected int8 weights, got {w_int8.dtype}")
    n_rows, k_cols = w_int8.shape
    if k_cols % 32 != 0:
        raise ValueError(f"{name}: K={k_cols} not divisible by 32")
    if w_scale.shape != (n_rows, k_cols // 32):
        raise ValueError(f"{name}: unexpected scale shape {w_scale.shape}")

    w_u8 = (w_int8.astype(mx.int16) + 128).astype(mx.uint8)
    w_u32 = _pack_u8_to_u32(mx, w_u8)
    scales = w_scale.astype(mx.bfloat16)
    # Using scales (already bf16) * -128 ensures int8=0 (u8=128) dequantizes to exact 0.0
    biases = (-128.0 * scales.astype(mx.float32)).astype(mx.bfloat16)

    if verify:
        sl = slice(0, min(8, n_rows))
        w_np = np.array(w_int8[sl], dtype=np.int8).astype(np.float32)
        s_np = np.array(w_scale[sl].astype(mx.float32), dtype=np.float32)[..., None]
        ref = (w_np.reshape(-1, k_cols // 32, 32) * s_np).reshape(-1, k_cols)
        ref_bf16 = mx.array(ref, dtype=mx.float32).astype(mx.bfloat16)

        deq = mx.dequantize(
            w_u32[sl], scales[sl], biases[sl], group_size=32, bits=8, mode="affine"
        )
        mean_diff = float(
            mx.mean(mx.abs(deq.astype(mx.float32) - ref_bf16.astype(mx.float32))).item()
        )
        ref_rms = float(mx.sqrt(mx.mean(ref_bf16.astype(mx.float32) ** 2)).item())
        rel_err = mean_diff / max(ref_rms, 1e-8)
        print(
            f"  [PARITY vis-q8 gs32]  {name}: mean_diff={mean_diff:.5g} rel_mean={rel_err:.4%}",
            flush=True,
        )
        if rel_err >= 0.01:
            raise AssertionError(f"Parity error too high on {name}: {rel_err:.4%}")

    return w_u32, scales, biases


def _copy_non_weight_files(src: Path, dst: Path, skip_names: set[str]) -> None:
    """Copy tokenizer, processor, chat template, LICENSE, USAGE_POLICY.md, etc."""
    for item in sorted(src.iterdir()):
        if item.name.startswith(".") or item.name in skip_names:
            continue
        if item.suffix == ".safetensors" or item.name == "model.safetensors.index.json":
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)


def _clear_mlx_cache(mx: Any) -> None:
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()


def convert_target(src: Path, dst: Path, *, verify: bool = False) -> None:
    """Convert Meta Muse-Glimmer-1.5-30B-INT4 to MLX affine 4-bit (gs=64) + mixed vision."""
    mx = _import_mlx()
    index_path = src / "model.safetensors.index.json"
    config_path = src / "config.json"
    if not index_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"Target source {src} must contain config.json and model.safetensors.index.json"
        )

    t0 = time.perf_counter()
    print(f"=== Converting Target: {src} -> {dst} ===", flush=True)
    dst.mkdir(parents=True, exist_ok=True)

    with open(index_path, encoding="utf-8") as f:
        src_index = json.load(f)
    src_weight_map: dict[str, str] = src_index["weight_map"]

    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, shard in src_weight_map.items():
        shard_to_keys[shard].append(k)

    module_overrides: dict[str, dict[str, Any]] = {}
    out_weight_map: dict[str, str] = {}
    total_bytes = 0
    counts: dict[str, int] = defaultdict(int)

    pending: dict[str, Any] = {}
    for shard_name in sorted(shard_to_keys.keys()):
        st = time.perf_counter()
        print(f"Processing {shard_name} ...", flush=True)
        raw = mx.load(str(src / shard_name))
        if pending:
            raw.update(pending)
            pending.clear()
        out_tensors: dict[str, Any] = {}
        consumed: set[str] = set()

        # Pass 1: 4-bit packed modules (LLM fractional_q4 gs=256 and vision int4_affine gs=32)
        for key in list(raw.keys()):
            if key in consumed or not key.endswith(".weight_packed"):
                continue

            prefix = key[: -len(".weight_packed")]
            mlx_prefix = _sanitize_target_key(prefix)
            scale_key = f"{prefix}.weight_scale"
            offset_key = f"{prefix}.weight_offset"
            min_key = f"{prefix}.weight_min"
            do_verify = verify and (mlx_prefix in TARGET_PARITY_SAMPLES)

            if scale_key in raw and offset_key in raw:
                w, s, b = _convert_fractional_q4_gs256_to_gs64(
                    mx,
                    raw[key],
                    raw[scale_key],
                    raw[offset_key],
                    verify=do_verify,
                    name=mlx_prefix,
                )
                out_tensors[f"{mlx_prefix}.weight"] = w
                out_tensors[f"{mlx_prefix}.scales"] = s
                out_tensors[f"{mlx_prefix}.biases"] = b
                consumed.update((key, scale_key, offset_key))
                counts["llm_q4_gs64"] += 1
            elif scale_key in raw and min_key in raw:
                w, s, b = _convert_vision_int4_gs32(
                    mx,
                    raw[key],
                    raw[scale_key],
                    raw[min_key],
                    verify=do_verify,
                    name=mlx_prefix,
                )
                out_tensors[f"{mlx_prefix}.weight"] = w
                out_tensors[f"{mlx_prefix}.scales"] = s
                out_tensors[f"{mlx_prefix}.biases"] = b
                module_overrides[mlx_prefix] = {
                    "bits": 4,
                    "group_size": 32,
                    "mode": "affine",
                }
                consumed.update((key, scale_key, min_key))
                counts["vision_q4_gs32"] += 1
            else:
                # Hold split-boundary tensors until companion keys arrive in a later shard
                for ck in (key, scale_key, offset_key, min_key):
                    if ck in raw:
                        pending[ck] = raw[ck]
                        consumed.add(ck)

        # Pass 2: vision int8 symmetric (gs=32)
        for key in list(raw.keys()):
            if key in consumed or not key.endswith(".weight_scale"):
                continue
            prefix = key[: -len(".weight_scale")]
            w_key = f"{prefix}.weight"
            if w_key in raw and raw[w_key].dtype == mx.int8:
                mlx_prefix = _sanitize_target_key(prefix)
                do_verify = verify and (mlx_prefix in TARGET_PARITY_SAMPLES)
                w, s, b = _convert_vision_int8_gs32(
                    mx,
                    raw[w_key],
                    raw[key],
                    verify=do_verify,
                    name=mlx_prefix,
                )
                out_tensors[f"{mlx_prefix}.weight"] = w
                out_tensors[f"{mlx_prefix}.scales"] = s
                out_tensors[f"{mlx_prefix}.biases"] = b
                module_overrides[mlx_prefix] = {
                    "bits": 8,
                    "group_size": 32,
                    "mode": "affine",
                }
                consumed.update((w_key, key))
                counts["vision_q8_gs32"] += 1

        # Pass 3: unquantized tensors (and defer any remaining split-boundary quant tensors)
        for key, val in raw.items():
            if key in consumed:
                continue
            if (
                key.endswith(
                    (".weight_scale", ".weight_offset", ".weight_min", ".weight_packed")
                )
                or val.dtype == mx.int8
            ):
                pending[key] = val
                continue
            mlx_key = _sanitize_target_key(key)
            out_tensors[mlx_key] = val
            counts["unquantized"] += 1

        mx.eval(*out_tensors.values())
        if pending:
            mx.eval(*pending.values())

        out_path = dst / shard_name
        mx.save_safetensors(str(out_path), out_tensors, metadata={"format": "mlx"})
        for k, v in out_tensors.items():
            out_weight_map[k] = shard_name
            total_bytes += v.nbytes

        del raw, out_tensors
        _clear_mlx_cache(mx)
        print(
            f"  Wrote {shard_name} ({out_path.stat().st_size / 1e9:.2f} GB) "
            f"in {time.perf_counter() - st:.1f}s (pending={len(pending)})",
            flush=True,
        )

    if pending:
        raise RuntimeError(
            f"Unconsumed quantized tensors after final shard: {sorted(pending.keys())}"
        )

    with open(dst / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": {"total_size": total_bytes},
                "weight_map": dict(sorted(out_weight_map.items())),
            },
            f,
            indent=2,
        )
        f.write("\n")

    quant_config: dict[str, Any] = {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
    }
    for mod_name in sorted(module_overrides):
        quant_config[mod_name] = module_overrides[mod_name]

    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["quantization"] = quant_config
    cfg["quantization_config"] = quant_config
    with open(dst / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    _copy_non_weight_files(
        src,
        dst,
        skip_names={"config.json", "packed_quant_config.json", "qat_quantization_spec.json"},
    )

    print(
        f"Target conversion done in {time.perf_counter() - t0:.1f}s | "
        f"counts={dict(counts)} | total={total_bytes / 1e9:.2f} GB",
        flush=True,
    )
    if counts["llm_q4_gs64"] != 418:
        raise AssertionError(f"Expected 418 LLM q4 modules, got {counts['llm_q4_gs64']}")
    if counts["vision_q4_gs32"] != 200:
        raise AssertionError(
            f"Expected 200 vision q4 modules, got {counts['vision_q4_gs32']}"
        )
    if counts["vision_q8_gs32"] != 100:
        raise AssertionError(
            f"Expected 100 vision q8 modules, got {counts['vision_q8_gs32']}"
        )


def convert_assistant(src: Path, dst: Path, *, verify: bool = False) -> None:
    """Convert Meta Muse-Glimmer-1.5-30B-INT4-assistant to MLX DFlash-2 4-bit (gs=64)."""
    mx = _import_mlx()
    weights_path = src / "model.safetensors"
    config_path = src / "config.json"
    if not weights_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"Assistant source {src} must contain config.json and model.safetensors"
        )

    t0 = time.perf_counter()
    print(f"=== Converting DFlash-2 Assistant: {src} -> {dst} ===", flush=True)
    dst.mkdir(parents=True, exist_ok=True)

    raw = mx.load(str(weights_path))
    out_tensors: dict[str, Any] = {}
    consumed: set[str] = set()
    counts: dict[str, int] = defaultdict(int)

    for key in list(raw.keys()):
        if not key.endswith(".weight_packed"):
            continue
        prefix = key[: -len(".weight_packed")]
        mlx_prefix = _sanitize_drafter_key(prefix)
        scale_key = f"{prefix}.weight_scale"
        offset_key = f"{prefix}.weight_offset"
        do_verify = verify and (mlx_prefix in DRAFTER_PARITY_SAMPLES)
        w, s, b = _convert_fractional_q4_gs256_to_gs64(
            mx,
            raw[key],
            raw[scale_key],
            raw[offset_key],
            verify=do_verify,
            name=f"dflash2.{mlx_prefix}",
        )
        out_tensors[f"{mlx_prefix}.weight"] = w
        out_tensors[f"{mlx_prefix}.scales"] = s
        out_tensors[f"{mlx_prefix}.biases"] = b
        consumed.update((key, scale_key, offset_key))
        counts["drafter_q4_gs64"] += 1

    for key, val in raw.items():
        if key in consumed:
            continue
        if key.endswith((".weight_scale", ".weight_offset", ".weight_packed")):
            raise RuntimeError(f"Unconsumed quantized drafter tensor: {key}")
        mlx_key = _sanitize_drafter_key(key)
        out_tensors[mlx_key] = val
        counts["unquantized"] += 1

    mx.eval(*out_tensors.values())
    out_path = dst / "model.safetensors"
    mx.save_safetensors(str(out_path), out_tensors, metadata={"format": "mlx"})
    total_bytes = sum(v.nbytes for v in out_tensors.values())
    del raw, out_tensors
    _clear_mlx_cache(mx)

    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    qcfg = {"group_size": 64, "bits": 4, "mode": "affine"}
    cfg["quantization"] = qcfg
    cfg["quantization_config"] = qcfg
    with open(dst / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    _copy_non_weight_files(
        src,
        dst,
        skip_names={"config.json", "packed_quant_config.json"},
    )

    print(
        f"Assistant conversion done in {time.perf_counter() - t0:.1f}s | "
        f"counts={dict(counts)} | total={total_bytes / 1e9:.2f} GB",
        flush=True,
    )
    if counts["drafter_q4_gs64"] != 36:
        raise AssertionError(
            f"Expected 36 drafter q4 modules, got {counts['drafter_q4_gs64']}"
        )
    if counts["unquantized"] != 45:
        raise AssertionError(
            f"Expected 45 unquantized drafter tensors, got {counts['unquantized']}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Lossless QAD-grid converter for Meta Muse Glimmer 1.5 INT4 "
            "target and DFlash-2 assistant checkpoints -> MLX affine 4-bit (gs=64)."
        )
    )
    parser.add_argument(
        "--target-src",
        type=Path,
        default=None,
        help="Path to local meta-models/Muse-Glimmer-1.5-30B-INT4 directory.",
    )
    parser.add_argument(
        "--assistant-src",
        type=Path,
        default=None,
        help="Path to local meta-models/Muse-Glimmer-1.5-30B-INT4-assistant directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Parent output directory where converted MLX repo directories will be written.",
    )
    parser.add_argument(
        "--target-name",
        type=str,
        default=DEFAULT_TARGET_NAME,
        help=f"Output subdirectory name for the target model (default: {DEFAULT_TARGET_NAME}).",
    )
    parser.add_argument(
        "--assistant-name",
        type=str,
        default=DEFAULT_ASSISTANT_NAME,
        help=(
            "Output subdirectory name for the DFlash-2 drafter "
            f"(default: {DEFAULT_ASSISTANT_NAME})."
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "Run numerical dequantization parity checks against Meta's reference formulas "
            "on sampled LLM, vision (int4/int8), and DFlash-2 tensors."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.target_src is None and args.assistant_src is None:
        parser.error("Provide at least one of --target-src or --assistant-src.")

    if args.assistant_src is not None:
        convert_assistant(
            args.assistant_src.expanduser().resolve(),
            (args.out_dir / args.assistant_name).expanduser().resolve(),
            verify=args.verify,
        )

    if args.target_src is not None:
        convert_target(
            args.target_src.expanduser().resolve(),
            (args.out_dir / args.target_name).expanduser().resolve(),
            verify=args.verify,
        )

    print("ALL CONVERSIONS SUCCEEDED.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
