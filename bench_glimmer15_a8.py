#!/usr/bin/env python3
"""Muse Glimmer 1.5 A8 prefill benchmark + coverage + decode regression."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

WORKTREE = "/Users/hjlee/Projects/omlx-glimmer15-a8"
sys.path.insert(0, WORKTREE)

import mlx.core as mx

from omlx.patches.mlx_vlm_muse_glimmer_compat import (
    apply_mlx_vlm_muse_glimmer_compat_patch,
)

apply_mlx_vlm_muse_glimmer_compat_patch()

from mlx_vlm import load
from omlx.patches import qwen35_oq_a8 as a8
from omlx.patches.qwen35_q4_mlp import (
    apply_muse_glimmer_q4_prefill_patch,
    apply_qwen35_q4_mlp_patch,
    apply_qwen35_q4_prefill_linear_patch,
)

PROJECTIONS = {
    "attn": ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


def lm_forward(model, input_ids, cache):
    lm = model.language_model
    out = lm(input_ids, cache=cache)
    return out.logits if hasattr(out, "logits") else out


def backbone_forward(model, input_ids, cache):
    lm = model.language_model
    return lm.model(input_ids, cache=cache)


def tag_model(model, on: bool, min_tokens: int):
    if on:
        a8.apply_qwen35_oq_a8_patch(model, min_tokens=min_tokens)
    else:
        for _, module in model.named_modules():
            if hasattr(module, a8._CONFIG_ATTR):
                delattr(module, a8._CONFIG_ATTR)


def coverage(model):
    rows = []
    summary = {}
    layers = model.language_model.model.layers
    for idx, layer in enumerate(layers):
        for kind, parent, names in (
            ("attn", layer.self_attn, PROJECTIONS["attn"]),
            ("mlp", layer.mlp, PROJECTIONS["mlp"]),
        ):
            for name in names:
                linear = getattr(parent, name)
                bits = getattr(linear, "bits", None)
                plan = a8.classify_linear(linear)
                logical = int(linear.weight.shape[0]) * int(linear.scales.shape[1]) * 64
                key = f"{kind}.{name}:Q{bits}"
                entry = {
                    "layer": idx,
                    "kind": kind,
                    "name": name,
                    "bits": bits,
                    "logical_weights": logical,
                    "routed": plan is not None,
                    "plan": None if plan is None else plan.kernel,
                }
                rows.append(entry)
                s = summary.setdefault(
                    key,
                    {
                        "projections": 0,
                        "layers": set(),
                        "logical_weights": 0,
                        "routed": 0,
                        "fallback": 0,
                    },
                )
                s["projections"] += 1
                s["layers"].add(idx)
                s["logical_weights"] += logical
                if plan is not None:
                    s["routed"] += 1
                else:
                    s["fallback"] += 1
    out = {"by_projection": {}, "totals": {}}
    total_w = 0
    routed_w = 0
    total_p = 0
    routed_p = 0
    for key, s in sorted(summary.items()):
        total_w += s["logical_weights"]
        total_p += s["projections"]
        # routed weight is same as logical when routed; fallback weight separate
        if s["fallback"] == 0:
            routed_w += s["logical_weights"]
            routed_p += s["projections"]
        out["by_projection"][key] = {
            "projections": s["projections"],
            "layers": len(s["layers"]),
            "logical_weights": s["logical_weights"],
            "routed": s["routed"],
            "fallback": s["fallback"],
        }
    # bit-by-bit totals
    bits_summary = {}
    for r in rows:
        b = r["bits"]
        s = bits_summary.setdefault(
            b, {"projections": 0, "layers": set(), "logical_weights": 0, "routed": 0, "fallback": 0}
        )
        s["projections"] += 1
        s["layers"].add(r["layer"])
        s["logical_weights"] += r["logical_weights"]
        s["routed" if r["routed"] else "fallback"] += 1
    out["by_bits"] = {
        str(b): {
            **{k: v for k, v in s.items() if k != "layers"},
            "layers": len(s["layers"]),
        }
        for b, s in sorted(bits_summary.items(), key=lambda kv: str(kv[0]))
    }
    fb_w = total_w - routed_w
    out["totals"] = {
        "projections": total_p,
        "routed_projections": routed_p,
        "fallback_projections": total_p - routed_p,
        "rooted_or_projection_sites": len({(r["layer"], r["kind"], r["name"]) for r in rows}),
        "logical_weights": total_w,
        "routed_logical_weights": routed_w,
        "fallback_logical_weights": fb_w,
        "routed_weight_pct": 100.0 * routed_w / max(total_w, 1),
        "fallback_weight_pct": 100.0 * fb_w / max(total_w, 1),
        "layers": len(layers),
    }
    # lm_head separately
    lm_head = model.language_model.lm_head
    if hasattr(lm_head, "weight") and hasattr(lm_head, "scales"):
        logical = int(lm_head.weight.shape[0]) * int(lm_head.scales.shape[1]) * 64
        plan = a8.classify_linear(lm_head)
        out["lm_head"] = {
            "bits": getattr(lm_head, "bits", None),
            "logical_weights": logical,
            "would_classify": plan is not None,
            "plan": None if plan is None else plan.kernel,
            "routed": False,
        }
    return out


def bench_prefill(model, base_ids, min_tokens, modes=("off", "on"), warmup_ms=None):
    results = {}
    for ctx, reps in ((2048, 3), (8192, 2), (16384, 1), (32768, 1)):
        ids = (base_ids * ((ctx // len(base_ids)) + 1))[:ctx]
        x = mx.array([ids], dtype=mx.int32)
        results[str(ctx)] = {}
        for mode in modes:
            tag_model(model, mode == "on", min_tokens)
            # warmup at 512 for each mode/context, matching prior protocol
            wc = model.language_model.make_cache()
            wl = lm_forward(model, mx.array([ids[:512]], dtype=mx.int32), wc)
            mx.eval(wl)
            del wc, wl
            mx.clear_cache()
            times = []
            for _ in range(reps):
                cache = model.language_model.make_cache()
                t0 = time.perf_counter()
                logits = lm_forward(model, x, cache)[:, -1:, :]
                mx.eval(logits)
                dt = time.perf_counter() - t0
                times.append(dt)
                del cache, logits
                mx.clear_cache()
            best = min(times)
            results[str(ctx)][mode] = {
                "tok_s_best": ctx / best,
                "tok_s_mean": ctx / (sum(times) / len(times)),
                "times_s": times,
            }
            print(
                f"ctx={ctx:6d} mode={mode:3s} best={ctx / best:7.1f} tok/s "
                f"mean={ctx / (sum(times) / len(times)):7.1f} times={[round(t,3) for t in times]}",
                flush=True,
            )
    return results


def bench_decode_and_check(model, base_ids, min_tokens):
    ctx = 2048
    ids = (base_ids * ((ctx // len(base_ids)) + 1))[:ctx]
    x = mx.array([ids], dtype=mx.int32)
    out = {}
    tokens = {}
    # spy stage_a during decode
    orig_stage_a = a8.stage_a
    stage_calls = {"decode": 0}

    def spy(*args, **kwargs):
        stage_calls["decode"] += 1
        return orig_stage_a(*args, **kwargs)

    for mode in ("off", "on"):
        tag_model(model, mode == "on", min_tokens)
        cache = model.language_model.make_cache()
        logits = lm_forward(model, x, cache)[:, -1:, :]
        mx.eval(logits)
        tok = int(mx.argmax(logits[0, 0]).item())
        seq = [tok]
        # warm up decode 8
        for _ in range(8):
            logits = lm_forward(model, mx.array([[tok]], dtype=mx.int32), cache)
            mx.eval(logits)
            tok = int(mx.argmax(logits[0, 0]).item())
            seq.append(tok)
        # timed 32 decode steps, with spy installed only on mode on/off
        a8.stage_a = spy
        stage_calls["decode"] = 0
        t0 = time.perf_counter()
        for _ in range(32):
            logits = lm_forward(model, mx.array([[tok]], dtype=mx.int32), cache)
            mx.eval(logits)
            tok = int(mx.argmax(logits[0, 0]).item())
            seq.append(tok)
        dt = time.perf_counter() - t0
        a8.stage_a = orig_stage_a
        out[mode] = {
            "decode_tok_s": 32 / dt,
            "decode_s": dt,
            "stage_a_calls_in_decode": stage_calls["decode"],
        }
        tokens[mode] = seq
        print(
            f"decode 2048 mode={mode:3s}: {32 / dt:6.2f} tok/s stage_a_calls={stage_calls['decode']}",
            flush=True,
        )
        del cache, logits
        mx.clear_cache()
    out["greedy_tokens_equal"] = tokens["off"] == tokens["on"]
    out["first_3_off"] = tokens["off"][:3]
    out["first_3_on"] = tokens["on"][:3]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/hjlee/Models/Muse-Glimmer-1.5-30B-INT4-MLX-gs64")
    ap.add_argument("--min-tokens", type=int, default=128)
    ap.add_argument("--out", default="/private/tmp/glimmer15_a8_bench.json")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model} ...", flush=True)
    model, processor = load(args.model)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    print(f"Loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    # Same production prefill setup as engine/vlm.py.
    apply_qwen35_q4_mlp_patch()
    apply_qwen35_q4_prefill_linear_patch(model)
    apply_muse_glimmer_q4_prefill_patch()

    # Tag once so classification/coverage is available; do not leave untagged for off bench.
    cov = coverage(model)
    print("COVERAGE " + json.dumps(cov, indent=2), flush=True)

    base_ids = tokenizer.encode("def f(x):\n    return x * 2 + 1\n" * 60)
    print(f"base_ids len={len(base_ids)}", flush=True)

    results = {"model": args.model, "min_tokens": args.min_tokens, "coverage": cov}

    # lm_head share: time backbone vs full at 2K/8K on the OFF path first.
    lm_share = {}
    for ctx in (2048, 8192):
        ids = (base_ids * ((ctx // len(base_ids)) + 1))[:ctx]
        x = mx.array([ids], dtype=mx.int32)
        tag_model(model, False, args.min_tokens)
        cache = model.language_model.make_cache()
        t0 = time.perf_counter()
        h = backbone_forward(model, x, cache)
        mx.eval(h)
        dt_bb = time.perf_counter() - t0
        del cache, h
        mx.clear_cache()
        cache = model.language_model.make_cache()
        t0 = time.perf_counter()
        l = lm_forward(model, x, cache)[:, -1:, :]
        mx.eval(l)
        dt_full = time.perf_counter() - t0
        del cache, l
        mx.clear_cache()
        lm_share[str(ctx)] = {
            "backbone_s": dt_bb,
            "full_s": dt_full,
            "lm_head_s_est": dt_full - dt_bb,
            "lm_head_share_pct": 100.0 * (dt_full - dt_bb) / dt_full,
        }
        print(f"lm_head share ctx={ctx}: {lm_share[str(ctx)]}", flush=True)
    results["lm_head_share"] = lm_share

    if not args.skip_prefill:
        results["prefill"] = bench_prefill(model, base_ids, args.min_tokens)
    if not args.skip_decode:
        results["decode"] = bench_decode_and_check(model, base_ids, args.min_tokens)

    Path(args.out).write_text(json.dumps(results, indent=2))
    print("WROTE " + args.out, flush=True)


if __name__ == "__main__":
    main()
