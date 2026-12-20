#!/usr/bin/env python3
"""A16 vs A8 quality for Muse Glimmer (teacher-forced KL/top-1)."""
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

PROMPTS = [
    (
        "code_review",
        "Review the following Python code for correctness, edge cases, and performance.\n\n"
        + "\n".join(
            f"def transform_{i}(values: list[float]) -> list[float]:\n"
            f"    \"\"\"Apply stage {i} of the pipeline.\"\"\"\n"
            f"    factor = {(i % 9) + 1}.5\n"
            f"    bias = {(i % 5) * 0.25}\n"
            f"    return [v * factor + bias for v in values if v == v]\n"
            for i in range(25)
        )
        + "\nList the three most important issues and how to fix them.\n"
    ),
    (
        "math_steps",
        "Solve each of the following problems step by step, showing your reasoning.\n\n"
        + "\n".join(
            f"Problem {i}: A worker earns ${(i + 1) * 12} per hour and works "
            f"{i + 3} hours on day {i + 1}. If overtime after 8 hours pays "
            f"1.5 times the base rate, what are the total earnings?"
            for i in range(1, 16)
        )
        + "\nFinally, explain the general formula used.\n"
    ),
    (
        "long_ctx_code",
        (
            "Below is a long reference codebase module. Read it carefully and then answer "
            "the question at the end.\n\n"
            + "\n".join(
                f"def compute_metric_{i}(x: float, y: float) -> float:\n"
                f"    \"\"\"Compute weighted metric variant {i}.\"\"\"\n"
                f"    scale = {(i % 17) + 1}.25\n"
                f"    offset = {(i % 7) * 0.5}\n"
                f"    return (x * scale + y * offset) / (1.0 + abs(x - y) * 0.01)\n"
                for i in range(60)
            )
            + "\nQuestion: What is the exact formula used in compute_metric_42?\nAnswer:"
        ),
    ),
]


def lm_forward(model, input_ids, cache):
    lm = model.language_model
    out = lm(input_ids, cache=cache)
    return out.logits if hasattr(out, "logits") else out


def kl_divergence(logits_p: mx.array, logits_q: mx.array) -> float:
    p = logits_p.astype(mx.float32)
    q = logits_q.astype(mx.float32)
    log_p = p - mx.logsumexp(p, axis=-1, keepdims=True)
    log_q = q - mx.logsumexp(q, axis=-1, keepdims=True)
    probs_p = mx.exp(log_p)
    kl = mx.sum(probs_p * (log_p - log_q), axis=-1)
    return float(mx.mean(kl).item())


def tag_model(model, on: bool, min_tokens: int):
    if on:
        a8.apply_qwen35_oq_a8_patch(model, min_tokens=min_tokens)
    else:
        for _, module in model.named_modules():
            if hasattr(module, a8._CONFIG_ATTR):
                delattr(module, a8._CONFIG_ATTR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/hjlee/Models/Muse-Glimmer-1.5-30B-INT4-MLX-gs64")
    ap.add_argument("--min-tokens", type=int, default=128)
    ap.add_argument("--n-decode", type=int, default=24)
    ap.add_argument("--out", default="/private/tmp/glimmer15_a8_quality.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model} ...", flush=True)
    model, processor = load(args.model)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    print(f"Loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    apply_qwen35_q4_mlp_patch()
    apply_qwen35_q4_prefill_linear_patch(model)
    apply_muse_glimmer_q4_prefill_patch()

    results = {"model": args.model, "min_tokens": args.min_tokens, "prompts": {}}
    for name, text in PROMPTS:
        ids = tokenizer.encode(text)
        x = mx.array([ids], dtype=mx.int32)
        print(f"\nPrompt '{name}' {len(ids)} tokens", flush=True)

        # Teacher: A16 (a8 untagged)
        tag_model(model, False, args.min_tokens)
        cache = model.language_model.make_cache()
        logits = lm_forward(model, x, cache)[:, -1:, :]
        mx.eval(logits)
        teacher_logits = [logits]
        next_tok = int(mx.argmax(logits[0, 0]).item())
        teacher_tokens = [next_tok]
        for _ in range(args.n_decode - 1):
            logits = lm_forward(
                model, mx.array([[next_tok]], dtype=mx.int32), cache
            )
            mx.eval(logits)
            teacher_logits.append(logits)
            next_tok = int(mx.argmax(logits[0, 0]).item())
            teacher_tokens.append(next_tok)
        del cache
        mx.clear_cache()

        # Candidate: A8 tagged
        tag_model(model, True, args.min_tokens)
        cache = model.language_model.make_cache()
        cl0 = lm_forward(model, x, cache)[:, -1:, :]
        mx.eval(cl0)
        kls = [kl_divergence(teacher_logits[0], cl0)]
        top1_matches = int(int(mx.argmax(cl0[0, 0]).item()) == teacher_tokens[0])
        max_abs_diff = [float(mx.max(mx.abs(cl0.astype(mx.float32) - teacher_logits[0].astype(mx.float32))).item())]
        for i in range(args.n_decode - 1):
            cl = lm_forward(
                model, mx.array([[teacher_tokens[i]]], dtype=mx.int32), cache
            )
            mx.eval(cl)
            kls.append(kl_divergence(teacher_logits[i + 1], cl))
            if int(mx.argmax(cl[0, 0]).item()) == teacher_tokens[i + 1]:
                top1_matches += 1
            max_abs_diff.append(
                float(
                    mx.max(
                        mx.abs(
                            cl.astype(mx.float32)
                            - teacher_logits[i + 1].astype(mx.float32)
                        )
                    ).item()
                )
            )
        res = {
            "tokens": len(ids),
            "n_decode": args.n_decode,
            "mean_kl_a16_to_a8": sum(kls) / len(kls),
            "max_kl_a16_to_a8": max(kls),
            "prefill_kl": kls[0],
            "top1_matches": top1_matches,
            "top1_pct": 100.0 * top1_matches / args.n_decode,
            "mean_kl_list": kls,
            "mean_max_abs_logit_diff": sum(max_abs_diff) / len(max_abs_diff),
        }
        results["prompts"][name] = res
        print(
            f"  {name}: mean_KL={res['mean_kl_a16_to_a8']:.6f} "
            f"max_KL={res['max_kl_a16_to_a8']:.6f} "
            f"top1={top1_matches}/{args.n_decode} ({res['top1_pct']:.1f}%)",
            flush=True,
        )
        del cache, cl0
        mx.clear_cache()

    Path(args.out).write_text(json.dumps(results, indent=2))
    print("WROTE " + args.out, flush=True)


if __name__ == "__main__":
    main()
