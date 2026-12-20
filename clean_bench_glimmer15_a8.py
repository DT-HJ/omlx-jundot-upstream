#!/usr/bin/env python3
import json, sys, time, statistics
from pathlib import Path
sys.path.insert(0, "/Users/hjlee/Projects/omlx-glimmer15-a8")
import mlx.core as mx
from omlx.patches.mlx_vlm_muse_glimmer_compat import apply_mlx_vlm_muse_glimmer_compat_patch
apply_mlx_vlm_muse_glimmer_compat_patch()
from mlx_vlm import load
from omlx.patches import qwen35_oq_a8 as a8
from omlx.patches.qwen35_q4_mlp import (
    apply_muse_glimmer_q4_prefill_patch,
    apply_qwen35_q4_mlp_patch,
    apply_qwen35_q4_prefill_linear_patch,
)

def lm_forward(model, x, cache):
    lm = model.language_model
    out = lm(x, cache=cache)
    return out.logits if hasattr(out, "logits") else out

def tag(model, on, floor=128):
    if on:
        a8.apply_qwen35_oq_a8_patch(model, min_tokens=floor)
    else:
        for _, m in model.named_modules():
            if hasattr(m, a8._CONFIG_ATTR):
                delattr(m, a8._CONFIG_ATTR)

model_path = sys.argv[1]
out_path = sys.argv[2]
model, proc = load(model_path)
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
apply_qwen35_q4_mlp_patch(); apply_qwen35_q4_prefill_linear_patch(model); apply_muse_glimmer_q4_prefill_patch()
base_ids = tok.encode("def f(x):\n    return x * 2 + 1\n" * 60)
res = {"model": model_path, "prefill": {}}
tag(model, True, 128)  # install wrappers once
for ctx, reps in ((2048, 2), (8192, 2), (16384, 1), (32768, 1)):
    ids = (base_ids * ((ctx // len(base_ids)) + 1))[:ctx]
    x = mx.array([ids], dtype=mx.int32)
    res["prefill"][str(ctx)] = {"off": [], "on": []}
    for rep in range(reps):
        for mode in (("off", "on") if rep % 2 == 0 else ("on", "off")):
            tag(model, mode == "on", 128)
            cache = model.language_model.make_cache()
            t0 = time.perf_counter()
            logits = lm_forward(model, x, cache)[:, -1:, :]
            mx.eval(logits)
            dt = time.perf_counter() - t0
            res["prefill"][str(ctx)][mode].append({"s": dt, "tok_s": ctx/dt})
            print(f"ctx={ctx} rep={rep} {mode}: {ctx/dt:7.1f} tok/s ({dt:.3f}s)", flush=True)
            del cache, logits
            mx.clear_cache()
for ctx, d in res["prefill"].items():
    for mode in ("off", "on"):
        ts = [r["s"] for r in d[mode]]
        d[mode] = {
            "best_tok_s": int(ctx)/min(ts),
            "mean_tok_s": int(ctx)/statistics.mean(ts),
            "times_s": ts,
        }
Path(out_path).write_text(json.dumps(res, indent=2))
print("WROTE", out_path)
