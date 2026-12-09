# Experimental Branch: Qwen4-35B-A3B Native NVFP4 QAT KV Cache & Compact FP8 Indexer

> [!IMPORTANT]
> This branch (`exp/qwen4-qsa-nvfp4-fp8-indexer`) is an **experimental research implementation** stacked on `jundot/omlx@3cd3ec7c` (`v0.8.6rc1`) + PR `#6079` (INT8 QSA KV).
> It brings Alibaba/vLLM's official **Native NVFP4 QAT KV cache** and **Compact FP8 E4M3FN QSA Indexer** to Apple Silicon (M5 NAX + non-NAX Steel `simdgroup_matrix` kernels for M1–M4 + 5-tensor paged SSD prefix cache).

### At a Glance (`Qwen4-35B-A3B-oQ8e-mtp`, Apple M5 Max 128 GB)

| Dimension | Baseline | **NVFP4 KV + FP8 Indexer** | Delta |
|---|---|---|---:|
| **QSA KV + Indexer Memory (10L)** | `23,720 B/tok` (BF16) / `14,120 B/tok` (INT8 `#6079`) | **`6,080.6 B/tok`** (`0.74 GiB` @ 128K, `5.94 GiB` @ 1M) | **`-74.4%`** vs BF16 / **`-56.9%`** vs INT8 |
| **Quality vs BF16 (4K sparse + 64 steps)** | KL `0.0`, Top-1 `100%` | Mean KL **`0.000010`**, NLL **`-0.00000 ± 0.00001`**, Top-1 **`100.0%`**, NaN `0` | Near-lossless |
| **Long-Context NIAH (35% depth)** | 57K / 116K PASS (INT8) | **57K & 116K PASS** (`24.26s` vs `24.91s` at 116K) | `100%` exact match |
| **Matched M5 Kernel Speedups (vs BF16)** | Decode Attn `0.257 ms` / Indexer `0.231 ms` @ 128K | **Fused NVFP4 Decode `0.198 ms`** / **FP8 Indexer `0.172 ms`** | **`1.30x`** / **`1.35x`** (`1.39x` @ 144K) |
| **Matched `0.8.6rc1` A/B vs INT8 (`#6079`)** | `4,558 tok/s` (~145K prefill) · `6,361 MiB` SSD | **`4,753 tok/s`** (~145K prefill) · **`3,665 MiB`** SSD | **`+4.3%`** prefill · **`-42.4%`** SSD disk |
| **Live 128K Server Sweep (PLE + A8 + MTP)** | — | **`4,708 tok/s`** prefill · **`134.1 tok/s`** code decode (`81.2%` MTP) | Peak `phys_footprint` **`42.84 GiB`** |

---

## Background & Reference Specification

Per the official [vLLM Qwen4-35B-A3B Recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) ([source YAML](https://github.com/vllm-project/vllm/blob/main/recipes/models/Qwen/Qwen4-35B-A3B.yaml)) and the [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B):

> **Native NVFP4 KV cache**:
> *"The model is trained with quantization-aware training for a native NVFP4 KV cache (`--kv-cache-dtype nvfp4`), about 3.6x smaller than BF16 K/V; the QSA indexer cache uses FP8 (`--attention-config.indexer_kv_dtype fp8`)."*

### What Is Implemented in This Branch

1. **Bit-exact QAT NVFP4 KV (`group_size=16`, `bits=4`)**
   - `quantize_nvfp4_qat`: 0/0 bit mismatches against vLLM's [`_store_qat_row`](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py) — E2M1 nibbles + single-level E4M3FN block scale clamped to `[2^-9, 448.0]`, round-to-nearest-even, no biases, no global scale (`A16KV4` attention).
   - `sparse_gqa_attention_nvfp4`: M5 NAX `16x32x32` on-chip dequantization with folded `2^22` scale (`maxdiff=0.0` vs dequantized BF16 for both `GQA=8` and `GQA=12`).
   - `sparse_gqa_decode_nvfp4`: fused 2-pass split-K decode reading packed NVFP4 directly (zero BF16 gather buffer).
   - `_gather_dequant_nvfp4_kv_rows`: 1-pass strided Metal gather-dequant for batched decode / verify.
2. **Compact FP8 QSA Indexer + 5-Tensor Paged SSD Cache**
   - Unscaled signed FP8 E4M3FN (`uint8`) 4-token pooled block bank matching vLLM's [`qsa_indexer.py`](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/qsa_indexer.py), with an `O(1)` rolling raw tail (`<= 16` tokens, ~40 KB across 10 layers) for exact Lightning MTP rollback and immediate eviction of historical raw BF16 keys + MRoPE positions.
   - `indexer_scores_nax` (vectorized `uchar4` FP8 prefill NAX) and `_fp8_indexer_head_scores` (zero-buffer multi-TG FP8 Metal kernel safe past 128K–1M tokens).
   - 5-tensor paged SSD prefix cache `(keys_w, keys_scales, values_w, values_scales, compressed_index_keys)` with `sequence_stride=4` slicing (`1.48 MiB` per 256-token page across 10 QSA layers) and isolated compatibility signature `qsa_nvfp4_fp8idx_v1`.
3. **Non-NAX Apple Silicon (M1–M4) Steel Kernels & `MemoryMonitor` Fix**
   - `sparse_gqa_attention_nvfp4`: native Steel (`simdgroup_matrix`) on-chip NVFP4 (`group_size=16`) prefill kernel in `omlx/custom_kernels/attention/` (`GQA=8/12`, `bfloat16`/`float16`), eliminating the per-chunk `[1, 128, 2, 2051, 256]` gather-dequant DRAM spike on non-NAX GPUs (`max_err=0.000977` bf16 / `0.000122` fp16, 0 NaN).
   - Native Steel FP8 indexer dispatch on non-NAX GPUs: converts the compact FP8 pooled index bank once per prefill call (`<=16 MiB` at 256K) and routes directly to `fast.qsa_indexer_scores`, with a 512-row query chunk cap above 128K (`<=128 MiB` FP32 score sheet).
   - `MemoryMonitor.estimate_resident_kv_bytes` fix: honors `kv_bytes_per_token_override` (`6,080 B/tok`) on `_Qwen4ExpPrefillMemoryProfile` instead of charging BF16 (`23,280 B/tok`) at preflight (critical on 36–64 GB Macs).
4. **>128K Decode & Speculative Verify Optimization (All Apple Silicon, M1–M5)**
   - `_fp8_indexer_block_scores`: fused multi-row Metal kernel that reads each compact FP8 pooled block once across all `R` query rows (`chunked <= 8` rows for zero register spill) and computes the exact `ReLU + head sum / sqrt(128)` reduction with optional per-row causal `-FLT_MAX` masking in registers — eliminating the `[1, R, 4, P]` FP32 intermediate head-score buffer (80 MiB across 10 layers at `256Ki`, `R=8`).
   - Native `qsa_topk_indices(min_rows=1)` above `128K` (`> 32,768` blocks, where `decode_block_selection_tokens`'s `PER=32` single-TG cap drops out): replaces the per-row `mx.argpartition + mx.sort` fallback with one batched native top-k launch across all verify rows (already sorted ascending, bit-for-bit exact with `argpartition + sort`).
   - Lifts the compact FP8 grouped-scoring cap in `_row_exact_gathered_verify` from `length <= 4` to `length <= 16` (benefiting wider speculative verify windows such as DFlash2 `b=8` as well as standard MTP) and fixes `_indexer_keys_to_float(pooled_keys, dtype=mx.float32)` signature compatibility (`test_qwen4_verify_attention_rows.py`).
5. **Non-QAT Safeguard for `Qwen3.8-Flash-Next` (`qwen4_exp`)**
   - Unlike `Qwen4-35B-A3B` (`qwen4_moe`), the [vLLM Qwen3.8-Flash-Next recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next) specifies FP8 KV without NVFP4 KV QAT. Opting into `"nvfp4"` on `qwen4_exp` is permitted for experimentation but emits an explicit quality-degradation warning on both settings save and model load.

---

## Detailed Benchmarks (Apple M5 Max 128 GB)

### 1. Direct Logit Quality & Exact QSA Cache Footprint (Identical Weights)

Measured on `Qwen4-35B-A3B-oQ8e-mtp` across a 4,096-token multilingual + code prefix (Korean, English, Japanese, Python, SQL — past the 2,048-token QSA sparse crossover) followed by 64 teacher-forced sparse decode steps:

| Mode | Mean KL (vs BF16) | Max KL | NLL Delta (95% CI) | Greedy Top-1 | NaN | 32K QSA Cache (10L) | 64K QSA Cache (10L) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `0.000000` | `0.000000` | `+0.00000 ± 0.00000` | `100.0%` | `0` | `~741 MiB` (`23,720 B/tok`) | `~1,482 MiB` (`23,720 B/tok`) |
| **INT8 (`#6079`)** | `0.000004` | `0.000103` | `-0.00000 ± 0.00001` | `100.0%` | `0` | `441.25 MiB` (`14,120.0 B/tok`) | `882.50 MiB` (`14,120.0 B/tok`) |
| **NVFP4 + FP8** | **`0.000010`** | **`0.000285`** | **`-0.00000 ± 0.00001`** | **`100.0%`** | **`0`** | **`190.04 MiB` (`6,081.3 B/tok`)** | **`380.04 MiB` (`6,080.6 B/tok`)** |

### 2. End-to-End Server Sweep (`short` → `128K`, `PLE mmap + A8 + Lightning MTP`)

Cold prefill (`cached=0`) followed by 512-token code generation (`temperature=0`, `enable_thinking=false`; idle `phys_footprint = 37.36 GiB`):

| Context | Cold Prefill | Code Decode (MTP ON) | MTP Acceptance | Peak `phys_footprint` | Post `phys_footprint` |
|---|---:|---:|---:|---:|---:|
| `short` (149 tok) | `708 tok/s` (`0.21s`) | **`163.3 tok/s`** | `78.8%` | `37.90 GiB` | `37.90 GiB` |
| `8K` (8,190 tok) | **`5,132 tok/s`** (`1.60s`) | **`143.9 tok/s`** | `80.0%` | `40.12 GiB` | `38.91 GiB` |
| `32K` (32,767 tok) | **`5,812 tok/s`** (`5.64s`) | **`154.4 tok/s`** | `78.1%` | `41.10 GiB` | `38.49 GiB` |
| `64K` (65,535 tok) | **`5,197 tok/s`** (`12.61s`) | **`142.3 tok/s`** | `79.3%` | **`41.57 GiB`** | `39.04 GiB` |
| `128K` (131,071 tok) | **`4,708 tok/s`** (`27.84s`) | **`134.1 tok/s`** | **`81.2%`** | **`42.84 GiB`** | `40.00 GiB` |

- **32K SSD 5-tensor prefix hit**: Turn 1 (`cached=0`, TTFT `6.45s`) → Turn 2 (`cached=24,576`, TTFT **`1.67s`**, `3.86x` faster).

### 3. Matched Isolated `0.8.6rc1` A/B: INT8 (`#6079`) vs NVFP4 + FP8

Same binary (`3cd3ec7c`), same model (`oQ8e-mtp`), same settings (`PLE mmap + A8 + MTP`), fresh SSD cache per arm:

| Workload | INT8 (`#6079`) | **NVFP4 + FP8** | Delta |
|---|---:|---:|---:|
| OpenAI API smoke (`normal`, `json`, `code`, `tool`) | 4/4 PASS | **4/4 PASS** | 0 errors |
| 512-tok code decode (MTP ON) | `157.2 tok/s` (`79.5%` accept) | `150.3 tok/s` (**`80.9%`** accept) | `+1.4%p` MTP accept |
| Cold prefill ~8.8K / ~36K / ~72K | `5,130` / `5,783` / `5,272 tok/s` | `5,137` / `5,549` / `5,043 tok/s` | `+0.1%` / `-4.0%` / `-4.3%` |
| Cold prefill **>128K (~145K)** | `4,558 tok/s` (`141K`, `30.98s`) | **`4,753 tok/s`** (`145K`, `30.50s`) | **`+4.3%` faster**, `-160 MiB` RSS |
| Chat NIAH 57K / 116K (35% depth) | PASS (`10.87s`) / PASS (`24.91s`) | **PASS** (`10.97s`) / **PASS** (**`24.26s`**) | Exact retrieval |
| SSD prefix cache dir size (incl. GDN sidecars) | `6,361 MiB` | **`3,665 MiB`** | **`-42.4%`** (`-2.70 GiB`) |
| Concurrency=2 (`8K+6K`, 128 tok each) | `39.6 agg tok/s` (batch MTP parked) | `37.9 agg tok/s` (batch MTP active: `77.9%`/`76.8%`) | Full batch MTP |

### 4. M5 Max Kernel Microbenchmarks & Automated Tests

| Kernel | BF16 | INT8 (`#6079`) | **NVFP4 / FP8** | vs BF16 |
|---|---:|---:|---:|---:|
| Main Attention NAX Prefill (`Lq=1024`, 64K scattered) | `3.365 ms` | `2.978 ms` | **`3.300 ms`** | `1.02x` |
| Main Attention Decode (`Lq=1`, 64K, 2K selected) | `0.257 ms` | `0.199 ms` | **`0.198 ms`** (fused 2-pass) | **`1.30x`** |
| Indexer Decode Scores (`L=1` @ 64K / 128K / 144K) | `0.197` / `0.231` / `0.221 ms` | — | **`0.157`** / **`0.172`** / **`0.159 ms`** | **`1.26x` / `1.35x` / `1.39x`** |

- **Tests**: `pytest tests/test_qwen4_qsa_nvfp4_kv.py tests/test_qwen4_qsa_int8_kv.py tests/test_scheduler_prefill_memory_guard.py` — **93 passed, 0 failed** on M5 Max; full Qwen4/QSA suite on M4 Max — **671 passed, 258 skipped, 0 failed** (including `test_qwen4_qsa_nvfp4_kv.py` 17 passed / 7 NAX-only skipped and `test_qwen4_verify_attention_rows.py` 22 passed; covers vLLM `_store_qat_row` bit-exactness, `GQA=8/12` NAX / non-NAX Steel / decode parity, `>128K` 32,768-block boundary fused FP8 block scores + batched native top-k bit-exactness, rolling tail MTP rollback, batch `merge`/`extend`/`filter`/`extract`/`finalize`, 5-tensor SSD round-trip & signature isolation, and `qwen4_exp` degradation warning).

---

## Non-NAX Apple Silicon (M1–M4) Validation (Apple M4 Max 36 GB)

The non-NAX Steel (`simdgroup_matrix`) path targets all pre-M5 / non-NAX Apple Silicon GPUs (**M1–M4**, `is_nax_available() == False`) and was validated end-to-end on a **Mac Studio M4 Max 36 GB** (`applegpu_g16s`, `iogpu.wired_limit_mb=30720`, `unsloth/Qwen4-35B-A3B-MLX-4bit`, PLE `mmap` resident `22.88 GB`, `memory_guard_tier="aggressive"`, `prefill_priority="context"`, `max_concurrent_requests=1`, Lightning MTP ON, `a8_prefill_enabled=false`).

### 1. Non-NAX Kernel Microbenchmarks (Apple M4 Max, Single QSA Layer)

| Workload | BF16 + BF16 Idx | NVFP4 + FP8 (Before: Fallback) | **NVFP4 + FP8 (After: Steel)** | Speedup |
|---|---:|---:|---:|---:|
| QSA Prefill (`Lq=2048`, 32K) | `33.3 ms` | `141.6 ms` | **`31.4 ms`** | **`4.51x`** vs fallback (`-5.7%` vs BF16) |
| QSA Prefill (`Lq=2048`, 128K) | `45.8 ms` | `164.6 ms` | **`42.0 ms`** | **`3.92x`** vs fallback (`-8.3%` vs BF16) |
| FP8 Indexer (`Lq=1024`, 128K) | `3.58 ms` | `13.52 ms` (scalar) | **`3.59 ms`** (native Steel) | **`3.77x`** vs scalar FP8 |
| QSA Decode (`Lq=1`, 32K / 128K) | `0.289` / `0.406 ms` | — | **`0.219` / `0.265 ms`** | **`1.32x` / `1.53x`** vs BF16 |
| MTP Verify (`Lq=4`, 32K / 128K) | `0.788` / `0.934 ms` | — | **`0.656` / `0.746 ms`** | **`1.20x` / `1.25x`** vs BF16 |

### 2. End-to-End 36 GB Server Sweep (`short` → `256Ki` Cold + Warm SSD Round-Trip)

Before the non-NAX Steel kernel + `MemoryMonitor` fix, 32K prefill spiked to `28.43 GiB` and aborted under memory pressure (`48.21s`), and 64K+/192K+ were rejected at preflight. With the non-NAX Steel path (`enable_thinking=false`, `max_tokens=256`, `temperature=0`, API smoke 4/4 PASS, 0 errors):

| Context | Prompt Tokens | Cached | TTFT | Cold Prefill | Decode (MTP ON) | MTP Accept | NIAH | Peak `phys_footprint` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `short` | 100 | 0 | `0.30s` (warm) | — | `128.6–140.2 tok/s` | `86.7–92.7%` | **PASS** | `24.38 GiB` |
| `32K` cold | 32,716 | 0 | `26.16s` | **`1,250.7 tok/s`** | **`111.3 tok/s`** | `92.0%` | **PASS** | `26.20 GiB` |
| `32K` warm (SSD) | 33,010 | 32,768 | **`0.64s`** (`40.9x`) | — | **`125.8 tok/s`** | `93.2%` | **PASS** | `24.69 GiB` |
| `64K` cold | 65,533 | 0 | `52.53s` | **`1,247.6 tok/s`** | **`99.4 tok/s`** | `85.8%` | **PASS** | `26.05 GiB` |
| `128K` cold | 131,052 | 0 | `109.74s` | **`1,194.2 tok/s`** | **`110.5 tok/s`** | `90.4%` | **PASS** | `26.68 GiB` |
| `192K` cold | 196,591 | 0 | `169.77s` | **`1,158.0 tok/s`** | **`110.3 tok/s`** | `91.7%` | **PASS** | `26.96 GiB` |
| `256Ki` cold | 262,096 | 0 | `253.59s` | **`1,033.5 tok/s`** | **`96.3 tok/s`** | `93.6%` | **PASS** | **`28.22 GiB`** |
| `256Ki` warm (SSD) | 262,391 | 262,144 | **`2.53s`** (`100x`) | — | **`112.4 tok/s`** | `74.5%` (`5.57 tok/cyc`) | **PASS** | **`27.60 GiB`** |

- **`256Ki` 5-tensor SSD prefix hit**: 128 blocks (`1.49 GB`) prefetched in `0.1s` (`14,708 MB/s`), `reconstruct=177.9 ms`, warm TTFT **`2.53s`** vs cold `253.59s`.

### 3. `>128K` Fused FP8 Indexer & Batched Native Top-K (`256Ki` Decode / Verify)

Above `128K` (`32,768` blocks), `decode_block_selection_tokens` exceeded its `PER=32` thread limit and fell back to per-row `mx.argpartition + mx.sort`, while `_row_exact_gathered_verify` capped grouped indexer scoring at `length <= 4`. Adding `_fp8_indexer_block_scores` + batched `qsa_topk_indices(min_rows=1)` + `length <= 16` FP8 batching eliminates both bottlenecks across all Apple Silicon (M1–M5, pure Python + `mx.fast.metal_kernel`, no C++ rebuild required).

**10-Layer Chained QSA Microbenchmark (`256Ki`, 65,536 blocks, 10 distinct 8 MiB FP8 banks, Apple M4 Max):**

| Verify Width `R` | `idx + topk` Before (Fallback) | **`idx + topk` After (Fused + Native Top-K)** | Speedup | Total 10L QSA (`+NVFP4 attn`) |
|---|---:|---:|---:|---:|
| `R=1` (serial decode) | `1.41 ms` | **`0.78 ms`** | **`1.81x`** | `2.01 → 1.38 ms` |
| `R=4` (MTP `d0=3`) | `3.83 ms` | **`1.15 ms`** | **`3.33x`** | `5.63 → 2.95 ms` |
| `R=6` | `6.39 ms` | **`1.43 ms`** | **`4.47x`** | `9.03 → 4.07 ms` |
| `R=8` (e.g. DFlash2 `b=8`) | `8.55 ms` | **`1.67 ms`** | **`5.12x`** | `11.92 → 5.03 ms` (`32K` baseline: `4.77 ms`) |

**Matched `256Ki` Warm SSD Server A/B (`cached=260,752`, `Qwen4-35B-A3B-MLX-4bit`, Lightning MTP `d0=3` `R<=4`, `temperature=0`, `enable_thinking=false`):**

| Turn | Before (`b04be01c`) | **After (Fused + Native Top-K)** | Delta | Output Parity |
|---|---:|---:|---:|---|
| `warm1` (256 tok, NIAH PASS) | `120.6 tok/s` (`backbone 24.41 ms/cyc`) | **`121.8–122.7 tok/s`** (`backbone 23.58–23.73 ms/cyc`, TTFT `0.99s`) | **`-3.4%` backbone** (`+1.2–2.1 tok/s`) | **100% char-exact** (972/972 chars) |
| `warm2` (512 tok) | `110.2 tok/s` (`backbone 22.21 ms/cyc`) | **`111.9 tok/s`** (`backbone 21.82 ms/cyc`, TTFT `0.97s`) | **`-1.8%` backbone** (`+1.7 tok/s`) | **100% char-exact** (2,271/2,271 chars) |

*(Because Qwen4 Lightning MTP uses `d0=3` (`R <= 4`), live per-step savings are `0.4–0.8 ms/cyc`; wider verify windows such as `R=8` or 18-QSA-layer 72L looped models see larger gains from the `5.1x` `idx+topk` reduction.)*

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">oMLX</h1>
<p align="center"><b>LLM inference, optimized for your Mac</b><br>Continuous batching and tiered KV caching, managed directly from your menu bar.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="mailto:junkim.dot@gmail.com">junkim.dot@gmail.com</a> · <a href="https://omlx.ai/me">https://omlx.ai/me</a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a> ·
  <a href="https://omlx.ai/benchmarks">Benchmarks</a> ·
  <a href="https://omlx.ai">oMLX.ai</a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="800">
</p>

> *Every LLM server I tried made me choose between convenience and control. I wanted to pin everyday models in memory, auto-swap heavier ones on demand, set context limits - and manage it all from a menu bar.*
>
> *oMLX persists KV cache across a hot in-memory tier and cold SSD tier - even when context changes mid-conversation, all past context stays cached and reusable across requests, making local LLMs practical for real coding work with tools like Claude Code. That's why I built it.*

## Install

### macOS App

Download the `.dmg` from [Releases](https://github.com/jundot/omlx/releases), drag to Applications, done. The app includes in-app auto-update, so future upgrades are just one click. The macOS app also installs a lightweight `~/.omlx/bin/omlx` CLI shim so terminal commands and Apple Shortcuts can control the app-managed server.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # With native custom kernels (needs full Xcode)
# No full Xcode? brew install jundot/omlx/omlx installs without the kernels

# Upgrade to the latest version
brew update && brew upgrade omlx

# Run as a background service (auto-restarts on crash)
omlx start

# Optional: MCP (Model Context Protocol) support, then restart to load it
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart
```

### From Source

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make install                # Editable install with the web UI and native custom kernels
# No full Xcode? make install-no-kernels installs without the kernels
make mcp                    # Optional: MCP support, restart `omlx serve` to load it
```

Requires macOS 15.0+ (Sequoia), Python 3.11–3.13, and Apple Silicon (M1/M2/M3/M4/M5).

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them.
> Without them those families silently fall back to much slower generic paths --
> for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels
> (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more
> memory (#2137). `make install` builds them and checks that each one loads. That
> needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error:
> unable to find utility "metal"`). Without Xcode, use the official DMG, which
> ships the kernels precompiled, or `make install-no-kernels`. A plain
> `pip install -e .` also skips them. `make kernels` rebuilds only the kernels
> from scratch. Homebrew builds them with `--with-custom-kernel`, which also needs
> full Xcode. To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## Quickstart

### macOS App

Launch oMLX from your Applications folder. The Welcome screen guides you through three steps - model directory, server start, and first model download. That's it. To connect OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, or DeepSeek Harness, see [Integrations](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Foreground server attached to this terminal
omlx serve --model-dir ~/models
```

The server discovers LLMs, VLMs, embedding models, and rerankers from subdirectories automatically. Any OpenAI-compatible client can connect to `http://localhost:8000/v1`. A built-in chat UI is also available at `http://localhost:8000/admin/chat`.

### Homebrew Service

If you installed via Homebrew, you can run oMLX as a managed background service:

```bash
omlx start                    # Start via brew services
omlx stop                     # Stop
omlx restart                  # Restart

brew services start omlx    # Start (auto-restarts on crash)
brew services stop omlx     # Stop
brew services restart omlx  # Restart
brew services info omlx     # Check status
```

The service runs `omlx serve` with zero-config defaults (`~/.omlx/models`, port 8000). `omlx start`, `omlx stop`, and `omlx restart` are the portable lifecycle commands; Homebrew installs delegate them to `brew services`. To customize, run `omlx serve --model-dir /your/path` once to persist settings to `~/.omlx/settings.json`.

Logs are written to two locations:
- **Service log**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **Server log**: `~/.omlx/logs/server.log` (structured application log)

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings, and rerankers on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, and per-model settings. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimental Multi-Mac Inference

Source builds can split one downloaded language model across unequal-memory Macs
using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. The Cluster
dashboard handles read-only peer discovery, strict SSH/runtime verification,
byte-aware unequal shard planning, measured compute/link rebalancing,
headroom-aware execution tuning, activation, and a live shard/performance map
on both Macs. Interactive, balanced, and throughput profiles expose coalesced
batching, prompt-cache affinity, rotating-KV limits, Ring connection tuning,
and a capability-gated experimental token-only output path. See
[Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup,
security boundaries, current limitations, and the physical-hardware validation
checklist.

A paired Mac can also speed up prefill without splitting the model: the
[Prefill Accelerator](docs/experimental/prefill-accelerator.md) runs the first
layers of long prompts on the other Mac while the model, its cache and
decoding stay on this one (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3 and Inkling 2). The helper can also be a Linux machine with
NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-Language Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars also accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints (dense and MoE) accept native video input as base64 `video_url` / `input_video` data URIs; video needs OpenCV (`opencv-python-headless`). oQ conversion of official MiMo V2.6 checkpoints preserves image and audio support. OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write. The cache operates across two tiers:

- **Hot tier (RAM)**: Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD)**: When the hot cache fills up, blocks are offloaded to SSD in safetensors format. On the next request with a matching prefix, they're restored from disk instead of recomputed from scratch - even after a server restart.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings → Memory Saving → KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching

Handles concurrent requests through mlx-lm's BatchGenerator. Max concurrent requests is configurable via CLI or admin panel.

### Claude Code Optimization

Runs smaller context models with Claude Code by reporting the model's real context window to auto-compact instead of scaling token counts, and SSE keep-alive prevents read timeouts during long prefill.

### Multi-Model Serving

Load LLMs, VLMs, embedding models, and rerankers within the same server. Models are managed through a combination of automatic and manual controls:

- **LRU eviction**: Least-recently-used models are evicted automatically when memory runs low.
- **Manual load/unload**: Interactive status badges in the admin panel let you load or unload models on demand.
- **Model pinning**: Pin frequently used models to keep them always loaded.
- **Per-model TTL**: Set an idle timeout per model to auto-unload after a period of inactivity.
- **Process memory enforcement**: Total memory limit (default: system RAM - 8GB) prevents system-wide OOM.

### Per-Model Settings

Configure sampling parameters, chat template kwargs, TTL, model alias, model type override, and more per model directly from the admin panel. Changes apply immediately without server restart.

- **Model alias**: set a custom API-visible name. `/v1/models` returns the alias, and requests accept both the alias and directory name.
- **Model type override**: manually set a model as LLM or VLM regardless of auto-detection.
- **External engine**: serve the models [Splash](https://github.com/incoai/splash) supports, including GGUF files, from your model directories on Splash's Metal engine in its own process. See [docs/Splash.md](docs/Splash.md) for the supported models and Splash versions.
- **Profiles**: save named bundles of per-model settings and switch between them from the admin panel. A profile can optionally be exposed as its own model: `/v1/models` then also lists `<model>:<profile>` (e.g. `qwen3-8b:thinking`), which serves on the same engine as the base model with the profile's settings overlaid per request — no extra memory, no reload. When the base model has an alias, the exposed ID is advertised as `<alias>:<profile>`; the directory-name form keeps working, just like for the base model.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### Built-in Chat

Chat directly with any loaded model from the admin panel. Supports conversation history, model switching, dark mode, reasoning model output, and image upload for VLM/OCR models.

Document attachments support PDF, DOCX, PPTX, TXT, and MD. Attachments are accepted by filename extension. If the client reports a MIME type oMLX does not recognize, such as `application/octet-stream`, the converter MIME type is inferred from the extension.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Model Downloader

Search and download models from HuggingFace directly in the admin dashboard, in MLX, GGUF or all formats. Browse model cards, then pick the files to download: an MLX checkpoint keeps the files it needs, and a GGUF brings its vision projector.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Integrations

Set up OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Mistral Vibe, and DeepSeek Harness directly from the admin dashboard with a single click. No manual config editing required.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`omlx launch codex` and `omlx launch codex_app` give Codex a catalog of every chat model on the server, so you switch models with `/model` or the app's model picker. `--model`, the saved Codex model, or the server default picks the starting model. This needs Codex 0.148 or newer; relaunch after you add or remove models.

`omlx launch copilot` gives Copilot CLI a catalog of every chat model on the server, so you switch models with `/model`. `--model`, the saved Copilot model, or the server default picks the starting model. The catalog goes into Copilot's `providers.json` next to your other providers, and the file is kept at `0600` because it holds the server's API key. This needs Copilot CLI 1.0.83 or newer; relaunch after you add or remove models.

Install [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 or newer with `uv tool install mistral-vibe`, then run `omlx launch vibe` to select a local model, or `omlx launch vibe --model <model-id>`. Vibe's provider, model, API-key reference and context window are configured for that process through its `VIBE_*` environment overrides. Existing `config.toml`, `VIBE_HOME`, tool permissions and cloud configuration are preserved. Pass Vibe arguments after `--`, for example `omlx launch vibe --model <model-id> -- --resume`.

### Performance Benchmark

One-click benchmarking from the admin panel. Measures prefill (PP) and text generation (TG) tokens per second, with partial prefix cache hit testing for realistic performance numbers.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron). Start, stop, and monitor the server without opening a terminal. Includes [local usage history](docs/usage-analytics.md) with per-model totals and an hourly heatmap, persistent serving stats (survives restarts), auto-restart on crash, and built-in auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in replacement for OpenAI and Anthropic APIs. Supports streaming usage stats (`stream_options.include_usage`), llama.cpp-style prefill progress (`return_progress`), Anthropic adaptive thinking, and vision inputs (images as base64 or URL, video as base64).

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | Text embeddings |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions with decision models or chat models (TypeSafe System One) |
| `GET /v1/models` | List available models |
| `GET /v1/models/{model_id}` | Retrieve one model |
| `POST /v1/audio/transcriptions` | Speech-to-text, including speaker labels when supported |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`); embedding models take `prompt` only |

The admin API for settings, models, downloads, quantization, and benchmarks takes the main API key as a Bearer token and also works in headless mode. See [Admin API](docs/admin-api.md).

#### Transcription with speaker labels

Select an installed speech model that supports timed speaker attribution, such as VibeVoice-ASR or Nemotron 3.5 Transcribe. Send a multipart request with the model ID from `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

The response includes text, the audio duration, and one segment per speaker turn with `speaker`, `start`, `end`, and `text`. Speaker labels are local to the recording.

Streaming is not supported, and `chunking_strategy` must be `auto` or omitted; the whole file goes to the model. Models without timed speaker labels, including Nemotron checkpoints without the CTC alignment files, return HTTP 400.

### Tool Calling & Structured Output

Supports all function calling formats available in mlx-lm, JSON schema validation, and MCP tool integration. Tool calling requires the model's chat template to support the `tools` parameter. The following model families are auto-detected:

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>`. Requires `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Models not listed above may still work if their chat template accepts `tools` and their output uses a recognized `<tool_call>` XML format. For tool-enabled streaming, assistant text is emitted incrementally while known tool-call control markup is suppressed from visible content; structured tool calls are emitted after parsing the completed turn.

A bare JSON, EBNF, or regex grammar constrains the answer from the first generated token, so `thinking_budget` is ignored. Configure a compatible `reasoning_parser` to combine constrained output with a separate, budgeted reasoning phase. Qwen4 (`qwen4_moe`) automatically uses its native `qwen4` structural tag when no parser is configured. It closes the reasoning block already opened by the chat encoder, including empty reasoning, and constrains the answer immediately after `</think>` without requiring padding newlines. `enable_thinking=false` or `reasoning_effort="off"` constrains the answer directly because the encoder prefills the closed block. Explicit parser selections take precedence.

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories. Two-level organization folders (e.g., `mlx-community/model-name/`) are also supported. GGUF files in these folders are listed one model per file and run on an [external engine](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Models are auto-detected by type. You can also download models directly from the admin dashboard.

| Type | Models |
|------|--------|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2 |
| Reranker | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge) |

## CLI Configuration

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Start with default settings (memory guard tier = balanced, manage via admin UI)
omlx serve --model-dir ~/models

# Choose a memory guard tier at startup
omlx serve --model-dir ~/models --memory-guard safe

# Set a custom memory guard ceiling in GB
omlx serve --model-dir ~/models --memory-guard-gb 48

# Enable SSD cache for KV blocks
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Set in-memory hot cache size
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# With MCP tools
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace mirror endpoint (for restricted regions)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
omlx serve --model-dir ~/models --api-key your-secret-key
# Localhost-only: skip verification via admin panel global settings

# Network access requires authentication
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key your-secret-key

# Serve the API and dashboard over HTTPS on the configured host
omlx serve --model-dir ~/models \
  --host 0.0.0.0 --api-key your-secret-key \
  --tls-port 8443 \
  --tls-cert ~/certs/chain.pem \
  --tls-key ~/certs/key.pem

# Inference and admin APIs only, without the web UI (not saved to settings)
omlx serve --model-dir ~/models --headless
```

With TLS enabled, `--host` and `--tls-port` (default `8443`) serve HTTPS, and plain HTTP on `--port` moves to `127.0.0.1` for the macOS app and other local tools. `chain.pem` starts with the server certificate, then any intermediates. The certificate must list every DNS name or IP that remote clients use, and those clients need its CA in their trust store. TLS cannot be combined with distributed inference yet.

The default SSD cache limit, `auto`, uses 50% of the sum of free disk space and existing SSD cache files, including GDN sidecars. The budget is refreshed during use and does not shrink simply because the cache grows or the server restarts. Other disk usage can change the budget. Set `--paged-ssd-cache-max-size 20GB` for a fixed limit.


Most settings can also be configured from the web admin panel at `/admin`. Settings are persisted to `~/.omlx/settings.json`, and CLI flags take precedence.
Set the main API key before changing the server host to a LAN address or `0.0.0.0`, or save both settings together. oMLX refuses to start on any non-loopback address without a main API key. "Disable all authentication" (`skip_api_key_verification`) turns off both inference and admin authentication, so it stays restricted to loopback-only binds.

For keyless inference on a network bind, turn on "Allow inference without API key" in the web admin settings or the Security screen of the macOS app. It sets `auth.allow_unauthenticated_inference`, defaults to `false`, and applies without a restart. This allows anyone who can reach the server to use inference (including stored Responses and audio), MCP tools, and web search. Management endpoints still require the main API key or an admin login.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Build commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and the web UI, then the native custom kernels |
| `make install-no-kernels` | The same without the kernels, for machines without full Xcode |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips the kernels) |
| `make kernels` | Delete any built native custom kernels, compile them again in place, and check that each one loads |
| `make web` | Rebuild the web UI CSS and normalize the translation files |
| `make app` | Stage a runnable `oMLX.app` with freshly compiled native custom kernels |

The native custom kernels need full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

### CLI Server

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest
```

### Web UI

The web admin UI lives in `apps/omlx-web/` and ships in the same package, so `make dev` installs it too. After editing its templates, JavaScript, or translations, run `make web` to rebuild the CSS and normalize the translation files.

### macOS App

The native SwiftUI app lives at `apps/omlx-mac/`. Requires Xcode 26.5+ and Python 3.11+. venvstacks is declared as a dev dependency so `make dev` (or `uv sync --dev`) brings the pinned version in. The build script also falls back to `uvx venvstacks` or `pipx run venvstacks` if you prefer a host-global tool runner.

```bash
# Stage a runnable oMLX.app (xcodebuild + venvstacks Python layers + native kernels + ad-hoc sign)
make app

# Result lands at apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Force a fresh venvstacks rebuild (otherwise it's cached by fingerprint)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

First cold build takes 10–20 minutes (venvstacks Python layer assembly). Subsequent builds reuse the cached `packaging/_export/` and finish in about 4 minutes. See [packaging/README.md](packaging/README.md) for the layer configuration and [apps/omlx-mac/](apps/omlx-mac/) for the Swift sources.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details.

- Bug fixes and improvements
- Performance optimizations
- Documentation improvements

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
