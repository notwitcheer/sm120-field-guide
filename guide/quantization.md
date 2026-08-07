# quantization & fitting models in VRAM

Which quantization formats actually pay on consumer Blackwell (sm_120), and the arithmetic that decides whether a model fits a 32GB card at all. Short version: mature int4 (AWQ/Marlin, Q4_K_M) beats the FP4 headline formats for decoding, FP4's compute win is real only in compute-bound regimes, and a fit-wall is provable from parameter count before you download anything.

### 2-bit KV quantization destroys mid-context recall while sink and recent bands stay perfect: report recall by region

**Symptom:** a needle-in-haystack sweep against a KV arena that keeps sink (512 tokens) and recent (2048 tokens) bands at full precision while quantizing the middle to int2: at ~5.7K prompt tokens, needles placed in the int2 band were found 0/6 times where an f16 control found 6/6 at the same token budget. Needles in the recent-hp band: 4/4 for both. The quantized band, not the model or the probe, is what forgets.

**Cause:** int2 KV of middle-context blocks loses the retrieval signal for exact strings; attention still reads the full-precision sink and recent windows fine, which is exactly what the arena design promises. One subtlety: the hp/int2 boundary is soft. A needle sitting ~30 tokens inside the nominal recent-hp boundary still failed both runs; within tens of tokens of the boundary, treat recall as int2-grade.

**Fix:** three protocol rules for anyone evaluating KV quantization. Run the f16 control at the same token budget or failures cannot be attributed. Report needle results per region (sink/quantized/recent), never per depth fraction, because depth is meaningless without the arena geometry. And for agent/RAG use on such a cache, re-inject facts you need verbatim near the tail rather than trusting mid-context storage. Sidebar: the whole sweep ran CPU-only (`CUDA_VISIBLE_DEVICES="" -ngl 0`) while the GPU stayed in service for another lane; recall probes are correctness-only, so CPU is a free venue, and the scary-looking `ggml_cuda_init: failed to initialize CUDA` line on a CUDA build with the device masked is benign.

**Verified:** 2026-07-16 · RTX 5090 box (CPU run) · llama.cpp OSCAR build, qwen3-4b, HP_SINK=512 HP_RECENT=2048

### a perplexity ladder ordering can be an artifact of chunk size

**Symptom:** a K-quant ladder measured at `-c 4096` over a 34-chunk sample produced a non-physical ordering: a lower-bit quant "beating" Q8_0.

**Cause:** chunked large-context perplexity over few chunks is a small-sample estimator; orderings within ~1% are noise, and the chunking geometry itself shifts the estimate.

**Fix:** before publishing any "quant X beats higher-precision Y" perplexity claim, re-run both rungs at the standard `-c 512` full-corpus stride with the same binary and corpus. If the ordering flips or the gap collapses, it was the estimator, not the quant.

**Verified:** 2026-08-04 · RTX 5090 32GB · llama.cpp, wikitext-2, Q8_0 vs Q3_K_M

### real-FP4 (QuTLASS MXFP4) delivers its 4x at the GEMM and loses 3-4x at the token

**Claim:** the academic real-FP4 path (QuTLASS / MR-GPTQ, arXiv 2509.23202) runs on a consumer RTX 5090 (sm_120a), and its claimed 4x is real, but only in the compute-bound regime. QuTLASS's own sm_120 GEMM benchmark on Qwen3-8B's gate+up shape (MXFP4 vs bf16, TFLOP/s) crosses 4x by batch 128 and peaks around 5.7-6x. End-to-end decode is the opposite: Qwen3-8B batch-1 decode measured 20.4 tok/s vs 78.6 for bf16 (0.26x, and 3-4x slower across batches 1/8/32) at roughly 2x the VRAM (32.4 vs 17.1GB).

**Why it matters:** decode is memory-bound (matrix dimension M=1 per step), so a compute-side GEMM win never applies there, and every layer pays a fixed online Hadamard-rotation plus activation-quantisation tax (`fusedQuantizeMx`) that a tiny decode matmul cannot amortise. The unoptimised HF integration also appears to hold a bf16 weight copy beside the 4-bit weights, which explains the VRAM doubling. General rule: an FP4 or quant speedup claim is usually a prefill, compute-bound or large-batch number; measure that regime (the kernel GEMM) before declaring the claim real or dead, not just decode tok/s.

**How to apply:** building qutlass on sm_120a needs torch 2.8 + CUDA 12.8 + a CUTLASS source compile (a torch 2.11/cu130 env fails on the torch headers). CUDA 12.8's nvcc rejects GCC 15 as host compiler:

    export CC=gcc-14 CXX=g++-14
    export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-14"

Loading an MR-GPTQ/FPQuant checkpoint through Transformers needs the `fp_quant` package (the bridge to the qutlass kernels); transformers 5.12.1 ships `FPQuantConfig` and registers the quantizer. Import gotcha: run Python from anywhere except the qutlass repo root, because a bare `qutlass/` source dir shadows the editable install as an empty namespace package.

**Verified:** 2026-06-25 · RTX 5090 32GB · torch 2.8 + CUDA 12.8, transformers 5.12.1 · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### NVFP4 in vLLM is the only quant that will not run out of the box, and it still loses to AWQ int4

**Symptom:** serving an NVFP4 checkpoint in vLLM on an RTX 50-series card fails at model load while flashinfer JIT-compiles FP4 cutlass kernels (`fp4_gemm_cutlass_sm120.cu`, compute_120f). Typical causes surface one at a time: `ninja` not found, a wrong CUDA_HOME, or a poisoned build cache from an earlier failed attempt.

**Cause:** AWQ and FP8 use prebuilt Marlin kernels, but NVFP4 on sm_120 makes flashinfer compile native FP4 kernels at load time. That JIT needs `ninja` on PATH (it lives in the venv's `bin`, which running `venv/bin/python` directly does not add), a real CUDA toolkit at the path flashinfer expects (its default `/usr/local/cuda-13.0` is often wrong), and a clean cache: a failed build writes the bad nvcc path into `build.ninja` under `~/.cache/flashinfer` and every later attempt reuses it.

**Fix:** working recipe:

    export CUDA_HOME=/usr/local/cuda-13        # wherever nvcc actually lives
    export PATH="$CUDA_HOME/bin:$VENV/bin:$PATH"
    export FLASHINFER_CUDA_ARCH_LIST=12.0f
    export VLLM_USE_FLASHINFER_SAMPLER=0
    rm -rf ~/.cache/flashinfer                  # after any failed build

Then decide whether you want it at all: even running natively (declared `modelopt_fp4`, not a Marlin dequant fallback), NVFP4 decode on Qwen3-14B loses to plain AWQ int4 at every batch size (batch 1: 100 vs 150 tok/s, 0.66x; batch 32: 3321 vs 3937), with FP8 slowest of the three (0.60x). The 4-6x FP4 numbers are B200 (sm_100) tensor-core throughput; consumer sm_120 does not have that path and a mature int4 Marlin kernel wins. bf16 at 14B does not fit 32GB with usable KV. For a ~14B model on one 32GB card, use AWQ int4 and skip NVFP4. NVFP4 MoE is in a worse state again (negative-scale Marlin, cutlass gated to sm_100a, CUTLASS issue #2800).

**Verified:** 2026-06-24 · RTX 5090 32GB · vLLM 0.21, flashinfer 0.6.8, Qwen3-14B · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### the home-lab fit gate: bits-per-weight and KV-at-headline-context, provable before downloading

**Claim:** whether a frontier MoE can ever run on your box is decidable from arithmetic alone. Worked example, GLM-5.2 (`glm_moe_dsa`, 743B-A39B, 1M context, MIT licence): fitting 743B parameters into 96GB of addressable memory (32GB VRAM + 64GB RAM) requires 1.03 bits per weight, below any coherent quantisation; the smallest real quant (~1.58-bit) is ~147GB, already larger than a single H200's 141GB. Its MLA attention genuinely compresses KV about 57x (1M context: ~88 GiB vs ~4.9 TiB naive), yet 88 GiB of KV alone still equals the whole box before loading a single weight. Roughly 235GB resident is needed to use the 1M headline.

**Why it matters:** two independent walls, and either one kills the deployment. Sparse-attention tricks confuse the picture: DSA-style sparse attention saves attention compute, not KV memory (you cannot attend to KV you evicted, and reference kernels still materialise the full N-by-N indexer). Clever architecture is not the same thing as consumer-runnable.

**How to apply:** gate any frontier model in two steps before spending bandwidth or disk. First, weights: `params_in_B / addressable_GB` gives required bits per weight; below ~1.6 bits, no coherent quant exists. Second, KV: compute the cache size at the headline context length from the config (heads, head_dim, layers, or MLA latent dims) and compare against what remains after weights. If either fails, the model is an autopsy subject, not a benchmark subject.

**Verified:** 2026-06-17 · arithmetic audit from config and param count, no GPU run required · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### fused-expert MoE checkpoints are invisible to Linear-swap quantizers

**Symptom:** a bitsandbytes/AWQ-style quantisation pass completes without error, but the model is still essentially bf16-sized. On Keye-VL-2.0 (a 31.12B fused-expert VLM), bnb-4bit reached 4.7% of parameters: it quantised the 452 `nn.Linear` modules and left the 95.3% of weights living inside 3D expert tensors untouched.

**Cause:** consumer quantizers work by swapping `nn.Linear` modules. A MoE checkpoint that stores its experts as fused 3D `nn.Parameter` tensors (for example `experts.gate_up_proj` with shape [num_experts, in, out]) exposes no Linear to swap. With no llama.cpp architecture support and no vLLM registration, the only consumer config left for that model was 62GB bf16 with CPU offload at 0.5 tok/s.

**Fix:** check the expert tensor layout in the safetensors index (a five-second JSON read) before assuming any quant path exists. Cheap diagnosis kit when a model misbehaves: instantiate on the `meta` device (full `__init__`, zero weights, seconds) to surface init errors; run the quantizer's `preprocess_model` on the meta model to see what quantisation actually reaches; add per-layer norm hooks to localise semantic breakage. Two adjacent traps from the same autopsy: `trust_remote_code` modelling files can require a transformers API window that only existed in release candidates (this one needed 5.0.0rc0/rc1 exactly: `OutputRecorder` removed in 5.2, `check_model_inputs` absent in 4.57, `SlidingWindowCache` removed in 5.0.0rc3, expert layout flipped in 5.0.0rc2), and "sparse attention" reference implementations materialise the full N-by-N indexer scores: one measured 30.65GiB allocation at ~32K tokens (16 heads, bf16), extrapolating to ~2.1TB at 256K. Long-context claims on such models are datacenter-only by arithmetic.

**Verified:** 2026-06-12 · RTX 5090 32GB · transformers 5.0.0rc0/rc1 window, bnb-4bit · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### QAT quants buy VRAM, not benchmark points

**Claim:** on a quantisation-robust model, QAT's benchmark edge over a naive quant is negligible, and its real value is the memory footprint. Gemma 4 31B measured at matched settings: QAT-Q4 quality average 94.26, Q6_K 94.24, naive Q4 94.07, all within 0.19 of each other across five tasks.

**Why it matters:** the Q4 footprint (16GB vs Q6's 23GB) is what let the same model load its full 128K context on a 32GB card (31.5/32GB used) where Q6_K went out of memory at 32K, and it leaves headroom for a speculative-decoding draft head besides.

**How to apply:** frame QAT (and Q4 generally, on robust models) as a capability enabler: long context plus speculative decoding on one card. Do not pick QAT expecting quality wins over a decent naive Q4; measure both if the 0.2-point band matters to you.

**Verified:** 2026-06-08 · RTX 5090 32GB · Gemma 4 31B, think-off, five-task quality suite · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### for 100B+ MoEs on one card, the runnable path is an MXFP4_MOE GGUF with partial offload

**Claim:** for big MoE releases there is often no NVFP4 GGUF at all, and the official NVFP4 checkpoint is compressed-tensors format, which means vLLM plus a full CUDA toolkit. The path that actually runs on a single consumer card is an MXFP4_MOE GGUF in llama.cpp with MoE experts partially offloaded to RAM. Mistral Small 4 (119B total, 6B active) decoded at ~36 tok/s this way; gpt-oss-120B (59GB, 5.1B active, so a lighter offload) ran about 30% faster.

**Why it matters:** offloaded decode stays usable because only the active expert path, not the total parameter count, bounds per-token work. A 119B model with 6B active parameters per token reads like a ~6B model per step, just with its experts spread across VRAM and system RAM.

**How to apply:** when a big MoE drops, look for a community MXFP4_MOE (or similar) GGUF rather than the vendor's NVFP4/compressed-tensors artefact, and budget the offload with llama.cpp's MoE-offload flags. Check the architecture is compiled into your llama.cpp build before downloading tens of GB.

**Verified:** 2026-06-08 · RTX 5090 32GB · llama.cpp b9365, Mistral Small 4 MXFP4_MOE (arch `mistral4`), gpt-oss-120B · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### NVFP4 GGUFs win prefill by a third and decode by almost nothing

**Claim:** in llama.cpp on sm_120, native FP4 tensor cores win prefill: +32 to 42% over an equal-bit Q4_K_M and +52 to 68% over Q6_K (measured on Qwen3.6-27B). Decode is memory-bandwidth bound, so it tracks model file size, not format: only +9% vs the equal-size Q4, +36% vs the heavier Q6.

**Why it matters:** the community figure "NVFP4 = +43-68% prefill, ~0% decode" comes from a same-model kernel comparison; across quants of different sizes, decode does move, but with the size, not the format. Quality tax at 4-bit was small here (quality average 93.2 vs 94.0 at Q6; HumanEval the only real dip at -2.5). Also note the ecosystem split: NVFP4-GGUF community files (~15GB for this model) are leaner than vLLM's compressed-tensors NVFP4 checkpoints (20-28GB, which keep more layers in BF16).

**How to apply:** reach for an NVFP4 GGUF when your workload is prefill-heavy (long prompts, RAG, batch scoring). For chat-style decode-heavy use, pick by file size and kernel maturity instead: a good Q4_K_M gives you nearly the same decode speed.

**Verified:** 2026-06-05 · RTX 5090 32GB · llama.cpp b9365, Qwen3.6-27B · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### expert-pruning (REAP) is a VRAM play, not a speed play

**Claim:** a 20%-expert-pruned REAP variant of Qwen3.6-35B-A3B (28B, Q6_K) saved about 6GB of VRAM (21.6 vs 27.3GB) at the same generation speed (247 vs 260 tok/s, the pruned model marginally slower), and scored modestly behind the unpruned parent on all five quality tasks (n≈100 per task, reasoning on).

**Why it matters:** both models activate ~3B parameters per token, and active-path size is what sets decode speed. Removing experts removes stored weights, not per-token work, so the win is memory, bought with a small quality cost across the board.

**How to apply:** consider expert-pruned variants when you need to free a few GB (for longer context or a co-resident model), not when you need speed. If you need speed, look at quant size, speculative decoding or a smaller active-path model instead.

**Verified:** 2026-06-03 · RTX 5090 32GB · Q6_K, five-task quality suite, n≈100 per task · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks
