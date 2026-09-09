# serving & inference

Running and speeding up local model servers on consumer Blackwell: llama.cpp, vLLM, speculative decoding, and offload.

### q4_0 KV cache is a decode tax at depth, not a quality question: 17 to 23% slower against a 16k prefix on two 27B/31B models

**Symptom:** `--cache-type-k q4_0 --cache-type-v q4_0` looks nearly free on a short-prompt benchmark (59.6 vs 63.1 tok/s on Qwen3.8-27B Q6_K, 61.6 vs 75.6 on Gemma 4 31B Q4_0), then a coding agent with a 16k-token system prompt decodes far slower than the number you wrote down.

**Cause:** the KV dequant sits on the attention path, so its cost scales with how much cache attention reads per token. Measured decoding against a cached 16k prefix (`cache_prompt` warm, p50 of 8): Qwen 50.4 vs 60.5 tok/s at f16 KV (-17%), Gemma 48.0 vs 62.3 (-23%). `q8_0/q8_0` costs 1 to 5 tok/s and saves 0.9 to 2.6 GiB at 32k ctx; q4_0 saves 1.4 to 4.1 GiB. A 40-item GPQA-diamond think-off spot check on base / q8 / q4 moved by at most 2 items on both models, so at this sample the cost is speed, not answers.

**Fix:** treat q8_0 KV as the memory lever and q4_0 KV as a last resort; if you need the extra gigabytes, take a smaller quant of the weights instead. Measure any KV-cache change against a long prefix, never on an empty-prompt llama-bench line. Full six-set tables per model in the llm-bench-rig `reports/recipes/` pages.

**Verified:** 2026-09-09 · RTX 5090 32GB · llama.cpp b10371, ctx 32768, `--flash-attn on`, Qwen3.8-27B Q6_K and Gemma 4 31B Q4_0 (QAT)

### expert offload on a box with less RAM than the model file: the page-cache edge makes prefill-at-depth swing 2.7x between identical runs

**Symptom:** the same `llama-bench -d 0,8192,32768` sweep on a 125B MoE (78.9 GB GGUF, `--n-cpu-moe 28`, 59 GB system RAM) returned pp512 at 8k depth of 356, 710, 266, 709 and 265 tok/s across five passes on an identical build and flag set. tg128 at zero depth was 52.5 every time, so nothing looked broken.

**Cause:** the GGUF is memory-mapped; at N=28 about 56 GB of experts are expected to live in RAM on a 59 GB box. Sampling the process's major page faults every 2 s during a slow pass: 736,000 faults with MemFree under 0.5 GB throughout. The experts were being evicted and re-read from NVMe mid-run, and prefill at depth (the phase that touches the most experts per unit time) paid first; decode at 32k moved with it (41 vs 46 tok/s). The same probe at N=22 (28.5 GiB on the GPU, ~50 GB in RAM) took 7,500 faults and every depth number repeated to within 1 tok/s.

**Fix:** when file size is close to system RAM, moving more experts onto the GPU protects prefill as well as decode; pick the offload point with the RAM side in mind, not only VRAM. Before quoting any prefill-at-depth number from an offload run, read `/proc/<pid>/stat` field 12 (majflt) at start and end; a six-figure delta means the number is a cache state, not a measurement. A 96 GB box would not see this at all.

**Verified:** 2026-09-09 · RTX 5090 32GB, 59 GB RAM · llama.cpp b10853, Qwen3.8-Flash-Next UD-Q2_K_XL (3-shard GGUF)

### the `--n-cpu-moe` optimum leaves ~3.5 GiB of VRAM free: the last rung that loads is slower, and the one after fails to load

**Symptom:** stepping `--n-cpu-moe` down (more experts on the GPU) gains decode speed near-linearly, then the fullest rung that still loads is slower than the one before it, and the next rung dies at load with a bare `ggml-cuda.cu:108: CUDA error` and a core dump instead of an out-of-memory message.

**Cause:** measured on a 125B/10B-active MoE: N=44 33.8 tok/s (8.2 GiB), 40 42.1, 36 44.8, 32 48.5, 28 52.5, 26 54.6, 24 57.0, **22 59.7 (28.5 GiB)**, 20 50.2 (30.3 GiB), 18 fails. At 30.3 GiB the allocator squeezes the compute buffers and KV cache and decode drops 16%. A 127B MoE (Ling-3.0-flash Q3_K_M) measured in August peaked at 27.5 GiB with the same shape. The load failure surfaces as a generic CUDA error, not an OOM string, so a naive `grep -i "out of memory"` on the stderr misses it.

**Fix:** run the ladder open-ended from a safe high N downwards until decode drops or the load fails, then back up one rung; do not stop at a preset floor (the first pass here stopped at 28 and published a 13% lower headline). Rule of thumb for a 32 GB card: the optimum is the last rung that leaves about 3.5 GiB free. Per-card points fall out of the same ladder (16 GB: N=40, 24 GB: N=28 for this model). Template with per-point VRAM sampling: `moe-offload-treatment.sh` in the llm-bench-rig capsule scripts.

**Verified:** 2026-09-08/09 · RTX 5090 32GB · llama.cpp b10853 master worktree, Qwen3.8-Flash-Next UD-Q2_K_XL; Ling-3.0-flash Q3_K_M on a PR #26608 build (2026-08-09)

### sglang 0.5.14 cannot serve a hybrid-GDN model in AWQ: fp16 crashes on the first request, bf16 loads and outputs garbage

**Symptom:** two different failures on the same Qwen3.6-27B AWQ artifact that serves perfectly on vLLM. At the default fp16 the server reports ready, then dies on the first prefill inside `sglang/srt/layers/attention/linear/gdn_backend.py`: `RuntimeError: Index put requires the source and destination dtypes match, got BFloat16 for the destination and Half for the source`, followed by `SIGQUIT received`. Forcing `--dtype bfloat16` gets past the crash: the server loads clean, reports `Using awq_marlin kernel`, answers requests, and the output is degenerate. MMLU per-subject came back at 2 to 12% with most responses unparseable, against 87.5% for the same artifact on vLLM 0.21.

**Cause:** the GDN linear-attention backend hard-codes its `conv_states` buffer to bf16, so an fp16 serve writes Half sources into a BFloat16 destination on the first request. The bf16 path loads but produces numerically corrupt output on this arch; not root-caused further here. Marlin itself is healthy on sm_120 in both engines, so this is an engine-path wall, not a quant or kernel problem.

**Fix:** none inside sglang 0.5.14; serve hybrid-GDN AWQ on vLLM (awq_marlin, fp16, works as expected). The transferable lesson: a "server ready" health check does not catch the degenerate-output mode. Fire one cheap sanity generation and read it before burning a multi-hour eval suite on a fresh engine+model+quant combination.

**Verified:** 2026-07-16 · RTX 5090 32GB · sglang 0.5.14, torch 2.11.0+cu130 vs vLLM 0.21.0, Qwen3.6-27B AWQ int4 g128

### unsloth NVFP4 checkpoints with a quantized lm_head fail to load on vLLM 0.21.0; fixed in 0.25.1

**Symptom:** serving an as-shipped NVFP4 (compressed-tensors) checkpoint dies at engine init with `ValueError: There is no module or parameter named 'lm_head.weight_scale' in Qwen3_5ForCausalLM. The available parameters belonging to lm_head (ParallelLMHead) are: {'lm_head.weight'}`.

**Cause:** vLLM 0.21's `ParallelLMHead` does not accept quantized lm_head parameters from compressed-tensors checkpoints; the loader tries to place `lm_head.weight_scale` into a module that only exposes `lm_head.weight`.

**Fix:** on 0.21.0, dequantize the lm_head to bf16 in the checkpoint (keep the originals as `.bak`). On vLLM 0.25.1 the as-shipped checkpoint loads with no workaround, picks `FlashInferCutlassNvFp4LinearKernel` for the NVFP4 GEMM, auto-resolves an FP8 KV cache on sm120, and decodes at roughly 60 tok/s at batch 1. One install note for 0.25.1: pip dies in `ResolutionImpossible` on its cuda-tile/cuda-toolkit dependency pins; `uv pip install vllm==0.25.1` resolves the same set without complaint.

**Verified:** 2026-07-15 · RTX 5090 32GB · vLLM 0.21.0 (fails) and 0.25.1 (loads), unsloth Qwen3.6-27B-NVFP4

### the flashinfer serving env for sm_120: arch list, PATH for ninja, and MAX_JOBS on first JIT

**Symptom:** three separate engine-init deaths on vLLM+flashinfer, each with its own trigger. (1) `RuntimeError: No supported CUDA architectures found for major versions [12].` (2) a scripted `~/venv/bin/vllm serve` by absolute path dies during warmup even though the flashinfer kernels are already JIT-cached. (3) the first serve on a fresh flashinfer version dies with `ninja ... returned non-zero exit status 137` while compiling `fp4_gemm_cutlass_sm120`.

**Cause:** (1) flashinfer's arch selection does not enumerate compute capability 12.x unless told explicitly. (2) the JIT shells out to `ninja`, which lives in the venv's `bin/`; an absolute-path invocation does not inherit it, and the JIT verifies via ninja even on cached kernels. (3) ninja defaults to nproc-wide parallelism: about 12 concurrent nvcc instances at roughly 6GB each exceed a 64GB box, and the OOM killer returns 137.

**Fix:** the env block that ended up in every working serve script on this box:

    export FLASHINFER_CUDA_ARCH_LIST=12.0f
    export PATH="$HOME/<venv>/bin:$PATH"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export MAX_JOBS=4        # first serve on a fresh flashinfer version only

Note the `f` suffix (family-conditional arch; it also appears in flashinfer's cache paths as `120f`). This is the serving-side sibling of the spec-decode workaround already in this guide (`VLLM_USE_FLASHINFER_SAMPLER=0`): that one avoids the sampler JIT entirely, this one makes the JIT work.

**Verified:** 2026-07-14/15 · RTX 5090 32GB · vLLM 0.21.0 + flashinfer 0.6.8, vLLM 0.25.1 + flashinfer 0.6.13

### sglang silently floors --mem-fraction-static at the weight footprint

**Symptom:** asking sglang for `--mem-fraction-static 0.85` on a model whose weights alone are ~0.80 of VRAM behaves as expected, but asking for less than the weight footprint does not error: you silently get the floor, and cuda-graph capture then allocates its ~120MB on top of a budget you did not think you had set.

**Cause:** 0.5.14 clamps the effective static fraction to at least the weight footprint rather than rejecting an impossible request.

**Fix:** on 32GB cards compute the weight footprint first and set the fraction for headroom above it, then watch the `avail_mem` progression in the load log to confirm the number you asked for is the number you got. A 27B AWQ teacher plus an EAGLE-3 trainer co-resident used 0.72 to leave ~10.5GB free at graph-capture time.

**Verified:** 2026-07-12 · RTX 5090 32GB · sglang 0.5.14, 36B and 27B AWQ teachers

### pin HF_HUB_OFFLINE=1 for any multi-hour eval, or a Hub outage can kill the run

**Symptom:** a 2.5-hour quality suite died at the 149-minute mark with `HfHubHTTPError: Server error '504 Gateway Timeout'` from `datasets.load_dataset("cais/mmlu", ...)`, despite every dataset being fully cached locally.

**Cause:** `datasets` re-validates against the Hub on every `load_dataset` call even when the cache is complete, so a Hub outage anywhere inside a long suite is a run-killer.

**Fix:** after confirming the suite's datasets are cached, `export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`. The retake logged "Using the latest cached version of the dataset" per subject and completed rc=0. Related download-side pattern: large checkpoint pulls that stall repeatedly can be finished by a supervisor loop that kills and restarts `hf download` whenever the byte count is unchanged for 60s (resume does the rest), with `HF_HUB_DOWNLOAD_TIMEOUT=30`.

**Verified:** 2026-07-16 · RTX 5090 32GB · huggingface_hub outage window, cais/mmlu

### CUDA-graph capture allocates beyond --mem-fraction-static: a fraction that fit yesterday can OOM at load after a stack upgrade

**Symptom:** `sglang.launch_server` dies during startup with `torch.OutOfMemoryError: Tried to allocate 40.00 MiB` on a card where the same checkpoint served cleanly before. The arithmetic looks impossible: `--mem-fraction-static 0.85` on a 31.36 GiB card should budget ~26.7 GiB, yet the dying process reports 30.56 GiB allocated by PyTorch.

**Cause:** the static fraction budgets weights plus the KV pool, not the whole process. CUDA-graph capture and runtime buffers allocate on top of it after weights load, and both scale with knobs you may be inheriting rather than choosing: graph capture is on by default with a ladder of batch sizes, and the context length defaults to the model config's maximum, which for Seed-OSS is 524,288. The same model at the same 0.85 fit on an older engine where graphs were off. Measured overage on the failing load: ~4.7 GiB beyond the static budget. Attribution caveat: the fix below changes three knobs together (fraction, context cap, graph batch cap); I did not isolate which dominates, and both capture and context sizing are implicated.

**Fix:** for a 36B w4a16 on 32 GB: `--mem-fraction-static 0.80 --context-length 8192 --cuda-graph-max-bs 16`. Cap the context to what the workload needs instead of inheriting a 512K default; cap the graph batch ladder at your real concurrency. With that set the server loads clean and pushes 709 tok/s output on a 200-question gsm8k run at parallel 16. Rule of thumb: a load-time OOM that appears after an engine upgrade is a graph-capture or default-context suspect before it is a model problem.

**Verified:** 2026-07-10 · RTX 5090 32GB · sglang main (0.0.0.dev51), torch 2.11.0, flashinfer 0.6.14 cu13, Hermes-4.3-36B w4a16 (compressed-tensors)

### serve a bias-modified Qwen2.5 in stock vLLM by re-badging it as LlamaForCausalLM

**Claim:** a Qwen2.5 checkpoint that needs extra bias terms (for example learned steering vectors on `mlp.down_proj`) can run in stock transformers and stock vLLM at full speed, with no custom modelling code.

**Why it matters:** Qwen2.5 is Llama-shaped with identical state-dict key names, but Qwen2's modelling code hardcodes the bias flags off. Stock `LlamaConfig` exposes `attention_bias` and `mlp_bias`, so the Llama code path will happily load the same tensors plus your added biases.

**How to apply:** surgically add the bias modules to the checkpoint (your learned `down_proj` biases, plus zero-filled o/gate/up biases where Llama expects one and Qwen2 has none, which is mathematically identical), `save_pretrained`, then overwrite `config.json` with a re-badged Llama config (`LlamaForCausalLM`, `mlp_bias: true`). Verify with a logit-equivalence gate before trusting it, and know the bf16 caveat: cross-architecture kernel dispatch produces up to ~0.25 max-abs logit difference on some prompt shapes while others are bit-exact. The same prompt in fp32 comes out at exactly 0.0, so it is reduction-order noise, not maths. Gate on argmax match plus an fp32 spot-check, not on a tight bf16 tolerance. Helper code lives in the rig repo: https://github.com/notwitcheer/llm-bench-rig

**Verified:** 2026-07-02 · RTX 5090 32GB · stock transformers + stock vLLM

### one oversized JSON-schema field silently disables ALL tool-calling grammar in llama.cpp

**Symptom:** tool calls from a grammar-constrained server increasingly come back with malformed syntax, and a strict downstream parser rejects them at a different byte offset on every retry. The server log shows `parse: error parsing grammar` and the compiler message `number of repetitions exceeds sane defaults, please reduce the number of repetitions`.

**Cause:** `llama-grammar.cpp` defines `#define MAX_REPETITION_THRESHOLD 2000`, and the GBNF parser throws if any literal `{min,max}` quantifier exceeds it. The JSON-schema-to-grammar converter faithfully translates a schema's `maxLength` into a literal `char{0,N}` repeat, so one MCP tool with a `maxLength: 10000` string field (seen in the wild: Firecrawl MCP's `firecrawl_scrape` and `firecrawl_search`, via a shared `queryOptions.prompt` sub-schema) produces `char{0,10000}` and blows the cap. The failure is not scoped to that one tool: it kills grammar compilation for the entire toolset, on every request, silently. With no grammar constraint the model free-hands tool-call syntax from training. Short calls still mostly land, which hides the bug; longer payloads fail as generation noise, so the error location never repeats.

**Fix:** diagnose, then trim.

    journalctl -u llama-server | grep 'parse: error parsing grammar'   # does the compile failure exist at all
    # capture one grammar dump as a request lands, then:
    grep -oE '\{[0-9]+,[0-9]+\}' dump.txt                              # find the offending quantifier

Trace the rule name backwards to the MCP tool and field that declared it, remove the offending tool(s) from the MCP server's `tools.include` list, then verify with a fresh dump (no quantifier over 2000) and a live test message (zero `parse: error parsing grammar` lines).

**Verified:** 2026-07-01 · RTX 5090 32GB · llama.cpp (`llama-grammar.cpp:13`)

### "thinking off" is model-specific: send every suppression key, serve with --jinja, verify by token counts

**Symptom:** a capable model runs an eval absurdly slowly (0.2 to 1 question/s where similar models do 17 to 18) with a high rate of unparseable answers. Or the reverse: a "thinking on" run that is suspiciously fast, with ~150 completion tokens per question.

**Cause:** there is no universal think-toggle. `chat_template_kwargs: {enable_thinking: false}` is the Qwen/Gemma key; Cohere-style reasoning models (with `<|START_THINKING|>` tokens) gate on `reasoning`/`reasoning_effort` and silently ignore `enable_thinking`, so they reason on every question and overrun your parser. Mistral Small 4 gates behind a `reasoning_effort` dial that defaults to `none`, so a nominal thinking-on run can actually be a no-think run. Compounding it: without `--jinja`, llama-server never applies the GGUF's Jinja chat template, so `chat_template_kwargs` are dropped entirely and raw `<think>` tokens leak into `content` instead of `reasoning_content`.

**Fix:** two parts, both required. Send all suppression keys together, `{enable_thinking: false, reasoning: false, reasoning_effort: "none"}`: each template reads the one it knows and unknown keys are harmless. Launch llama-server with `--jinja`. Then verify the regime actually engaged by reading per-question completion-token counts, never by trusting the flag (one affected model went from 106 to 4 completion tokens per question once the fix landed).

**Verified:** 2026-06-15 · RTX 5090 32GB · llama.cpp

### vLLM speculative decoding on sm_120: six fixes, a /metrics trap, and the speedup ≤ acceptance-length gate

**Claim:** vLLM 0.21 runs speculative decoding on consumer Blackwell out of the box (device capability (12,0), no source build), and all three gemma-4 draft methods work, but only after a fixed set of environment fixes, and only if you instrument acceptance correctly.

**Why it matters:** each fix addresses a hard failure or a silently wrong measurement; the result (gemma-4-26B-A4B NVFP4, median of 3 runs) was DFlash 2.19× ≈ MTP 2.13× > EAGLE-3 1.69× over a 193 t/s baseline, with DFlash workload-bimodal (prose 1.04× up to repetitive text 4.37×) and MTP the steady all-rounder.

**How to apply:** the six fixes: (1) flashinfer JIT fails on sm_120 ("no supported CUDA arch for major versions [12]"): set `VLLM_USE_FLASHINFER_SAMPLER=0` (greedy needs no sampler). (2) Consumer Blackwell has no native FP4 kernel: set `VLLM_NVFP4_GEMM_BACKEND=marlin` (bf16 dequant: a memory win, not FLOPS). (3) A multimodal target aborts budget validation unless `--max-num-batched-tokens >= 2496`. (4) Instruction-tuned models degenerate on raw `/completions` ("is is is"): send chat-templated requests or acceptance is measured on garbage. (5) DFlash plus a multimodal gemma target deadlocks attention backends (vLLM #42068): only `FLEX_ATTENTION` serves the drafter while the target stays on TRITON_ATTN. (6) KV fit on 32GB is razor-thin (DFlash's k=15 verify buffers are the tightest): lower `--max-model-len` or raise `--gpu-memory-utilization`.

The /metrics trap: read ONLY the exact `vllm:spec_decode_num_accepted_tokens_total` counter. Prefix-matching also catches `..._per_pos_total` (usually 0.0) and `..._created` (a timestamp), and non-deterministic iteration order then produces intermittent zero acceptance and run-to-run drift. The universal sanity gate: measured speedup greater than mean acceptance length is physically impossible (acceptance length is the ceiling; realised speedup = accept-len / (1 + draft overhead)). Gate every run on it before publishing; it catches parser bugs and outliers alike. Also: single-shot concurrency sweeps are not reproducible (one c16 point swung 1989 to 3165 t/s between runs); take repeats before any throughput claim. A 31B wall for reference: the vendor NVFP4-31B keeps attention and vision in bf16 (31GB, no room for a drafter on 32GB), and community full-quants shift the output distribution enough to collapse drafter acceptance.

Full report and data: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

**Verified:** 2026-06-13 · RTX 5090 32GB · vLLM 0.21.0, torch 2.11+cu130

### three gemma-4 draft families, three vLLM methods: do not conflate EAGLE-style, MTP, and DFlash

**Claim:** gemma-4 has three distinct speculative-decoding draft families, each mapping to a different vLLM `method`, with different inputs and different scaling behaviour. Confusing them wastes days.

**Why it matters:** the `-assistant` checkpoints (for example `google/gemma-4-E4B-it-assistant`, 78.5M params) are EAGLE-style: the forward pass ignores `input_ids` and hard-requires `inputs_embeds` (the target's hidden states through a `pre_projection` linear) plus `shared_kv_states` (the target's last-layer KV). Its `masked_embedding` submodule is a centroid output head, not a parallel-drafting mask. vLLM serves it as `method=eagle`, and loading the architecture needs transformers ≥ 5.7.dev. `gemma4_mtp` maps to `method=mtp`: a single MTP layer run autoregressively per draft token, so acceptance decays with depth. `dflash` maps to `method=dflash` (arXiv 2602.06036): a ~5-layer drafter that reuses the target's embedding and LM head, conditions on hidden states from ~5 uniformly spaced target layers, and predicts a 16-token block in one forward pass (paper: 5.8× at concurrency 1, acceptance length ~8.59). PARD (arXiv 2504.18583, PARD-2 2605.08632) cannot adapt gemma: its trainer drives a standalone autoregressive draft and never supplies `shared_kv_states` (feeding it the EAGLE assistant raises `ValueError` immediately), and no small dense gemma-4 AR model exists to train from scratch. In vLLM, PARD is `method=draft_model` plus `parallel_drafting: true` over a normal AR draft, with the mask token in the draft's own config (`pard_token`).

**How to apply:** identify the family before anything else (does the forward take `input_ids`, or require target states?). Serve DFlash via vLLM PR #41703 with `num_speculative_tokens=15`, `dflash_config.mask_token_id=4` for gemma, and the documented `target_layer_ids`. The strategic point: past the easy levers, a serving-speed win is drafter-training-bound. DFlash's released drafters cover 31B/26B/12B and the trainer is unreleased, so a missing size (such as E4B) means reimplementing and training from scratch, which is GPU-weeks, not config work.

**Verified:** 2026-06-11 · RTX 5090 32GB · vLLM (DFlash via PR #41703), transformers ≥ 5.7.dev

### maxing single-stream serving speed is a stack, and acceptance is the only unfloored lever

**Claim:** state-of-the-art single-stream local serving speed in 2026 comes from composing quant + surgery + speculation, and once the easy levers are floored, the binding constraint is drafter acceptance.

**Why it matters:** a public single-stream challenge (gemma-4-E4B-it on a fixed 24GB A10G, perplexity within 5% of reference) plateaued near ~389 t/s on this stack, in rough order of contribution: int4 quant + 16k vocab-prune (~330 t/s), physically removing redundant decoder layers (for example {2,3,4,36,37} of 42; early-layer depth proved redundant at ~0.3% acceptance cost) (~356 to 359), then a retrained MTP drafter + one captured CUDA graph + fused sparse argmax (~388 to 389). Greedy speculative decoding is lossless (the target verifies every token), so quality holds while throughput roughly triples a plain vLLM baseline. Every other lever measured floored: int4-Marlin is the weight-byte floor (sub-4-bit formats had no loadable kernel for that card in vLLM 0.22), the lm_head was already int4, attention is a non-lever at concurrency 1 (~1.3% of per-token bytes), and the draft head is width-floored (centroid top-32 optimal; widening to 256 regressed) and byte-floored (do not quantise the draft head).

**How to apply:** know the depth ceiling before tuning `num_speculative_tokens`: a single-layer MTP drafter runs the same layer autoregressively per draft token, so per-position acceptance falls with depth (measured 0.69/0.53/0.43/0.34/0.27/0.22/0.17). Depth 7 was a genuine peak: raising it to 8, on a retrained higher-acceptance drafter, measured −1.4% TPS with unchanged PPL. To speculate deeper profitably you need a multi-layer or tree drafter, not more depth on a single MTP head. One operational gotcha if you work with HF challenge/org tokens: `hf auth login` swaps the CLI's single active token, and a challenge token silently displaces your personal publishing token until you switch back.

**Verified:** 2026-06-11 · A10G 24GB (single-stream challenge; the pattern, not the exact numbers, transfers to sm_120) · vLLM 0.22

### a gemma-4 MTP drafter GGUF can be rejected as "unknown architecture" over a hyphen

**Symptom:** llama.cpp rejects a community MTP draft-head GGUF with an unknown-architecture error for `gemma4_assistant` (underscore), even though gemma-4 MTP support is merged.

**Cause:** right after the merge of gemma-4 MTP support (PR #23398, merged 2026-06-07) the MTP-head GGUF format was still settling: the build expects the architecture string `gemma4-assistant` (hyphen). Two community exports of the same head differ only in that string.

**Fix:** use a GGUF whose architecture matches what your build expects (the working one here was unsloth's `MTP/gemma-4-31B-it-MTP-Q8_0.gguf`, hyphen arch). Launch flags: `--model-draft <head> --spec-type draft-mtp --spec-draft-n-max 4 -fa on --jinja`. Measured payoff on gemma-4 31B QAT-Q4: 76 → 125 t/s (1.67×, 33% draft acceptance at n_max=4).

**Verified:** 2026-06-08 · RTX 5090 32GB · llama.cpp b9562

### a Mamba-Transformer hybrid tops generation throughput but buys no quality-per-token at equal active params

**Claim:** linear-attention hybrids win raw decode speed, but at the same active-parameter count a plain transformer MoE can match the speed and beat the quality on short-context work.

**Why it matters:** Nemotron-3-Nano-30B-A3B (hybrid Mamba-2 + MoE, 3B active, UD-Q4_K_XL, thinking off) measured 369.6 t/s decode, the fastest model on this card at the time; its fixed-size state means no growing KV. But gpt-oss-20B (transformer MoE, ~3B active) ran the same ~367 t/s and scored +5 quality-average (87.4 vs 82.2) and +14 HumanEval (94.5 vs 80.5). Mamba's real advantage is long-context efficiency (linear scaling), which a short-context quality benchmark never rewards.

**How to apply:** pick a hybrid for long-context throughput, not for general value at a given speed tier. Practicalities: the `nemotron_h_moe` architecture loads on llama.cpp b9365; the Q6_K (33GB) overflows a 32GB card, so run Q4.

**Verified:** 2026-06-04 · RTX 5090 32GB · llama.cpp b9365

### a 117B MoE runs on one 32GB card: offload the experts, pay the tax on decode

**Claim:** gpt-oss-120B (117B total, 5.1B active, native MXFP4, 59GB on disk) runs on a single RTX 5090 via `llama.cpp --n-cpu-moe 20`, at 47 tok/s generation and 473 tok/s prefill, with frontier-grade quality (MMLU 89.5 / GSM8K 97.0 / HumanEval 98.0 at ~100 questions per task, reasoning on).

**Why it matters:** `--n-cpu-moe N` keeps the MoE experts of the first N layers in system RAM while attention and the active path stay on GPU (~30GB of 32GB used; lower N is faster until VRAM fills). Prefill runs on GPU and stays fast; generation pays the offload tax because expert reads land in RAM and are CPU-bandwidth-bound. The sparsity is what makes this feasible: only 5.1B params are active per token. The governing pattern is the bandwidth ladder, VRAM ≫ RAM ⋙ NVMe (measured on an earlier RTX 4060 Ti 8GB machine as ~448 vs ~96 vs ~1-3 GB/s): where the active-expert reads land determines your speed. Partial MoE offload is fundamentally different from generic full offload (it pins the hot path in VRAM), and on small cards the cliff is sharp (on 8GB, crossing ~7GB triggered CUDA page faults and throughput halved instantly).

**How to apply:** start with `--n-cpu-moe` around the point where VRAM sits just under the card's limit, and step down while it fits. For long unattended runs, pre-cache datasets and set `HF_HUB_OFFLINE=1`: `load_dataset` pings the Hub to resolve file lists even when the data is fully cached, so one mid-run 504 kills an eval that had everything on disk.

**Verified:** 2026-06-03 · RTX 5090 32GB (ladder figures from an RTX 4060 Ti 8GB machine) · llama.cpp

### MTP self-speculation is workload-dependent, and three ways your spec-decode measurement lies

**Claim:** a baked-in multi-token-prediction head (self-speculative decoding, no separate draft model) gives 1.8× to 2.2× on one RTX 5090, rising with output predictability, and it is lossless because the full model verifies every token. But three separate traps produce wrong numbers if you measure it naively.

**Why it matters:** measured on a 27B MTP GGUF with `--spec-type draft-mtp --spec-draft-n-max 2`: base decode is flat ~62 t/s regardless of content; with MTP, free prose 1.8× (62 → 113), Q&A 1.9×, code 2.0×, JSON 2.2×, repetitive text 2.2× (62 → 137). The head costs ~2GB extra weights; pairing with `--cache-type-k q8_0 --cache-type-v q8_0` keeps 64K context around 25GB. MTP requires `--parallel 1`.

**How to apply:** the three traps. (1) `ignore_eos: true` suppresses speculative decoding entirely (llama.cpp b9365): it pins MTP to baseline speed and makes the head look dead. Do not force generation length that way; use prompts that naturally run long. (2) `llama-bench` cannot measure speculative gains at all (raw decode, no speculator); measure on a live llama-server via `timings.predicted_per_second`. (3) The wrong-server trap: a systemd-managed server with `Restart=always` and a slow multi-GB shutdown can leave an orphan holding the port, so a naive stop-and-relaunch silently benchmarks the old server (base and MTP arms then read identical). Gate on readiness: after stopping, poll until the port is free AND VRAM has drained before launching; verify your own PID actually bound the port; kill strays; and use an exit trap that always restores the service. Related reboot trap: enabled-but-broken GPU services re-activate on reboot and squat VRAM between crash-loop restarts (a leftover `vllm.service` held 16GB, invisible until the main server was stopped). Killing the process does not help because systemd respawns it; `systemctl disable --now <svc>` does.

**Verified:** 2026-06-02 · RTX 5090 32GB · llama.cpp b9365

### llama-server ops defaults that bite: parallel slots quarter your context, and symlink your model paths

**Symptom:** a single chat session hits context limits far below the launched `--ctx-size`; or a model path breaks after a re-download and the server refuses the file.

**Cause:** llama-server defaults to 4 parallel slots, and the context window is divided among them, so one session gets a quarter of what you configured. And the HF cache stores weights as content-addressed blobs behind symlinked filenames; pointing a service at a snapshot path that later changes (or resolving it to the blob) breaks both the path and extension-based engine detection.

**Fix:** set `--parallel 1` for a single-agent box (self-speculative MTP requires it anyway). Point systemd units at a stable symlink you own (`~/models/X.gguf` → the HF snapshot file), never at the content-addressed blob. Sizing reference: a 27B Q6_K (21GB) at 64K context with `-fa on` sits at ~25.9GB of 32GB; 128K would tighten headroom to ~2GB.

**Correction (2026-09-09):** on current builds (b10371) the context-quartering no longer happens: with the default auto slots and unified KV, `/props` reports `total_slots: 4` and `default_generation_settings.n_ctx: 32768` for a `-c 32768` launch, so every slot sees the full window. `--parallel 1` is still worth setting: it is free on Qwen3.8-27B (63.0 vs 63.1 tok/s, 0.4 GiB saved) and on Gemma 4 31B it is +10% decode against a 16k prefix (68.7 vs 62.3), 0.3 s off the cold 16k TTFT and 2.3 GiB saved, because the single-sequence cache layout suits its interleaved sliding-window attention. Verify the per-slot window on your build with one `curl /props` before believing either version of this entry.

**Verified:** 2026-05/06 (setup era) · RTX 5090 32GB · llama.cpp llama-server; correction 2026-09-09 · llama.cpp b10371

### vLLM on a system Python crashes at startup without the dev headers

**Symptom:** vLLM crashes on startup with `torch._inductor.exc.InductorError`.

**Cause:** Triton compiles CUDA kernels at runtime via gcc and needs the Python development headers; a bare system Python lacks them.

**Fix:** install `python3.X-dev` (matching your interpreter) and `build-essential`. Run vLLM as a systemd service via the venv binary's full path (`/home/<user>/vllm-env/bin/vllm`); no venv activation is needed in the unit file. A local UI connects with `OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1` and `OPENAI_API_KEY=none`.

**Verified:** 2026-05/06 (setup era) · RTX 5090 32GB · Python 3.14 (`python3.14-dev`), vLLM

### same-family MoE vs dense at the same quant: 2.4× prefill, 3.5× decode

**Claim:** at matched quantisation (Q4_K_M), a 3B-active MoE (Qwen3.6-35B-A3B) measures 2.4× faster prompt processing and 3.5× faster generation than its same-family dense sibling (Qwen3.6-27B) on one RTX 5090.

**Why it matters:** the speedup follows active parameters, not total. Both models degrade ~17% at 16K context, which is attention/VRAM overhead, again independent of parameter count. The cost is storage: you hold the full 35B weights on disk and in VRAM even though only 3B are active per token.

**How to apply:** for interactive single-user serving, prefer the MoE sibling when it exists and fits; budget VRAM for total params, speed for active params.

**Verified:** 2026-05/06 (setup era) · RTX 5090 32GB · llama.cpp

### GBNF-structured chain-of-thought stops rumination

**Claim:** constraining reasoning output with a 3-field GBNF grammar (llama.cpp) measured 6.2× token compression and 5× end-to-end speed on Qwen3.6, with 6/6 valid Python on the code task, versus free-form thinking.

**Why it matters:** thinking-mode models ruminate; a grammar that forces a compact plan/answer structure removes the free-form loop without removing the reasoning. The measurement predates this card (RTX 4060 Ti 8GB) but the mechanism is engine-level GBNF, not hardware-specific.

**How to apply:** define a minimal grammar with named fields for plan, answer, and (for code) a fenced block; pass it via llama.cpp's grammar/GBNF option. Re-verify on your model: grammar pressure interacts with each model's output style.

**Verified:** 2026-05 (inherited pre-5090 notes) · RTX 4060 Ti 8GB · llama.cpp GBNF

