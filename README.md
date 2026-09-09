# the sm_120 field guide

**AI on consumer Blackwell. the fixes and footguns from one RTX 5090, measured honestly.**

every entry here is something I hit running modern AI on an RTX 50-series card: the error message, the mechanism behind it, the fix that worked, and the date + versions it was verified on. if I didn't run it, it isn't here. if you own a 50-series card (sm_120), this is the debugging session you get to skip.

most AI infrastructure targets datacenter cards. consumer Blackwell is close enough to look supported and different enough to break in quiet, expensive ways: wheels that ship without kernels, and headline speedups that assume an H200. this guide maps where it breaks and what to do about it.

## the machine

| part | spec |
|---|---|
| GPU | RTX 5090 32GB (Blackwell, sm_120) |
| CPU | AMD Ryzen 5 9600 (6c/12t) |
| RAM | 64GB DDR5-5600 |
| OS | Ubuntu Server 26.04 LTS, headless |

one card you can actually buy. no rack, no cloud fallback.

## the rules

1. **reproducible.** open code, open data, on a machine I specify. the raw benchmark data behind these entries is public.
2. **honest.** every claim is dated and versioned. entries go stale as stacks move; the `Verified:` line tells you how much to trust each one.
3. **sovereign.** if a result needs the cloud, it doesn't count here.

## start here: the 5-minute kill test

before building any repo's stack on a 50-series card, test only its torch pin:

```bash
uv venv /tmp/probe && source /tmp/probe/bin/activate
uv pip install "torch==<their-pin>" --index-url https://download.pytorch.org/whl/cu124
python -c 'import torch; x = torch.ones(2, device="cuda"); print(x + x)'
```

if that fails with `CUDA error: no kernel image is available for execution on the device`, stop. torch wheels below 2.7 (the cu124/cu126 era) ship no sm_120 kernels, and nothing built on top of that pin can fix it. reimplement on torch ≥ 2.7 + cu128 instead. old-transformers-on-new-torch is salvageable; old-torch never is. full entry in [torch, kernels & training stacks](guide/torch-and-kernels.md).

## the guide

99 entries across seven files, newest first in each.

### [torch, kernels & training stacks](guide/torch-and-kernels.md) · 7 entries

- torch pins below 2.7 ship no sm_120 kernels: kill a doomed stack in 5 minutes
- custom trust_remote_code models inherit transformers version skew: pin the OLD transformers, keep the NEW torch
- torch.compile is a real ~4x speed lever on sm_120, but it does not flip a model-size gap
- single-GPU multi-turn RL (GRPO) runs on sm_120: the flash-attn fork has Blackwell kernels, Docker Compose v2 is the only real wall
- FP8 RL is walled twice on a toolkit-less Blackwell box; GRPO with use_vllm=False is the escape hatch
- the working Blackwell training stack: Triton bundles its own ptxas, bitsandbytes 4-bit works, vLLM quant is the only piece that needs a system toolkit
- RTX 50-series first hour: Secure Boot off, the -open driver variant, CUDA from NVIDIA's own repo

### [serving & inference](guide/serving.md) · 23 entries

- q4_0 KV cache is a decode tax at depth, not a quality question: 17 to 23% slower against a 16k prefix on two 27B/31B models
- expert offload on a box with less RAM than the model file: the page-cache edge makes prefill-at-depth swing 2.7x between identical runs
- the `--n-cpu-moe` optimum leaves ~3.5 GiB of VRAM free: the last rung that loads is slower, and the one after fails to load
- sglang 0.5.14 cannot serve a hybrid-GDN model in AWQ: fp16 crashes on the first request, bf16 loads and outputs garbage
- unsloth NVFP4 checkpoints with a quantized lm_head fail to load on vLLM 0.21.0; fixed in 0.25.1
- the flashinfer serving env for sm_120: arch list, PATH for ninja, and MAX_JOBS on first JIT
- sglang silently floors --mem-fraction-static at the weight footprint
- pin HF_HUB_OFFLINE=1 for any multi-hour eval, or a Hub outage can kill the run
- CUDA-graph capture allocates beyond --mem-fraction-static: a fraction that fit yesterday can OOM at load after a stack upgrade
- serve a bias-modified Qwen2.5 in stock vLLM by re-badging it as LlamaForCausalLM
- one oversized JSON-schema field silently disables ALL tool-calling grammar in llama.cpp
- "thinking off" is model-specific: send every suppression key, serve with --jinja, verify by token counts
- vLLM speculative decoding on sm_120: six fixes, a /metrics trap, and the speedup ≤ acceptance-length gate
- three gemma-4 draft families, three vLLM methods: do not conflate EAGLE-style, MTP, and DFlash
- maxing single-stream serving speed is a stack, and acceptance is the only unfloored lever
- a gemma-4 MTP drafter GGUF can be rejected as "unknown architecture" over a hyphen
- a Mamba-Transformer hybrid tops generation throughput but buys no quality-per-token at equal active params
- a 117B MoE runs on one 32GB card: offload the experts, pay the tax on decode
- MTP self-speculation is workload-dependent, and three ways your spec-decode measurement lies
- llama-server ops defaults that bite: parallel slots quarter your context, and symlink your model paths
- vLLM on a system Python crashes at startup without the dev headers
- same-family MoE vs dense at the same quant: 2.4× prefill, 3.5× decode
- GBNF-structured chain-of-thought stops rumination

### [training draft heads on one card](guide/drafter-training.md) · 12 entries

- accept-length saturates long before the epoch ends: put a cheap fixed-eval point on every night
- a bigger draft tree can raise acceptance and still lose: select spec-decode configs by tok/s
- multi-night training: pin the vocab-mapping file across every resume, and warm it with a shakedown
- EAGLE-3 offline training stores the teacher's brain scan: ~41KB per token, terabytes per recipe
- transformers decompresses 4-bit compressed-tensors on the first forward: big teachers OOM after loading fine
- FSDP allocates gradient storage for frozen params: a vocab × hidden OOM in backward is the tell
- the co-residency budget: a 36B teacher plus a draft training loop in 31.4 GiB
- the serving engine's memory floor counts everything allocated before it: init order is worth 2.3 GiB
- porting a llama-family arch to an engine: never derive head_dim, and reuse the maintained twin
- gradient checkpointing a TTT unroll with a mutable KV cache: rebuild the cache per replay
- the draft-vocab mapping is keyed on max-length: resuming at a new length silently remaps the head's vocabulary
- max-length prices the token histogram, not the cap: doubling to 2048 cost 6% in step time

### [quantization & fitting models in VRAM](guide/quantization.md) · 10 entries

- 2-bit KV quantization destroys mid-context recall while sink and recent bands stay perfect: report recall by region
- a perplexity ladder ordering can be an artifact of chunk size
- real-FP4 (QuTLASS MXFP4) delivers its 4x at the GEMM and loses 3-4x at the token
- NVFP4 in vLLM is the only quant that will not run out of the box, and it still loses to AWQ int4
- the home-lab fit gate: bits-per-weight and KV-at-headline-context, provable before downloading
- fused-expert MoE checkpoints are invisible to Linear-swap quantizers
- QAT quants buy VRAM, not benchmark points
- for 100B+ MoEs on one card, the runnable path is an MXFP4_MOE GGUF with partial offload
- NVFP4 GGUFs win prefill by a third and decode by almost nothing
- expert-pruning (REAP) is a VRAM play, not a speed play

### [building from source on sm_120](guide/source-builds.md) · 9 entries

- nvcc 13.3 refuses gcc 15: CUDA configure hard-fails on stock Ubuntu 26.04
- a CUDA build can pass every health check while running on CPU: assert the VRAM footprint after serve
- sglang from source now needs rustc AND protoc: the python package build compiles a gRPC crate
- PyPI latex2sympy2 is broken on modern Python: install the Qwen2.5-Eval vendored 1.9.0 instead
- torch from an --index-url replaces PyPI, torchaudio must match torch's CUDA ABI, and 2023-era audio stacks need three shims
- llama.cpp from master fails to build headless: disable the embedded web UI, and -no-cnv is gone
- cmake over non-interactive SSH cannot find nvcc, and llama-cli is silent in detached tmux
- CUDA 13.x miscompiles SOFT_MAX for sm_120, and CUDA 12.8 needs a glibc 2.41 header patch
- never .resolve() a path from the HuggingFace cache

### [honest measurement](guide/measurement.md) · 30 entries

- a 16k-prompt TTFT can be derived from a depth sweep within 4%, but only the served lane measures it: 16384 / pp512@d8192
- a +0.3% daily-canary delta is not a finding: interleave arms, rotate order, spend reps
- the first prompt after server spin-up contaminates a baseline: one warmup outlier moved a mean 9%
- "prompt cache off" wasn't: repeat-run latencies are not independent samples
- training-log metrics are single-sample noise: curve conclusions need fixed-config eval points
- per-op VRAM from nvidia-smi is polluted by PyTorch's caching allocator
- a parallel-decode speedup is only a consumer win if it is memory-cheap
- the agent harness is a first-class variable: it can invert a model ranking
- a saturated synthetic benchmark is blind to transfer claims; protocol-match before reusing a baseline
- verify the accuracy gain, not that training ran
- bf16 greedy decode is non-deterministic at exact logit ties
- a "compatibility fix" re-release can heal real capability regressions
- headroom-check the testbed before benchmarking an adaptive-sampling method
- an anchor can predict across the model zoo and still be blind within a base family
- drafter survival and capability are independent axes a fine-tune moves separately
- a synthetic agentic score cannot separate same-base coding tunes; ask which traces, not just whether they were real
- decompose quantisation from post-training before claiming a regression, and verify which base
- an "agentic" distillation can regress a model below its own base
- ARC-Challenge is reasoning-gated: think-off understates reasoning models by ~35 points there
- a vendor's self-published benchmark number is not free calibration
- PrefixLM models silently lose ~26 points in standard harnesses
- the synthetic-to-real agentic gap is persistence under ambiguity, and a new axis has to earn its place
- tighten a benchmark expecting to lose your prettiest number, then publish the correction
- error recovery discriminates agentic models, and long-context reach is two independent abilities
- four fine-tuning measurement rules
- parameters store facts, not reasoning
- generative code-eval harnesses understate models by up to 4×
- thinking models return empty content at low max_tokens
- lm_eval loglikelihood tasks fail against llama-server
- long-context and loop evals fail silently unless you size and gate them

### [beyond text: image, video, music, speech](guide/modalities.md) · 8 entries

- Z-Image-Turbo runs on sm_120 out of the box: 1024² in 3.18 s, no VRAM wall
- LTX-2.3 joint audio-video generation runs on one 32 GB card: fp8-cast, offload none, tiled VAE
- ACE-Step 1.5 text-to-music is a clean GO, and its real-time factor rises with song length
- open TTS on consumer hardware separates on serving, not quality
- native-resolution vision transformers OOM without flash-attn: the image-token limit is the consumer knob
- a 0.6B transducer beats Whisper-large on noisy speech, at 451× realtime on 2 GB
- every public DiffusionGemma GGUF fails to load: build the PR fork and convert from source
- a vision-language embedder can be the best pure-text retriever

## corrections

if a number here is wrong, prove it and I'll fix it publicly. see [CONTRIBUTING.md](CONTRIBUTING.md) for the repro bar and the entry template.

## where the data lives

- benchmark code: [github.com/notwitcheer/llm-bench-rig](https://github.com/notwitcheer/llm-bench-rig)
- raw reports and datasets: [huggingface.co/datasets/witcheer/rtx-5090-benchmarks](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks) · [agentic-score-leaderboard](https://huggingface.co/datasets/witcheer/agentic-score-leaderboard) · [sovereign-asr-bench](https://huggingface.co/datasets/witcheer/sovereign-asr-bench)
- long-form write-ups: [t.me/witcheergrimoire](https://t.me/witcheergrimoire)

## license

content is [CC BY 4.0](LICENSE): use it, cite it.

onward!
