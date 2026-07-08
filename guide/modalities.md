# beyond text: image, video, music, speech

What generative and perception modalities actually run on one consumer Blackwell card (RTX 50-series, sm_120), with the working configs, the measured numbers, and the walls. Entries newest first.

### Z-Image-Turbo runs on sm_120 out of the box: 1024² in 3.18 s, no VRAM wall

**Claim:** Tongyi-MAI/Z-Image-Turbo (6B DiT + Qwen3-4B text encoder, Apache-2.0) runs on an RTX 5090 with zero compatibility work. The model card says to install diffusers from git, but diffusers 0.37.1 already ships `ZImagePipeline`. bf16, SDPA attention by default (flash-attn optional), `num_inference_steps=9` (8 DiT forwards), `guidance_scale=0.0`.

**Why it matters:** Few-step distilled text-to-image is fully practical on one consumer card, and the scaling behaviour is predictable. Time is linear in steps, since each step is one DiT forward: 1.69 s at 4 steps, 3.20 s at 8, 6.23 s at 16. The distillation from ~50 steps down to 8 is the entire speedup. Time is super-linear in resolution, since attention scales with the square of the pixel count: 0.83 / 3.18 / 9.99 / 23.36 s at 512² / 1024² / 1536² / 2048². The classically hard cases survive the 8-step distillation: exact sign text with correct letters, exact object counts, colours and spatial relations.

**How to apply:** Standard diffusers pipeline usage, no source build. True per-generation VRAM, measured with `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()` (see [measurement.md](measurement.md) for why nvidia-smi lies here): 20.4 / 21.7 / 24.6 / 28.8 GB across the four sizes. It fits a 32 GB card at every tested resolution; the constraint is a time wall, not a VRAM wall. Ship the generated images alongside any quality claim: at 8 steps the honest quality signal is the samples themselves.

**Verified:** 2026-07-06 · RTX 5090 32GB · diffusers 0.37.1, bf16, SDPA · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### LTX-2.3 joint audio-video generation runs on one 32 GB card: fp8-cast, offload none, tiled VAE

**Claim:** Lightricks LTX-2.3 (~19B: 14B video + 5B audio dual-stream DiT; the "22B" branding rounds up) generates synchronised video-with-audio in one pass on an RTX 5090 via the native repo. A 768×512, 97-frame clip (~4 s at 24 fps) took 50 s wall including model loads, output h264 with AAC 48 kHz stereo in sync, with none of the documented green/grayscale corruption (fixed in 2.3 with fp8). Licence: LTX-2 Community License, free under $10M revenue.

**Why it matters:** The consumer path exists but it is exactly one configuration wide. `fp8-cast` downcasts a bf16 checkpoint on the fly and is the consumer-Blackwell route; `fp8-scaled-mm` is Hopper/TensorRT only. flash-attn-4 is B200 only, and xformers breaks on Blackwell, so SDPA is the attention path. Tiled VAE decode (the default `TilingConfig.default()`) keeps the decode inside 32 GB.

**How to apply:**

    git clone https://github.com/Lightricks/LTX-2
    cd LTX-2 && uv sync --frozen    # wants torch~=2.7; torch 2.10+cu128 satisfies it
    python -m ltx_pipelines.distilled --quantization fp8-cast --offload none ...

Use `DistilledPipeline` (fast two-stage, 8+4 steps: stage 1 at half resolution, stage 2 upsamples 2×). Weights: `ltx-2.3-22b-distilled-1.1.safetensors` (~43 GB bf16) plus `ltx-2.3-spatial-upscaler-x2-1.1.safetensors`. The DistilledPipeline needs the spatial upscaler, not the distilled LoRA. The text encoder is Gemma-3-12B: the repo wants `google/gemma-3-12b-it-qat-q4_0-unquantized`, which is gated behind the Google licence; diffusers-converted repos such as `diffusers/LTX-2.3-Diffusers` bundle a non-gated encoder in `text_encoder/` as a fallback. Constraints: height and width divisible by 64, frame count of the form 8k+1 (97 works). Gotcha: torchcodec cannot decode the resulting mp4 without ffmpeg libraries even though the pipeline encodes fine; inspect clips on a machine with ffmpeg.

**Verified:** 2026-07-06 · RTX 5090 32GB · torch 2.10+cu128, fp8-cast, SDPA, tiled VAE

### ACE-Step 1.5 text-to-music is a clean GO, and its real-time factor rises with song length

**Claim:** ACE-Step 1.5 (github ace-step/ACE-Step-1.5) runs on sm_120 out of the box: its pyproject pins `torch==2.10.0+cu128` (native sm_120 kernels), the Python package carries no xformers, deepspeed or custom CUDA, and flash-attn is optional with an automatic SDPA fallback (`initialize_service(..., use_flash_attention=False)`; the loader picks SDPA on its own when flash-attn is absent).

**Why it matters:** The measured real-time factor rises with song length: the 2B turbo goes from 81× realtime at 30 s to 137× at 240 s. The turbo step count is fixed at 8 (distilled from ~50), so fixed overhead amortises: a 4-minute track costs about 5× the compute of a 30 s one, not 8×. Both tiers fit easily: the 2B DiT sits around 9 GB and the XL 4B around 15 GB, bf16. When checking a vendor speed claim, bench the tier the claim is about: the "under 2 s on A100" headline belongs to the 2B turbo, not the XL 4B.

**How to apply:** `uv sync` in the clone (uv.lock present), then download weights with `.venv/bin/acestep-download` (main bundle: VAE + 2B `acestep-v15-turbo` DiT + 1.7B LM; `--model acestep-v15-xl-turbo` adds the 4B). Use the vendor harness: `profile_inference.py` or the functional API (`AceStepHandler` + `LLMHandler` + `generate_music`), DiT-only by omitting `--thinking` or setting `ACESTEP_INIT_LLM=false`. For timing, read `result.extra_outputs["time_costs"]["pipeline_total_time"]` (diffusion + VAE compute, the paper-comparable number); a wall-clock `perf_counter` adds ~0.2-0.4 s of file saving on top.

**Verified:** 2026-07-03 · RTX 5090 32GB · ACE-Step-1.5 v0.1.8, torch 2.10.0+cu128 · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### Open TTS on consumer hardware separates on serving, not quality

**Claim:** Head-to-head on one RTX 5090 (150 Seed-TTS-eval EN utterances, both models bf16, neither compiled, same harness): Qwen3-TTS-1.7B (Apache-2.0) vs Fish-S2-Pro (4B, research licence). Round-trip WER is a tie at 0.6% each. Everything else goes to the smaller model: speaker similarity (SIM-o) 0.699 vs 0.625, throughput 2.22× vs 0.39× realtime, first audio 1.72 s vs 9.74 s. The 4×-smaller Apache model wins every non-tie axis out of the box.

**Why it matters:** Intelligibility is no longer where modern TTS models separate; serving speed is. Fish-S2-Pro's stack is built for torch.compile plus datacenter cards, and its vendor RTF < 0.5 is an H100/H200 number. Run it the way you would actually deploy on a consumer GPU (bf16, no compile) and it generates at 0.39× realtime, slower than the audio it produces. A later compiled rerun narrowed the speed gap from 5.7× to 1.4× but did not close it (see [torch-and-kernels.md](torch-and-kernels.md)). Licence compounds the verdict: Apache ships, research licences do not.

**How to apply:** For any TTS or serving benchmark, report the out-of-box no-compile number AND name the compiled/datacenter path the vendor claim assumes. The compiled rerun is the honest follow-up, not the headline.

**Verified:** 2026-06-18 · RTX 5090 32GB · both bf16, no torch.compile · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### Native-resolution vision transformers OOM without flash-attn: the image-token limit is the consumer knob

**Symptom:** CUDA OOM feeding a large screenshot to a native-resolution ViT VLM on a consumer card. At the shipped 25,600-patch limit, a 6016×3384 screenshot needs a single 40.6 GB attention tensor.

**Cause:** Without flash-attn the SDPA fallback materialises O(N²) attention over image patches. No consumer GPU runs the official protocol of such models; every consumer-measured number is taken under forced downscale.

**Fix:** Cap the image token budget in the processor, e.g. `proc.image_processor.in_token_limit = 12288` (the 32 GB maximum: 29.5-29.8 GB peak, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`). State the downscale next to any accuracy number: measured ScreenSpot-Pro came to 55.3% vs the 60.3% claim on the full 1,581 items, and accuracy tracks screenshot size (58.0 → 53.3 → 48.1 as screens grow). Two related findings from the same run: parallel box decoding (6-token blocks in one step) survives the SDPA fallback at 2.07× tokens/s and 2.19× boxes/s at 7.75 GB, without MagiAttention (which requires CUDA ≥ 13 anyway); and GUI grounding's real fault line is text vs iconography, 63.2% on text targets vs 42.7% on icons.

**Verified:** 2026-06-12 · RTX 5090 32GB · CUDA 12.8, SDPA fallback · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### A 0.6B transducer beats Whisper-large on noisy speech, at 451× realtime on 2 GB

**Claim:** Parakeet-TDT-0.6b-v2 via parakeet.cpp, measured on LibriSpeech (200 utterances per split, one shared normaliser, micro-WER): ties Whisper on clean speech (1.49 vs 1.47/1.42%) and wins the noisy split, 4.73% vs whisper-large-v3's 5.96% and turbo's 6.26%. The smallest model is the most noise-robust, and it dominates efficiency: 451× realtime (vs 117× turbo, 53× large-v3) on the least VRAM (2.0 vs 2.5/4.6 GB). Even Whisper's speed variant loses on both axes. Keep Whisper only for multilingual and translation; Parakeet is English-only.

**Why it matters:** The 2026 ASR frontier left Whisper's attention encoder-decoder architecture, and the self-hosted ggml line followed it: parakeet.cpp is a ggml C++ runtime (same family as llama.cpp and whisper.cpp) for the TDT transducer.

**How to apply:** Prebuilt GGUFs at `mudler/parakeet-cpp-gguf`, no NeMo conversion needed. CLI: `parakeet-cli transcribe --model X.gguf --input Y.wav --decoder tdt`. Building with CUDA: the flag is `-DPARAKEET_GGML_CUDA=ON`, not the generic `GGML_CUDA`; the wrong name compiles clean and silently runs CPU-only. Verify CUDA via the CMakeCache (`GGML_CUDA:BOOL=ON`) and the runtime log (`ggml_cuda_init: ... compute capability 12.0`), never the exit code. Measure throughput load-once: `parakeet-cli bench --manifest <tsv> --json` and `whisper-cli -m M -oj f1 f2 ...` load the model once over all files; a per-file CLI loop reloads the model every call and measures load time, not transcription. Push every model's output and the reference through ONE shared text normaliser before computing WER; mixing normalisers is the top source of bogus ASR comparisons.

**Verified:** 2026-06-11 · RTX 5090 32GB · board and code: https://huggingface.co/datasets/witcheer/sovereign-asr-bench

### Every public DiffusionGemma GGUF fails to load: build the PR fork and convert from source

**Symptom:** `missing tensor 'self_cond_norm.weight'` loading any public DiffusionGemma GGUF (unsloth, AlexAtomic, and others) on the llama.cpp support branch.

**Cause:** The public GGUFs predate the support PR's schema. The arch is `diffusion-gemma` and support lives in the unmerged draft PR ggml-org/llama.cpp #24427, whose converter emits self-conditioning tensors those files lack. The day-0 "GGUF + llama.cpp support" story was, in practice, an unmerged same-week draft plus incompatible GGUFs.

**Fix:** Build the runtime from the PR fork in an isolated clone and convert from the `google/...` source weights with the PR's own `convert_hf_to_gguf.py` (converter classes live in a `conversion/` package; `@ModelBase.register("DiffusionGemmaForBlockDiffusion")`). It runs via a dedicated `llama-diffusion-gemma-cli`, not the generic `llama-diffusion-cli`. The finding once it runs: autoregressive beats block-diffusion at every answer length on one 5090 (Q4_K_M, batch 1, both models source-converted through the same pipeline, so the only variable is the generation paradigm). AR holds a steady ~248 tok/s; diffusion pays a fixed ~3 s per 256-token canvas regardless of answer length, which means 0.8 effective tok/s on a 2-token answer (~142× slower), and even its best canvas-filling case peaks at 107 tok/s, still 2.3× slower, on more VRAM (19.6 vs 17.6 GB). The day-0 "120+ t/s, faster than AR" claim does not reproduce at batch-1 single-stream.

**Verified:** 2026-06-11 · RTX 5090 32GB · llama.cpp PR #24427 build, Q4_K_M · report: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

### A vision-language embedder can be the best pure-text retriever

**Claim:** On BEIR/SciFact (nDCG@10): Qwen3-VL-Embedding-2B 0.744 > Qwen3-Embedding-0.6B 0.701 > e5-small 0.688. The multimodal contrastive training sharpens the text encoder, not just the image one. Matryoshka truncation holds up: cut the VL vector to 512 dims (a quarter of full size) and it still beats the full-size text model, so big vectors are a dial, not a fixed cost.

**Why it matters:** Model choice is not the first lever in a small retrieval stack. At small corpus scale the corpus, not the retriever, is the wall: on a real ~15-note vault the upgrade barely moved recall. Measure recall on your own corpus before upgrading the retriever.

**How to apply:** The VL embedder needs pillow and torchvision, not a CUDA toolkit; it loads via sentence-transformers. Use the official repo, not the mis-arch'd community repackage.

**Verified:** 2026-06-08 · RTX 5090 32GB

