# MobileI2VConsole — Local 5-Second Model Roadmap

## Product decision
- Runtime generation must happen entirely on the Android device after model files are downloaded.
- Target device: Condor NOVA 60i, Android 13, 6 GB RAM.
- Priority: balanced visual quality, memory use, thermal load, and generation time.
- Product goal: image + meaningful motion prompt -> one coherent 5-second MP4, saved in the app's persistent project output folder.
- No cloud inference and no fake duration created by repeating still frames or concatenating unrelated one-second clips.

## Verified baseline in the current branch
The current `InferenceOrchestrator.cs` explicitly declares:
- `SupportsTextPrompt = false`.
- 1280x720, 17 frames, 17 FPS, 2 denoising steps.
- It rejects any request that differs from these dimensions and states that the output is about one second.
- The current model downloader lists three ONNX files: VAE encoder, MobileI2V UNet, and Turbo-VAED decoder. It does not download a text encoder or tokenizer.
- `GenerationRequest.Prompt` exists in the app data model, but the inference code logs that the prompt is ignored.
- The README describes a Qwen text encoder and prompt conditioning, which does not match the current runtime implementation. Treat the code and actual model metadata as authoritative until reconciled.

The upstream MobileI2V paper describes a 270M mobile-oriented model and a 17-frame demo; those claims do not prove that this exact Android port will produce a native 5-second clip on the Condor device.

## Core technical decision
Do not change `FrameCount` to 85 or concatenate five outputs and call that a model upgrade. The checkpoint and its temporal training must support the requested duration.

Preferred implementation path:
1. Evaluate a genuine image-to-video checkpoint that supports text conditioning and at least 5 seconds of temporal generation.
2. If a one-pass 60-frame model exceeds device memory, evaluate a trained continuation/chunk model. Each chunk must condition on the previous generated endpoint and temporal context; use a short overlap for seam correction. This is acceptable only if it produces coherent new motion, not repeated frames or independent clips.
3. Start with a 480p-class inference profile and a 5-second / 60-frame target (12 native FPS). Evaluate optional frame interpolation to a higher playback FPS only after temporal quality is acceptable.
4. Keep model weights and intermediate tensors in FP16 where supported; evaluate INT8 only with quality measurements. Stream/decode frames incrementally and release tensors/sessions as soon as safe.
5. Benchmark ONNX Runtime CPU first. Test Android NNAPI or another accelerator only when the device/runtime supports the required operators; retain a reliable CPU fallback. Do not assume the PowerVR GPU is automatically usable by ONNX Runtime.

## Work phases and gates

### Phase 0 — Protect and measure the working app
- Keep the current stable branch and model directory untouched.
- Record current APK signing identity, package ID, model file hashes, available storage, and a baseline generation result.
- Add diagnostic reporting for model input/output names, tensor shapes, data types, peak memory if measurable, elapsed time, and device backend.
- Confirm the current model's actual output and whether the current one-second generation succeeds on-device.

Gate: no model replacement until the baseline and existing downloaded files are protected.

### Phase 1 — Model feasibility audit
For every candidate, verify from its official repository/model card:
- commercial/use license and redistribution terms;
- native clip duration, frame count, frame rate, and supported resolution;
- actual image-conditioning and text-conditioning inputs;
- parameter count, weight size, precision, and memory requirements;
- exportability to ONNX and Android operator support;
- documented mobile benchmarks on comparable hardware.

Reject candidates that only create a still image, require cloud inference, omit prompt conditioning, or exceed the device's measured memory budget.

Gate: choose one candidate only after a reproducible export and tensor-shape test.

### Phase 2 — Small on-device proof of concept
- Add the candidate behind a separate model profile; do not overwrite the existing three models.
- Run a low-resolution short test first, then a 5-second 480p test.
- Measure peak RAM, total generation time, temperature/throttling, output duration, and crash rate.
- Test prompt adherence with a small fixed set of motion prompts and compare results.

Gate: a real 5-second clip is produced locally without network access after model download and without exhausting memory.

### Phase 3 — Production inference pipeline
- Implement correct tokenizer/text-encoder conditioning if required by the selected checkpoint.
- Implement native temporal generation or trained continuation with temporal context and overlap validation.
- Use bounded buffers, sequential decoding, cancellation, progress reporting, and guaranteed ONNX session disposal.
- Save MP4s in the persistent app output folder and preserve old models/results during upgrades.
- Expose only controls supported by the selected model.

Gate: no false success state; validate MP4 duration, frame count, decodeability, and file size.

### Phase 4 — Device acceptance and APK release
Acceptance checks:
- duration: 5.0 seconds within container tolerance;
- 60 native generated frames for the initial 12 FPS profile, with no duplicate-frame duration padding;
- prompt changes produce meaningfully different motion;
- source subject/background remain reasonably consistent;
- app remains responsive and completes without Android low-memory termination;
- repeat generation works after process restart;
- installation over the existing app preserves model files and output videos.

Build on a dedicated branch, run CI, inspect APK ABI/native libraries/signing identity, then publish an APK. A successful CI build is not a substitute for physical-device testing.

## Explicit non-goals
- No cloud API for generation.
- No claim of 720p or professional quality before measurement.
- No duration extension by looping, freezing, or stitching independent generations.
- No deleting the user's existing model files to make room without an explicit migration plan.

## Immediate next engineering task
Create a read-only model audit report from the current ONNX files and runtime:
1. list every model filename, size, SHA-256, input/output names, shapes, and element types;
2. compare those facts with the official checkpoint/export documentation;
3. identify exactly what is missing for text conditioning and 5-second temporal output;
4. publish a candidate decision with memory and Android compatibility evidence before changing inference code.

## Research correction and implementation priority (2026-12-24)

The official MobileI2V repository clarifies that the original research pipeline does include text conditioning and instructs users to download Qwen2-0.5B, alongside its VAE and hybrid transformer. Therefore, the app's current `SupportsTextPrompt = false` is a limitation of this Android port/checkpoint export, not proof that the research model family cannot use prompts. The Android port must be audited against the official pipeline before choosing a replacement.

Official references:
- https://github.com/hustvl/MobileI2V
- https://huggingface.co/hustvl/MobileI2V
- https://hustvl.github.io/MobileI2V/

Important hardware caveat: the published mobile speed result is not a benchmark on the Condor NOVA 60i. Do not promise comparable speed or 720p output on this device.

### Revised single objective
Deliver the best coherent, prompt-guided 5-second image-to-video result that can run fully on the Condor NOVA 60i, while staying within measured memory and thermal limits. Quality and stability outrank resolution or nominal FPS.

### Engineering order (do not skip gates)
1. **Audit the actual Android export first.** Compare each ONNX graph's input/output names, shapes, dtypes, and model hashes with the official MobileI2V pipeline. Specifically verify whether Qwen2-0.5B text encoder/tokenizer and prompt embeddings are absent, and identify the exact conditioning inputs expected by the transformer.
2. **Restore genuine prompt conditioning if compatible.** Export/quantize the correct text encoder and tokenizer only if Android inference can run them within measured RAM. Do not pass prompt text to the model as a no-op or claim it affects generation.
3. **Prove the temporal model capability.** Official examples show variable training clip lengths (e.g. 17 or 25 frames); they do not by themselves establish native 5-second generation. Inspect model config/training code and test a supported longer temporal length. If the checkpoint is fixed at 17 frames, extending tensor dimensions is not a valid solution.
4. **Choose a real 5-second strategy based on evidence.** Prefer a checkpoint trained/distilled for the longer temporal window. Consider continuation chunks only if the model has been trained for temporal continuation and can condition on previous-frame/latent context; reject simple independent clip concatenation, looping, or frozen-frame padding.
5. **Optimize for the actual phone.** Start with the lowest viable resolution/profile, FP16 where supported, bounded/incremental decode buffers, sequential model loading, explicit session disposal, and CPU fallback. Benchmark any Android accelerator against CPU; do not assume GPU/NPU support.
6. **Acceptance tests before release.** Verify exactly 5 seconds of decodable MP4, genuine generated temporal motion (not padding), prompt adherence, subject consistency, peak RAM, thermal behavior, elapsed time, repeat-run stability, and preservation of existing downloaded models/results during app updates.

### Current immediate task
Produce a factual ONNX/model audit report and a small compatibility proof of concept. Do not change the production inference pipeline or replace existing model files until the report proves the selected path is viable. If the phone cannot meet the objective with available checkpoints, state the limitation plainly and keep the current working app intact rather than shipping fake duration or misleading prompt controls.

## Source-code audit findings (2026-12-24)

This section records facts verified by reading the current Android C# port and the upstream MobileI2V source/configuration. It is not a claim that a 5-second Android build has been completed.

### Current Android port — verified
- `InferenceOrchestrator.Capabilities` sets `SupportsTextPrompt = false`, `FrameCount = 17`, `FramesPerSecond = 17`, and 1280×720.
- `GenerateVideoAsync` rejects requests unless they are exactly 1280×720, 17 frames, 17 FPS, and 2 denoising steps. Its own exception describes the output as about one second.
- The Android downloader registers exactly three ONNX files: `vae_encoder.onnx`, `mobilei2v_unet.onnx`, and `turbo_vaed.onnx`. There is no Qwen text encoder or tokenizer in the registered model set.
- The transformer call supplies only `latent`, `timestep`, `cond_mask`, and `flow_score`; it does not supply caption embeddings or an embedding mask. The source comment explicitly says text prompting is unsupported by this exported hybrid checkpoint.
- The C# port hard-codes three latent temporal slots and decodes 17 frames. This is a fixed-shape export path, not a general-duration implementation.

### Upstream MobileI2V — verified
- `configs/mobilei2v_config/MobileI2V_300M_img512.yaml` sets `data.num_frames: 17`, `frame_interval: 1`, `text_encoder_name: ./model/Qwen2-0.5B`, `model_max_length: 300`, and `caption_channels: 896`.
- Upstream inference tokenizes the prompt, runs the Qwen text encoder, builds caption embeddings and an embedding mask, and passes those as transformer conditioning through `FlowEuler`.
- Upstream inference derives temporal latent depth as `num_frames // 8 + 1`; for 17 frames this is 3 temporal latent slots. The model is not simply a 17-frame image interpolator.
- The upstream README says training clips can use a fixed frame count such as 17 or 25. That is evidence of variable training configurations, but it does not prove that the released checkpoint supports 85 frames or a five-second clip natively.
- The official README's mobile speed and visual demos are not evidence of performance on the Condor NOVA 60i.

### Engineering conclusion
1. The first safe improvement is to build an ONNX audit/diagnostic against the three existing model files and record their true graph metadata. The files are downloaded by the app, not available as text source in this repository; do not invent tensor metadata.
2. Prompt support requires an export of the correct upstream transformer that accepts the 896-channel Qwen caption conditioning and attention mask, plus a compatible Qwen2 text encoder/tokenizer export. Merely adding a prompt field to the UI is not prompt conditioning.
3. Five seconds at 17 FPS would require 85 output frames. The current fixed 17-frame export cannot produce that by changing request fields. A checkpoint trained/exported for the intended longer temporal length, or a validated temporal-continuation model, is required.
4. Keep the stable Android branch and its three downloaded model files untouched while a separate candidate profile is developed and benchmarked.
5. No production inference code or model manifest should be changed until the candidate's ONNX graph inputs, outputs, shapes, dtypes, memory footprint, and Android operator compatibility are verified.

## Deeper repository audit — converter and release integrity

Verified by inspecting the Android app, converter scripts, checked-in manifest, and release metadata:

- `scripts/convert/convert_all.py` claims to convert four models but actually calls only the VAE encoder, MobileI2V denoiser, and Turbo-VAED decoder. It never calls the existing `convert_qwen2_encoder.py`.
- `MobileditONNXWrapper` explicitly creates an all-zero caption tensor of shape `[batch, 1, 300, 896]` and passes it to the model. The wrapper documentation says text is intentionally not exposed because the current hybrid blocks do not consume caption embeddings. This confirms that adding Qwen2 to the Android downloader alone would not make prompts work.
- The Qwen exporter source comments describe a 1024-wide output, while the official MobileI2V config sets `caption_channels: 896`. The actual exported graph metadata and tensor compatibility must be measured before connecting it.
- The current denoiser export uses a fixed dummy latent shape `[1,128,3,23,40]`; the app also hard-codes three temporal latent slots. The decoder exporter allows a temporal axis in its export metadata but its post-export acceptance check only validates the native 3-latent-slot → 17-frame output. No 85-frame path is currently validated.
- There are conflicting model hashes in source control: the Android fallback manifest and the checked-in conversion manifest list different SHA-256 values for all three shared model names. Do not replace or redownload the user's installed models based on either manifest until the published release assets are independently audited and a single trusted manifest is agreed.

## Audit tooling added

- Added `scripts/audit_onnx_models.py`: inspects ONNX Runtime input/output names, tensor types, shapes, provider list, file size, and SHA-256, one model session at a time. It also reports whether the denoiser graph exposes a caption-like input.
- Added `.github/workflows/audit-onnx-models.yml`: downloads the currently published three-model Android release and stores the graph audit JSON as a GitHub Actions artifact.
- This workflow has been committed on the isolated planning branch. It has not yet produced an audit artifact; graph metadata is therefore still unknown.

## Device-side graph capture added

The Android model manager now writes the exact ONNX Runtime input/output names, element types, and dimensions to separate files under the app's persistent output directory whenever each model is loaded:

- `output/onnx-audit-vae_encoder.json`
- `output/onnx-audit-mobilei2v_unet.json`
- `output/onnx-audit-turbo_vaed.json`

This is diagnostic-only and best-effort: if writing a report fails, model loading continues. It does not modify, delete, or redownload model files.

The first GitHub Actions audit is running against the published release assets. Its result is pending; no graph metadata or compatibility conclusion is claimed until that job completes.


## Prompt and multi-reference audit (2026-12-24)

The official upstream MobileI2V implementation was inspected directly. Although its config loads Qwen2-0.5B and declares 896-channel caption embeddings, the upstream `SanaBlock_cross.forward` and `SanaBlock_vanila.forward` do not consume the caption tensor: the cross-attention call is commented out. The current fork has the same behavior and exports an all-zero caption tensor. Therefore, adding a Qwen encoder alone cannot restore prompt guidance. A checkpoint with an active, trained text-conditioning path is required. See [PROMPT_MULTI_REFERENCE_FEASIBILITY.md](PROMPT_MULTI_REFERENCE_FEASIBILITY.md).

The current model is single-image only. A researched LiteRT candidate supports at most two references but its reported five-second/two-reference runtime is measured on a Galaxy S26, not this Helio G36 device. SkyReels V3 supports up to four references but uses a 14B checkpoint and is unsuitable for this phone. No candidate has yet been verified for 4–5 references, true text conditioning, five seconds, and this hardware together.

A lightweight finishing-effects stage (color grading, restrained glow/vignette, camera framing) is feasible as CPU post-processing, but it must be labelled as finishing effects, not AI-generated semantic content. The existing 15-minute timeout is only a hard cancellation limit; target-device completion time remains unmeasured.


## Project-owned prompt director prototype (2026-12-24)

Added `Services/PromptDirector.cs`, a deterministic, offline C# rules engine with no downloaded language model. It normalizes prompt text and extracts recognized motion cues (including multiple cues), camera framing, lighting, finishing-effect requests, and a bounded requested duration (1–5 seconds). The generation flow writes a `.prompt.json` sidecar beside the generated MP4 so the interpretation can be inspected. The prompt field is exposed with an explicit experimental notice.

Important boundary: this prototype is a local intent parser, not a neural semantic-understanding model. It does not yet condition the current denoiser, because the audited ONNX graph has no caption/text input. The current model still produces its native ~1-second clip; the 5-second target is not implemented by this parser.

## Actual released ONNX graph audit

The release assets were downloaded successfully and opened with ONNX Runtime. Actual graph metadata confirms:
- `vae_encoder.onnx`: input `pixel_values [batch,3,height,width]`, output `latent`.
- `mobilei2v_unet.onnx`: fixed latent input `[batch,128,3,23,40]`; other inputs are only `timestep`, `cond_mask`, and `flow_score`. There is no caption/text/prompt embedding input.
- `turbo_vaed.onnx`: accepts a dynamic `num_frames` axis for latent input, but that alone does not establish that the denoiser/checkpoint was trained for longer temporal sequences.
- `qwen2_encoder.onnx` is absent from the release bundle.

The first audit run failed only because the script treated the absent optional Qwen file as a fatal missing file; the graph inspection itself succeeded. The audit script was corrected so only the three required runtime models are mandatory and Qwen remains explicitly optional. A fresh audit run is queued after that fix.


### Lightweight effects implementation

Added `FrameEffectsProcessor.cs` and registered it in the app. When the user prompt explicitly requests supported finishing effects, the generated RGBA frames are processed in place (no duplicate frame buffers): warm/cool grade, vignette, and deterministic fine film grain. Processing checks cancellation between frames and validates RGBA frame dimensions. It runs after model decode and before MP4 encoding. It does not add synthetic frames, extend duration, or pretend to create new AI scene content. Unsupported effects such as semantic glow remain metadata-only until implemented properly.


## Original from-scratch model research

Added `research/legacy_video_core/` with original source code:
- `tokenizer.py` and `train_tokenizer.py`: project-owned multilingual byte-BPE tokenizer and corpus trainer.
- `model.py`: compact video autoencoder, trainable text encoder, five-reference image encoder with padding masks, factorized temporal denoiser, and the combined `LegacyVideoCore`.
- `train.py`: two-stage training pipeline (video autoencoder reconstruction/KL, then prompt+reference-conditioned noise prediction).
- `requirements.txt`, dataset schema and training stages in README, and multilingual tokenizer round-trip tests.

Initial research target is 60 frames at 12 FPS, 256×144, with up to five ordered references. The network is randomly initialized and has **no trained weights yet**. It is not wired into the Android app. It requires a properly licensed captioned-video dataset and GPU training before it can generate meaningful clips. 720p and the 15-minute on-phone target remain unverified later-stage goals.
