# Five-second video implementation audit

Date: 2026-12-24
Branch: `fix/model-storage-and-cleanup`

## Target

Produce a real five-second image-to-video clip, with the option to generate several consecutive shots and assemble them into a longer project. Keep the five-minute wall-clock generation deadline as a separate performance target. A five-second export is not evidence that the phone can complete inference within five minutes.

## Current verified source facts

This repository is an Android-targeted .NET MAUI application. It does not currently target a browser/WebAssembly runtime, so the Android app cannot simply be launched as a website.

The current generation path is not yet ready to claim a valid five-second result:

1. `InferenceOrchestrator` hard-codes `OutputFrames = 17`. `GenerationRequest.FrameCount` is not used. At 17 FPS, the current intended clip length is about one second, not five seconds.
2. `EncodeTextPromptAsync` converts UTF-8 bytes directly into Qwen token IDs. UTF-8 bytes are not Qwen tokenizer IDs, so prompt conditioning is invalid.
3. `convert_mobilei2v_unet.py` explicitly documents that `text_emb` is unused and is pruned from the exported ONNX graph. The C# inference call also does not feed a `text_emb` input. Therefore the prompt currently cannot reliably guide motion.
4. The UNet conversion dummy input uses 32x32 spatial latent dimensions, while the C# pipeline sends 64x64. The exported graph's actual dynamic-shape support must be inspected and runtime-tested before using 64x64.
5. The C# pipeline duplicates/tile-copies the VAE latent channels to 128 and repeats the same image latent across all 17 frames. This is not a verified implementation of the official model's image-conditioning and noise schedule.
6. The decoder and inference pipeline materialize full frame arrays in memory. Extending this directly to 85 frames (five seconds at 17 FPS) would multiply memory pressure and is unsuitable as the first approach on a 6 GB phone.
7. The Android MediaCodec encoder has not been exercised on the target device. Its YUV plane layout, cancellation cleanup, and output-file validity need device tests.
8. There is no confirmed Android APK build or physical-device test for the current branch.

## Required implementation sequence

### Gate A — make one native short clip trustworthy
- Pin the exact upstream MobileI2V model revision and reproduce its official preprocessing, latent conditioning, timestep/scheduler, and decoder contracts.
- Export ONNX with verified input/output names, types, and dimensions. Do not accept an export that silently prunes required conditioning inputs.
- Use the exact tokenizer assets and preprocessing that match the selected text encoder; do not substitute UTF-8 bytes for token IDs.
- Add automated checks that compare ONNX graph metadata with the C# tensor names, ranks, dimensions, and element types.
- Run a real one-clip inference test with supplied model files and validate the resulting MP4 by decoding it again.

### Gate B — five-second clip
- Generate five seconds as a sequence of short native model clips only if the model supports a valid continuation/conditioning method.
- Carry temporal continuity using the model's supported conditioning inputs; do not merely duplicate frames or loop a one-second clip and label it AI-generated five-second motion.
- Stream decoded frames into the encoder or temporary per-shot files instead of retaining all 85 full-resolution RGBA frames in memory.
- Make resolution/FPS presets adaptive to available device memory and runtime measurements. Never promise 720p quality on a device before it is measured.

### Gate C — consecutive shots and project assembly
- Persist each successfully completed shot immediately.
- Resume from the last completed shot after cancellation or app restart.
- Keep per-shot prompt, source image, output path, duration, and generation status.
- Assemble shots using a tested mux/encoding path; preserve audio only when an audio source is explicitly supplied.
- Keep the 300-second project limit independent from the five-second single-clip target.

### Gate D — browser testing
- A browser demo requires a separate web target or a hosted inference service. The current MAUI Android target is not a browser build.
- Do not expose a fake web page that only simulates generation. A web test must either run a real compatible browser inference backend or call a real remote inference endpoint with explicit user consent and clearly disclosed compute/privacy costs.

## Acceptance criteria before calling it ready

- Android Release APK builds successfully.
- ONNX graph contract tests pass for every model.
- Prompt tokens come from the matching tokenizer and the UNet actually consumes text conditioning if the selected model requires it.
- A generated five-second MP4 can be decoded and played; duration, dimensions, and FPS are verified from the file.
- Multiple consecutive shots survive app restart and can be assembled without out-of-memory failures.
- A real test is completed on the Condor NOVA 60i (Android 13, 6 GB RAM). Until then, compatibility and speed remain unverified.

## Current status

**Not ready for user testing yet.** The existing source has useful UI/storage scaffolding, but the model-conditioning and inference contracts are not sufficiently validated to produce a trustworthy quality result. No APK or successful device test is claimed by this audit.
