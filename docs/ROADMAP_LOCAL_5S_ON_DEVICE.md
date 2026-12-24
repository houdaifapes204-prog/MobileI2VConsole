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
