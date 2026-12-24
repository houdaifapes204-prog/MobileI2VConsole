# Repair status and feature roadmap

This document separates implemented source fixes from planned features. A successful GitHub commit is not proof that the Android app builds or that on-device inference works.

## Implemented in `fix/model-storage-and-cleanup`

- Model status starts as not downloaded. The previous value marked every model as present before checking the filesystem.
- Model loading now resolves files from the same models directory used by the download service. The previous code downloaded into the models directory but attempted to load from the app cache/package assets.
- Inference cleanup now unloads the exact model identifiers registered by the model manager (including the `.onnx` suffix), so the intended reverse-order unload can actually find the sessions.

## Known blockers to resolve before calling this usable

- The current UNet converter documents that `text_emb` is unused and pruned from the exported ONNX graph. Therefore text prompts are not yet proven to condition generated motion. Do not advertise prompt-controlled generation until the exported graph and inference path are corrected and verified.
- The C# prompt path currently turns UTF-8 bytes into token IDs. Qwen requires its matching tokenizer; raw UTF-8 bytes are not a valid substitute. A tokenizer implementation and matching tokenizer assets are required.
- The runtime tensor dimensions, model output names, and decoder frame layout need to be checked against the actual exported ONNX model metadata.
- Android MediaCodec output, memory use, cancellation, and model download integrity still need device testing.
- No APK build or physical-device test has been performed as part of this repair branch.

## Planned advanced features (not implemented yet)

1. **Motion regions** — let users mark areas that should move while keeping the rest of the image stable.
2. **Camera path presets** — controlled pan, tilt, dolly, orbit, and gentle zoom presets.
3. **Keyframe motion** — define start/end camera framing and interpolate the movement.
4. **Seed and variation controls** — reproduce a generation or explore controlled variations.
5. **Low-memory mode** — load one model at a time where the pipeline permits, use bounded frame buffers, and release native tensors promptly.
6. **Generation queue** — queue jobs, pause/cancel safely, and recover job state after app restart.
7. **Preview quality levels** — generate a smaller preview before committing to a heavier final render.
8. **Video extension and loop mode** — continue a clip or create a loop only after temporal consistency is implemented and tested.
9. **Export profiles** — selectable resolution, frame rate, and bitrate, with device capability checks.
10. **Model diagnostics** — show model file presence, size, checksum status, ONNX input/output metadata, and actionable error messages.

## Acceptance gates

- Build the Android target in CI using the repository's declared .NET MAUI workload.
- Add tests for model state, model path consistency, and exact unload identifiers.
- Validate each ONNX model's real input/output names and shapes.
- Validate tokenizer parity against the source Qwen tokenizer.
- Run an end-to-end generation on a physical Android device and record peak memory, elapsed time, output dimensions, and playback result.
