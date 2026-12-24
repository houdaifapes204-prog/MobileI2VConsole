# 30-minute maximum video project specification

**Product target:** Android-first, on-device image-to-video editor/generator. A finished project may be up to 30 minutes (1,800 seconds). This is a project/export ceiling, not a promise that the current AI model can generate 30 minutes in one inference pass.

## Product behavior

- Enforce a hard project duration ceiling of 1,800 seconds in the project model and export validation.
- Build long videos from short generated shots. Each shot is generated, previewed, and saved independently; never keep the entire video or all decoded frames in RAM.
- Store a resumable project manifest on disk. Record shot order, source image, prompt, seed when supported, model/version, generation settings, output path, duration, and completion state.
- If generation or the app is interrupted, preserve completed shots and resume from the first incomplete shot.
- Provide a timeline with reorder, trim, split, duplicate, and delete operations. Keep edits non-destructive by referencing source clips.
- Assemble the final timeline incrementally using Android media APIs. Prefer stream/file based muxing and bounded buffers; do not decode every source clip into memory.
- Validate free storage before generation and export. Estimate required space from measured output bitrate and duration, then show a safety margin.
- Offer draft and final export profiles only when supported by device capabilities. Check encoder availability and supported dimensions/frame rates at runtime.
- Preserve original generated shots. Re-exporting a timeline must not require regenerating them.

## AI shot generation

The current upstream model is an image-to-video model with a short fixed frame output. Long-form output therefore requires a shot-based workflow, not simply changing a duration constant.

For coherent continuation, the future pipeline should:
1. Use the last usable frame of a completed shot as an optional visual reference for the next shot.
2. Keep prompt, seed, camera/motion intent, and scene notes in the shot manifest.
3. Use explicit transition/overlap handling during editing; do not assume independently generated shots will be temporally consistent.
4. Let the user review and regenerate an individual shot without discarding the rest of the timeline.

Prompt conditioning is currently not trustworthy in this repository: the C# code feeds raw UTF-8 bytes as token IDs instead of using the matching Qwen tokenizer, and the converter currently prunes the text embedding input. Fix and validate those issues before exposing prompt-controlled motion as a finished feature.

## Low-memory requirements

- One inference stage/model resident at a time where technically possible; dispose sessions and native tensors deterministically.
- Decode and encode bounded batches of frames.
- Use app-private file storage for models and generated media; never use the temporary cache as the only copy of user work.
- Add cancellation checkpoints and cleanup of partial temporary files.
- Detect low storage and low memory conditions and fail gracefully without corrupting completed shots.
- Do not promise reliable on-device generation until peak memory and thermal behavior are measured on representative phones.

## Delivery stages and acceptance gates

### Stage A — trustworthy short-clip engine
- Correct model file state, storage path, tokenizer, ONNX graph conditioning, tensor names/shapes, and model lifecycle.
- Build Android APK in CI.
- Complete at least one real-device image-to-video generation and verify playable output.

### Stage B — project and shot management
- Persistent project manifest, shot list, resume/retry, preview, and non-destructive timeline edits.
- Automated tests for manifest recovery, interrupted jobs, trim boundaries, and project duration validation.

### Stage C — long-form assembly
- Incremental clip assembly, transitions, audio-track import/mix where supported, and export profiles.
- Tests proving a 30-minute timeline can be assembled without holding the full video in RAM.
- Measure storage, memory, export time, and playback compatibility on real Android devices.

### Stage D — advanced creative controls
- Motion-region masks and protected/static regions.
- Camera path presets and keyframes.
- Reproducible seeds and controlled variations.
- Shot continuation, loop tools, and project-level prompt/style continuity.
- Optional audio generation only if a suitable local model can be integrated within realistic storage and memory budgets.

## Honest capability labels

Until the relevant acceptance gates pass, show features as planned or experimental. Do not label the app as supporting 30-minute AI generation, text-to-video, native 720p generation, or reliable offline generation unless those exact capabilities have been implemented and tested. A 30-minute edited timeline assembled from short clips is a different capability from one 30-minute AI inference.
