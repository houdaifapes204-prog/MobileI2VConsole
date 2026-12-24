# Prompt-conditioned Image-to-Video: implementation requirements

## Product decision

The app's target generation input is **one source image + a natural-language motion/scene prompt**. Prompt conditioning must change the generated result, not merely be accepted by the UI.

## Audit of the current MobileI2V export

The current `mobiledit.py` forward pass computes `y_embedder(y)`, but the active `SanaBlock_cross` and `SanaBlock_vanila` implementations do not consume the `y` argument. The ONNX wrapper also supplies a zero-filled caption tensor. Therefore the exported model is image-conditioned, not prompt-conditioned. Enabling the Entry field or passing a text tensor would be misleading and is not an acceptable implementation.

## Required model contract

A replacement checkpoint/backend is acceptable only when all of the following are true:

1. It is trained for image-to-video with text/motion conditioning.
2. Its actual denoising blocks consume the text conditioning (for example, trained cross-attention), and the matching text encoder/tokenizer are included.
3. The ONNX/LiteRT export exposes the real text-conditioning inputs and passes a runtime smoke test.
4. An A/B test with the same image and seed but meaningfully different prompts produces measurably different motion/content; a no-op prompt path fails acceptance.
5. The source image remains a strong first-frame/reference condition.
6. The native output duration, FPS, resolution, and frame count are reported honestly. No frame duplication to fake a longer clip.
7. Memory, storage, thermal behaviour, and generation time are measured on the target Android device before claiming support.

## Device constraints and candidate rejection

Target device: Condor NOVA 60i, Android 13, 6 GB RAM, 128 GB storage.

The explored MiniMax H3/FastH3 LiteRT package is not a suitable default on-device replacement for this device: the published denoiser package is 11.83 GB and its companion VAE package is 3.01 GB. The published 5-second, 256x256 image-to-video measurement is about 460 seconds on a Samsung Galaxy S26. These figures are already beyond the intended lightweight-phone target; do not bundle this candidate as if it were suitable.

## Implementation policy

- Keep the current image-only MobileI2V path clearly labelled as image-only until a verified prompt-conditioned backend is integrated.
- Do not show a prompt field as functional while the active backend ignores it.
- Prefer a genuinely smaller prompt-conditioned checkpoint with a matching encoder and a reproducible export path.
- If no model passes the device budget, separate the backend interface from the UI so a future compatible backend can be added without rewriting the app; do not claim local prompt generation is available.
- Run model-shape validation, ONNX/LiteRT runtime smoke tests, APK build, and real-device testing before release.
