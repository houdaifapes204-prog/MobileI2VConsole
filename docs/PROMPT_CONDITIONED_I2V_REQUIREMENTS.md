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


## Candidate review and selected direction (2026-12-24)

| Candidate | Image + prompt | Resolution evidence | Device fit |
|---|---|---|---|
| MobileI2V 270M | The fork's active checkpoint/export does not consume text embeddings | Official project demonstrates 1280x720x17 | Best local 720p foundation; prompt requirement remains unmet |
| MiniMax H3 / FastH3 LiteRT | Yes | Published phone benchmark is 256x256; about 460 seconds for a 5-second clip on Galaxy S26 | Reject for Condor NOVA 60i; denoiser + VAE package is about 14.84 GB |
| Neo_Dragon LiteRT | Search result documents text-to-video, not verified image-conditioned video | 320x512, 9 frames | Reject as an image-to-video replacement |
| Kandinsky 5 Lite | Video family supports text/video tasks, but Lite checkpoint is 2B parameters and reported pipeline memory is desktop-class | Not a practical 6 GB Android target | Reject for local Condor execution |

### Engineering decision

1. Keep MobileI2V as the local 720p image-to-video engine. Do not add a fake prompt-conditioning path.
2. Do not bundle H3, Kandinsky, or another multi-gigabyte model into the Android app.
3. Separate the generation UI from model-specific inference behind a backend capability contract. A backend must declare whether it truly supports image + prompt, its native output resolution, frame count, and execution location.
4. The phone-local backend may advertise image-only 720p. A prompt-capable backend may be enabled only after its real model endpoint/checkpoint is available and validated; if remote, it must disclose network use and any service cost before generation.
5. A prompt-capable local backend is not accepted until it passes same-image/same-seed prompt A/B testing and an actual Condor NOVA 60i memory/thermal/time test.

### Important limit

No candidate found in this review simultaneously demonstrates all three required properties: genuine image+prompt conditioning, native 720p output, and practical execution on a Helio G36 / 6 GB Android phone. The app must not claim that combination is already solved.