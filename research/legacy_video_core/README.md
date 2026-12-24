# Project-owned Legacy Video Core (from-scratch research)

This directory is the original research implementation for a future MobileI2V generation core. It does **not** import pretrained weights or copy another model implementation.

## Current source

- `tokenizer.py`: multilingual UTF-8 byte-level BPE tokenizer. Train merges from the project's own caption corpus; vocabulary is saved as JSON.
- `model.py`: compact video autoencoder, trainable prompt encoder, five-reference image encoder, factorized temporal denoiser, and complete `LegacyVideoCore`.

All network weights are randomly initialized. The code is architecture, not a trained generator. It cannot produce meaningful video until trained on a properly licensed video/caption dataset.

## Initial target

- 5 seconds, 12 FPS, 60 frames.
- 256×144 RGB training frames (first weak-device target).
- 4 latent channels; temporal compression ×4 and spatial compression ×8.
- Up to five reference images, each encoded into a small set of tokens with a distinct reference-position embedding.
- 128 prompt tokens; trainable text-to-video cross-attention.
- Factorized temporal attention per spatial location and lightweight spatial convolutions to avoid full attention over every video token.

720p is a later output/upscaling target. Do not claim native 720p generation or a 15-minute runtime until the model has been trained, exported, profiled, and measured on the Condor NOVA 60i.

## Training stages

1. Build a project-owned caption corpus and train the tokenizer.
2. Train the video autoencoder on clips sampled to 60 frames; validate reconstruction before proceeding.
3. Train prompt and reference encoders jointly with the temporal denoiser using video-caption pairs and up to five ordered reference frames.
4. Validate prompt sensitivity (same seed, changed prompt) and reference sensitivity (change one reference at a time).
5. Distill/quantize only after quality tests; export the exact graph contract to ONNX.
6. Benchmark peak RAM, thermal behavior, generation latency, and MP4 integrity on the target phone.

## Dataset record

One JSONL line per training sample:

```json
{"video":"clips/000001.mp4","caption":"A cyclist rides through a quiet street at sunset.","references":["refs/000001_a.jpg","refs/000001_b.jpg"],"fps":12,"duration_seconds":5}
```

Paths are relative to the dataset root. Keep source/license/consent metadata in a separate manifest. Do not scrape copyrighted/private videos without rights.

## Important constraints

- No pretrained third-party checkpoint is loaded.
- The C# app's existing released ONNX graph is still single-image and has no prompt-conditioning input. The research model is not yet wired into the APK.
- The initial 256×144 target is a feasibility stage, not the final visual-quality target.
- A 15-minute maximum is a benchmark goal, not a guaranteed completion time.
