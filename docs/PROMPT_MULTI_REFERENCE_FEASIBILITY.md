# Prompt, multi-reference, and lightweight-effects feasibility

Date: 2026-12-24

## Findings from source inspection

### 1. The current MobileI2V checkpoint does not actually consume prompt embeddings

The official upstream repository does load Qwen2-0.5B and declares `caption_channels: 896`, `model_max_length: 300`, and optional CHI prompt refinement in `MobileI2V_300M_img512.yaml`.

However, the official upstream `diffusion/model/nets/mobiledit.py` implementation passes `y` into the transformer blocks but the `SanaBlock_cross.forward` implementation does not use it. The `cross_attn` module is commented out; the forward path only applies self-attention and the MLP. `SanaBlock_vanila` also comments out cross-attention. The forked converter has the same structure, and its ONNX wrapper feeds an all-zero caption tensor.

Consequences:
- Adding Qwen2/tokenizer files or exporting a text encoder alone cannot make this checkpoint obey prompts.
- Changing only the ONNX graph signature or passing caption embeddings will still not create prompt influence if the trained transformer has no active text-conditioning path.
- Do not enable a prompt-supported UI or advertise prompt-guided generation until a checkpoint with a trained, active text-conditioning path is integrated and tested.

### 2. Multiple reference images

The current app and checkpoint encode exactly one source image as the first latent frame. There is no multi-reference encoder or reference-image input contract.

Research candidates:
- Gestura MiniMax H3 LiteRT describes reference-conditioned generation with up to two reference inputs, at 256/384 resolution. Its published app measurements are on a Samsung Galaxy S26: about 10 minutes for two references and a five-second clip. This is not evidence it will run within memory/time on a Helio G36 / 6 GB device.
- SkyReels V3 reference-to-video supports 1–4 reference images and five-second output, but its published reference-to-video checkpoint is 14B parameters. It is not a realistic fit for this phone.
- No verified candidate found in this audit supports 4–5 references, prompt conditioning, five seconds, and this device class simultaneously.

Decision: keep 4–5 image selection as a product requirement, but do not implement a fake path by averaging images, selecting only the first image, or treating images as unrelated clips. A model must explicitly accept multiple references and preserve their semantic roles.

### 3. Lightweight effects

A small CPU post-processing stage can apply clearly identified visual treatments (for example, color grading, vignette, subtle glow, or restrained camera framing) after frames are generated. These are deterministic finishing effects, not AI-generated scene content and not a substitute for prompt conditioning.

Do not claim that such effects make the base model understand a prompt. Only apply effects selected by a validated prompt-intent stage, and keep them optional with bounded CPU/memory use.

### 4. Fifteen-minute limit

The app already has a 15-minute cancellation timeout in `GenerationViewModel`. This is a hard stop, not proof that generation will finish within 15 minutes. Measure end-to-end time, peak memory, and thermal throttling on the target phone before promising the limit.

## Implementation gates

1. Finish the ONNX graph audit for existing release assets; retain current model files and hashes.
2. Select a checkpoint whose trained architecture has real text conditioning and multi-reference support (or explicitly document a reduced reference count if no 4–5 image model fits).
3. Verify model license, model files, tensor signatures, precision, memory budget, Android operator support, and actual temporal training length.
4. Export the exact tokenizer/text encoder and transformer inputs together; prove prompt changes alter the denoiser output under a controlled fixed seed.
5. Prove multi-reference sensitivity by changing one reference at a time and checking the generated output changes in the expected role.
6. Add lightweight finishing effects as a separate post-processing layer, with effects off by default and cancellation checks between frames.
7. Benchmark a genuine five-second clip on the Condor NOVA 60i. Keep the 15-minute timeout, but do not promise completion until measured.

## Sources

- Official MobileI2V source: https://github.com/hustvl/MobileI2V
- Official MobileI2V config: https://github.com/hustvl/MobileI2V/blob/main/configs/mobilei2v_config/MobileI2V_300M_img512.yaml
- Official MobileI2V model implementation: https://github.com/hustvl/MobileI2V/blob/main/diffusion/model/nets/mobiledit.py
- Gestura MiniMax H3 LiteRT model card: https://huggingface.co/ZawShiShawn/Gestura-MiniMax-H3-VAE-LiteRT
- SkyReels V3 reference-to-video model card: https://huggingface.co/Skywork/SkyReels-V3-R2V-14B
