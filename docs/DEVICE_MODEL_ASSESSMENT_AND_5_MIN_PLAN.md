# Device Model Assessment and Five-Minute Project Plan

Updated: 2026-12-24

## Target device

Primary validation device: Condor NOVA 60i, Android 13, 6 GB RAM, 128 GB storage.
The chipset/NNAPI delegate support and actual free RAM have not yet been measured. No performance claim should be made until a real APK is profiled on this device.

## Model review

### MobileI2V (current project model)
- Project: https://github.com/hustvl/MobileI2V
- Model card: https://huggingface.co/hustvl/MobileI2V
- The authors describe a 270M-parameter image-to-video model, with a distilled two-step sampling path and mobile-oriented attention.
- Their published demo configuration is a fixed short sequence (17 frames), not a multi-minute generation.
- The pipeline uses a video VAE, Qwen2 text encoder and MobileI2V denoiser; Turbo-VAED is used to accelerate decoding.
- The upstream paper's reported mobile performance is not a benchmark of this app on the Condor NOVA 60i.

### MobileWan (research comparison, not selected for this phone)
- Project: https://qualcomm-ai-research.github.io/mobilewan/
- Model card: https://huggingface.co/Qualcomm-AI-Research/mobilewan
- Qualcomm describes a 5B-parameter Wan-derived model using recurrence distillation, chunk-wise generation, structured compression and three denoising steps.
- Its published 5-second 480x832 mobile result targets a Snapdragon 8 Gen 6 device. That is not evidence it will run on the Condor NOVA 60i, so it is not a safe drop-in replacement.

### Design decision
Keep MobileI2V as the first candidate because it is specifically designed for mobile and is much smaller than MobileWan. Do not replace the model merely because a newer model has better headline quality. First repair correctness (tokenization, ONNX conditioning inputs, tensor shapes), then measure RAM, latency, temperature and output quality on the actual phone.

## Important correctness blockers

1. The app's current prompt path turns UTF-8 bytes directly into Qwen input IDs. This is not Qwen tokenization; prompt conditioning is therefore not trustworthy.
2. The ONNX export notes indicate that the text embedding input may be pruned from the denoiser graph. Verify graph input names and confirm that changing the prompt changes the denoiser output.
3. Compare every ONNX input/output tensor name, rank and dimension against the C# tensors before claiming inference works.
4. Verify the decoder output frame dimensions and RGBA byte count before encoding.
5. The current encoder receives all decoded frames in memory. For multi-minute output, this must become bounded-memory streaming/chunked encoding.
6. Test NNAPI provider compatibility and CPU fallback on the actual device; successful provider registration is not proof that all model operators run on NNAPI.

## Two separate five-minute requirements

These are independent limits and must never be conflated:

1. **Generation wall-clock target:** a single generation request should finish within 300 seconds (5 minutes), measured from model preparation through MP4 encoding. The app now applies a five-minute cancellation deadline and shows elapsed time. This is a guardrail, not proof that the target phone will always finish before the deadline; native ONNX calls may only observe cancellation at operation boundaries. Benchmarking on the actual Condor phone is required.
2. **Final video duration:** retain a separate editable-project limit of up to 300 seconds (5 minutes). The project may combine short generated clips with imported video/images. This is not one five-minute diffusion inference.

The product target is an editable project with a maximum timeline duration of 300 seconds.

- Current model output: 17 frames at 17 FPS, approximately one second per inference.
- A five-minute timeline made only from one-second generated shots would need about 300 shots. This is too much repeated inference to promise on the target phone.
- The editor should therefore support a mix of generated short shots, user-provided video/images, trims, ordering, transitions and optional still-image motion.
- Generation must be resumable per shot. A failed shot must not erase completed shots.
- Export must read and encode one segment at a time; never hold the entire five-minute video in RAM.
- The app must show estimated storage before export and stop safely if free space is insufficient.
- The five-minute cap is a project/editor limit, not a claim that the current model can generate five minutes.

## Internet-assisted mode: realistic limits

- The current app uses the internet to download model files; inference then runs locally from those files.
- A faster cloud mode would require a real remote GPU inference service. Merely streaming model weights over the user's mobile data does not move the compute off the phone or make inference faster.
- Do not promise a free, unlimited cloud GPU. Any remote mode must disclose data usage, provider limits, privacy handling and whether the endpoint is genuinely available. Never upload a user's photo without an explicit action and clear notice.
- Recommended architecture: local mode remains private/offline after model download; an optional remote-provider adapter can be added only after a concrete, tested endpoint is selected.

## Next implementation gates

1. Make the existing short-clip pipeline truthful and reproducible: real model-file status, correct tokenizer, verified ONNX graph, validated output.
2. Add a project manifest and shot list with a hard 300-second total duration limit.
3. Add segment-at-a-time MP4 assembly with cancellation, resume and cleanup.
4. Add a minimal phone-first UI: choose image, optional motion prompt, generate short shot, add to project, export.
5. Build a signed/debug APK and measure it on the Condor NOVA 60i before changing resolution or model precision.

## Work completed in the current branch

- Home screen simplified with Arabic right-to-left labels and clear image/prompt/model/generate flow.
- Generation screen localized; elapsed time is displayed and each request has a five-minute cancellation deadline. This enforces a maximum wait, but does not prove the model will finish successfully before it.
- Added `VideoProject` and `VideoShot` data models with a strict 300-second cap and unit tests.
- Image preview visibility now follows actual image selection state.
- The app no longer marks models ready through a hardcoded success value.
- Startup checks existing model files without silently starting large downloads; downloading requires the user's tap.
- Model status is reconciled from files on disk after app restart.

## Validation status

Source edits only. No Android APK build, ONNX end-to-end test, or Condor device test has been run. The five-minute editor and incremental exporter are still planned, not implemented.
