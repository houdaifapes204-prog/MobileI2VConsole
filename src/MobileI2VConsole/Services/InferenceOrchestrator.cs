using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MobileI2VConsole.Models;
using SkiaSharp;
using System.Threading.Tasks;

namespace MobileI2VConsole.Services;

/// <summary>
/// Core pipeline coordinator for image-to-video generation.
/// Orchestrates LTX-VAE encode → MobileI2V FlowEuler denoising → Turbo-VAED decode.
/// </summary>
public class InferenceOrchestrator : IInferenceOrchestrator
{
    public GenerationCapabilities Capabilities { get; } = new()
    {
        SupportsImageInput = true,
        SupportsTextPrompt = false,
        Width = 1280,
        Height = 720,
        FrameCount = 17,
        FramesPerSecond = 17,
        ExecutionMode = "On-device"
    };

    private readonly IModelManager _modelManager;
    private readonly IFileService _fileService;

    // ── Model input dimensions ─────────────────────────────────────────────
    private const int VaeInputWidth = 1280;
    private const int VaeInputHeight = 720;
    private const int LatentH = 23;
    private const int LatentW = 40;
    private const int LatentFrames = 3;
    private const int UnetLatentChannels = 128;
    private const int OutputFrames = 17;
    // The published hybrid_371 checkpoint is sampled with the official 30-step FlowEuler schedule.
    private const int SamplingSteps = 30;
    private const float FlowShift = 3.0f;
    private const int VaeOutputW = 1280;
    private const int VaeOutputH = 736;

    // ── Pipeline progress boundaries ───────────────────────────────────────
    private const double ProgressLoadingModels = 0.00;
    private const double ProgressEncodingImage = 0.10;
    private const double ProgressDiffusionStart = 0.15;
    private const double ProgressDiffusionEnd   = 0.85;
    private const double ProgressDecodingStart  = 0.85;
    private const double ProgressDecodingEnd    = 0.95;
    private const double ProgressSavingStart    = 0.95;
    private const double ProgressComplete       = 1.00;

    public InferenceOrchestrator(IModelManager modelManager, IFileService fileService)
    {
        _modelManager = modelManager;
        _fileService = fileService;
    }

    /// <inheritdoc />
    public async Task<byte[][]> GenerateVideoAsync(
        GenerationRequest request,
        IProgress<GenerationProgress>? progress = null,
        CancellationToken ct = default)
    {
        if (request.Width != 1280 || request.Height != 720 ||
            request.FrameCount != OutputFrames || request.Fps != 17 || request.DiffusionSteps != SamplingSteps)
            throw new NotSupportedException(
                "The current checkpoint supports one native segment of 1280×720, 17 frames, 17 FPS, and 30 FlowEuler steps.");

        if (!string.IsNullOrWhiteSpace(request.Prompt))
            Console.Error.WriteLine("MobileI2V hybrid checkpoint does not currently use text prompts; generation is image-conditioned.");

        var result = new byte[OutputFrames][];

        try
        {
            // ═══════════════════════════════════════════════════════════════
            // Step 0 — Load all required models
            // ═══════════════════════════════════════════════════════════════
            ReportProgress(progress, "تحميل النماذج", ProgressLoadingModels, 0, 0);
            ct.ThrowIfCancellationRequested();

            // Load and unload one network at a time. Keeping the encoder,
            // denoiser and decoder resident together can exceed RAM on 6 GB phones.
            ReportProgress(progress, "تجهيز الصورة", ProgressEncodingImage, 0, 0);
            ct.ThrowIfCancellationRequested();

            await EnsureModelLoadedAsync("vae_encoder.onnx", ct);
            float[] firstFrameLatent;
            try
            {
                var inputTensor = LoadAndPreprocessImage(request.ImagePath);
                firstFrameLatent = await RunVaeEncoderAsync(inputTensor, ct);
            }
            finally
            {
                await _modelManager.UnloadModelAsync("vae_encoder.onnx");
            }

            ReportProgress(progress, "إنشاء الحركة", ProgressDiffusionStart, 0, 0);
            ct.ThrowIfCancellationRequested();

            await EnsureModelLoadedAsync("mobilei2v_unet.onnx", ct);
            float[] denoisedLatents;
            try
            {
                denoisedLatents = await RunUnetDenoisingAsync(firstFrameLatent, progress, ct);
            }
            finally
            {
                await _modelManager.UnloadModelAsync("mobilei2v_unet.onnx");
            }

            ReportProgress(progress, "تركيب إطارات الفيديو", ProgressDecodingStart, 0, OutputFrames);
            ct.ThrowIfCancellationRequested();

            await EnsureModelLoadedAsync("turbo_vaed.onnx", ct);
            try
            {
                result = await RunTurboVaedDecodeAsync(denoisedLatents, progress, ct);
            }
            finally
            {
                await _modelManager.UnloadModelAsync("turbo_vaed.onnx");
            }

            ReportProgress(progress, "حفظ الفيديو", ProgressSavingStart, OutputFrames, OutputFrames);
            ReportProgress(progress, "اكتمل التوليد", ProgressComplete, OutputFrames, OutputFrames);
            return result;
        }
        catch (OnnxRuntimeException ex)
        {
            Console.Error.WriteLine($"Model file corrupted during inference: {ex.Message}. Clear your app cache and re-download models.");
            throw;
        }
        catch (Exception ex)
        {
            // Log the exception (you can replace this with your preferred logging mechanism)
            Console.Error.WriteLine($"Error during video generation: {ex.Message}");
            throw;
        }
        finally
        {
            // Free model memory — unload in reverse dependency order
            foreach (var model in new[] { "turbo_vaed.onnx", "mobilei2v_unet.onnx", "vae_encoder.onnx" })
            {
                try { await _modelManager.UnloadModelAsync(model); }
                catch { /* best-effort cleanup */ }
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Image pre-processing
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Loads an image from disk, resizes to <paramref name="targetSize"/> while
    /// maintaining aspect ratio, centre-crops, and normalises pixels to [-1, 1].
    /// </summary>
    /// <returns>Float array in CHW layout: [1, 3, targetSize, targetSize].</returns>
    private static float[] LoadAndPreprocessImage(string imagePath)
    {
        using var input = File.OpenRead(imagePath);
        using var bitmap = SKBitmap.Decode(input);
        if (bitmap == null)
            throw new InvalidDataException("Failed to decode input image.");

        using var resized = new SKBitmap(
            new SKImageInfo(VaeInputWidth, VaeInputHeight, SKColorType.Rgba8888, SKAlphaType.Unpremul));
        using (var canvas = new SKCanvas(resized))
        {
            // Fill the target aspect ratio without distorting the source image:
            // scale to cover, then centre-crop the overflow.
            canvas.Clear(SKColors.Black);
            float scale = Math.Max(
                VaeInputWidth / (float)bitmap.Width,
                VaeInputHeight / (float)bitmap.Height);
            float drawWidth = bitmap.Width * scale;
            float drawHeight = bitmap.Height * scale;
            var destination = new SKRect(
                (VaeInputWidth - drawWidth) / 2f,
                (VaeInputHeight - drawHeight) / 2f,
                (VaeInputWidth + drawWidth) / 2f,
                (VaeInputHeight + drawHeight) / 2f);
            canvas.DrawBitmap(bitmap, destination, new SKSamplingOptions(SKFilterMode.Linear));
            canvas.Flush();
        }

        int plane = VaeInputWidth * VaeInputHeight;
        var result = new float[3 * plane];
        var pixels = new byte[resized.RowBytes * resized.Height];
        System.Runtime.InteropServices.Marshal.Copy(resized.GetPixels(), pixels, 0, pixels.Length);
        for (int y = 0; y < VaeInputHeight; y++)
        {
            int row = y * resized.RowBytes;
            for (int x = 0; x < VaeInputWidth; x++)
            {
                int pixel = y * VaeInputWidth + x;
                int offset = row + x * resized.BytesPerPixel;
                result[pixel] = pixels[offset] / 127.5f - 1f;
                result[plane + pixel] = pixels[offset + 1] / 127.5f - 1f;
                result[2 * plane + pixel] = pixels[offset + 2] / 127.5f - 1f;
            }
        }
        return result;
    }

    // ──────────────────────────────────────────────────────────────────────
    //  VAE Encoder — image pixels → latent
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Runs the LTX VAE encoder ONNX model: [1, 3, 720, 1280] → [1, 128, 23, 40].
    /// </summary>
    private async Task<float[]> RunVaeEncoderAsync(float[] preprocessedImage, CancellationToken ct)
    {
        return await Task.Run(() =>
        {
            if (!_modelManager.TryGetSession("vae_encoder.onnx", out var session))
                throw new InvalidOperationException("VAE encoder model not loaded.");
            var inputs = new[]
            {
                CreateNamedValueForFloatData(session, "pixel_values", preprocessedImage,
                    new[] { 1, 3, VaeInputHeight, VaeInputWidth })
            };
            using var results = session.Run(inputs, new[] { "latent" });
            var latent = ReadFloat16Output(results[0]);
            int expected = UnetLatentChannels * LatentH * LatentW;
            if (latent.Length != expected)
                throw new InvalidDataException($"VAE encoder returned {latent.Length} values; expected {expected}.");
            return latent;
        }, ct);
    }

    // Text prompting is not supported by the released hybrid MobileI2V
    // checkpoint: its transformer blocks do not consume caption embeddings.

    // ──────────────────────────────────────────────────────────────────────
    //  FlowEuler Denoising — image-conditioned latent → 17-frame latent
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Runs the published MobileI2V checkpoint with the reference FlowEuler schedule.
    /// The public hybrid_371 checkpoint uses 30 sampling steps and a shifted flow schedule.
    /// Produces the model's native three-latent-frame input for 17 decoded frames.
    /// </summary>
    private async Task<float[]> RunUnetDenoisingAsync(
        float[] firstFrameLatent,
        IProgress<GenerationProgress>? progress, CancellationToken ct)
    {
        return await Task.Run(() =>
        {
            if (!_modelManager.TryGetSession("mobilei2v_unet.onnx", out var session))
                throw new InvalidOperationException("MobileI2V transformer model not loaded.");

            int plane = LatentH * LatentW;
            int frameSize = UnetLatentChannels * plane;
            int latentSize = frameSize * LatentFrames;
            if (firstFrameLatent.Length != frameSize)
                throw new InvalidDataException($"VAE latent size mismatch: {firstFrameLatent.Length} != {frameSize}.");

            // Start with Gaussian noise and pin the encoded source image as frame 0.
            var current = new float[latentSize];
            for (int i = 0; i < current.Length; i += 2)
            {
                double u1 = Math.Max(Random.Shared.NextDouble(), 1e-12);
                double u2 = Random.Shared.NextDouble();
                double radius = Math.Sqrt(-2.0 * Math.Log(u1));
                current[i] = (float)(radius * Math.Cos(2.0 * Math.PI * u2));
                if (i + 1 < current.Length)
                    current[i + 1] = (float)(radius * Math.Sin(2.0 * Math.PI * u2));
            }
            for (int channel = 0; channel < UnetLatentChannels; channel++)
                Array.Copy(firstFrameLatent, channel * plane, current, channel * LatentFrames * plane, plane);

            // One mask value per latent token: only the first latent frame is fixed.
            var condMask = new float[LatentFrames * plane];
            Array.Fill(condMask, 1f, 0, plane);
            for (int step = 0; step < SamplingSteps; step++)
            {
                ct.ThrowIfCancellationRequested();

                // FlowMatchEulerDiscreteScheduler(shift: 3.0), matching the official MobileI2V sampler.
                float baseSigma = 1f - step / (float)SamplingSteps;
                float nextBaseSigma = 1f - (step + 1) / (float)SamplingSteps;
                float sigma = FlowShift * baseSigma / (1f + (FlowShift - 1f) * baseSigma);
                float nextSigma = FlowShift * nextBaseSigma / (1f + (FlowShift - 1f) * nextBaseSigma);
                float timestep = sigma * 1000f;

                ReportProgress(progress, $"FlowEuler ({step + 1}/{SamplingSteps})",
                    ProgressDiffusionStart + (step + 1) / (double)SamplingSteps * (ProgressDiffusionEnd - ProgressDiffusionStart),
                    step + 1, SamplingSteps);

                var inputs = new[]
                {
                    CreateNamedValueForFloatData(session, "latent", current,
                        new[] { 1, UnetLatentChannels, LatentFrames, LatentH, LatentW }),
                    CreateNamedValueForFloatData(session, "timestep", new[] { timestep }, new[] { 1 }),
                    CreateNamedValueForFloatData(session, "cond_mask", condMask,
                        new[] { 1, LatentFrames * plane }),
                    CreateNamedValueForFloatData(session, "flow_score", new[] { 2f }, new[] { 1 })
                };

                using var outputs = session.Run(inputs, new[] { "denoised_latent" });
                var prediction = ReadFloat16Output(outputs[0]);
                if (prediction.Length != latentSize)
                    throw new InvalidDataException($"Transformer returned {prediction.Length} values; expected {latentSize}.");

                float delta = nextSigma - sigma;
                for (int i = 0; i < latentSize; i++)
                    current[i] += prediction[i] * delta;

                // Preserve the source frame after every Euler update.
                for (int channel = 0; channel < UnetLatentChannels; channel++)
                    Array.Copy(firstFrameLatent, channel * plane, current,
                        channel * LatentFrames * plane, plane);
            }
            return current;
        }, ct);
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Turbo-VAED Decoder — latent → 17 RGB frames (720p each)
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Decodes all 17 frame latents through the Turbo-VAED decoder in a single call.
    /// Input: [1, 128, 3, 23, 40] → Output: [1, 3, 17, 736, 1280].
    /// </summary>
    /// <returns>Array of 17 float arrays, each [3, 720, 1280] in CHW layout.</returns>
    private async Task<byte[][]> RunTurboVaedDecodeAsync(
        float[] latentFrames,
        IProgress<GenerationProgress>? progress, CancellationToken ct)
    {
        return await Task.Run(() =>
        {
            if (!_modelManager.TryGetSession("turbo_vaed.onnx", out var session))
                throw new InvalidOperationException("Turbo-VAED decoder model not loaded.");
            ct.ThrowIfCancellationRequested();

            var inputs = new[]
            {
                CreateNamedValueForFloatData(session, "latent", latentFrames,
                    new[] { 1, UnetLatentChannels, LatentFrames, LatentH, LatentW })
            };
            using var results = session.Run(inputs, new[] { "frames" });
            var frames = ConvertDecoderOutputToRgba(results[0]);
            for (int frame = 0; frame < OutputFrames; frame++)
            {
                ct.ThrowIfCancellationRequested();
                ReportProgress(progress, "تركيب إطارات الفيديو",
                    ProgressDecodingStart + (frame + 1) / (double)OutputFrames *
                    (ProgressDecodingEnd - ProgressDecodingStart), frame + 1, OutputFrames);
            }
            return frames;
        }, ct);
    }

    private async Task EnsureModelLoadedAsync(string modelName, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (_modelManager.IsModelLoaded(modelName))
            return;
        if (!await _modelManager.LoadModelAsync(modelName, ct))
            throw new InvalidOperationException($"Failed to load model: {modelName}");
    }

    /// <summary>
    /// Converts the decoder tensor directly to RGBA. This avoids creating an
    /// additional 192 MB float32 copy plus 17 intermediate float-frame arrays
    /// when the model already returns FP16.
    /// </summary>
    private static byte[][] ConvertDecoderOutputToRgba(NamedOnnxValue value)
    {
        try
        {
            var tensor = value.AsTensor<Half>();
            return ConvertDecoderTensorToRgba(tensor);
        }
        catch
        {
            var tensor = value.AsTensor<float>();
            return ConvertDecoderTensorToRgba(tensor);
        }
    }

    private static byte[][] ConvertDecoderTensorToRgba<T>(Tensor<T> tensor) where T : struct
    {
        int plane = VaeOutputW * VaeOutputH;
        int expected = 3 * OutputFrames * plane;
        if (tensor.Length != expected)
            throw new InvalidDataException($"Decoder returned {tensor.Length} values; expected {expected}.");

        var frames = new byte[OutputFrames][];
        int outputPixels = VaeInputWidth * VaeInputHeight;
        for (int frame = 0; frame < OutputFrames; frame++)
        {
            var rgba = new byte[outputPixels * 4];
            int frameOffset = frame * plane;
            int outIndex = 0;
            for (int y = 0; y < VaeInputHeight; y++)
            {
                int rowOffset = frameOffset + y * VaeOutputW;
                for (int x = 0; x < VaeInputWidth; x++)
                {
                    int pixel = rowOffset + x;
                    rgba[outIndex++] = ToByte(tensor.GetValue(pixel));
                    rgba[outIndex++] = ToByte(tensor.GetValue(OutputFrames * plane + pixel));
                    rgba[outIndex++] = ToByte(tensor.GetValue(2 * OutputFrames * plane + pixel));
                    rgba[outIndex++] = 255;
                }
            }
            frames[frame] = rgba;
        }
        return frames;
    }

    private static byte ToByte<T>(T value) where T : struct
    {
        float sample = value switch
        {
            Half half => (float)half,
            float single => single,
            _ => Convert.ToSingle(value)
        };
        return (byte)Math.Clamp((sample + 1f) * 127.5f, 0f, 255f);
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Colour-space conversion — float32 RGB → byte RGBA
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Converts a float32 RGB frame (CHW layout, values in [-1, 1]) to a
    /// byte RGBA array suitable for video encoding.
    /// </summary>
    private static byte[] ConvertFloatsToRgba(float[] rgbFrame, int width, int height)
    {
        int sourcePlane = VaeOutputW * VaeOutputH;
        if (rgbFrame.Length != 3 * sourcePlane || width != 1280 || height != 720)
            throw new InvalidDataException("Unexpected decoded frame dimensions.");
        int pixelCount = width * height;
        var result = new byte[pixelCount * 4];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int pixel = y * width + x;
                int source = y * VaeOutputW + x;
                result[pixel * 4] = (byte)Math.Clamp((rgbFrame[source] + 1f) * 127.5f, 0, 255);
                result[pixel * 4 + 1] = (byte)Math.Clamp((rgbFrame[sourcePlane + source] + 1f) * 127.5f, 0, 255);
                result[pixel * 4 + 2] = (byte)Math.Clamp((rgbFrame[2 * sourcePlane + source] + 1f) * 127.5f, 0, 255);
                result[pixel * 4 + 3] = 255;
            }
        }
        return result;
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Helpers
    // ──────────────────────────────────────────────────────────────────────

    // C#
    /// <summary>
    /// Creates a NamedOnnxValue for float data, choosing between float32 and float16
    /// depending on the session input metadata. If Half creation fails, falls back
    /// to float32 to preserve robustness on platforms with broken Half support.
    /// </summary>
    private static NamedOnnxValue CreateNamedValueForFloatData(InferenceSession session, string name, float[] data, int[] shape)
    {
        if (data is null)
            throw new ArgumentNullException(nameof(data), $"CreateNamedValueForFloatData: '{name}' received null data.");
        long expected = 1;
        foreach (var dim in shape) expected *= dim;
        if (expected != data.Length)
            throw new ArgumentException($"CreateNamedValueForFloatData: '{name}' length mismatch: expected {expected}, got {data.Length}.");

        try
        {
            // NodeMetadata.ElementType is a TensorElementType enum. Check for
            // Float16 to decide whether to create a Half (float16) tensor.
            if (session.InputMetadata != null)
            {
                if (session.InputMetadata.TryGetValue(name, out var meta))
                {
                    Console.Error.WriteLine($"CreateNamedValueForFloatData: session has metadata for '{name}': ElementType={meta.ElementType}, dims=[{string.Join(',', meta.Dimensions)}]");
                    if (meta.ElementDataType == TensorElementType.Float16)
                    {
                        // Try to create a float16 tensor. This can throw on some runtimes; we
                        // catch and fall back to float32 below.
                        try
                        {
                            var halfData = new Half[data.Length];
                            for (int i = 0; i < data.Length; i++)
                                halfData[i] = (Half)data[i];
                            Console.Error.WriteLine($"CreateNamedValueForFloatData: '{name}' created Half tensor ({data.Length} elements).");
                            return NamedOnnxValue.CreateFromTensor(name, new DenseTensor<Half>(halfData, shape));
                        }
                        catch (Exception e)
                        {
                            Console.Error.WriteLine($"CreateNamedValueForFloatData: failed to create Half tensor for '{name}': {e.Message}. Falling back to Float32.");
                            // fall through to float32 creation
                        }
                    }
                }
                else
                {
                    // Log available input names/types to help diagnose name mismatches
                    try
                    {
                        Console.Error.WriteLine($"CreateNamedValueForFloatData: session metadata does NOT contain '{name}'. Available inputs:");
                        foreach (var kv in session.InputMetadata)
                            Console.Error.WriteLine($"  {kv.Key}: {kv.Value.ElementType} dims=[{string.Join(',', kv.Value.Dimensions)}]");
                    }
                    catch { }
                }
            }
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"CreateNamedValueForFloatData: exception while inspecting session metadata: {e.Message}");
            // fall through to create float32 tensor
        }

        // Default to float32 tensor
        Console.Error.WriteLine($"CreateNamedValueForFloatData: '{name}' created Float32 tensor ({data.Length} elements).");
        return NamedOnnxValue.CreateFromTensor(name, new DenseTensor<float>(data, shape));
    }

    private static NamedOnnxValue CreateInt64NamedValue(string name, long[] data, int[] shape)
    {
        return NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(data, shape));
    }

    private static NamedOnnxValue CreateInt32NamedValue(string name, int[] data, int[] shape)
    {
        return NamedOnnxValue.CreateFromTensor(name, new DenseTensor<int>(data, shape));
    }
    private static float[] ReadFloat16Output(NamedOnnxValue value)
    {
        // OnnxRuntime 1.27+: NamedOnnxValue no longer exposes .Tensor or .ElementType directly.
        // Use AsTensor<T>() with try-catch to determine the element type at runtime.
        try
        {
            var halfTensor = value.AsTensor<Half>();
            var result = new float[halfTensor.Length];
            for (int i = 0; i < halfTensor.Length; i++)
                result[i] = (float)halfTensor.GetValue(i);
            return result;
        }
        catch
        {
            // All other formats (Float32, Float64, etc.) - read as float
            var floatTensor = value.AsTensor<float>();
            var floatResult = new float[floatTensor.Length];
            for (int i = 0; i < floatTensor.Length; i++)
                floatResult[i] = floatTensor.GetValue(i);
            return floatResult;
        }
    }
    /// <summary>
    /// Reports pipeline progress through <see cref="IProgress{T}"/>.
    /// </summary>
    private static void ReportProgress(
        IProgress<GenerationProgress>? progress,
        string stepName,
        double overallProgress,
        int currentFrame,
        int totalFrames)
    {
        progress?.Report(new GenerationProgress
        {
            StepName = stepName,
            Progress = totalFrames > 0 ? (double)currentFrame / totalFrames : 0.0,
            OverallProgress = Math.Clamp(overallProgress, 0.0, 1.0),
            CurrentFrame = currentFrame,
            TotalFrames = totalFrames
        });
    }
}
