using Android.Media;
using System.Linq;
using Android.OS;
using Java.Nio;
using MobileI2VConsole.Services;
using SkiaSharp;
using System.Runtime.InteropServices;

namespace MobileI2VConsole.Platforms.Android;

/// <summary>
/// Android-specific video encoder that wraps MediaCodec to encode raw RGBA frames
/// into an H.264 .mp4 video file.
/// </summary>
public class AndroidVideoEncoder : IVideoEncoder
{
    // Android COLOR_FormatYUV420SemiPlanar (NV12: Y plane followed by interleaved U,V).
    // Do not pass arbitrary NV12 bytes to COLOR_FormatYUV420Flexible: its ByteBuffer
    // layout is codec/device-specific.
    private const int ColorFormatYuv420SemiPlanar = 21;

    public async Task<string> EncodeFramesAsync(
        byte[][] frames,
        string outputPath,
        int width,
        int height,
        int fps,
        IProgress<double>? progress = null,
        CancellationToken ct = default)
    {
        if (frames == null || frames.Length == 0)
            throw new ArgumentException("At least one frame is required");
        if (width <= 0 || height <= 0 || (width & 1) != 0 || (height & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(width), "YUV420 encoding requires positive even dimensions.");
        if (fps <= 0)
            throw new ArgumentOutOfRangeException(nameof(fps), "FPS must be positive.");
        int expectedRgbaBytes = checked(width * height * 4);
        if (frames.Any(frame => frame == null || frame.Length != expectedRgbaBytes))
            throw new ArgumentException($"Every frame must contain exactly {expectedRgbaBytes} RGBA bytes.", nameof(frames));

        // Ensure output directory exists
        var outputDir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(outputDir))
            Directory.CreateDirectory(outputDir);

        // Remove existing file if present
        if (File.Exists(outputPath))
            File.Delete(outputPath);

        var mimeType = MediaFormat.MimetypeVideoAvc;
        const int bitRate = 4_000_000; // 4 Mbps
        const int iFrameInterval = 1; // 1 second

        // Configure MediaFormat
        var format = MediaFormat.CreateVideoFormat(mimeType, width, height);
        format.SetInteger(MediaFormat.KeyColorFormat, ColorFormatYuv420SemiPlanar);
        format.SetInteger(MediaFormat.KeyBitRate, bitRate);
        format.SetInteger(MediaFormat.KeyFrameRate, fps);
        format.SetInteger(MediaFormat.KeyIFrameInterval, iFrameInterval);

        using var mediaCodec = MediaCodec.CreateEncoderByType(mimeType);
        if (mediaCodec == null)
            throw new InvalidOperationException("Failed to create MediaCodec encoder for H.264");

        mediaCodec.Configure(format, null, null, MediaCodecConfigFlags.Encode);
        mediaCodec.Start();

        var outputFile = new Java.IO.File(outputPath);
        using var pfd = ParcelFileDescriptor.Open(
            outputFile, ParcelFileMode.Create | ParcelFileMode.Truncate | ParcelFileMode.ReadWrite);
        using var mediaMuxer = new MediaMuxer(pfd.FileDescriptor, 0); // 0 = OutputFormat.Mpeg4

        var trackIndex = -1;
        var muxerStarted = false;
        var frameCount = 0;
        var totalFrames = frames.Length;
        var presentationTimeUs = 0L;
        var frameDurationUs = 1_000_000L / fps;

        var inputBuffers = mediaCodec.GetInputBuffers();
        var outputBuffers = mediaCodec.GetOutputBuffers();

        var inputFrameIndex = 0;
        var outputDone = false;

        while (!outputDone && !ct.IsCancellationRequested)
        {
            // Feed input frames
            if (inputFrameIndex < totalFrames)
            {
                var inputBufferIndex = mediaCodec.DequeueInputBuffer(10_000); // 10ms timeout
                if (inputBufferIndex >= 0)
                {
                    var inputBuffer = inputBuffers[inputBufferIndex];
                    inputBuffer.Clear();

                    // Convert RGBA to NV12 (YUV420 semi-planar)
                    var yuvData = ConvertRgbaToNv12(frames[inputFrameIndex], width, height);
                    if (inputBuffer.Capacity() < yuvData.Length)
                        throw new InvalidOperationException(
                            $"MediaCodec input buffer is too small ({inputBuffer.Capacity()} < {yuvData.Length}).");
                    inputBuffer.Put(yuvData);

                    var flags = inputFrameIndex == totalFrames - 1
                        ? MediaCodecBufferFlags.EndOfStream
                        : 0;

                    mediaCodec.QueueInputBuffer(inputBufferIndex, 0, yuvData.Length,
                        presentationTimeUs, flags);

                    inputFrameIndex++;
                    presentationTimeUs += frameDurationUs;
                }
            }

            // Dequeue output
            var outputBufferInfo = new MediaCodec.BufferInfo();
            var outputBufferIndex = mediaCodec.DequeueOutputBuffer(outputBufferInfo, 10_000);

            if (outputBufferIndex >= 0)
            {
                var outputBuffer = outputBuffers[outputBufferIndex];
                var isConfigFrame = (outputBufferInfo.Flags & MediaCodecBufferFlags.CodecConfig) != 0;

                if (!isConfigFrame && outputBufferInfo.Size > 0)
                {
                    if (!muxerStarted)
                    {
                        trackIndex = mediaMuxer.AddTrack(mediaCodec.OutputFormat);
                        mediaMuxer.Start();
                        muxerStarted = true;
                    }

                    outputBuffer.Position(outputBufferInfo.Offset);
                    var encodedData = new byte[outputBufferInfo.Size];
                    outputBuffer.Get(encodedData, 0, outputBufferInfo.Size);

                    // The copied buffer starts at offset zero; preserve the original
                    // timestamp/flags but reset offset and size for the new buffer.
                    outputBufferInfo.Offset = 0;
                    outputBufferInfo.Size = encodedData.Length;
                    mediaMuxer.WriteSampleData(trackIndex, ByteBuffer.Wrap(encodedData),
                        outputBufferInfo);

                    frameCount++;
                    progress?.Report((double)frameCount / totalFrames);
                }

                mediaCodec.ReleaseOutputBuffer(outputBufferIndex, false);

                if ((outputBufferInfo.Flags & MediaCodecBufferFlags.EndOfStream) != 0)
                    outputDone = true;
            }
            else if (outputBufferIndex == (int)MediaCodecInfoState.OutputBuffersChanged)
            {
                outputBuffers = mediaCodec.GetOutputBuffers();
            }
            else if (outputBufferIndex == (int)MediaCodecInfoState.TryAgainLater)
            {
                if (inputFrameIndex >= totalFrames)
                {
                    // No more input, wait briefly for remaining output
                    await Task.Delay(10, ct);
                }
            }
        }

        // Flush and stop
        try { mediaCodec.SignalEndOfInputStream(); } catch { }
        mediaCodec.Stop();
        mediaCodec.Release();

        if (muxerStarted)
        {
            try { mediaMuxer.Stop(); } catch { }
        }
        mediaMuxer.Release();

        if (ct.IsCancellationRequested)
        {
            if (File.Exists(outputPath)) File.Delete(outputPath);
            ct.ThrowIfCancellationRequested();
        }

        if (!muxerStarted || frameCount == 0 || !File.Exists(outputPath) ||
            new FileInfo(outputPath).Length == 0)
        {
            if (File.Exists(outputPath)) File.Delete(outputPath);
            throw new InvalidOperationException(
                "Video encoding produced no valid H.264 samples; no MP4 was saved.");
        }

        return outputPath;
    }

    public Task<string> SaveFrameAsImageAsync(
        byte[] rgbaFrame, string outputPath, int width, int height,
        CancellationToken ct = default)
    {
        if (rgbaFrame == null || rgbaFrame.Length != checked(width * height * 4))
            throw new ArgumentException("The reference frame is not a valid RGBA image.", nameof(rgbaFrame));

        var directory = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);

        return Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();
            using var bitmap = new SKBitmap(
                new SKImageInfo(width, height, SKColorType.Rgba8888, SKAlphaType.Unpremul));
            Marshal.Copy(rgbaFrame, 0, bitmap.GetPixels(), rgbaFrame.Length);
            using var image = SKImage.FromBitmap(bitmap);
            using var data = image.Encode(SKEncodedImageFormat.Jpeg, 92);
            if (data == null)
                throw new IOException("Could not encode the continuation frame.");
            using var stream = File.Create(outputPath);
            data.SaveTo(stream);
            stream.Flush();
            return outputPath;
        }, ct);
    }

    public Task<string> ConcatenateVideosAsync(
        IReadOnlyList<string> inputPaths, string outputPath, int fps,
        CancellationToken ct = default)
    {
        if (inputPaths == null || inputPaths.Count == 0)
            throw new ArgumentException("At least one MP4 segment is required.", nameof(inputPaths));
        if (fps <= 0)
            throw new ArgumentOutOfRangeException(nameof(fps));

        var directory = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);
        if (File.Exists(outputPath))
            File.Delete(outputPath);

        return Task.Run(() =>
        {
            using var muxer = new MediaMuxer(outputPath, 0); // MPEG-4 container
            var outputTrack = -1;
            var muxerStarted = false;
            long timelineOffsetUs = 0;
            long lastWrittenPtsUs = -1;
            var frameDurationUs = 1_000_000L / fps;
            const int bufferCapacity = 8 * 1024 * 1024;

            try
            {
                foreach (var segmentPath in inputPaths)
                {
                    ct.ThrowIfCancellationRequested();
                    if (!File.Exists(segmentPath))
                        throw new FileNotFoundException("A generated MP4 segment is missing.", segmentPath);

                    using var extractor = new MediaExtractor();
                    extractor.SetDataSource(segmentPath);

                    var videoTrack = -1;
                    MediaFormat? videoFormat = null;
                    for (var track = 0; track < extractor.TrackCount; track++)
                    {
                        var candidate = extractor.GetTrackFormat(track);
                        var mime = candidate.GetString(MediaFormat.KeyMime);
                        if (!string.IsNullOrEmpty(mime) && mime.StartsWith("video/", StringComparison.OrdinalIgnoreCase))
                        {
                            videoTrack = track;
                            videoFormat = candidate;
                            break;
                        }
                    }

                    if (videoTrack < 0 || videoFormat == null)
                        throw new InvalidDataException($"No video track was found in {Path.GetFileName(segmentPath)}.");

                    if (outputTrack < 0)
                    {
                        outputTrack = muxer.AddTrack(videoFormat);
                        muxer.Start();
                        muxerStarted = true;
                    }
                    else
                    {
                        var mime = videoFormat.GetString(MediaFormat.KeyMime);
                        if (!string.Equals(mime, "video/avc", StringComparison.OrdinalIgnoreCase))
                            throw new InvalidDataException("All generated segments must use H.264 video.");
                    }

                    extractor.SelectTrack(videoTrack);
                    using var buffer = ByteBuffer.AllocateDirect(bufferCapacity);
                    var segmentLastPtsUs = -1L;

                    while (true)
                    {
                        ct.ThrowIfCancellationRequested();
                        buffer.Clear();
                        var sampleSize = extractor.ReadSampleData(buffer, 0);
                        if (sampleSize < 0)
                            break;

                        var sampleTimeUs = extractor.SampleTime;
                        if (sampleTimeUs < 0)
                            throw new InvalidDataException("An MP4 segment contains a sample without a timestamp.");

                        buffer.Position(0);
                        buffer.Limit(sampleSize);

                        var info = new MediaCodec.BufferInfo();
                        info.Offset = 0;
                        info.Size = sampleSize;
                        info.PresentationTimeUs = timelineOffsetUs + sampleTimeUs;
                        info.Flags = (MediaCodecBufferFlags)(int)extractor.SampleFlags;
                        muxer.WriteSampleData(outputTrack, buffer, info);

                        segmentLastPtsUs = sampleTimeUs;
                        lastWrittenPtsUs = info.PresentationTimeUs;
                        if (!extractor.Advance())
                            break;
                    }

                    if (segmentLastPtsUs < 0)
                        throw new InvalidDataException($"No encoded video samples were found in {Path.GetFileName(segmentPath)}.");

                    timelineOffsetUs = lastWrittenPtsUs + frameDurationUs;
                }

                if (!muxerStarted || lastWrittenPtsUs < 0)
                    throw new InvalidOperationException("No video samples were joined.");

                muxer.Stop();
                muxerStarted = false;
            }
            finally
            {
                if (muxerStarted)
                {
                    try { muxer.Stop(); } catch { }
                }
            }

            if (!File.Exists(outputPath) || new FileInfo(outputPath).Length < 1024)
                throw new IOException("The joined MP4 was not written correctly.");

            return outputPath;
        }, ct);
    }

    /// <summary>
    /// Converts RGBA byte array to NV12 (YUV420 semi-planar) format
    /// required by Android MediaCodec.
    /// </summary>
    private static byte[] ConvertRgbaToNv12(byte[] rgba, int width, int height)
    {
        int frameSize = width * height;
        int ySize = frameSize;
        int uvSize = frameSize / 2; // UV plane is half the size (quarter resolution × 2 channels)
        var nv12 = new byte[ySize + uvSize];

        int yIndex = 0;
        int uvIndex = ySize;

        for (int j = 0; j < height; j++)
        {
            for (int i = 0; i < width; i++)
            {
                int pixelIndex = (j * width + i) * 4;
                byte r = rgba[pixelIndex];
                byte g = rgba[pixelIndex + 1];
                byte b = rgba[pixelIndex + 2];
                // a = rgba[pixelIndex + 3]; // alpha unused for video

                // Y = 0.299*R + 0.587*G + 0.114*B
                int y = (r * 77 + g * 150 + b * 29) >> 8;
                nv12[yIndex++] = (byte)Math.Clamp(y, 0, 255);

                // U/V at half resolution
                if (j % 2 == 0 && i % 2 == 0)
                {
                    // U = -0.169*R - 0.331*G + 0.499*B + 128
                    int u = ((-r * 43 - g * 84 + b * 127) >> 8) + 128;
                    // V = 0.499*R - 0.418*G - 0.0813*B + 128
                    int v = ((r * 127 - g * 107 - b * 21) >> 8) + 128;

                    nv12[uvIndex++] = (byte)Math.Clamp(u, 0, 255); // U first in NV12
                    nv12[uvIndex++] = (byte)Math.Clamp(v, 0, 255); // V second
                }
            }
        }

        return nv12;
    }
}
