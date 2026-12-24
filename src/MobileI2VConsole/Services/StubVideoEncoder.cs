namespace MobileI2VConsole.Services;

/// <summary>Stub encoder used for non-Android targets (compilation only).</summary>
public class StubVideoEncoder : IVideoEncoder
{
    public Task<string> EncodeFramesAsync(
        byte[][] frames, string outputPath, int width, int height, int fps,
        IProgress<double>? progress = null, CancellationToken ct = default) =>
        throw new PlatformNotSupportedException("Video encoding is only supported on Android.");

    public Task<string> SaveFrameAsImageAsync(
        byte[] rgbaFrame, string outputPath, int width, int height,
        CancellationToken ct = default) =>
        throw new PlatformNotSupportedException("Frame image export is only supported on Android.");

    public Task<string> ConcatenateVideosAsync(
        IReadOnlyList<string> inputPaths, string outputPath, int fps,
        CancellationToken ct = default) =>
        throw new PlatformNotSupportedException("MP4 concatenation is only supported on Android.");
}
