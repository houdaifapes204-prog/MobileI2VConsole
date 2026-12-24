namespace MobileI2VConsole.Services;

/// <summary>
/// Encodes generated frames and joins independently generated H.264 segments.
/// </summary>
public interface IVideoEncoder
{
    Task<string> EncodeFramesAsync(
        byte[][] frames, string outputPath, int width, int height, int fps,
        IProgress<double>? progress = null, CancellationToken ct = default);

    /// <summary>Saves one RGBA frame as a JPEG reference image for the next generation segment.</summary>
    Task<string> SaveFrameAsImageAsync(
        byte[] rgbaFrame, string outputPath, int width, int height,
        CancellationToken ct = default);

    /// <summary>Joins H.264 MP4 segments without decoding/re-encoding their video samples.</summary>
    Task<string> ConcatenateVideosAsync(
        IReadOnlyList<string> inputPaths, string outputPath, int fps,
        CancellationToken ct = default);
}
