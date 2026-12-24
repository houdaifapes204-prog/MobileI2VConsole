namespace MobileI2VConsole.Models;

/// <summary>
/// Declares the real capabilities of the active generation checkpoint.
/// UI controls must be driven by this contract, not by the presence of a prompt string.
/// </summary>
public sealed record GenerationCapabilities
{
    public bool SupportsImageInput { get; init; } = true;
    public bool SupportsTextPrompt { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public int FrameCount { get; init; }
    public int FramesPerSecond { get; init; }
    public string ExecutionMode { get; init; } = "On-device";
}
