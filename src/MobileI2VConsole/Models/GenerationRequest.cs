namespace MobileI2VConsole.Models;

/// <summary>Input parameters for one native MobileI2V generation segment.</summary>
public record GenerationRequest
{
    public required string ImagePath { get; init; }
    public string? Prompt { get; init; }
    public int Width { get; init; } = 1280;
    public int Height { get; init; } = 720;
    /// <summary>Native checkpoint output length. Five segments are chained for a 5-second result.</summary>
    public int FrameCount { get; init; } = 17;
    public int Fps { get; init; } = 17;
    /// <summary>Base MobileI2V checkpoint uses the reference FlowEuler schedule.</summary>
    public int DiffusionSteps { get; init; } = 30;
}
