namespace MobileI2VConsole.Models;

/// <summary>
/// A timeline project assembled from generated clips and user-provided media.
/// The five-minute limit applies to the edited project, not to one model inference.
/// </summary>
public sealed class VideoProject
{
    public const int MaximumDurationSeconds = 300;

    public string Id { get; init; } = Guid.NewGuid().ToString("N");
    public string Name { get; set; } = "New video";
    public DateTime CreatedUtc { get; init; } = DateTime.UtcNow;
    public List<VideoShot> Shots { get; init; } = new();

    public int DurationSeconds => Shots.Sum(shot => shot.DurationSeconds);
    public TimeSpan Duration => TimeSpan.FromSeconds(DurationSeconds);

    public void AddShot(VideoShot shot)
    {
        ArgumentNullException.ThrowIfNull(shot);
        if (shot.DurationSeconds <= 0)
            throw new ArgumentOutOfRangeException(nameof(shot), "Shot duration must be greater than zero.");
        if (DurationSeconds + shot.DurationSeconds > MaximumDurationSeconds)
            throw new InvalidOperationException("A project cannot exceed five minutes.");
        Shots.Add(shot);
    }

    public bool RemoveShot(string shotId)
    {
        var index = Shots.FindIndex(shot => string.Equals(shot.Id, shotId, StringComparison.Ordinal));
        if (index < 0) return false;
        Shots.RemoveAt(index);
        return true;
    }
}

/// <summary>
/// One timeline item. MediaPath may point to a generated clip or imported media.
/// </summary>
public sealed record VideoShot
{
    public string Id { get; init; } = Guid.NewGuid().ToString("N");
    public required string MediaPath { get; init; }
    public int DurationSeconds { get; init; } = 1;
    public string? Prompt { get; init; }
    public bool IsGenerated { get; init; }
}
