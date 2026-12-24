using MobileI2VConsole.Models;

namespace MobileI2VConsole.Tests.Models;

public class VideoProjectTests
{
    [Fact]
    public void NewProjectStartsEmpty()
    {
        var project = new VideoProject();
        Assert.Equal(0, project.DurationSeconds);
        Assert.Empty(project.Shots);
    }

    [Fact]
    public void AddShotAccumulatesDuration()
    {
        var project = new VideoProject();
        project.AddShot(new VideoShot { MediaPath = "clip-1.mp4", DurationSeconds = 12 });
        project.AddShot(new VideoShot { MediaPath = "clip-2.mp4", DurationSeconds = 18 });
        Assert.Equal(30, project.DurationSeconds);
    }

    [Fact]
    public void ProjectCannotExceedFiveMinutes()
    {
        var project = new VideoProject();
        project.AddShot(new VideoShot { MediaPath = "clip.mp4", DurationSeconds = 300 });
        Assert.Throws<InvalidOperationException>(() =>
            project.AddShot(new VideoShot { MediaPath = "extra.mp4", DurationSeconds = 1 }));
    }

    [Fact]
    public void ShotDurationMustBePositive()
    {
        var project = new VideoProject();
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            project.AddShot(new VideoShot { MediaPath = "empty.mp4", DurationSeconds = 0 }));
    }

    [Fact]
    public void RemoveShotUpdatesDuration()
    {
        var project = new VideoProject();
        var shot = new VideoShot { MediaPath = "clip.mp4", DurationSeconds = 9 };
        project.AddShot(shot);
        Assert.True(project.RemoveShot(shot.Id));
        Assert.Equal(0, project.DurationSeconds);
    }
}
