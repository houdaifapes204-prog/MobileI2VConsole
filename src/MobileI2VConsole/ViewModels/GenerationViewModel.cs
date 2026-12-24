using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using MobileI2VConsole.Models;
using MobileI2VConsole.Services;
using System.Diagnostics;
using System.Text.Json;

namespace MobileI2VConsole.ViewModels;

[QueryProperty(nameof(Request), "Request")]
public partial class GenerationViewModel : ObservableObject
{
    private const int SegmentCount = 5;
    private readonly IInferenceOrchestrator _orchestrator;
    private readonly IVideoEncoder _videoEncoder;
    private readonly IFileService _fileService;
    private CancellationTokenSource? _cts;

    // Five consecutive native 17-frame segments take longer than a single short clip.
    public static readonly TimeSpan MaximumGenerationTime = TimeSpan.FromMinutes(60);

    [ObservableProperty] private string? request;
    [ObservableProperty] private string stepName = "جارٍ التحضير...";
    [ObservableProperty] private double progress;
    [ObservableProperty] private string progressText = "";
    [ObservableProperty] private bool isRunning = true;
    [ObservableProperty] private bool isCompleted;
    [ObservableProperty] private string? resultPath;
    [ObservableProperty] private string? errorMessage;

    public bool HasError => !string.IsNullOrWhiteSpace(ErrorMessage);
    partial void OnErrorMessageChanged(string? value) => OnPropertyChanged(nameof(HasError));

    public GenerationViewModel(
        IInferenceOrchestrator orchestrator,
        IVideoEncoder videoEncoder,
        IFileService fileService)
    {
        _orchestrator = orchestrator;
        _videoEncoder = videoEncoder;
        _fileService = fileService;
    }

    partial void OnRequestChanged(string? value)
    {
        if (value != null)
            _ = StartGenerationAsync();
    }

    private async Task StartGenerationAsync()
    {
        if (string.IsNullOrWhiteSpace(Request)) return;

        _cts?.Dispose();
        _cts = new CancellationTokenSource();
        using var timeoutCts = new CancellationTokenSource(MaximumGenerationTime);
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token, timeoutCts.Token);
        var ct = linkedCts.Token;
        var stopwatch = Stopwatch.StartNew();
        string? workDirectory = null;
        IsRunning = true;
        IsCompleted = false;
        ErrorMessage = null;
        ResultPath = null;

        try
        {
            var request = JsonSerializer.Deserialize<GenerationRequest>(Request);
            if (request == null)
                throw new InvalidDataException("طلب التوليد غير صالح.");

            if (request.Width != 1280 || request.Height != 720 || request.FrameCount != 17 ||
                request.Fps != 17 || request.DiffusionSteps != 30)
                throw new NotSupportedException("إعدادات النموذج الحالية: 720p، 17 إطاراً لكل مقطع، و30 خطوة تحسين.");

            var outputDirectory = _fileService.GetOutputDirectory();
            Directory.CreateDirectory(outputDirectory);
            workDirectory = Path.Combine(outputDirectory, ".work_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(workDirectory);

            var segmentPaths = new List<string>(SegmentCount);
            var sourceImagePath = request.ImagePath;

            for (var segment = 0; segment < SegmentCount; segment++)
            {
                ct.ThrowIfCancellationRequested();
                StepName = $"إنشاء المقطع {segment + 1}/{SegmentCount}";
                var segmentPath = Path.Combine(workDirectory, $"segment_{segment + 1:00}.mp4");
                var nextImagePath = segment < SegmentCount - 1
                    ? Path.Combine(workDirectory, $"continuation_{segment + 1:00}.jpg")
                    : null;

                sourceImagePath = await GenerateAndEncodeSegmentAsync(
                    request with { ImagePath = sourceImagePath },
                    segment, segmentPath, nextImagePath, stopwatch, ct)
                    ?? sourceImagePath;

                segmentPaths.Add(segmentPath);
                GC.Collect(2, GCCollectionMode.Optimized, blocking: false);
            }

            StepName = "دمج المقاطع الخمسة وحفظ الفيديو";
            Progress = 0.96;
            ProgressText = "دمج 85 إطاراً في فيديو مدته 5 ثوانٍ تقريباً...";
            var outputPath = Path.Combine(outputDirectory,
                $"video_{DateTime.Now:yyyyMMdd_HHmmss_fff}.mp4");
            var videoPath = await _videoEncoder.ConcatenateVideosAsync(
                segmentPaths, outputPath, request.Fps, ct);

            if (string.IsNullOrWhiteSpace(videoPath) || !File.Exists(videoPath))
                throw new IOException("لم يتم إنشاء ملف الفيديو النهائي.");
            var savedInfo = new FileInfo(videoPath);
            if (savedInfo.Length < 1024)
                throw new IOException("ملف الفيديو النهائي فارغ أو غير مكتمل.");

            ResultPath = videoPath;
            Progress = 1.0;
            ProgressText = $"تم حفظ فيديو 5 ثوانٍ · {savedInfo.Length / (1024d * 1024d):0.0} MB";
            StepName = "اكتمل التوليد والحفظ";
            IsCompleted = true;
        }
        catch (OperationCanceledException) when (
            timeoutCts.IsCancellationRequested && !(_cts?.IsCancellationRequested ?? false))
        {
            ErrorMessage = "انتهت مهلة التوليد (60 دقيقة). يمكنك إعادة المحاولة؛ الملفات المؤقتة تُنظّف تلقائياً.";
            StepName = "انتهت المهلة";
        }
        catch (OperationCanceledException)
        {
            ErrorMessage = "تم إلغاء التوليد.";
        }
        catch (Exception ex)
        {
            ErrorMessage = $"فشل التوليد: {ex.Message}";
        }
        finally
        {
            if (!string.IsNullOrWhiteSpace(workDirectory) && Directory.Exists(workDirectory))
            {
                try { Directory.Delete(workDirectory, recursive: true); } catch { }
            }
            IsRunning = false;
        }
    }

    private async Task<string?> GenerateAndEncodeSegmentAsync(
        GenerationRequest request,
        int segmentIndex,
        string segmentPath,
        string? nextImagePath,
        Stopwatch stopwatch,
        CancellationToken ct)
    {
        var generationProgress = new Progress<GenerationProgress>(p =>
        {
            StepName = $"المقطع {segmentIndex + 1}/{SegmentCount}: {p.StepName}";
            Progress = (segmentIndex + Math.Clamp(p.OverallProgress, 0, 1) * 0.8) /
                       SegmentCount * 0.95;
            ProgressText = p.TotalFrames > 0
                ? $"المقطع {segmentIndex + 1}/{SegmentCount} · {p.CurrentFrame}/{p.TotalFrames} · {stopwatch.Elapsed:mm\\:ss}"
                : $"المقطع {segmentIndex + 1}/{SegmentCount} · {p.OverallProgress:P0} · {stopwatch.Elapsed:mm\\:ss}";
        });

        // Keep only one 17-frame segment in managed memory at a time.
        var frames = await Task.Run(
            () => _orchestrator.GenerateVideoAsync(request, generationProgress, ct), ct);

        var encodeProgress = new Progress<double>(p =>
        {
            Progress = (segmentIndex + 0.8 + Math.Clamp(p, 0, 1) * 0.2) /
                       SegmentCount * 0.95;
            ProgressText = $"حفظ المقطع {segmentIndex + 1}/{SegmentCount} · {p:P0} · {stopwatch.Elapsed:mm\\:ss}";
        });

        await _videoEncoder.EncodeFramesAsync(
            frames, segmentPath, request.Width, request.Height, request.Fps, encodeProgress, ct);

        if (string.IsNullOrWhiteSpace(nextImagePath))
            return null;

        // The next segment starts from the previous segment's final generated frame,
        // rather than repeating the original still image.
        return await _videoEncoder.SaveFrameAsImageAsync(
            frames[^1], nextImagePath, request.Width, request.Height, ct);
    }

    [RelayCommand]
    private void Cancel()
    {
        _cts?.Cancel();
        StepName = "جارٍ الإلغاء...";
    }

    [RelayCommand]
    private async Task ViewResultAsync()
    {
        if (!string.IsNullOrEmpty(ResultPath))
        {
            await Shell.Current.GoToAsync("result", new Dictionary<string, object>
            {
                ["VideoPath"] = ResultPath
            });
        }
    }
}
