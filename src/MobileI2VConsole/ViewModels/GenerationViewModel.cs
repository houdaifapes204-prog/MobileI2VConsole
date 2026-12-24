using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using MobileI2VConsole.Models;
using MobileI2VConsole.Services;
using System.Text.Json;
using System.Diagnostics;

namespace MobileI2VConsole.ViewModels;

[QueryProperty(nameof(Request), "Request")]
public partial class GenerationViewModel : ObservableObject
{
    private readonly IInferenceOrchestrator _orchestrator;
    private readonly IVideoEncoder _videoEncoder;
    private readonly IFileService _fileService;
    private readonly PromptDirector _promptDirector;
    private readonly FrameEffectsProcessor _effectsProcessor;
    private CancellationTokenSource? _cts;
    public static readonly TimeSpan MaximumGenerationTime = TimeSpan.FromMinutes(15);

    [ObservableProperty]
    private string? request;

    [ObservableProperty]
    private string stepName = "جارٍ التحضير...";

    [ObservableProperty]
    private double progress;

    [ObservableProperty]
    private string progressText = "";

    [ObservableProperty]
    private bool isRunning = true;

    [ObservableProperty]
    private bool isCompleted;

    [ObservableProperty]
    private string? resultPath;

    [ObservableProperty]
    private string? errorMessage;

    public bool HasError => !string.IsNullOrWhiteSpace(ErrorMessage);

    partial void OnErrorMessageChanged(string? value) => OnPropertyChanged(nameof(HasError));

    public GenerationViewModel(
        IInferenceOrchestrator orchestrator,
        IVideoEncoder videoEncoder,
        IFileService fileService,
        PromptDirector promptDirector,
        FrameEffectsProcessor effectsProcessor)
    {
        _orchestrator = orchestrator;
        _videoEncoder = videoEncoder;
        _fileService = fileService;
        _promptDirector = promptDirector;
        _effectsProcessor = effectsProcessor;
    }

    partial void OnRequestChanged(string? value)
    {
        if (value != null)
        {
            // Start generation automatically when request is received
            _ = StartGenerationAsync();
        }
    }

    private async Task StartGenerationAsync()
    {
        if (string.IsNullOrEmpty(Request)) return;

        _cts?.Dispose();
        _cts = new CancellationTokenSource();
        using var timeoutCts = new CancellationTokenSource(MaximumGenerationTime);
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token, timeoutCts.Token);
        var generationToken = linkedCts.Token;
        var stopwatch = Stopwatch.StartNew();
        IsRunning = true;
        IsCompleted = false;
        ErrorMessage = null;

        try
        {
            var genRequest = JsonSerializer.Deserialize<GenerationRequest>(Request);
            if (genRequest == null)
            {
                ErrorMessage = "طلب التوليد غير صالح.";
                return;
            }

            // Analyze the prompt offline and persist the structured intent beside the result.
            // This director is a deterministic rules engine; the current denoiser still has no text-conditioning input.
            var promptDirection = _promptDirector.Analyze(genRequest.Prompt);

            var progress = new Progress<GenerationProgress>(p =>
            {
                StepName = p.StepName;
                Progress = p.OverallProgress;
                if (p.TotalFrames > 0)
                    ProgressText = $"الإطار {p.CurrentFrame}/{p.TotalFrames} · {stopwatch.Elapsed:mm\\:ss}";
                else
                    ProgressText = $"{p.OverallProgress:P0} · {stopwatch.Elapsed:mm\\:ss}";
            });

            // Run inference pipeline (background thread to keep UI responsive)
            var rawFrames = await Task.Run(
                () => _orchestrator.GenerateVideoAsync(genRequest, progress, generationToken), generationToken);

            // Apply only explicitly requested, inexpensive finishing effects.
            StepName = "تطبيق المؤثرات الخفيفة";
            rawFrames = _effectsProcessor.Apply(rawFrames, promptDirection,
                genRequest.Width, genRequest.Height, generationToken);

            // Encode video
            StepName = "ترميز الفيديو";
            // Keep every generated MP4 in the app's persistent project output folder.
            // App-private files survive normal restarts and need no storage permission.
            var outputDirectory = _fileService.GetOutputDirectory();
            Directory.CreateDirectory(outputDirectory);
            var outputPath = Path.Combine(outputDirectory,
                $"video_{DateTime.Now:yyyyMMdd_HHmmss_fff}.mp4");

            var encodeProgress = new Progress<double>(p =>
            {
                Progress = 0.9 + p * 0.1;
                ProgressText = $"حفظ الفيديو {p:P0} · {stopwatch.Elapsed:mm\\:ss}";
            });

            var videoPath = await _videoEncoder.EncodeFramesAsync(
                rawFrames, outputPath, genRequest.Width, genRequest.Height,
                genRequest.Fps, encodeProgress, generationToken);

            if (string.IsNullOrWhiteSpace(videoPath) || !File.Exists(videoPath))
                throw new IOException("انتهى الترميز لكن ملف الفيديو لم يُحفظ.");
            var savedInfo = new FileInfo(videoPath);
            if (savedInfo.Length < 1024)
                throw new IOException("ملف الفيديو الناتج فارغ أو غير مكتمل.");

            var directionPath = Path.ChangeExtension(videoPath, ".prompt.json");
            await File.WriteAllTextAsync(directionPath,
                JsonSerializer.Serialize(promptDirection, new JsonSerializerOptions { WriteIndented = true }), generationToken);

            ResultPath = videoPath;
            Progress = 1.0;
            ProgressText = $"تم حفظ الفيديو · {savedInfo.Length / (1024d * 1024d):0.0} MB";
            StepName = "اكتمل التوليد والحفظ";
            IsCompleted = true;
        }
        catch (OperationCanceledException) when (timeoutCts.IsCancellationRequested && !(_cts?.IsCancellationRequested ?? false))
        {
            ErrorMessage = "انتهت مهلة التوليد (15 دقيقة). جرّب مرة أخرى بعد إغلاق التطبيقات الأخرى.";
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
            IsRunning = false;
        }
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
