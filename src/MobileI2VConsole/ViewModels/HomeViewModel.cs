using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using MobileI2VConsole.Models;
using MobileI2VConsole.Services;
using System.Collections.ObjectModel;
using System.Text.Json;
using Microsoft.Maui.Storage;

namespace MobileI2VConsole.ViewModels;

public partial class HomeViewModel : ObservableObject
{
    private readonly IMediaPickerService _mediaPicker;
    private readonly IModelManager _modelManager;
    private readonly IInferenceOrchestrator _inference;
    private bool _initialized;

    [ObservableProperty] private string? selectedImagePath;
    [ObservableProperty] private string? promptText;
    [ObservableProperty] private ImageSource? imagePreview;
    [ObservableProperty] private bool isModelDownloaded;
    [ObservableProperty] private bool isDownloading;
    [ObservableProperty] private double downloadProgress;
    [ObservableProperty] private string downloadStatusText = "ملفات النموذج تحتاج إلى التحميل";

    public bool IsPromptSupported => _inference.Capabilities.SupportsTextPrompt;
    public string PromptCapabilityText => IsPromptSupported
        ? "وصف الحركة (مدعوم)"
        : "وصف الحركة (غير مدعوم في النموذج المحلي الحالي)";

    public ObservableCollection<PromptTemplate> PromptTemplates { get; } = new();
    public bool IsDownloadNeeded => !IsModelDownloaded;
    public bool IsImageSelected => !string.IsNullOrWhiteSpace(SelectedImagePath) && File.Exists(SelectedImagePath);
    public bool IsImageMissing => !IsImageSelected;
    public bool CanDownload => !IsDownloading;
    public string DownloadButtonText => IsModelDownloaded ? "فحص وإصلاح ملفات النموذج" : "تحميل ملفات الذكاء الاصطناعي";
    public bool CanGenerate => IsModelDownloaded && IsImageSelected && !IsDownloading;

    partial void OnIsModelDownloadedChanged(bool value)
    {
        OnPropertyChanged(nameof(IsDownloadNeeded));
        OnPropertyChanged(nameof(CanDownload));
        OnPropertyChanged(nameof(DownloadButtonText));
        OnPropertyChanged(nameof(CanGenerate));
    }

    partial void OnIsDownloadingChanged(bool value)
    {
        OnPropertyChanged(nameof(CanDownload));
        OnPropertyChanged(nameof(CanGenerate));
    }

    partial void OnSelectedImagePathChanged(string? value)
    {
        ImagePreview = !string.IsNullOrWhiteSpace(value) && File.Exists(value)
            ? ImageSource.FromFile(value) : null;
        OnPropertyChanged(nameof(IsImageSelected));
        OnPropertyChanged(nameof(IsImageMissing));
        OnPropertyChanged(nameof(CanGenerate));
    }

    public HomeViewModel(IMediaPickerService mediaPicker, IFileService fileService, IModelManager modelManager, IInferenceOrchestrator inference)
    {
        _mediaPicker = mediaPicker;
        _modelManager = modelManager;
        _inference = inference;
    }

    // Run optional startup work only after the first page is visible.
    // Never start unobserved async work from a view-model constructor.
    public async Task InitializeAsync()
    {
        if (_initialized) return;
        _initialized = true;

        try
        {
            await LoadPromptTemplatesAsync();
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Prompt template initialization failed: {ex}");
        }

        try
        {
            await CheckAndExtractModelsAsync();
        }
        catch (Exception ex)
        {
            IsModelDownloaded = false;
            DownloadStatusText = "تعذر فحص ملفات النموذج؛ يمكنك إعادة الفحص من الزر.";
            System.Diagnostics.Debug.WriteLine($"Model status initialization failed: {ex}");
        }
    }

    private async Task LoadPromptTemplatesAsync()
    {
        try
        {
            await using var stream = await FileSystem.OpenAppPackageFileAsync("PromptTemplates.json");
            using var reader = new StreamReader(stream);
            var json = await reader.ReadToEndAsync();
            var templates = JsonSerializer.Deserialize<List<PromptTemplate>>(json);
            if (templates != null)
                foreach (var template in templates) PromptTemplates.Add(template);
        }
        catch
        {
            // Keep startup independent from optional template assets.
            PromptTemplates.Add(new PromptTemplate { Name = "حركة هادئة", Prompt = "gentle motion, smooth and subtle movement", Icon = "🌊" });
            PromptTemplates.Add(new PromptTemplate { Name = "كاميرا سينمائية", Prompt = "cinematic panning shot, slow camera movement", Icon = "🎬" });
        }
    }

    [RelayCommand]
    private async Task PickImageAsync()
    {
        var result = await _mediaPicker.PickImageAsync();
        if (result != null) SelectedImagePath = result.FullPath;
    }

    [RelayCommand]
    private async Task CaptureImageAsync()
    {
        var result = await _mediaPicker.CaptureImageAsync();
        if (result != null) SelectedImagePath = result.FullPath;
    }

    [RelayCommand]
    private void ApplyTemplate(PromptTemplate template) => PromptText = template.Prompt;

    [RelayCommand]
    private async Task DownloadModelsAsync()
    {
        if (IsDownloading || IsModelDownloaded) return;
        IsDownloading = true;
        DownloadProgress = 0;
        DownloadStatusText = "جارٍ تحميل ملفات النموذج…";
        try
        {
            var progress = new Progress<ModelStatus>(status =>
            {
                DownloadProgress = status.DownloadProgress;
                DownloadStatusText = $"تحميل {status.ModelName}: {status.DownloadProgress:P0}";
            });

            var success = await _modelManager.DownloadModelsAsync(progress, CancellationToken.None);
            var statuses = _modelManager.GetAllStatus();
            IsModelDownloaded = success && statuses.Count > 0 && statuses.All(s => s.IsDownloaded);
            DownloadStatusText = IsModelDownloaded
                ? "اكتمل تحميل ملفات النموذج"
                : "لم تكتمل ملفات النموذج؛ أعد المحاولة";
        }
        catch (Exception ex)
        {
            IsModelDownloaded = false;
            DownloadStatusText = $"فشل التحميل: {ex.Message}";
        }
        finally
        {
            IsDownloading = false;
        }
    }

    [RelayCommand]
    private async Task GenerateAsync()
    {
        if (!IsImageSelected)
        {
            await Shell.Current.DisplayAlert("اختر صورة", "اختَر صورة من المعرض أولاً.", "حسناً");
            return;
        }
        if (!IsModelDownloaded)
        {
            await Shell.Current.DisplayAlert("النموذج غير جاهز", "حمّل ملفات النموذج أولاً.", "حسناً");
            return;
        }

        var request = new GenerationRequest
        {
            ImagePath = SelectedImagePath!,
            Prompt = PromptText,
            Width = 1280,
            Height = 720,
            FrameCount = 17,
            Fps = 17,
            DiffusionSteps = 2
        };

        await Shell.Current.GoToAsync("generation", new Dictionary<string, object>
        {
            ["Request"] = JsonSerializer.Serialize(request)
        });
    }

    [RelayCommand]
    private Task CheckModelStatusAsync() => CheckAndExtractModelsAsync();

    private Task CheckAndExtractModelsAsync()
    {
        // Only inspect local files on startup. Large model downloads require
        // an explicit tap on the download button.
        var statuses = _modelManager.GetAllStatus();
        IsModelDownloaded = statuses.Count > 0 && statuses.All(s => s.IsDownloaded);
        DownloadStatusText = IsModelDownloaded
            ? "ملفات النموذج جاهزة"
            : "حمّل ملفات النموذج للبدء";
        return Task.CompletedTask;
    }
}
