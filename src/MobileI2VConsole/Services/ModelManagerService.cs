using Microsoft.Maui.Storage;
using Microsoft.ML.OnnxRuntime;
using MobileI2VConsole.Models;
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text.Json;

namespace MobileI2VConsole.Services;

/// <summary>
/// Manages ONNX model downloading from HuggingFace, caching, loading, and unloading.
/// </summary>
public class ModelManagerService : IModelManager, IDisposable
{
    private readonly IFileService _fileService;
    private readonly HttpClient _httpClient;
    private readonly ConcurrentDictionary<string, InferenceSession> _sessions = new();
    private readonly ConcurrentDictionary<string, ModelStatus> _status = new();
    private OrtEnv? _ortEnv;
    private Dictionary<string, ModelManifestEntry>? _manifest;

    // Model registry
    private static readonly ModelInfo[] Models = new[]
    {
        new ModelInfo("vae_encoder.onnx", "https://github.com/houdaifapes204-prog/MobileI2VConsole/releases/download/mobilei2v-models-v1/vae_encoder.onnx", 1),
        new ModelInfo("mobilei2v_unet.onnx", "https://github.com/houdaifapes204-prog/MobileI2VConsole/releases/download/mobilei2v-models-v1/mobilei2v_unet.onnx", 2),
        new ModelInfo("turbo_vaed.onnx", "https://github.com/houdaifapes204-prog/MobileI2VConsole/releases/download/mobilei2v-models-v1/turbo_vaed.onnx", 3),
    };

    private record ModelInfo(string Name, string Url, int Order);
    private record ModelManifestEntry(string FileName, long Size, string Sha256);

    public ModelManagerService(IFileService fileService)
    {
        _fileService = fileService;
        _httpClient = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };

        // Initialize status entries
        foreach (var model in Models)
        {
            _status[model.Name] = new ModelStatus
            {
                ModelName = model.Name,
                DownloadProgress = 0,
                IsDownloaded = false,
                IsLoaded = false
            };
        }
    }

    public async Task<bool> DownloadModelsAsync(IProgress<ModelStatus>? progress, CancellationToken ct)
    {
        await _fileService.InitializeAsync();
        var modelsDir = _fileService.GetModelsDirectory();

        // First download manifest
        await DownloadManifestAsync(modelsDir, ct);

        foreach (var model in Models.OrderBy(m => m.Order))
        {
            ct.ThrowIfCancellationRequested();
            var targetPath = Path.Combine(modelsDir, model.Name);

            if (File.Exists(targetPath))
            {
                if (await ValidateModelFileAsync(model.Name, targetPath, ct))
                {
                    var status = _status[model.Name] with { IsDownloaded = true, DownloadProgress = 1.0 };
                    _status[model.Name] = status;
                    progress?.Report(status);
                    continue;
                }
                try { File.Delete(targetPath); } catch { }
            }

            // If not already downloaded, try extracting from app package (Resources/Raw)
            if (await TryCopyFromAppPackageAsync(model.Name, targetPath, ct).ConfigureAwait(false))
            {
                if (await ValidateModelFileAsync(model.Name, targetPath, ct))
                {
                    var appStatus = _status[model.Name] with { IsDownloaded = true, DownloadProgress = 1.0 };
                    _status[model.Name] = appStatus;
                    progress?.Report(appStatus);
                    continue;
                }
                try { File.Delete(targetPath); } catch { }
            }

            // Download with progress and retry
            var tempPath = targetPath + ".tmp";
            const int maxRetries = 3;
            var attempt = 0;
            var success = false;

            while (!success && attempt < maxRetries)
            {
                attempt++;
                try
                {
                    using var response = await _httpClient.GetAsync(model.Url, HttpCompletionOption.ResponseHeadersRead, ct);
                    response.EnsureSuccessStatusCode();
                    var total = response.Content.Headers.ContentLength ?? -1;
                    using var stream = await response.Content.ReadAsStreamAsync(ct);
                    using var fileStream = File.Create(tempPath);

                    var buffer = new byte[81920];
                    long bytesRead = 0;
                    int read;
                    while ((read = await stream.ReadAsync(buffer, ct)) > 0)
                    {
                        await fileStream.WriteAsync(buffer.AsMemory(0, read), ct);
                        bytesRead += read;
                        if (total > 0)
                        {
                            var pct = (double)bytesRead / total;
                            var status = _status[model.Name] with { DownloadProgress = pct };
                            _status[model.Name] = status;
                            progress?.Report(status);
                        }
                    }

                    // Verify model integrity before exposing the file to inference.
                    if (!await ValidateModelFileAsync(model.Name, tempPath, ct))
                    {
                        File.Delete(tempPath);
                        throw new InvalidDataException($"Downloaded model failed integrity validation: {model.Name}");
                    }

                    File.Move(tempPath, targetPath, overwrite: true);

                    var doneStatus = _status[model.Name] with { IsDownloaded = true, DownloadProgress = 1.0 };
                    _status[model.Name] = doneStatus;
                    progress?.Report(doneStatus);
                    success = true;
                }
                catch (OperationCanceledException)
                {
                    if (File.Exists(tempPath)) File.Delete(tempPath);
                    throw;
                }
                catch
                {
                    if (File.Exists(tempPath)) File.Delete(tempPath);
                    if (attempt >= maxRetries)
                        throw;
                    // Brief delay before retry
                    await Task.Delay(1000 * attempt, ct);
                }
            }
        }
        return true;
    }

    public async Task<bool> LoadModelAsync(string modelName, CancellationToken ct)
    {
        if (_sessions.ContainsKey(modelName))
            return true;

        var modelPath = await GetModelPathAsync(modelName);
        if (!File.Exists(modelPath))
            return false;

        if (_ortEnv == null || _ortEnv.IsInvalid)
            _ortEnv = OrtEnv.Instance();

        InferenceSession? session = null;

        // The Condor-class target is memory constrained. Prefer a small,
        // sequential CPU session as the reliable baseline. Try NNAPI first,
        // but fall back to CPU if the device driver/provider cannot load the graph.
        try
        {
            using var nnapiOptions = CreateMobileSessionOptions(enableNnapi: true);
            session = new InferenceSession(modelPath, nnapiOptions);
            Console.WriteLine($"Loaded {modelName} with NNAPI.");
        }
        catch (Exception nnapiError)
        {
            Console.WriteLine($"NNAPI unavailable for {modelName}; using CPU: {nnapiError.Message}");
            using var cpuOptions = CreateMobileSessionOptions(enableNnapi: false);
            session = new InferenceSession(modelPath, cpuOptions);
        }

        // Force early validation to detect corrupt model files.
        try { _ = session.InputMetadata; }
        catch (OnnxRuntimeException ex)
        {
            Console.Error.WriteLine($"Corrupt model detected: {modelName} - {ex.Message}. Deleting and will re-download.");
            session.Dispose();
            try { File.Delete(modelPath); } catch { }
            _status[modelName] = _status[modelName] with { IsLoaded = false, IsDownloaded = false };
            return false;
        }

        _sessions[modelName] = session;

        _status[modelName] = _status[modelName] with { IsLoaded = true };
        return true;
    }

    private static SessionOptions CreateMobileSessionOptions(bool enableNnapi)
    {
        var options = new SessionOptions
        {
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = 2,
            InterOpNumThreads = 1,
            EnableCpuMemArena = true,
            EnableMemoryPattern = true
        };

        // Avoid busy-spinning on low-power mobile CPUs. This trades a small
        // amount of peak throughput for lower idle CPU use and heat.
        options.AddSessionConfigEntry("session.intra_op.allow_spinning", "0");
        options.AddSessionConfigEntry("session.inter_op.allow_spinning", "0");

        if (enableNnapi)
            options.AppendExecutionProvider_Nnapi(0);

        return options;
    }

    public Task UnloadModelAsync(string modelName)
    {
        if (_sessions.TryRemove(modelName, out var session))
        {
            session.Dispose();
            _status[modelName] = _status[modelName] with { IsLoaded = false };
        }
        return Task.CompletedTask;
    }

    public bool IsModelDownloaded(string modelName) =>
        _status.TryGetValue(modelName, out var s) && s.IsDownloaded;

    public bool IsModelLoaded(string modelName) =>
        _status.TryGetValue(modelName, out var s) && s.IsLoaded;

    public bool TryGetSession(string modelName, out InferenceSession session) =>
        _sessions.TryGetValue(modelName, out session);

    public async Task<string> GetModelPathAsync(string modelName)
    {
        // Downloads are stored in IFileService's models directory. Always load
        // from that same location instead of a separate cache/package path.
        await _fileService.InitializeAsync();
        var modelsDir = _fileService.GetModelsDirectory();
        Directory.CreateDirectory(modelsDir);
        return Path.Combine(modelsDir, modelName);
    }

    // Synchronous wrapper used in unit tests / legacy callers
    public string GetModelPath(string modelName)
    {
        return Path.Combine(_fileService.GetModelsDirectory(), modelName);
    }

    public IReadOnlyList<ModelStatus> GetAllStatus()
    {
        // Reconcile persisted model files on every status read. The in-memory
        // dictionary is recreated when the app process starts.
        foreach (var model in Models)
        {
            var path = Path.Combine(_fileService.GetModelsDirectory(), model.Name);
            if (File.Exists(path))
            {
                var current = _status[model.Name];
                _status[model.Name] = current with { IsDownloaded = true, DownloadProgress = 1.0 };
            }
            else
            {
                var current = _status[model.Name];
                _status[model.Name] = current with { IsDownloaded = false, DownloadProgress = 0.0, IsLoaded = false };
            }
        }

        return Models.Select(m => _status[m.Name]).ToList().AsReadOnly();
    }

    public async Task ClearCacheAsync()
    {
        foreach (var model in Models)
        {
            await UnloadModelAsync(model.Name);
        }
        var dir = _fileService.GetModelsDirectory();
        if (Directory.Exists(dir))
        {
            foreach (var file in Directory.GetFiles(dir))
            {
                try { File.Delete(file); } catch { }
            }
        }
        foreach (var model in Models)
        {
            _status[model.Name] = _status[model.Name] with { IsDownloaded = false, DownloadProgress = 0, IsLoaded = false };
        }
    }

    public void Dispose()
    {
        foreach (var session in _sessions.Values)
            session.Dispose();
        _sessions.Clear();
        _httpClient.Dispose();
    }

    private async Task<bool> TryCopyFromAppPackageAsync(string modelName, string targetPath, CancellationToken ct)
    {
        try
        {
            if (!await FileSystem.AppPackageFileExistsAsync(modelName).ConfigureAwait(false))
                return false;

            ct.ThrowIfCancellationRequested();

            using var packageStream = await FileSystem.OpenAppPackageFileAsync(modelName).ConfigureAwait(false);
            using var fileStream = File.Create(targetPath);
            await packageStream.CopyToAsync(fileStream, ct).ConfigureAwait(false);
            return true;
        }
        catch (FileNotFoundException)
        {
            return false;
        }
        catch (OperationCanceledException)
        {
            // Clean up partial copy
            try { if (File.Exists(targetPath)) File.Delete(targetPath); } catch { }
            throw;
        }
    }

    private static async Task<string> ComputeSha256Async(string filePath)
    {
        using var stream = File.OpenRead(filePath);
        using var sha256 = SHA256.Create();
        var hash = await sha256.ComputeHashAsync(stream);
        return Convert.ToHexStringLower(hash);
    }

    private async Task<bool> ValidateModelFileAsync(string modelName, string filePath, CancellationToken ct)
    {
        if (!File.Exists(filePath))
            return false;

        var length = new FileInfo(filePath).Length;
        if (length <= 0)
            return false;

        if (_manifest == null || !_manifest.TryGetValue(modelName, out var entry))
            return true; // Manifest is optional, but empty files are never accepted.

        if (entry.Size > 0 && length != entry.Size)
            return false;

        if (string.IsNullOrWhiteSpace(entry.Sha256))
            return true;

        ct.ThrowIfCancellationRequested();
        var hash = await ComputeSha256Async(filePath);
        ct.ThrowIfCancellationRequested();
        return string.Equals(hash, entry.Sha256, StringComparison.OrdinalIgnoreCase);
    }

    private async Task DownloadManifestAsync(string modelsDir, CancellationToken ct)
    {
        var manifestUrl = "https://github.com/houdaifapes204-prog/MobileI2VConsole/releases/download/mobilei2v-models-v1/models_manifest.json";
        try
        {
            var json = await _httpClient.GetStringAsync(manifestUrl, ct);
            using var document = JsonDocument.Parse(json);
            var models = document.RootElement.GetProperty("models");
            var entries = new Dictionary<string, ModelManifestEntry>(StringComparer.OrdinalIgnoreCase);
            foreach (var model in models.EnumerateObject())
            {
                var fileName = model.Name + ".onnx";
                var size = model.Value.GetProperty("size_bytes").GetInt64();
                var sha256 = model.Value.GetProperty("sha256").GetString() ?? "";
                entries[fileName] = new ModelManifestEntry(fileName, size, sha256);
            }
            _manifest = entries;
        }
        catch
        {
            // No manifest means downloads cannot be cryptographically verified.
            _manifest = null;
        }
    }
}
