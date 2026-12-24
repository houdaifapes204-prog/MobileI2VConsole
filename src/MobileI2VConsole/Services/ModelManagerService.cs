using Microsoft.Maui.Storage;
using Microsoft.ML.OnnxRuntime;
using MobileI2VConsole.Models;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;

namespace MobileI2VConsole.Services;

/// <summary>Downloads, verifies, caches, loads and unloads ONNX models.</summary>
public class ModelManagerService : IModelManager, IDisposable
{
    private readonly IFileService _fileService;
    private readonly HttpClient _httpClient;
    private readonly ConcurrentDictionary<string, InferenceSession> _sessions = new();
    private readonly ConcurrentDictionary<string, ModelStatus> _status = new();
    private OrtEnv? _ortEnv;
    private Dictionary<string, ModelManifestEntry>? _manifest;

    private static readonly ModelInfo[] Models =
    {
        new("vae_encoder.onnx", "https://github.com/houdaifapes204-prog/MobileI2VConsole/releases/download/mobilei2v-models-v1/vae_encoder.onnx", 1),
        new("mobilei2v_unet.onnx", "https://github.com/houdaifapes204-prog/MobileI2VConsole/releases/download/mobilei2v-models-v1/mobilei2v_unet.onnx", 2),
        new("turbo_vaed.onnx", "https://github.com/houdaifapes204-prog/MobileI2VConsole/releases/download/mobilei2v-models-v1/turbo_vaed.onnx", 3),
    };

    // Trusted release metadata is also available locally if the manifest endpoint is unreachable.
    private static readonly Dictionary<string, ModelManifestEntry> FallbackManifest = new(StringComparer.OrdinalIgnoreCase)
    {
        ["vae_encoder.onnx"] = new("vae_encoder.onnx", 721865762, "fda9ccdf15c8cdf626635f703b3086da818cf8c06423b3b5137a6183a96245c0"),
        ["mobilei2v_unet.onnx"] = new("mobilei2v_unet.onnx", 1111986090, "8d78c7d2f05cdd84c56ac5b5dc331c396f9e27178d1168b145a16c3e4b0115d3"),
        ["turbo_vaed.onnx"] = new("turbo_vaed.onnx", 167866347, "98f284314863a56d2ff38ab3cb7985db273beb528ef63202ed97e7c84be3435e"),
    };

    private record ModelInfo(string Name, string Url, int Order);
    private record ModelManifestEntry(string FileName, long Size, string Sha256);

    public ModelManagerService(IFileService fileService)
    {
        _fileService = fileService;
        _httpClient = new HttpClient { Timeout = TimeSpan.FromHours(2) };
        _httpClient.DefaultRequestHeaders.UserAgent.ParseAdd("MobileI2VConsole/1.1 Android");
        _httpClient.DefaultRequestHeaders.AcceptEncoding.Clear();
        foreach (var model in Models)
            _status[model.Name] = new ModelStatus { ModelName = model.Name, DownloadProgress = 0, IsDownloaded = false, IsLoaded = false };
    }

    public async Task<bool> DownloadModelsAsync(IProgress<ModelStatus>? progress, CancellationToken ct)
    {
        await _fileService.InitializeAsync();
        var modelsDir = _fileService.GetModelsDirectory();
        Directory.CreateDirectory(modelsDir);
        await DownloadManifestAsync(modelsDir, ct);

        foreach (var model in Models.OrderBy(m => m.Order))
        {
            ct.ThrowIfCancellationRequested();
            var targetPath = Path.Combine(modelsDir, model.Name);
            var tempPath = targetPath + ".part";

            if (File.Exists(targetPath))
            {
                if (await ValidateModelFileAsync(model.Name, targetPath, ct))
                {
                    Report(model.Name, 1, true, progress);
                    continue;
                }
                File.Delete(targetPath);
            }

            if (await TryCopyFromAppPackageAsync(model.Name, targetPath, ct).ConfigureAwait(false))
            {
                if (await ValidateModelFileAsync(model.Name, targetPath, ct))
                {
                    Report(model.Name, 1, true, progress);
                    continue;
                }
                try { File.Delete(targetPath); } catch { }
            }

            await DownloadOneModelAsync(model, tempPath, targetPath, progress, ct);
        }
        return true;
    }

    private void Report(string name, double value, bool done, IProgress<ModelStatus>? progress)
    {
        var status = _status[name] with { DownloadProgress = value, IsDownloaded = done };
        _status[name] = status;
        progress?.Report(status);
    }

    // Resume partial files with HTTP Range. A failed connection leaves the .part file intact.
    private async Task DownloadOneModelAsync(ModelInfo model, string tempPath, string targetPath,
        IProgress<ModelStatus>? progress, CancellationToken ct)
    {
        const int maxAttempts = 8;
        for (var attempt = 1; attempt <= maxAttempts; attempt++)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                long existing = File.Exists(tempPath) ? new FileInfo(tempPath).Length : 0;
                using var request = new HttpRequestMessage(HttpMethod.Get, model.Url);
                if (existing > 0) request.Headers.Range = new RangeHeaderValue(existing, null);

                using var response = await _httpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct);
                if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && existing > 0)
                {
                    if (await ValidateModelFileAsync(model.Name, tempPath, ct))
                    {
                        File.Move(tempPath, targetPath, true);
                        Report(model.Name, 1, true, progress);
                        return;
                    }
                    File.Delete(tempPath);
                    throw new IOException("Server rejected the resume range; restarting this model.");
                }
                response.EnsureSuccessStatusCode();

                var append = existing > 0 && response.StatusCode == HttpStatusCode.PartialContent;
                if (!append) existing = 0; // Server ignored Range: safely restart from byte zero.

                var expectedTotal = response.Content.Headers.ContentRange?.Length
                    ?? (response.Content.Headers.ContentLength is long length ? existing + length : -1);
                using var input = await response.Content.ReadAsStreamAsync(ct);
                await using (var output = new FileStream(tempPath, append ? FileMode.Append : FileMode.Create,
                    FileAccess.Write, FileShare.None, 1024 * 1024, useAsync: true))
                {
                    var buffer = new byte[1024 * 1024];
                    long current = existing;
                    int count;
                    while ((count = await input.ReadAsync(buffer.AsMemory(0, buffer.Length), ct)) > 0)
                    {
                        await output.WriteAsync(buffer.AsMemory(0, count), ct);
                        current += count;
                        if (expectedTotal > 0)
                            Report(model.Name, Math.Clamp((double)current / expectedTotal, 0, 0.999), false, progress);
                    }
                    await output.FlushAsync(ct);
                }

                if (!await ValidateModelFileAsync(model.Name, tempPath, ct))
                    throw new InvalidDataException($"Model verification failed: {model.Name}. The partial file is kept for a safe retry.");

                File.Move(tempPath, targetPath, true);
                Report(model.Name, 1, true, progress);
                return;
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex) when (attempt < maxAttempts)
            {
                var current = File.Exists(tempPath) ? new FileInfo(tempPath).Length : 0;
                var expected = GetExpectedSize(model.Name);
                if (expected > 0 && current >= expected)
                {
                    if (await ValidateModelFileAsync(model.Name, tempPath, ct))
                    {
                        File.Move(tempPath, targetPath, true);
                        Report(model.Name, 1, true, progress);
                        return;
                    }
                    File.Delete(tempPath);
                }
                var status = _status[model.Name] with { ErrorMessage = $"Connection retry {attempt}/{maxAttempts}: {ex.Message}" };
                _status[model.Name] = status;
                progress?.Report(status);
                await Task.Delay(TimeSpan.FromSeconds(Math.Min(30, attempt * 3)), ct);
            }
        }
        throw new HttpRequestException($"Connection failure while downloading {model.Name}. Partial data is saved; tap retry to resume.");
    }

    private long GetExpectedSize(string modelName)
    {
        var source = _manifest ?? FallbackManifest;
        return source.TryGetValue(modelName, out var entry) ? entry.Size : 0;
    }

    public async Task<bool> LoadModelAsync(string modelName, CancellationToken ct)
    {
        if (_sessions.ContainsKey(modelName)) return true;
        var modelPath = await GetModelPathAsync(modelName);
        if (!File.Exists(modelPath)) return false;
        if (_ortEnv == null || _ortEnv.IsInvalid) _ortEnv = OrtEnv.Instance();
        using var sessionOptions = CreateMobileSessionOptions();
        var session = new InferenceSession(modelPath, sessionOptions);
        try { _ = session.InputMetadata; }
        catch (OnnxRuntimeException)
        {
            session.Dispose();
            try { File.Delete(modelPath); } catch { }
            _status[modelName] = _status[modelName] with { IsLoaded = false, IsDownloaded = false };
            return false;
        }
        _sessions[modelName] = session;
        _status[modelName] = _status[modelName] with { IsLoaded = true };
        await SaveModelGraphAuditAsync(modelName, session);
        return true;
    }

    // Persist the exact ONNX graph contract observed on the device. This is
    // diagnostic-only: failures must never prevent model loading or generation.
    private async Task SaveModelGraphAuditAsync(string modelName, InferenceSession session)
    {
        try
        {
            var report = new
            {
                Model = modelName,
                InspectedAtUtc = DateTimeOffset.UtcNow,
                RuntimeVersion = typeof(InferenceSession).Assembly.GetName().Version?.ToString(),
                Inputs = session.InputMetadata.Select(item => new
                {
                    Name = item.Key,
                    ElementType = item.Value.ElementDataType.ToString(),
                    Shape = item.Value.Dimensions
                }).ToArray(),
                Outputs = session.OutputMetadata.Select(item => new
                {
                    Name = item.Key,
                    ElementType = item.Value.ElementDataType.ToString(),
                    Shape = item.Value.Dimensions
                }).ToArray()
            };

            var outputDirectory = _fileService.GetOutputDirectory();
            Directory.CreateDirectory(outputDirectory);
            var safeName = Path.GetFileNameWithoutExtension(modelName);
            var auditPath = Path.Combine(outputDirectory, $"onnx-audit-{safeName}.json");
            var json = JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true });
            await File.WriteAllTextAsync(auditPath, json, CancellationToken.None);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Could not save ONNX graph audit for {modelName}: {ex.Message}");
        }
    }

    private static SessionOptions CreateMobileSessionOptions()
    {
        var options = new SessionOptions
        {
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = Math.Clamp(Environment.ProcessorCount / 2, 2, 4),
            InterOpNumThreads = 1,
            EnableCpuMemArena = true,
            EnableMemoryPattern = true
        };
        options.AddSessionConfigEntry("session.intra_op.allow_spinning", "0");
        options.AddSessionConfigEntry("session.inter_op.allow_spinning", "0");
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

    public bool IsModelDownloaded(string modelName) => _status.TryGetValue(modelName, out var s) && s.IsDownloaded;
    public bool IsModelLoaded(string modelName) => _status.TryGetValue(modelName, out var s) && s.IsLoaded;
    public bool TryGetSession(string modelName, out InferenceSession session) => _sessions.TryGetValue(modelName, out session);

    public async Task<string> GetModelPathAsync(string modelName)
    {
        await _fileService.InitializeAsync();
        var dir = _fileService.GetModelsDirectory();
        Directory.CreateDirectory(dir);
        return Path.Combine(dir, modelName);
    }

    public string GetModelPath(string modelName) => Path.Combine(_fileService.GetModelsDirectory(), modelName);

    public IReadOnlyList<ModelStatus> GetAllStatus()
    {
        foreach (var model in Models)
        {
            var path = Path.Combine(_fileService.GetModelsDirectory(), model.Name);
            if (File.Exists(path))
                _status[model.Name] = _status[model.Name] with { IsDownloaded = true, DownloadProgress = 1 };
            else
                _status[model.Name] = _status[model.Name] with { IsDownloaded = false, DownloadProgress = 0, IsLoaded = false };
        }
        return Models.Select(m => _status[m.Name]).ToList().AsReadOnly();
    }

    public async Task ClearCacheAsync()
    {
        foreach (var model in Models) await UnloadModelAsync(model.Name);
        var dir = _fileService.GetModelsDirectory();
        if (Directory.Exists(dir))
            foreach (var file in Directory.GetFiles(dir))
                try { File.Delete(file); } catch { }
        foreach (var model in Models)
            _status[model.Name] = _status[model.Name] with { IsDownloaded = false, DownloadProgress = 0, IsLoaded = false };
    }

    public void Dispose()
    {
        foreach (var session in _sessions.Values) session.Dispose();
        _sessions.Clear();
        _httpClient.Dispose();
    }

    private async Task<bool> TryCopyFromAppPackageAsync(string modelName, string targetPath, CancellationToken ct)
    {
        try
        {
            if (!await FileSystem.AppPackageFileExistsAsync(modelName).ConfigureAwait(false)) return false;
            ct.ThrowIfCancellationRequested();
            using var packageStream = await FileSystem.OpenAppPackageFileAsync(modelName).ConfigureAwait(false);
            await using var fileStream = File.Create(targetPath);
            await packageStream.CopyToAsync(fileStream, ct).ConfigureAwait(false);
            return true;
        }
        catch (FileNotFoundException) { return false; }
        catch (OperationCanceledException)
        {
            try { if (File.Exists(targetPath)) File.Delete(targetPath); } catch { }
            throw;
        }
    }

    private static async Task<string> ComputeSha256Async(string filePath)
    {
        await using var stream = File.OpenRead(filePath);
        using var sha256 = SHA256.Create();
        return Convert.ToHexStringLower(await sha256.ComputeHashAsync(stream));
    }

    private async Task<bool> ValidateModelFileAsync(string modelName, string filePath, CancellationToken ct)
    {
        if (!File.Exists(filePath)) return false;
        var source = _manifest ?? FallbackManifest;
        if (!source.TryGetValue(modelName, out var entry)) return new FileInfo(filePath).Length > 0;
        if (new FileInfo(filePath).Length != entry.Size) return false;
        ct.ThrowIfCancellationRequested();
        var hash = await ComputeSha256Async(filePath);
        ct.ThrowIfCancellationRequested();
        return string.Equals(hash, entry.Sha256, StringComparison.OrdinalIgnoreCase);
    }

    private async Task DownloadManifestAsync(string modelsDir, CancellationToken ct)
    {
        var url = "https://github.com/houdaifapes204-prog/MobileI2VConsole/releases/download/mobilei2v-models-v1/models_manifest.json";
        try
        {
            using var response = await _httpClient.GetAsync(url, ct);
            response.EnsureSuccessStatusCode();
            using var document = JsonDocument.Parse(await response.Content.ReadAsStringAsync(ct));
            var entries = new Dictionary<string, ModelManifestEntry>(StringComparer.OrdinalIgnoreCase);
            foreach (var model in document.RootElement.GetProperty("models").EnumerateObject())
            {
                var name = model.Name + ".onnx";
                entries[name] = new ModelManifestEntry(name, model.Value.GetProperty("size_bytes").GetInt64(),
                    model.Value.GetProperty("sha256").GetString() ?? "");
            }
            if (Models.All(m => entries.ContainsKey(m.Name))) _manifest = entries;
            else _manifest = FallbackManifest;
        }
        catch (OperationCanceledException) { throw; }
        catch { _manifest = FallbackManifest; }
    }
}