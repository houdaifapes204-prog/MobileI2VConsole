using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CommunityToolkit.Maui.Views;
using MobileI2VConsole.Models;

namespace MobileI2VConsole.ViewModels;

[QueryProperty(nameof(VideoPath), "VideoPath")]
public partial class ResultViewModel : ObservableObject
{
    [ObservableProperty]
    private string? videoPath;

    [ObservableProperty]
    private MediaSource? videoSource;

    public ResultViewModel()
    {
    }

    partial void OnVideoPathChanged(string? value)
    {
        if (!string.IsNullOrEmpty(value) && File.Exists(value))
        {
            VideoSource = MediaSource.FromFile(value);
        }
    }

    [RelayCommand]
    private async Task ShareVideoAsync()
    {
        if (string.IsNullOrEmpty(VideoPath) || !File.Exists(VideoPath))
        {
            await Shell.Current.DisplayAlert("خطأ", "ملف الفيديو غير موجود.", "حسناً");
            return;
        }

        await Share.Default.RequestAsync(new ShareFileRequest
        {
            Title = "مشاركة الفيديو",
            File = new ShareFile(VideoPath)
        });
    }

    [RelayCommand]
    private async Task SaveToGalleryAsync()
    {
        if (string.IsNullOrWhiteSpace(VideoPath) || !File.Exists(VideoPath))
        {
            await Shell.Current.DisplayAlert("خطأ", "ملف الفيديو غير موجود.", "حسناً");
            return;
        }

        try
        {
#if ANDROID
            var resolver = Android.App.Application.Context.ContentResolver
                ?? throw new InvalidOperationException("خدمة تخزين الوسائط غير متاحة.");
            var fileName = $"MobileI2V_{DateTime.Now:yyyyMMdd_HHmmss}.mp4";

            if (Android.OS.Build.VERSION.SdkInt >= Android.OS.BuildVersionCodes.Q)
            {
                var values = new Android.Content.ContentValues();
                values.Put(Android.Provider.MediaStore.IMediaColumns.DisplayName, fileName);
                values.Put(Android.Provider.MediaStore.IMediaColumns.MimeType, "video/mp4");
                values.Put(Android.Provider.MediaStore.IMediaColumns.RelativePath,
                    Android.OS.Environment.DirectoryMovies + "/MobileI2V");
                values.Put(Android.Provider.MediaStore.IMediaColumns.IsPending, 1);

                var uri = resolver.Insert(Android.Provider.MediaStore.Video.Media.ExternalContentUri, values)
                    ?? throw new InvalidOperationException("تعذّر إنشاء ملف الفيديو في المعرض.");

                try
                {
                    using var input = File.OpenRead(VideoPath);
                    using var output = resolver.OpenOutputStream(uri)
                        ?? throw new InvalidOperationException("تعذّر فتح ملف الحفظ.");
                    await input.CopyToAsync(output);
                    values.Clear();
                    values.Put(Android.Provider.MediaStore.IMediaColumns.IsPending, 0);
                    resolver.Update(uri, values, null, null);
                }
                catch
                {
                    resolver.Delete(uri, null, null);
                    throw;
                }
            }
            else
            {
#pragma warning disable CA1416
                var movies = Android.OS.Environment.GetExternalStoragePublicDirectory(
                    Android.OS.Environment.DirectoryMovies)?.AbsolutePath
                    ?? throw new InvalidOperationException("مجلد Movies غير متاح.");
                var folder = Path.Combine(movies, "MobileI2V");
                Directory.CreateDirectory(folder);
                File.Copy(VideoPath, Path.Combine(folder, fileName), overwrite: true);
#pragma warning restore CA1416
            }

            await Shell.Current.DisplayAlert("تم الحفظ",
                "تم حفظ الفيديو في المعرض داخل مجلد Movies/MobileI2V.", "حسناً");
#else
            await Shell.Current.DisplayAlert("غير مدعوم",
                "حفظ الفيديو في المعرض متاح على Android فقط.", "حسناً");
#endif
        }
        catch (Exception ex)
        {
            await Shell.Current.DisplayAlert("خطأ",
                $"تعذّر حفظ الفيديو: {ex.Message}", "حسناً");
        }
    }

    [RelayCommand]
    private async Task GenerateNewAsync()
    {
        await Shell.Current.GoToAsync("//home");
    }
}
