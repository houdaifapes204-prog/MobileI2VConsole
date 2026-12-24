using Microsoft.Extensions.DependencyInjection;

namespace MobileI2VConsole;

public partial class App : Application
{
    private readonly IServiceProvider _services;

    public App(IServiceProvider services)
    {
        InitializeComponent();
        _services = services;
    }

    protected override Window CreateWindow(IActivationState? activationState)
    {
        var window = new Window();
        window.Page = new StartupPage(_services, page => window.Page = page);
        return window;
    }
}

/// <summary>
/// Starts with a dependency-free page, then resolves the real Shell after the
/// first frame is visible. Managed startup failures are shown on screen instead
/// of disappearing behind the Android splash screen.
/// </summary>
internal sealed class StartupPage : ContentPage
{
    private readonly IServiceProvider _services;
    private readonly Action<Page> _showPage;
    private readonly Label _status;
    private readonly Label _details;
    private bool _started;

    public StartupPage(IServiceProvider services, Action<Page> showPage)
    {
        _services = services;
        _showPage = showPage;

        BackgroundColor = Color.FromArgb("#101522");
        _status = new Label
        {
            Text = "جاري تشغيل MobileI2V…",
            TextColor = Colors.White,
            FontSize = 20,
            HorizontalTextAlignment = TextAlignment.Center
        };
        _details = new Label
        {
            TextColor = Color.FromArgb("#FFB4AB"),
            FontSize = 12,
            LineBreakMode = LineBreakMode.WordWrap
        };

        var retry = new Button
        {
            Text = "إعادة المحاولة",
            IsVisible = false,
            BackgroundColor = Color.FromArgb("#3478C8"),
            TextColor = Colors.White
        };
        retry.Clicked += async (_, _) =>
        {
            retry.IsVisible = false;
            _details.Text = string.Empty;
            _status.Text = "إعادة تشغيل الواجهة…";
            _started = false;
            await StartMainAppAsync();
        };

        Content = new ScrollView
        {
            Content = new VerticalStackLayout
            {
                Padding = new Thickness(22),
                Spacing = 18,
                VerticalOptions = LayoutOptions.Center,
                Children = { _status, _details, retry }
            }
        };

        _retryButton = retry;
    }

    private readonly Button _retryButton;

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        if (_started) return;
        _started = true;
        await Task.Delay(250);
        await StartMainAppAsync();
    }

    private async Task StartMainAppAsync()
    {
        try
        {
            _status.Text = "جاري تجهيز الواجهة والخدمات…";
            await Task.Yield();
            var shell = _services.GetRequiredService<AppShell>();
            _showPage(shell);
        }
        catch (Exception ex)
        {
            _status.Text = "تعذر تشغيل الواجهة. هذا هو الخطأ الحقيقي:";
            _details.Text = ex.ToString();
            _retryButton.IsVisible = true;
            System.Diagnostics.Debug.WriteLine($"MobileI2V startup failure: {ex}");
        }
    }
}
