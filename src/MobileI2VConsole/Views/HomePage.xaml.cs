using MobileI2VConsole.ViewModels;

namespace MobileI2VConsole.Views;

public partial class HomePage : ContentPage
{
    private readonly HomeViewModel _viewModel;
    private bool _initialized;

    public HomePage(HomeViewModel viewModel)
    {
        InitializeComponent();
        _viewModel = viewModel;
        BindingContext = viewModel;
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        if (_initialized) return;
        _initialized = true;

        try
        {
            await _viewModel.InitializeAsync();
        }
        catch (Exception ex)
        {
            _initialized = false;
            System.Diagnostics.Debug.WriteLine($"Home page initialization failed: {ex}");
            await DisplayAlert("خطأ في بدء التطبيق",
                "تعذر تجهيز الصفحة. أعد فتح التطبيق، وإذا تكرر الخطأ أرسل لقطة للشاشة.",
                "حسنًا");
        }
    }
}
