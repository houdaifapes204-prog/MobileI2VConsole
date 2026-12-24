using MobileI2VConsole.Views;

namespace MobileI2VConsole;

public partial class AppShell : Shell
{
    public AppShell(HomePage homePage)
    {
        InitializeComponent();

        // Build the root page through MAUI's DI container. A XAML DataTemplate
        // would call HomePage's parameterless constructor, but HomePage uses DI.
        Items.Add(new ShellContent
        {
            Title = "MobileI2V",
            Route = "home",
            Content = homePage
        });

        Routing.RegisterRoute("generation", typeof(GenerationPage));
        Routing.RegisterRoute("result", typeof(ResultPage));
    }
}
