using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace MobileI2VConsole.Services;

/// <summary>
/// Deterministic, offline prompt-intent parser. This is a small project-owned
/// rules engine, not a neural language model and not a substitute for trained
/// text conditioning in the video denoiser.
/// </summary>
public sealed class PromptDirector
{
    public PromptDirection Analyze(string? prompt)
    {
        var normalized = Normalize(prompt ?? string.Empty);
        var clauses = Regex.Split(normalized, @"[.!?،؛;\n]+")
            .Select(x => x.Trim())
            .Where(x => x.Length > 0)
            .Take(12)
            .ToArray();

        var motionGroups = new Dictionary<string, string[]>
        {
            ["slow_camera_push"] = ["slow push in", "push in", "zoom in", "camera moves closer", "camera approaches", "تقرب الكاميرا", "الكاميرا تقترب", "الكاميرا تقرب", "الكاميرا تتقدم", "تقريب الكاميرا", "زوم للداخل", "زوم ان", "rapprochement caméra"],
            ["camera_pull_back"] = ["pull back", "zoom out", "camera moves away", "الكاميرا تبتعد", "ابتعاد الكاميرا", "رجوع الكاميرا", "dézoom"],
            ["pan_left"] = ["pan left", "move left", "لليسار", "تحرك يسارا", "دور لليسار", "vers la gauche"],
            ["pan_right"] = ["pan right", "move right", "لليمين", "تحرك يمينا", "دور لليمين", "vers la droite"],
            ["orbit"] = ["orbit", "circle around", "دور حول", "تدور حول", "caméra orbitale"],
            ["tilt"] = ["tilt up", "tilt down", "رفع الكاميرا", "خفض الكاميرا", "انظر للأعلى", "انظر للأسفل"],
            ["subject_walk"] = ["walk", "walking", "person walks", "الشخص يمشي", "يمشي", "تمشي", "يمشيو", "مارش", "marche"],
            ["subject_run"] = ["run", "running", "person runs", "الشخص يركض", "يركض", "تجري", "يجري", "court"],
            ["wind_motion"] = ["wind", "breeze", "leaves sway", "الريح", "الرياح", "نسيم", "الأوراق تتحرك", "vent"],
            ["water_motion"] = ["waves", "water flows", "موج", "الأمواج", "الماء يجري", "الماء يتحرك", "vagues"],
            ["static"] = ["static shot", "locked camera", "بدون حركة", "ثابت", "caméra fixe"]
        };
        var motions = MatchAll(normalized, motionGroups);
        var motion = motions.FirstOrDefault();

        var camera = BestMatch(normalized, new Dictionary<string, string[]>
        {
            ["close_up"] = ["close up", "close-up", "لقطة قريبة", "مقربة", "gros plan"],
            ["wide_shot"] = ["wide shot", "long shot", "لقطة واسعة", "مشهد واسع", "plan large"],
            ["tracking"] = ["tracking shot", "follow shot", "تتبع", "الكاميرا تتبع", "travelling"],
            ["handheld"] = ["handheld", "كاميرا يدوية", "اهتزاز خفيف", "caméra portée"],
            ["aerial"] = ["drone", "aerial view", "من الأعلى", "لقطة جوية", "vue aérienne"]
        });

        var lighting = BestMatch(normalized, new Dictionary<string, string[]>
        {
            ["golden_hour"] = ["golden hour", "sunset", "sunrise", "الغروب", "الشروق", "الساعة الذهبية", "coucher de soleil"],
            ["night"] = ["night", "dark", "ليل", "ليلا", "ظلام", "nuit"],
            ["daylight"] = ["daylight", "bright day", "نهار", "ضوء النهار", "journée"],
            ["neon"] = ["neon", "أضواء نيون", "نيون", "néon"],
            ["soft"] = ["soft light", "diffused light", "إضاءة ناعمة", "ضوء ناعم", "lumière douce"],
            ["dramatic"] = ["dramatic lighting", "high contrast", "إضاءة درامية", "تباين قوي", "éclairage dramatique"]
        });

        var effects = MatchAll(normalized, new Dictionary<string, string[]>
        {
            ["color_grade_warm"] = ["warm colors", "warm tone", "ألوان دافئة", "لون دافئ"],
            ["color_grade_cool"] = ["cool colors", "blue tone", "ألوان باردة", "لون بارد"],
            ["vignette"] = ["vignette", "dark edges", "تغميق الأطراف"],
            ["subtle_glow"] = ["glow", "bloom", "توهج", "وهج خفيف"],
            ["slow_motion"] = ["slow motion", "slowmo", "بطيء الحركة", "حركة بطيئة"],
            ["film_grain"] = ["film grain", "grain", "تحبب سينمائي", "حبيبات الفيلم"]
        });

        var seconds = ParseDuration(normalized);
        return new PromptDirection
        {
            OriginalPrompt = prompt ?? string.Empty,
            NormalizedPrompt = normalized,
            Clauses = clauses,
            Motion = motion,
            Motions = motions,
            Camera = camera,
            Lighting = lighting,
            Effects = effects,
            RequestedSeconds = Math.Clamp(seconds ?? 5, 1, 5),
            ParserVersion = "0.1-rules",
            IsAmbiguous = motion is null && camera is null && lighting is null && effects.Length == 0
        };
    }

    private static string Normalize(string value)
    {
        var decomposed = value.Normalize(NormalizationForm.FormD);
        var builder = new StringBuilder(decomposed.Length);
        foreach (var c in decomposed)
        {
            var category = CharUnicodeInfo.GetUnicodeCategory(c);
            if (category is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark)
                continue;
            builder.Append(char.ToLowerInvariant(c));
        }
        return Regex.Replace(builder.ToString().Normalize(NormalizationForm.FormC), @"\s+", " ").Trim();
    }

    private static string? BestMatch(string text, IReadOnlyDictionary<string, string[]> groups)
    {
        foreach (var group in groups)
            if (group.Value.Any(term => text.Contains(term, StringComparison.Ordinal)))
                return group.Key;
        return null;
    }

    private static string[] MatchAll(string text, IReadOnlyDictionary<string, string[]> groups) =>
        groups.Where(group => group.Value.Any(term => text.Contains(term, StringComparison.Ordinal)))
            .Select(group => group.Key).ToArray();

    private static int? ParseDuration(string text)
    {
        var match = Regex.Match(text, @"(?<n>\d{1,2})\s*(?:s|sec|secs|second|seconds|ثواني|ثانية)");
        if (match.Success && int.TryParse(match.Groups["n"].Value, out var value))
            return value;
        if (text.Contains("five seconds", StringComparison.Ordinal) || text.Contains("خمس ثواني", StringComparison.Ordinal))
            return 5;
        if (text.Contains("four seconds", StringComparison.Ordinal) || text.Contains("أربع ثواني", StringComparison.Ordinal))
            return 4;
        if (text.Contains("three seconds", StringComparison.Ordinal) || text.Contains("ثلاث ثواني", StringComparison.Ordinal))
            return 3;
        return null;
    }
}

public sealed record PromptDirection
{
    public string OriginalPrompt { get; init; } = string.Empty;
    public string NormalizedPrompt { get; init; } = string.Empty;
    public string[] Clauses { get; init; } = [];
    public string? Motion { get; init; }
    public string[] Motions { get; init; } = [];
    public string? Camera { get; init; }
    public string? Lighting { get; init; }
    public string[] Effects { get; init; } = [];
    public int RequestedSeconds { get; init; } = 5;
    public string ParserVersion { get; init; } = "0.1-rules";
    public bool IsAmbiguous { get; init; }
}
