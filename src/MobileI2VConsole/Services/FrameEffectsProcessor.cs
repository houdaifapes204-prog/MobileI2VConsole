namespace MobileI2VConsole.Services;

/// <summary>
/// Low-cost, deterministic finishing effects for already decoded RGBA frames.
/// These are post-processing effects, not generative scene understanding.
/// </summary>
public sealed class FrameEffectsProcessor
{
    public byte[][] Apply(byte[][] frames, PromptDirection direction, int width, int height,
        CancellationToken cancellationToken = default)
    {
        if (frames.Length == 0 || direction.Effects.Length == 0)
            return frames;

        bool warm = direction.Effects.Contains("color_grade_warm");
        bool cool = !warm && direction.Effects.Contains("color_grade_cool");
        bool vignette = direction.Effects.Contains("vignette");
        bool grain = direction.Effects.Contains("film_grain");
        int expected = checked(width * height * 4);

        for (int frameIndex = 0; frameIndex < frames.Length; frameIndex++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var pixels = frames[frameIndex];
            if (pixels.Length != expected)
                throw new InvalidDataException($"Frame {frameIndex} has {pixels.Length} bytes; expected {expected} RGBA bytes.");

            uint random = (uint)(0x9E3779B9u ^ (uint)(frameIndex + 1) * 0x85EBCA6Bu);
            for (int y = 0; y < height; y++)
            {
                float ny = (y - (height - 1) * 0.5f) / Math.Max(1f, height * 0.5f);
                for (int x = 0; x < width; x++)
                {
                    int offset = (y * width + x) * 4;
                    int red = pixels[offset];
                    int green = pixels[offset + 1];
                    int blue = pixels[offset + 2];

                    if (warm)
                    {
                        red = Math.Min(255, red + 5);
                        blue = Math.Max(0, blue - 4);
                    }
                    else if (cool)
                    {
                        red = Math.Max(0, red - 3);
                        blue = Math.Min(255, blue + 5);
                    }

                    if (vignette)
                    {
                        float nx = (x - (width - 1) * 0.5f) / Math.Max(1f, width * 0.5f);
                        float radius = Math.Clamp((nx * nx + ny * ny - 0.22f) * 0.20f, 0f, 0.14f);
                        float factor = 1f - radius;
                        red = (int)(red * factor);
                        green = (int)(green * factor);
                        blue = (int)(blue * factor);
                    }

                    if (grain)
                    {
                        // Xorshift32: repeatable fine grain without allocating noise buffers.
                        random ^= random << 13;
                        random ^= random >> 17;
                        random ^= random << 5;
                        int noise = (int)(random & 7) - 3;
                        red = Math.Clamp(red + noise, 0, 255);
                        green = Math.Clamp(green + noise, 0, 255);
                        blue = Math.Clamp(blue + noise, 0, 255);
                    }

                    pixels[offset] = (byte)red;
                    pixels[offset + 1] = (byte)green;
                    pixels[offset + 2] = (byte)blue;
                }
            }
        }

        return frames;
    }
}
