// SPDX-License-Identifier: GPL-3.0-only
// Texture transforms adapted from Bounding Box Software's Materialize shaders.
#include "material.h"
#include "color_apply_gl.h"
#include "color_blur_gl.h"
#include "alignment_gl.h"
#include "height_compute.h"
#include "normal_bands_gl.h"
#include "normal_height.h"
#include "occlusion.h"
#include "parallel_rows.h"
#include "preview_texture.h"
#include "tile_compute.h"

#include <QColor>
#include <QFloat16>
#include <QJsonArray>
#include <QVector2D>
#include <QVector3D>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <type_traits>

namespace materialize {
namespace {

using Vec = QVector3D;
constexpr float pi = std::numbers::pi_v<float>;

const std::array<MapInfo, index(Map::Count)> maps = {{
    {"diffuseOriginal", "Source Diffuse", "diffuseMapOriginalPath"},
    {"diffuse", "Diffuse / Base Color", "diffuseMapPath"},
    {"height", "Height", "heightMapPath"},
    {"normal", "Normal", "normalMapPath"},
    {"metallic", "Metallic", "metallicMapPath"},
    {"smoothness", "Smoothness", "smoothnessMapPath"},
    {"roughness", "Roughness", "roughnessMapPath"},
    {"edge", "Edge", "edgeMapPath"},
    {"ao", "Ambient Occlusion", "aoMapPath"},
    {"property", "Property (RGB)", "propertyMapPath"},
}};

Parameter number(const char *key, const char *label, double initial,
                 double minimum, double maximum, double step = 0.01)
{
    return {key, label, initial, minimum, maximum, step, {}};
}

Parameter toggle(const char *key, const char *label, bool initial)
{
    return {key, label, initial, 0, 1, 1, {}};
}

Parameter color(const QString &key, const QString &label)
{
    return {key, label, sampleColorSetting({0, 0, 0, 1}), 0, 1, 1, {}};
}

Parameter sampleUv(const QString &key)
{
    return {key, {}, QJsonObject{{"x", 0}, {"y", 0}}, 0, 1, 1, {}};
}

Parameter choice(const char *key, const char *label, const char *initial, QStringList choices)
{
    return {key, label, initial, 0, 1, 1, std::move(choices)};
}

void levels(std::vector<Parameter> &list, double contrast = 1, double minimumContrast = 0)
{
    list.push_back(number("FinalContrast", "Contrast", contrast, minimumContrast, 12));
    list.push_back(number("FinalBias", "Bias", 0, -1, 1));
}

void bands(std::vector<Parameter> &list, const std::array<double, 7> &weights, bool contrast = false)
{
    for (int band = 0; band < 7; ++band) {
        const QString prefix = QStringLiteral("Blur%1").arg(band);
        const QString label = QStringLiteral("Band %1").arg(band + 1);
        list.push_back({prefix + "Weight", label + " weight", weights[band], 0, 2, 0.01, {}});
        if (contrast)
            list.push_back({prefix + "Contrast", label + " contrast", 1.0, -5, 5, 0.01, {}});
    }
}

void colorMask(std::vector<Parameter> &list, const QString &suffix)
{
    const QString label = suffix.isEmpty() ? QString() : QStringLiteral("Sample %1 ").arg(suffix);
    list.push_back({"HueWeight" + suffix, label + "hue weight", 1.0, 0, 2, 0.01, {}});
    list.push_back({"SatWeight" + suffix, label + "saturation weight", 0.5, 0, 2, 0.01, {}});
    list.push_back({"LumWeight" + suffix, label + "lightness weight", 0.2, 0, 2, 0.01, {}});
    list.push_back({"MaskLow" + suffix, label + "mask low", 0.0, 0, 1, 0.01, {}});
    list.push_back({"MaskHigh" + suffix, label + "mask high", 1.0, 0, 1, 0.01, {}});
}

void samples(std::vector<Parameter> &list, bool height)
{
    list.push_back(number("BlurSize", "Color mask blur", 0, 0, 100, 1));
    for (int sample = 1; sample <= 2; ++sample) {
        const QString suffix = QString::number(sample);
        const QString label = QStringLiteral("Sample %1").arg(sample);
        list.push_back({"UseSample" + suffix, "Use " + label.toLower(), false, 0, 1, 1, {}});
        list.push_back(color("SampleColor" + suffix, label + " color"));
        list.push_back(sampleUv("SampleUV" + suffix));
        list.push_back({(QStringLiteral("Sample") + suffix) + (height ? "Height" : "Smoothness"),
                        label + (height ? " height" : " smoothness"), sample == 1 ? 0.5 : 0.3,
                        0, 1, 0.01, {}});
        colorMask(list, suffix);
    }
}

const auto tools = [] {
    std::array<ToolInfo, index(Tool::Count)> table = {{
        {"diffuse", "Edit Diffuse", Map::Diffuse, {
            number("AvgColorBlurSize", "Average Color Blur Size", 50, 1, 400, 1),
            number("BlurSize", "Overlay Blur Size", 20, 1, 200, 1),
            number("BlurContrast", "Overlay Blur Contrast", 0, -1, 2),
            number("LightMaskPow", "Light Mask Power", 0.5, 0, 1),
            number("LightPow", "Remove Light", 0, 0, 1),
            number("DarkMaskPow", "Shadow Mask Power", 0.5, 0, 1),
            number("DarkPow", "Remove Shadow", 0, 0, 1),
            number("HotSpot", "Hot Spot Removal", 0, 0, 1),
            number("DarkSpot", "Dark Spot Removal", 0, 0, 1),
            number("FinalContrast", "Final Contrast", 1, -2, 12),
            number("FinalBias", "Final Bias", 0, -1, 1),
            number("ColorLerp", "Keep Original Color", 0.5, 0, 1),
            number("Saturation", "Saturation", 1, 0, 2),
        }},
        {"height", "Height from Diffuse", Map::Height, {
            toggle("useOriginalDiffuse", "Use source diffuse", false),
            toggle("useNormal", "Use normal map", false),
            toggle("Invert", "Invert height", false),
            number("FinalGain", "Gain", 0, -1, 1),
            number("SampleBlend", "Color sample blend", 0.5, 0, 1),
        }},
        {"normalHeight", "Height from Normal", Map::Height, {
            number("Spread", "Spread", 50, 1, 300),
            number("SpreadBoost", "Spread boost", 1, 0.1, 5),
            number("FinalGain", "Gain", 0, -1, 1),
            toggle("Invert", "Invert height", false),
        }},
        {"normal", "Normal from Height / Diffuse", Map::Normal, {
            number("Blur0Contrast", "Height strength", 20, 0, 100, 0.5),
            toggle("UseDiffuse", "Shape from Diffuse", true),
            number("ShapeRecognition", "Diffuse shape influence", 0, 0, 1),
            number("LightRotation", "Diffuse light angle", 0, -180, 180, 1),
            number("SlopeBlur", "Diffuse shape blur", 50, 1, 400, 1),
            number("ShapeBias", "Diffuse shape bias", 0.5, 0, 1),
            number("Angularity", "Angularity", 0, 0, 1),
            number("AngularIntensity", "Angular intensity", 0.5, 0, 1),
            number("FinalContrast", "Final strength", 5, 0, 12),
        }},
        {"metallic", "Metallic from Diffuse", Map::Metallic, {
            toggle("useAdjustedDiffuse", "Use edited diffuse", false),
            toggle("UseColor", "Match a metal color", true),
            color("MetalColor", "Metal color"),
            sampleUv("SampleUV"),
            number("BaseMetallic", "Base metallic", 0, 0, 1),
            number("BlurSize", "Color mask blur", 0, 0, 100, 1),
            number("OverlayBlurSize", "Detail blur", 30, 1, 200, 1),
            number("BlurOverlay", "High Pass Overlay", 1, -10, 10),
            number("FinalContrast", "Final Contrast", 1, -2, 12),
            number("FinalBias", "Final Bias", 0, -1, 1),
        }},
        {"smoothness", "Smoothness from Diffuse", Map::Smoothness, {
            toggle("useAdjustedDiffuse", "Use edited diffuse", false),
            number("BaseSmoothness", "Base smoothness", 0.1, 0, 1),
            number("MetalSmoothness", "Metal smoothness", 0.7, 0, 1),
            number("OverlayBlurSize", "Detail blur", 30, 1, 200, 1),
            number("BlurOverlay", "High Pass Overlay", 3, -10, 10),
            number("FinalContrast", "Final Contrast", 1, -2, 12),
            number("FinalBias", "Final Bias", 0, -1, 1),
            toggle("IsolateSample1", "Isolate Mask", false),
            toggle("IsolateSample2", "Isolate Mask", false),
        }},
        {"roughness", "Roughness from Smoothness", Map::Roughness, {}},
        {"edge", "Edge from Normal", Map::Edge, {
            number("Blur0Contrast", "Pre Contrast", 1, 0, 8),
            number("EdgeAmount", "Edge Amount", 1, 0, 5),
            number("CreviceAmount", "Crevice Amount", 1, 0, 5),
            number("Pinch", "Pinch", 1, 0.1, 10),
            number("Pillow", "Pillow", 1, 0.1, 5),
            number("FinalContrast", "Final Contrast", 1, 0, 30),
            number("FinalBias", "Final Bias", 0, -1, 1),
        }},
        {"ao", "Occlusion from Normal / Height", Map::Occlusion, {
            number("Spread", "AO pixel Spread", 50, 1, 300),
            number("Depth", "Pixel Depth", 100, 0, 500),
            number("Blend", "Blend Normal AO and Depth AO", 1, 0, 1),
            number("FinalContrast", "AO Power", 1, 0, 12),
            number("FinalBias", "AO Bias", 0, -1, 1),
        }},
        {"seamless", "Tile Maps", Map::Count, {
            choice("Technique", "Technique", "Overlap", {"Overlap", "Splat"}),
            choice("SizeX", "New Texture Size X", "2048", {"Source", "512", "1024", "2048", "4096"}),
            choice("SizeY", "New Texture Size Y", "2048", {"Source", "512", "1024", "2048", "4096"}),
            number("Falloff", "Edge Falloff", 0.1, 0.01, 1),
            number("OverlapX", "Overlap X", 0.20, 0, 1),
            number("OverlapY", "Overlap Y", 0.20, 0, 1),
            number("SplatRotation", "Splat Rotation", 0, 0, 1),
            number("SplatRotationRandom", "Splat Random Rotation", 0.25, 0, 1),
            number("SplatScale", "Splat Scale", 1, 0.5, 2),
            number("SplatWobble", "Splat Wobble Amount", 0.2, 0, 1),
            number("SplatRandomize", "Splat Randomize", 0, 0, 1),
            number("PreviewTiling", "Texture Tiling", 1, 0.1, 5),
            number("PreviewOffsetX", "Texture Offset X", 0, -1, 1),
            number("PreviewOffsetY", "Texture Offset Y", 0, -1, 1),
            toggle("UseHeight", "Use height to blend", true),
        }},
        {"align", "Align Textures", Map::Count, {
            choice("PreviewMap", "Preview Map", "diffuseOriginal",
                {"diffuseOriginal", "diffuse", "height", "normal", "metallic", "smoothness", "edge", "ao",
                 "roughness", "property"}),
            number("OffsetX", "Horizontal offset", 0, -1, 1),
            number("OffsetY", "Vertical offset", 0, -1, 1),
            number("Rotation", "Rotation", 0, -180, 180, 1),
            number("ScaleX", "Horizontal scale", 1, 0.1, 4),
            number("ScaleY", "Vertical scale", 1, 0.1, 4),
            number("PerspectiveX", "Horizontal perspective", 0, -5, 5),
            number("PerspectiveY", "Vertical perspective", 0, -5, 5),
            number("Lens", "Lens correction", 0, -1, 1),
            number("TopLeftX", "Top-left X", 0, -1, 2),
            number("TopLeftY", "Top-left Y", 0, -1, 2),
            number("TopRightX", "Top-right X", 1, -1, 2),
            number("TopRightY", "Top-right Y", 0, -1, 2),
            number("BottomLeftX", "Bottom-left X", 0, -1, 2),
            number("BottomLeftY", "Bottom-left Y", 1, -1, 2),
            number("BottomRightX", "Bottom-right X", 1, -1, 2),
            number("BottomRightY", "Bottom-right Y", 1, -1, 2),
        }},
        {"pack", "Pack RGB Properties", Map::Property, {}},
    }};
    auto &height = table[index(Tool::Height)].parameters;
    levels(height, 1.5, -10);
    bands(height, {0.15, 0.19, 0.3, 0.5, 0.7, 0.9, 1}, true);
    samples(height, true);
    height.push_back(toggle("IsolateSample1", "Isolate Mask", false));
    height.push_back(toggle("IsolateSample2", "Isolate Mask", false));
    levels(table[index(Tool::NormalHeight)].parameters, 1.5, -10);
    bands(table[index(Tool::Normal)].parameters, {0.3, 0.35, 0.5, 0.8, 1, 0.95, 0.8});
    auto &metal = table[index(Tool::Metallic)].parameters;
    colorMask(metal, {});
    auto &smooth = table[index(Tool::Smoothness)].parameters;
    samples(smooth, false);
    auto &edge = table[index(Tool::Edge)].parameters;
    bands(edge, {1, 0.5, 0.3, 0.5, 0.7, 0.7, 0.3});

    QStringList channels = {"None", "Height", "Metallic", "Smoothness", "Roughness",
                            "Edge", "Ao", "AoEdge"};
    table[index(Tool::Pack)].parameters = {
        choice("propRed", "Red", "None", channels),
        choice("propGreen", "Green", "None", channels),
        choice("propBlue", "Blue", "None", channels),
    };
    return table;
}();

float number(const QJsonObject &p, const QString &key)
{
    return static_cast<float>(p.value(key).toDouble());
}

float saturate(float value) { return std::clamp(value, 0.0f, 1.0f); }
float luminance(Vec color) { return Vec::dotProduct(color, {0.3f, 0.5f, 0.2f}); }
float dot(Vec a, Vec b) { return Vec::dotProduct(a, b); }
Vec uniform(float v) { return {v, v, v}; }
Vec multiply(Vec a, Vec b) { return {a.x()*b.x(), a.y()*b.y(), a.z()*b.z()}; }
Vec clipped(Vec v) { return {saturate(v.x()), saturate(v.y()), saturate(v.z())}; }
float fraction(float n) { return n - std::floor(n); }
int wrap(int n, int count)
{
    // Keep the common in-range and single-wrap texel cases off the integer remainder path.
    if (n >= 0 && n < count)
        return n;
    if (n < 0) {
        n += count;
        if (n >= 0)
            return n;
    } else {
        n -= count;
        if (n < count)
            return n;
    }
    const int remainder = n % count;
    return remainder < 0 ? remainder + count : remainder;
}

template<class T>
T mix(T a, T b, float t) { return a + (b - a) * t; }

float smooth(float low, float high, float v)
{
    if (high <= low)
        return v >= low ? 1.0f : 0.0f;
    const float t = saturate((v - low) / (high - low));
    return t * t * (3 - 2 * t);
}

struct GridAxisSample {
    int first, second;
    float fraction;
};

GridAxisSample gridAxisSample(int index, int length, float fraction)
{
    const int first = wrap(index, length);
    return {first, first + 1 == length ? 0 : first + 1, fraction};
}

GridAxisSample gridAxisSample(float coordinate, int length)
{
    const int index = std::floor(coordinate);
    return gridAxisSample(index, length, coordinate - index);
}

#if defined(__SSE2__)
GridAxisSample fixedGridAxisSample(int fixed, int length)
{
    return gridAxisSample(fixed >> 8, length, (fixed & 255) * (1.0f / 256.0f));
}
#endif

template<typename Pixel>
auto sampleGrid(GridAxisSample column, GridAxisSample row, const Pixel &pixel)
{
    return mix(mix(pixel(column.first, row.first), pixel(column.second, row.first), column.fraction),
        mix(pixel(column.first, row.second), pixel(column.second, row.second), column.fraction), row.fraction);
}

template<typename Pixel>
auto sampleGrid(QSize size, float x, float y, const Pixel &pixel)
{
    return sampleGrid(gridAxisSample(x, size.width()), gridAxisSample(y, size.height()), pixel);
}

template<class T>
struct Grid {
    int width;
    int height;
    std::vector<T> pixels;

    explicit Grid(QSize size)
        : width(size.width()), height(size.height()), pixels(std::size_t(width) * height) {}
    QSize size() const { return {width, height}; }
    const T *line(int y) const { return pixels.data() + std::size_t(y) * width; }
    T *line(int y) { return pixels.data() + std::size_t(y) * width; }
    T at(int x, int y) const { return line(wrap(y, height))[wrap(x, width)]; }
    T sample(float x, float y) const
    {
        return sampleGrid(size(), x, y, [&](int column, int row) { return line(row)[column]; });
    }
    T uv(float u, float v) const
    {
        return sample(fraction(u) * width - 0.5f, fraction(v) * height - 0.5f);
    }
    T d3dSample(float x, float y) const
    {
#if defined(__SSE2__)
        // The rounded texel already contains both parts of each linear sample.
        const auto texel = fixedLinearTexel(x, y);
        const int fixedX = _mm_cvtsi128_si32(texel);
        const int fixedY = _mm_cvtsi128_si32(_mm_srli_si128(texel, sizeof(int)));
        return sampleGrid(fixedGridAxisSample(fixedX, width), fixedGridAxisSample(fixedY, height),
            [&](int column, int row) { return line(row)[column]; });
#else
        const auto texel = snapLinearTexel(QVector2D(x, y));
        return sample(texel.x(), texel.y());
#endif
    }
    T d3dUv(float u, float v) const
    {
        return d3dSample(u * width - 0.5f, v * height - 0.5f);
    }
    T d3dClampedUv(float u, float v) const
    {
        const auto texel = snapLinearTexel(QVector2D(u * width - 0.5f, v * height - 0.5f));
        return sample(std::clamp(texel.x(), 0.0f, float(width - 1)),
            std::clamp(texel.y(), 0.0f, float(height - 1)));
    }
};

template<class T, typename Fn>
Grid<T> grid(QSize size, Fn compute)
{
    Grid<T> result(size);
    rows(size, [&](int y) {
        T *line = result.line(y);
        for (int x = 0; x < size.width(); ++x)
            line[x] = compute(x, y);
    });
    return result;
}

Grid<Vec> rgb(const QImage &image)
{
    const QImage source = image.convertToFormat(QImage::Format_RGB32);
    return grid<Vec>(source.size(), [&](int x, int y) {
        const QRgb c = reinterpret_cast<const QRgb *>(source.constScanLine(y))[x];
        return Vec(qRed(c), qGreen(c), qBlue(c)) / 255.0f;
    });
}

Grid<Vec> rgbPreserving16Bits(const QImage &image)
{
    if (!has16BitChannels(image.format()))
        return rgb(image);
    return grid<Vec>(image.size(), [&](int x, int y) {
        const auto color = image.pixelColor(x, y);
        return Vec(color.redF(), color.greenF(), color.blueF());
    });
}

Grid<float> gray(const QImage &image, bool preserveColorPrecision = false)
{
    if (image.format() == QImage::Format_Grayscale16) {
        return grid<float>(image.size(), [&](int x, int y) {
            return reinterpret_cast<const quint16 *>(image.constScanLine(y))[x] / 65535.0f;
        });
    }
    if (preserveColorPrecision && has16BitChannels(image.format())) {
        return grid<float>(image.size(), [&](int x, int y) {
            const auto color = image.pixelColor(x, y);
            return luminance(Vec(color.redF(), color.greenF(), color.blueF()));
        });
    }
    const QImage source = image.convertToFormat(QImage::Format_RGB32);
    return grid<float>(source.size(), [&](int x, int y) {
        const QRgb c = reinterpret_cast<const QRgb *>(source.constScanLine(y))[x];
        return luminance(Vec(qRed(c), qGreen(c), qBlue(c))) / 255.0f;
    });
}

Grid<Vec> decodeNormals(Grid<Vec> source, bool directX)
{
    rows(source.size(), [&](int y) {
        for (int x = 0; x < source.width; ++x) {
            Vec &pixel = source.line(y)[x];
            pixel = pixel * 2 - uniform(1);
            if (directX)
                pixel.setY(-pixel.y());
        }
    });
    return source;
}

int byte(float value) { return static_cast<int>(saturate(value) * 255 + 0.5f); }

int renderTargetByte(float value)
{
    // The tile passes write to an eight-bit UNORM render target with ties rounded to even.
    const float scaled = saturate(value) * 255;
    const int lower = static_cast<int>(scaled);
    const float part = scaled - lower;
    return lower + (part > 0.5f || (part == 0.5f && lower % 2 != 0));
}

template<int (*encode)(float) = byte, typename Fn>
QImage rgbImage(QSize size, Fn compute, const std::atomic_bool *cancel = nullptr, int work = 1)
{
    QImage image(size, QImage::Format_RGB32);
    if (image.isNull())
        throw Error("Could not allocate the output image.");
    uchar *bits = image.bits();
    const auto stride = image.bytesPerLine();
    rows(size, [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        auto *line = reinterpret_cast<QRgb *>(bits + stride * y);
        for (int x = 0; x < size.width(); ++x) {
            const Vec c = compute(x, y);
            line[x] = qRgb(encode(c.x()), encode(c.y()), encode(c.z()));
        }
    }, work, work > 1 ? &mapFilterPool() : nullptr);
    return image;
}

template<int (*encode)(float) = byte, typename Fn>
QImage grayImage(QSize size, Fn compute, bool highPrecision = false,
    const std::atomic_bool *cancel = nullptr, int work = 1)
{
    QImage image(size, highPrecision ? QImage::Format_Grayscale16 : QImage::Format_Grayscale8);
    if (image.isNull())
        throw Error("Could not allocate the output image.");
    uchar *bits = image.bits();
    const auto stride = image.bytesPerLine();
    rows(size, [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        uchar *line = bits + stride * y;
        for (int x = 0; x < size.width(); ++x) {
            if (highPrecision)
                reinterpret_cast<quint16 *>(line)[x] = saturate(compute(x, y)) * 65535 + 0.5f;
            else
                line[x] = encode(compute(x, y));
        }
    }, work, work > 1 ? &mapFilterPool() : nullptr);
    return image;
}

struct HeightMaps {
    QImage image;
    std::shared_ptr<HeightField> detail;
};

void setHeightResult(Material &material, Tool tool, const QJsonObject &settings, HeightMaps maps)
{
    const bool fromNormal = tool == Tool::NormalHeight;
    auto &other = material.settings[index(fromNormal ? Tool::Height : Tool::NormalHeight)];
    if (fromNormal)
        other.insert("useNormal", true);
    for (const auto *key : {"FinalGain", "FinalContrast", "FinalBias", "Invert"})
        other.insert(key, settings.value(key));
    material.setMap(Map::Height, std::move(maps.image));
    material.setDetailHeight(std::move(maps.detail));
}

template<typename Fn>
HeightMaps heightMaps(QSize size, Fn compute, const std::atomic_bool *cancel, int work)
{
    QImage image(size, QImage::Format_Grayscale8);
    if (image.isNull())
        throw Error("Could not allocate the height map.");
    auto detail = std::make_shared<HeightField>(HeightField{size,
        std::vector<qfloat16>(std::size_t(size.width()) * size.height())});
    auto *bits = image.bits();
    const auto stride = image.bytesPerLine();
    rows(size, [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        auto *line = bits + stride * y;
        auto *half = detail->samples.data() + std::size_t(y) * size.width();
        for (int x = 0; x < size.width(); ++x) {
            const float value = compute(x, y);
            line[x] = byte(value);
            half[x] = qfloat16(value);
        }
    }, work, work > 1 ? &mapFilterPool() : nullptr);
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw Error("Map preview canceled.");
    return {std::move(image), std::move(detail)};
}

void checkMapPreview(const std::atomic_bool *cancel)
{
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw Error("Map preview canceled.");
}

float roundHalf(float value) { return float(qfloat16(value)); }

Vec roundHalf(Vec value)
{
    return {roundHalf(value.x()), roundHalf(value.y()), roundHalf(value.z())};
}

struct BlurTap {
    int offset;
    float fraction;
    float weight;
};

std::vector<BlurTap> blurTaps(float spread, int radius, float *inverseTotal = nullptr, bool d3dSampling = false)
{
    std::vector<BlurTap> taps;
    float total = 0;
    for (int i = 1 - radius; i < radius; ++i) {
        const float offset = d3dSampling ? snapLinearTexel(i * spread) : i * spread;
        const float weight = 0.5f + 0.5f * std::cos(pi * i / radius);
        taps.push_back({static_cast<int>(std::floor(offset)), fraction(offset), weight});
        total += weight;
    }
    if (inverseTotal) {
        *inverseTotal = 1 / total;
    } else {
        for (auto &tap : taps)
            tap.weight /= total;
    }
    return taps;
}

enum class BlurNormalization { TapWeights, FinalSum };
enum class BlurStorage { Float, Half, Byte };

template<class T>
void addBlurSpan(T *destination, const T *source, int count, float weight)
{
    for (int x = 0; x < count; ++x)
        destination[x] += source[x] * weight;
}

template<class T>
void accumulateIntegerBlurRow(const T *input, T *output, int width, const std::vector<BlurTap> &taps)
{
    for (const auto &tap : taps) {
        const int count = width - tap.offset;
        addBlurSpan(output, input + tap.offset, count, tap.weight);
        addBlurSpan(output + count, input, tap.offset, tap.weight);
    }
}

template<class T>
void accumulateIntegerBlur(const Grid<T> &input, T *line, int y, bool horizontal,
    const std::vector<BlurTap> &taps)
{
    if (horizontal) {
        accumulateIntegerBlurRow(input.line(y), line, input.width, taps);
        return;
    }
    for (const auto &tap : taps) {
        const int row = y + tap.offset;
        addBlurSpan(line, input.line(row < input.height ? row : row - input.height), input.width, tap.weight);
    }
}

float blurByte(float value) { return byte(value) / 255.0f; }
Vec blurByte(Vec value) { return {blurByte(value.x()), blurByte(value.y()), blurByte(value.z())}; }

// Precompute the wrapped sample indices for each raised-cosine blur pass.
template<class T>
Grid<T> blurAxis(const Grid<T> &input, float spread, int radius, bool horizontal,
    BlurStorage storage = BlurStorage::Float, const std::atomic_bool *cancel = nullptr,
    BlurNormalization normalization = BlurNormalization::TapWeights, bool d3dSampling = false)
{
    checkMapPreview(cancel);
    float inverseTotal = 1;
    auto taps = blurTaps(spread, radius, normalization == BlurNormalization::FinalSum ? &inverseTotal : nullptr,
        d3dSampling);
    const int dimension = horizontal ? input.width : input.height;
    const bool integerTaps = std::ranges::all_of(taps, [](const BlurTap &tap) { return tap.fraction == 0; });
    std::vector<int> first, second;
    if (integerTaps) {
        for (auto &tap : taps)
            tap.offset = wrap(tap.offset, dimension);
    } else {
        first.resize(dimension * taps.size());
        second.resize(first.size());
        for (int i = 0; i < dimension; ++i) {
            for (std::size_t t = 0; t < taps.size(); ++t) {
                first[i * taps.size() + t] = wrap(i + taps[t].offset, dimension);
                second[i * taps.size() + t] = wrap(i + taps[t].offset + 1, dimension);
            }
        }
    }
    Grid<T> output(input.size());
    rows(input.size(), [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        const T *line = input.line(y);
        T *result = output.line(y);
        if (integerTaps) {
            accumulateIntegerBlur(input, result, y, horizontal, taps);
        } else if (horizontal) {
            for (int x = 0; x < input.width; ++x) {
                T sum{};
                for (std::size_t t = 0; t < taps.size(); ++t) {
                    const auto lookup = x * taps.size() + t;
                    sum += mix(line[first[lookup]], line[second[lookup]], taps[t].fraction) * taps[t].weight;
                }
                result[x] = sum;
            }
        } else {
            // Each tap traverses a contiguous row, keeping the vertical pass cache-friendly.
            for (std::size_t t = 0; t < taps.size(); ++t) {
                const auto lookup = y * taps.size() + t;
                const T *a = input.line(first[lookup]);
                const T *b = input.line(second[lookup]);
                for (int x = 0; x < input.width; ++x)
                    result[x] += mix(a[x], b[x], taps[t].fraction) * taps[t].weight;
            }
        }
        if (inverseTotal != 1) {
            for (int x = 0; x < input.width; ++x)
                result[x] *= inverseTotal;
        }
        if (storage == BlurStorage::Half) {
            for (int x = 0; x < input.width; ++x)
                result[x] = roundHalf(result[x]);
        } else if (storage == BlurStorage::Byte) {
            for (int x = 0; x < input.width; ++x)
                result[x] = blurByte(result[x]);
        }
    }, storage != BlurStorage::Float ? radius : 1, storage != BlurStorage::Float ? &mapFilterPool() : nullptr);
    checkMapPreview(cancel);
    return output;
}

template<class T>
Grid<T> blur(const Grid<T> &source, float spread, int radius = 4, const std::atomic_bool *cancel = nullptr)
{
    return blurAxis(blurAxis(source, spread, radius, true, BlurStorage::Float, cancel),
        spread, radius, false, BlurStorage::Float, cancel);
}

Grid<Vec> blurRadius(Grid<Vec> source, float radius, const std::atomic_bool *cancel)
{
    const int samples = std::clamp(static_cast<int>(std::ceil(radius)), 2, 16);
    const float spread = radius / samples;
    source = blurAxis(source, spread, samples, true, BlurStorage::Float, cancel);
    return blurAxis(source, spread, samples, false, BlurStorage::Float, cancel);
}

struct Levels {
    float contrast;
    float bias;
    explicit Levels(const QJsonObject &p) : contrast(number(p, "FinalContrast")), bias(number(p, "FinalBias")) {}
    float apply(float v) const { return saturate((v - 0.5f) * contrast + 0.5f + bias); }
};

Vec hsl(Vec rgb)
{
    const float high = std::max({rgb.x(), rgb.y(), rgb.z()});
    const float low = std::min({rgb.x(), rgb.y(), rgb.z()});
    const float sum = high + low;
    const float lightness = sum * 0.5f;
    const float delta = high - low;
    // The Windows shader only drops hue for an exactly gray sample.
    if (delta == 0)
        return {0, 0, lightness};
    const float saturation = delta / (lightness < 0.5f ? sum : 2 - high - low);
    const auto hueOffset = [high, delta](float channel) {
        return std::fma(high - channel, 1.0f / 6, delta * 0.5f) / delta;
    };
    float hue;
    if (high == rgb.x())
        hue = hueOffset(rgb.z()) - hueOffset(rgb.y());
    else if (high == rgb.y())
        hue = 1.0f / 3 + hueOffset(rgb.x()) - hueOffset(rgb.z());
    else
        hue = 2.0f / 3 + hueOffset(rgb.y()) - hueOffset(rgb.x());
    if (hue < 0)
        hue += 1;
    else if (hue > 1)
        hue -= 1;
    return {hue, saturation, lightness};
}

Vec fromHsl(Vec hslColor)
{
    const float h = hslColor.x(), s = hslColor.y(), l = hslColor.z();
    const float a = s * std::min(l, 1 - l);
    const auto channel = [&](float n) {
        const float k = std::fmod(n + h * 12, 12.0f);
        return l - a * std::max(-1.0f, std::min({k - 3, 9 - k, 1.0f}));
    };
    return {channel(0), channel(8), channel(4)};
}

void blurDiffuseAverageInPlace(Grid<Vec> &grid, int radius, int spread, const std::atomic_bool *cancel)
{
    checkMapPreview(cancel);
    float verticalScale;
    auto verticalTaps = blurTaps(1, radius, &verticalScale);
    for (auto &tap : verticalTaps)
        tap.offset = wrap(tap.offset, grid.height);

    // Each vertical strip reads only its own columns, so it can be copied back before the next pass.
    constexpr int stripWidth = 16;
    const int strips = (grid.width - 1) / stripWidth + 1;
    const int pitch = std::min(grid.width, stripWidth);
    const int workers = std::min(strips, mapFilterPool().maxThreadCount());
    const auto scratchSize = std::size_t(pitch) * grid.height;
    std::vector<Vec> scratch(scratchSize * workers);
    rows({grid.height, workers}, [&](int worker) {
        auto *result = scratch.data() + scratchSize * worker;
        for (int strip = worker; strip < strips; strip += workers) {
            const int x = strip * stripWidth;
            const int width = std::min(stripWidth, grid.width - x);
            for (int y = 0; y < grid.height; ++y) {
                if (cancel && cancel->load(std::memory_order_relaxed))
                    return;
                auto *line = result + std::size_t(y) * pitch;
                std::fill_n(line, width, Vec{});
                for (const auto &tap : verticalTaps) {
                    const int row = y + tap.offset;
                    addBlurSpan(line, grid.line(row < grid.height ? row : row - grid.height) + x, width, tap.weight);
                }
                for (int column = 0; column < width; ++column)
                    line[column] = roundHalf(line[column] * verticalScale);
            }
            for (int y = 0; y < grid.height; ++y)
                std::copy_n(result + std::size_t(y) * pitch, width, grid.line(y) + x);
        }
    }, stripWidth * radius, &mapFilterPool());
    checkMapPreview(cancel);

    float horizontalScale;
    auto horizontalTaps = blurTaps(spread, radius, &horizontalScale);
    for (auto &tap : horizontalTaps)
        tap.offset = wrap(tap.offset, grid.width);
    rows(grid.size(), [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        auto *line = grid.line(y);
        std::vector<Vec> result(grid.width);
        accumulateIntegerBlurRow(line, result.data(), grid.width, horizontalTaps);
        for (int x = 0; x < grid.width; ++x)
            line[x] = roundHalf(result[x] * horizontalScale);
    }, radius, &mapFilterPool());
}

QImage finishColorBlur(const Grid<Vec> &horizontal, int radius, int spread, BlurStorage storage,
    const std::atomic_bool *cancel)
{
    checkMapPreview(cancel);
    float inverseTotal;
    auto taps = blurTaps(spread, radius, &inverseTotal);
    for (auto &tap : taps)
        tap.offset = wrap(tap.offset, horizontal.height);

    const bool byteLayer = storage == BlurStorage::Byte;
    QImage layer(horizontal.size(), byteLayer ? QImage::Format_RGB32 : QImage::Format_RGBX16FPx4);
    if (layer.isNull())
        throw Error("Could not allocate a color blur layer.");
    auto *bits = layer.bits();
    const auto stride = layer.bytesPerLine();
    // Write the last vertical pass directly to its render-target format.
    rows(horizontal.size(), [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        std::vector<Vec> sum(horizontal.width);
        accumulateIntegerBlur(horizontal, sum.data(), y, false, taps);
        if (inverseTotal != 1) {
            for (auto &pixel : sum)
                pixel *= inverseTotal;
        }
        auto *row = bits + stride * y;
        if (byteLayer) {
            auto *line = reinterpret_cast<QRgb *>(row);
            for (const auto &pixel : sum)
                *line++ = qRgb(byte(pixel.x()), byte(pixel.y()), byte(pixel.z()));
        } else {
            auto *line = reinterpret_cast<qfloat16 *>(row);
            for (const auto &pixel : sum) {
                line[0] = pixel.x();
                line[1] = pixel.y();
                line[2] = pixel.z();
                line[3] = 1;
                line += 4;
            }
        }
    }, radius, &mapFilterPool());
    checkMapPreview(cancel);
    return layer;
}

QImage colorBlurLayer(const Grid<Vec> &source, int radius, BlurStorage storage, const std::atomic_bool *cancel)
{
    if (radius == 0)
        return rgbImage(source.size(), [&](int x, int y) { return source.line(y)[x]; });
    return finishColorBlur(blurAxis(source, 1, radius, true, storage, cancel, BlurNormalization::FinalSum),
        radius, 1, storage, cancel);
}

Grid<Vec> blurDiffuseSourceRows(const QImage &image, int radius, const std::atomic_bool *cancel)
{
    checkMapPreview(cancel);
    float inverseTotal;
    auto taps = blurTaps(1, radius, &inverseTotal);
    const int width = image.width();
    for (auto &tap : taps)
        tap.offset = wrap(tap.offset, width);
    const bool wide = image.format() == QImage::Format_RGBX64;
    Grid<Vec> horizontal(image.size());
    // The color editor has already converted the source to RGB32 or RGBX64.
    rows(image.size(), [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        std::vector<Vec> input(width);
        if (wide) {
            for (int x = 0; x < width; ++x) {
                const auto color = image.pixelColor(x, y);
                input[x] = Vec(color.redF(), color.greenF(), color.blueF());
            }
        } else {
            const auto *row = reinterpret_cast<const QRgb *>(image.constScanLine(y));
            for (int x = 0; x < width; ++x)
                input[x] = Vec(qRed(row[x]), qGreen(row[x]), qBlue(row[x])) / 255.0f;
        }
        auto *output = horizontal.line(y);
        accumulateIntegerBlurRow(input.data(), output, width, taps);
        for (int x = 0; x < width; ++x)
            output[x] = roundHalf(output[x] * inverseTotal);
    }, radius, &mapFilterPool());
    checkMapPreview(cancel);
    return horizontal;
}

QImage colorEditorSource(const QImage &image)
{
    if (image.format() == QImage::Format_Grayscale16)
        return image.convertToFormat(QImage::Format_RGBX64);
    return previewPixels(image, false);
}

Vec colorEditorPixel(const QImage &image, int x, int y)
{
    if (image.format() == QImage::Format_RGBX64) {
        const auto color = reinterpret_cast<const QRgba64 *>(image.constScanLine(y))[x];
        return Vec(color.red(), color.green(), color.blue()) / 65535.0f;
    }
    const auto color = reinterpret_cast<const QRgb *>(image.constScanLine(y))[x];
    return Vec(qRed(color), qGreen(color), qBlue(color)) / 255.0f;
}

std::shared_ptr<const PreviewField> diffuseLayers(const QImage &image, const QJsonObject &p,
    const std::atomic_bool *cancel)
{
    static std::mutex mutex;
    static qint64 previousImage = 0;
    static int previousDetail = 0, previousAverage = 0;
    static std::weak_ptr<const PreviewField> cache;
    const int detail = qRound(number(p, "BlurSize"));
    const int average = qRound(number(p, "AvgColorBlurSize"));
    const std::scoped_lock lock(mutex);
    checkMapPreview(cancel);
    const auto cached = cache.lock();
    const bool sameImage = cached && image.cacheKey() == previousImage;
    const bool sameDetail = sameImage && detail == previousDetail;
    const bool sameAverage = sameImage && average == previousAverage;
    if (sameDetail && sameAverage)
        return cached;

    auto next = std::make_shared<PreviewField>(PreviewField{image.size(), FieldKind::Diffuse, {}});
    auto &layers = next->diffuse;
    layers.source = sameImage ? cached->diffuse.source : colorEditorSource(image);
    if (layers.source.isNull())
        throw Error("Could not prepare the diffuse source image.");
    if (sameDetail)
        layers.detail = cached->diffuse.detail;
    if (sameAverage)
        layers.filtered = cached->diffuse.filtered;
    if (!filterDiffuseLayersGl(layers, detail, average, cancel)) {
        checkMapPreview(cancel);
        const auto blur = [&](int radius, int extraSpread) {
            if (radius == 0)
                return colorBlurLayer(rgbPreserving16Bits(layers.source), radius, BlurStorage::Half, cancel);
            auto horizontal = blurDiffuseSourceRows(layers.source, radius, cancel);
            if (extraSpread > 0)
                blurDiffuseAverageInPlace(horizontal, radius, extraSpread, cancel);
            return finishColorBlur(horizontal, radius, std::max(1, extraSpread), BlurStorage::Half, cancel);
        };
        if (layers.detail.isNull())
            layers.detail = blur(detail, 0);
        if (layers.filtered.isNull()) {
            // Edit Diffuse divides the integer average radius by five before the second pair of passes.
            layers.filtered = blur(average, average / 5);
        }
    }
    cache = next;
    previousImage = image.cacheKey();
    previousDetail = detail;
    previousAverage = average;
    return next;
}

QImage editDiffuse(const QImage &image, const QJsonObject &p, std::shared_ptr<const PreviewField> *preview,
    const std::atomic_bool *cancel)
{
    const auto field = diffuseLayers(image, p, cancel);
    if (preview)
        *preview = field;
    const auto &layers = field->diffuse;
    const DiffuseLevels levels(p);
    if (auto edited = applyDiffuseGl(*field, levels, cancel); !edited.isNull())
        return edited;
    checkMapPreview(cancel);
    const auto result = rgbImage(image.size(), [&](int x, int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return Vec{};
        return levels.apply(colorEditorPixel(layers.source, x, y),
            halfRgbPixel(layers.detail, x, y), halfRgbPixel(layers.filtered, x, y));
    });
    checkMapPreview(cancel);
    return result;
}

Grid<float> heightAverage(const Grid<float> &source, float spread, const std::atomic_bool *cancel)
{
    // Both average passes render to a 256-square target with offsets in source pixels.
    constexpr int side = 256, radius = 32;
    float inverseTotal;
    const auto taps = blurTaps(1, radius, &inverseTotal);

    // Each pass changes the offsets along one axis. Keep one entry per tap on that axis.
    const auto axisSamples = [&](int length, float direction) {
        std::vector<std::array<GridAxisSample, side>> samples(direction == 0 ? 1 : taps.size());
        for (std::size_t t = 0; t < samples.size(); ++t) {
            const float offset = direction * taps[t].offset;
            for (int i = 0; i < side; ++i) {
                const float uv = std::fma(offset, spread, (i + 0.5f) / side);
                const auto texel = snapLinearTexel(QVector2D(uv * length - 0.5f, 0));
                samples[t][i] = gridAxisSample(texel.x(), length);
            }
        }
        return samples;
    };

    const auto pass = [&](const Grid<float> &input, float dx, float dy) {
        const auto columns = axisSamples(input.width, dx);
        const auto scanlines = axisSamples(input.height, dy);
        Grid<float> result{QSize(side, side)};
        rows(result.size(), [&](int y) {
            if (cancel && cancel->load(std::memory_order_relaxed))
                return;
            auto *line = result.line(y);
            for (std::size_t t = 0; t < taps.size(); ++t) {
                const auto &row = scanlines[dy == 0 ? 0 : t][y];
                const auto &column = columns[dx == 0 ? 0 : t];
                const auto *above = input.line(row.first);
                const auto *below = input.line(row.second);
                const float weight = taps[t].weight;
                for (int x = 0; x < side; ++x) {
                    const auto &sample = column[x];
                    const float top = mix(above[sample.first], above[sample.second], sample.fraction);
                    const float bottom = mix(below[sample.first], below[sample.second], sample.fraction);
                    line[x] += mix(top, bottom, row.fraction) * weight;
                }
            }
            for (int x = 0; x < side; ++x)
                line[x] = saturate(std::fma(line[x], inverseTotal, -0.5f) + 0.5f);
        });
        checkMapPreview(cancel);
        return result;
    };
    const auto horizontal = pass(source, 1.0f / source.width, 0);
    return pass(horizontal, 0, -1.0f / source.height);
}

template<typename T>
Grid<T> resampleGrid(Grid<T> input, QSize size, const std::atomic_bool *cancel, bool d3dSampling = false)
{
    if (input.size() == size)
        return input;
    Grid<T> output(size);
    rows(size, [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        auto *line = output.line(y);
        const float v = (y + 0.5f) / size.height();
        for (int x = 0; x < size.width(); ++x) {
            const float u = (x + 0.5f) / size.width();
            line[x] = d3dSampling ? input.d3dUv(u, v) : input.uv(u, v);
        }
    });
    checkMapPreview(cancel);
    return output;
}

std::shared_ptr<const PreviewField> diffuseHeightField(const QImage &image, const QJsonObject &p,
    const std::atomic_bool *cancel, QSize size = {})
{
    static std::mutex mutex;
    static qint64 previousImage = 0;
    static QSize previousSize;
    static QJsonObject previousParameters;
    static QByteArray previousRenderer;
    static std::weak_ptr<const PreviewField> cached;

    if (size.isEmpty())
        size = image.size();
    QJsonObject sampling = p;
    for (const auto *key : {"useNormal", "useOriginalDiffuse", "FinalGain", "FinalContrast", "FinalBias", "Invert",
                            "SampleUV1", "SampleUV2"})
        sampling.remove(key);
    for (int band = 0; band < 7; ++band) {
        sampling.remove(QStringLiteral("Blur%1Weight").arg(band));
        sampling.remove(QStringLiteral("Blur%1Contrast").arg(band));
    }
    const std::scoped_lock lock(mutex);
    checkMapPreview(cancel);
    const QByteArray renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    if (image.cacheKey() == previousImage && size == previousSize && previousParameters == sampling &&
        previousRenderer == renderer) {
        if (const auto existing = cached.lock())
            return existing;
    }

    const bool sampleOne = p.value("UseSample1").toBool(), sampleTwo = p.value("UseSample2").toBool();
    const bool isolateTwo = sampleTwo && p.value("IsolateSample2").toBool();
    const bool isolateOne = sampleOne && p.value("IsolateSample1").toBool() && !isolateTwo;
    constexpr float gamma = 2.2f;
    auto current = resampleGrid(gray(image, /*preserveColorPrecision=*/true), size, cancel, /*d3dSampling=*/true);
    if (sampleOne || sampleTwo) {
        const ColorMask first(p, "SampleColor1", "1"), second(p, "SampleColor2", "2");
        const float h1 = number(p, "Sample1Height"), h2 = number(p, "Sample2Height");
        const float strength = number(p, "SampleBlend");
        const auto applyMasks = [&](const auto &pixel) {
            const QSize sourceSize = image.size();
            const bool resample = sourceSize != size;
            rows(size, [&](int y) {
                if (cancel && cancel->load(std::memory_order_relaxed))
                    return;
                const float v = (y + 0.5f) / size.height();
                auto *line = current.line(y);
                for (int x = 0; x < current.width; ++x) {
                    Vec color;
                    if (resample) {
                        const float u = (x + 0.5f) / size.width();
                        const auto texel = snapLinearTexel(QVector2D(u * sourceSize.width() - 0.5f,
                            v * sourceSize.height() - 0.5f));
                        color = sampleGrid(sourceSize, texel.x(), texel.y(), pixel);
                    } else {
                        color = pixel(x, y);
                    }
                    const Vec sample = hsl(color);
                    float &base = line[x];
                    if (isolateTwo) {
                        base = second.apply(sample);
                    } else if (isolateOne) {
                        base = first.apply(sample);
                    } else {
                        if (sampleTwo)
                            base = mix(base, h2, second.apply(sample) * strength);
                        if (sampleOne)
                            base = mix(base, h1, first.apply(sample) * strength);
                    }
                }
            });
        };
        const float radius = number(p, "BlurSize");
        if (radius >= 0.5f) {
            const auto colors = blurRadius(rgbPreserving16Bits(image), radius, cancel);
            applyMasks([&](int x, int y) { return colors.line(y)[x]; });
        } else if (has16BitChannels(image.format())) {
            applyMasks([&](int x, int y) {
                const auto color = image.pixelColor(x, y);
                return Vec(color.redF(), color.greenF(), color.blueF());
            });
        } else {
            const auto colors = image.convertToFormat(QImage::Format_RGB32);
            applyMasks([&](int x, int y) { return colorEditorPixel(colors, x, y); });
        }
    }
    checkMapPreview(cancel);
    rows(size, [&](int y) {
        auto *line = current.line(y);
        for (int x = 0; x < current.width; ++x)
            line[x] = std::pow(saturate(line[x]), gamma);
    });
    auto layers = std::make_shared<DiffuseHeightLayers>();
    layers->isolate = isolateOne || isolateTwo;
    const float extraSpread = (current.width + current.height) / 2048.0f;
    layers->bands.front() = std::move(current.pixels);
    if (!filterDiffuseHeightGl(size, extraSpread, *layers, cancel)) {
        checkMapPreview(cancel);
        current.pixels = std::move(layers->bands.front());
        constexpr auto normalization = BlurNormalization::FinalSum;
        for (int i = 0; i < 6; ++i) {
            const float spread = 1 + ((1 << i) - 1) * extraSpread;
            auto horizontal = blurAxis(current, spread, 4, true, BlurStorage::Float, cancel, normalization,
                /*d3dSampling=*/true);
            auto next = blurAxis(horizontal, -spread, 4, false, BlurStorage::Float, cancel, normalization,
                /*d3dSampling=*/true);
            layers->bands[i] = std::move(current.pixels);
            current = std::move(next);
        }
        auto average = heightAverage(current, 64 * extraSpread, cancel);
        layers->averageSize = average.size();
        layers->average = std::move(average.pixels);
        layers->bands.back() = std::move(current.pixels);
    }
    checkMapPreview(cancel);
    auto field = std::make_shared<PreviewField>(PreviewField{size, FieldKind::DiffuseHeight, {},
        {}, std::move(layers)});
    cached = field;
    previousImage = image.cacheKey();
    previousSize = size;
    previousParameters = std::move(sampling);
    previousRenderer = renderer;
    return field;
}

HeightMaps diffuseHeightMaps(const PreviewField &field, const QJsonObject &p, QImage *displayPreview,
    const std::atomic_bool *cancel)
{
    const auto size = field.size;
    const auto &layers = *field.height;
    Grid<float> average(layers.averageSize);
    average.pixels = layers.average;
    const auto background = [&](int x, int y) {
        return average.d3dUv((x + 0.5f) / size.width(), (y + 0.5f) / size.height());
    };
    if (displayPreview && layers.isolate) {
        *displayPreview = grayImage(size, [&](int x, int y) {
            return layers.bands[0][std::size_t(y) * size.width() + x] -
                std::pow(saturate(background(x, y)), 0.45f) + 0.5f;
        }, true, cancel);
    }
    const HeightLevels adjust(p);
    return heightMaps(size, [&](int x, int y) {
        const auto offset = std::size_t(y) * size.width() + x;
        std::array<float, 7> samples;
        for (std::size_t i = 0; i < samples.size(); ++i)
            samples[i] = layers.bands[i][offset];
        return adjust.apply(adjust.combine(samples, background(x, y)));
    }, cancel, 7);
}

HeightMaps heightFromDiffuse(const QImage &image, const QJsonObject &p, QImage *displayPreview,
    std::shared_ptr<const PreviewField> *preview, const std::atomic_bool *cancel)
{
    const auto field = diffuseHeightField(image, p, cancel);
    if (preview)
        *preview = field;
    return diffuseHeightMaps(*field, p, displayPreview, cancel);
}

Grid<float> redChannel(const QImage &image)
{
    if (image.format() == QImage::Format_Grayscale8 || image.format() == QImage::Format_Grayscale16)
        return gray(image);
    return grid<float>(image.size(), [&](int x, int y) { return image.pixelColor(x, y).redF(); });
}

Grid<float> heightSamples(const QImage &image, const HeightField *detail)
{
    if (!detail)
        return redChannel(image);
    const int width = detail->size.width();
    return grid<float>(detail->size, [&](int x, int y) {
        return float(detail->samples[std::size_t(y) * width + x]);
    });
}

Grid<float> blurNormalLightHorizontal(const Grid<float> &input, QSize size, int radius,
    const std::atomic_bool *cancel)
{
    if (input.size() == size)
        return blurAxis(input, 1, radius, true, BlurStorage::Half, cancel, BlurNormalization::FinalSum);

    // The first pass samples Original Diffuse on the Height map's pixel grid.
    const float pixelWidth = 1.0f / size.width();
    float inverseTotal;
    const auto taps = blurTaps(1, radius, &inverseTotal);
    struct Lookup {
        int left, right;
        float fraction;
    };
    std::vector<Lookup> columns;
    columns.reserve(std::size_t(size.width()) * taps.size());
    for (int x = 0; x < size.width(); ++x) {
        const float u = (x + 0.5f) / size.width();
        for (const auto &tap : taps) {
            const float pixel = snapLinearTexel((u + tap.offset * pixelWidth) * input.width - 0.5f);
            const int left = std::floor(pixel);
            columns.push_back({wrap(left, input.width), wrap(left + 1, input.width), fraction(pixel)});
        }
    }

    Grid<float> result(size);
    rows(size, [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        const float v = (y + 0.5f) / size.height();
        const float pixel = snapLinearTexel(v * input.height - 0.5f);
        const int top = std::floor(pixel);
        const auto *above = input.line(wrap(top, input.height));
        const auto *below = input.line(wrap(top + 1, input.height));
        const float blend = fraction(pixel);
        std::vector<float> line(input.width);
        for (int x = 0; x < input.width; ++x)
            line[x] = mix(above[x], below[x], blend);
        auto *output = result.line(y);
        for (int x = 0; x < size.width(); ++x) {
            float sum = 0;
            for (std::size_t t = 0; t < taps.size(); ++t) {
                const auto &sample = columns[x * taps.size() + t];
                sum += mix(line[sample.left], line[sample.right], sample.fraction) * taps[t].weight;
            }
            output[x] = roundHalf(sum * inverseTotal);
        }
    }, radius, &mapFilterPool());
    checkMapPreview(cancel);
    return result;
}

struct NormalBandKey {
    qint64 height;
    qint64 light;
    std::shared_ptr<const HeightField> detailHeight;
    float strength;
    float shape;
    float angle;
    float bias;
    int blurRadius;
    bool fromDiffuse;

    bool operator==(const NormalBandKey &) const = default;
};

std::shared_ptr<const Grid<float>> normalLightBlur(const Grid<float> &heights, const QImage &lightSource,
    const NormalBandKey &key, const std::atomic_bool *cancel)
{
    struct Input {
        qint64 light;
        std::shared_ptr<const HeightField> detailHeight;
        QSize size;
        int radius;
        bool diffuse;
        bool operator==(const Input &) const = default;
    };
    struct CachedBlur {
        Input input;
        Grid<float> pixels;
    };
    static std::mutex mutex;
    static std::weak_ptr<const CachedBlur> cache;
    const Input input{key.light, key.fromDiffuse ? nullptr : key.detailHeight, heights.size(), key.blurRadius, key.fromDiffuse};
    const std::scoped_lock lock(mutex);
    checkMapPreview(cancel);
    if (const auto cached = cache.lock(); cached && input == cached->input)
        return {cached, &cached->pixels};

    auto filtered = key.fromDiffuse ?
        blurNormalLightHorizontal(gray(lightSource, true), input.size, input.radius, cancel) :
        blurNormalLightHorizontal(heights, input.size, input.radius, cancel);
    constexpr auto normalize = BlurNormalization::FinalSum;
    filtered = blurAxis(filtered, -1, input.radius, false, BlurStorage::Half, cancel, normalize);
    filtered = blurAxis(filtered, 3, input.radius, true, BlurStorage::Half, cancel, normalize);
    filtered = blurAxis(filtered, -3, input.radius, false, BlurStorage::Half, cancel, normalize);
    const auto next = std::make_shared<const CachedBlur>(CachedBlur{input, std::move(filtered)});
    cache = next;
    return {next, &next->pixels};
}

NormalBandPixel packNormal(Vec normal)
{
    return {qfloat16(normal.x()), qfloat16(normal.y()), qfloat16(normal.z())};
}

Vec unpackNormal(const NormalBandPixel &pixel)
{
    return {float(pixel[0]), float(pixel[1]), float(pixel[2])};
}

template<typename Pixel>
Grid<Pixel> normalBandBase(const QImage &height, const QImage &lightSource, const NormalBandKey &key,
    const std::atomic_bool *cancel, std::shared_ptr<const Grid<float>> *preparedLight = nullptr)
{
    const auto heights = heightSamples(height, key.detailHeight.get());
    std::optional<Grid<float>> originalRed;
    std::shared_ptr<const Grid<float>> blurred;
    if (key.shape > 0) {
        blurred = normalLightBlur(heights, lightSource, key, cancel);
        if (key.fromDiffuse)
            originalRed = redChannel(lightSource);
    }
    const Vec lightAxis(std::sin(key.angle), std::cos(key.angle), 0);
    const Vec across(lightAxis.y(), -lightAxis.x(), 0);
    Grid<Pixel> normals(heights.size());
    rows(heights.size(), [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        auto *line = normals.line(y);
        for (int x = 0; x < heights.width; ++x) {
            const float z = heights.line(y)[x];
            Vec normal = Vec((z - heights.at(x + 1, y)) * key.strength,
                (z - heights.at(x, y - 1)) * key.strength, 1).normalized();
            if (blurred) {
                // The shader clears its desaturation flag after blurring. The sharp sample uses red.
                const float sharp = originalRed ? originalRed->d3dUv((x + 0.5f) / heights.width,
                    (y + 0.5f) / heights.height) : z;
                const float relief = (sharp - blurred->line(y)[x] + key.bias) * 2 - 1;
                Vec shape = lightAxis * relief + across * dot(normal, across);
                shape.setZ(std::sqrt(1 - saturate(shape.lengthSquared())));
                normal = mix(normal, shape.normalized(), key.shape).normalized();
            }
            const Vec encoded = normal * 0.5f + uniform(0.5f);
            if constexpr (std::is_same_v<Pixel, NormalBandPixel>)
                line[x] = packNormal(encoded);
            else
                line[x] = roundHalf(encoded);
        }
    }, 1, &mapFilterPool());
    checkMapPreview(cancel);
    if (preparedLight)
        *preparedLight = std::move(blurred);
    return normals;
}

NormalBandKey normalBandKey(const Material &material, const QJsonObject &p)
{
    const auto &height = material[Map::Height];
    const auto &source = material[Map::Source];
    const float shape = number(p, "ShapeRecognition");
    const bool fromDiffuse = shape > 0 && p.value("UseDiffuse").toBool() && !source.isNull();
    const auto &light = fromDiffuse ? source : height;
    return {height.cacheKey(), shape > 0 ? light.cacheKey() : 0, material.detailHeight(), number(p, "Blur0Contrast"),
        shape, shape > 0 ? number(p, "LightRotation") * pi / 180 : 0,
        shape > 0 ? number(p, "ShapeBias") : 0, shape > 0 ? qRound(number(p, "SlopeBlur")) : 1, fromDiffuse};
}

template<typename Consume>
void filterNormalBands(Grid<Vec> current, const std::atomic_bool *cancel, Consume consume)
{
    const float extraSpread = (current.width + current.height) / 2048.0f;
    constexpr auto normalize = BlurNormalization::FinalSum;
    for (int i = 1; i < 7; ++i) {
        const float spread = 1 + ((1 << (i - 1)) - 1) * extraSpread;
        // The Windows shader walks positive V from the bottom of the texture.
        // Replace the source after each pass so the vertical pass only needs two working grids.
        current = blurAxis(current, spread, 4, true, BlurStorage::Half, cancel, normalize, true);
        current = blurAxis(current, -spread, 4, false, BlurStorage::Half, cancel, normalize, true);
        consume(i, current);
        checkMapPreview(cancel);
    }
}

void addInterpolatedSpan(float *destination, const float *first, const float *second,
    int count, float fraction, float weight)
{
    for (int x = 0; x < count; ++x)
        destination[x] += mix(first[x], second[x], fraction) * weight;
}

void filterNormalPreviewCpu(QSize size, NormalBands &bands, const std::atomic_bool *cancel)
{
    constexpr int channels = 3;
    constexpr int radius = 4;
    static_assert(sizeof(NormalBandPixel) == channels * sizeof(qfloat16));
    static_assert(std::is_trivially_copyable_v<NormalBandPixel>);
    const int width = size.width(), height = size.height();
    const int stride = width * channels;
    const std::size_t rowBytes = stride * sizeof(qfloat16);
    const float extraSpread = (width + height) / 2048.0f;
    Grid<float> horizontal(QSize(stride, height));
    for (std::size_t i = 1; i < bands.size(); ++i) {
        const float spread = 1 + ((1 << (i - 1)) - 1) * extraSpread;
        float horizontalScale, verticalScale;
        const auto horizontalTaps = blurTaps(spread, radius, &horizontalScale, true);
        const auto verticalTaps = blurTaps(-spread, radius, &verticalScale, true);
        const auto &source = bands[i - 1];
        auto &destination = bands[i];
        destination.resize(source.size());
        rows(size, [&](int y) {
            if (cancel && cancel->load(std::memory_order_relaxed))
                return;
            const std::size_t offset = std::size_t(y) * width;
            std::vector<qfloat16> packed(stride);
            std::memcpy(static_cast<void *>(packed.data()), source.data() + offset, rowBytes);
            std::vector<float> input(stride);
            qFloatFromFloat16(input.data(), packed.data(), stride);
            auto *line = horizontal.line(y);
            std::fill_n(line, stride, 0.0f);
            // Visit each tap in its original order while keeping the RGB spans contiguous.
            for (const auto &tap : horizontalTaps) {
                const int first = wrap(tap.offset, width) * channels;
                const int tail = stride - first;
                if (tap.fraction == 0) {
                    addBlurSpan(line, input.data() + first, tail, tap.weight);
                    addBlurSpan(line + tail, input.data(), first, tap.weight);
                } else {
                    addInterpolatedSpan(line, input.data() + first, input.data() + first + channels,
                        tail - channels, tap.fraction, tap.weight);
                    addInterpolatedSpan(line + tail - channels, input.data() + stride - channels, input.data(),
                        channels, tap.fraction, tap.weight);
                    addInterpolatedSpan(line + tail, input.data(), input.data() + channels,
                        first, tap.fraction, tap.weight);
                }
            }
            for (int x = 0; x < stride; ++x)
                line[x] *= horizontalScale;
            qFloatToFloat16(packed.data(), line, stride);
            qFloatFromFloat16(line, packed.data(), stride);
        }, radius, &mapFilterPool());
        checkMapPreview(cancel);
        rows(size, [&](int y) {
            if (cancel && cancel->load(std::memory_order_relaxed))
                return;
            std::vector<float> line(stride);
            for (const auto &tap : verticalTaps) {
                const int first = wrap(y + tap.offset, height);
                const auto *sourceLine = horizontal.line(first);
                if (tap.fraction == 0)
                    addBlurSpan(line.data(), sourceLine, stride, tap.weight);
                else
                    addInterpolatedSpan(line.data(), sourceLine, horizontal.line(wrap(first + 1, height)),
                        stride, tap.fraction, tap.weight);
            }
            for (float &sample : line)
                sample *= verticalScale;
            std::vector<qfloat16> packed(stride);
            qFloatToFloat16(packed.data(), line.data(), stride);
            std::memcpy(static_cast<void *>(destination.data() + std::size_t(y) * width), packed.data(), rowBytes);
        }, radius, &mapFilterPool());
        checkMapPreview(cancel);
    }
}

std::shared_ptr<const PreviewField> normalBandField(const Material &material, const NormalBandKey &key,
    bool prepare, const std::atomic_bool *cancel)
{
    struct CachedBands {
        NormalBandKey key;
        std::shared_ptr<const Grid<float>> lightBlur;
        PreviewField field;
    };
    static std::mutex mutex;
    static std::weak_ptr<const CachedBands> cache;
    const auto &height = material[Map::Height];
    const auto size = height.size();
    const std::scoped_lock lock(mutex);
    checkMapPreview(cancel);
    if (const auto cached = cache.lock(); cached && key == cached->key)
        return {cached, &cached->field};
    if (!prepare)
        return {};
    auto bands = std::make_shared<NormalBands>();
    const auto &light = key.fromDiffuse ? material[Map::Source] : height;
    std::shared_ptr<const Grid<float>> lightBlur;
    // The compute shader takes half-float RGB. Generate that base band directly for upload.
    bands->front() = normalBandBase<NormalBandPixel>(height, light, key, cancel, &lightBlur).pixels;
    if (!filterNormalBandsGl(size, *bands, cancel))
        filterNormalPreviewCpu(size, *bands, cancel);
    checkMapPreview(cancel);
    // Rotation and bias edits can reuse the light blur while the preview is open.
    const auto result = std::make_shared<CachedBands>(CachedBands{key, std::move(lightBlur),
        PreviewField{size, FieldKind::Normal, {}, {}, {}, std::move(bands)}});
    cache = result;
    return {result, &result->field};
}

QImage normalFromBands(const PreviewField &field, const NormalLevels &levels, bool directX,
    const std::atomic_bool *cancel)
{
    const auto size = field.size;
    if (!levels.hasFrequencyWeights) {
        checkMapPreview(cancel);
        return rgbImage(size, [](int, int) { return Vec{}; }, cancel);
    }
    const auto &bands = *field.normal;
    if (auto image = applyNormalBandsGl(size, bands, levels, directX, cancel); !image.isNull())
        return image;
    checkMapPreview(cancel);
    auto image = rgbImage(size, [&](int x, int y) {
        const auto offset = std::size_t(y) * size.width() + x;
        const auto combined = levels.combine([&](std::size_t i) {
            return unpackNormal(bands[i][offset]);
        });
        return levels.apply(combined, directX);
    }, cancel, 7);
    checkMapPreview(cancel);
    return image;
}

QImage normalFromHeight(const Material &material, const QJsonObject &p,
    std::shared_ptr<const PreviewField> *preview, const std::atomic_bool *cancel)
{
    const NormalLevels levels(p);
    const auto size = material[Map::Height].size();
    const auto key = normalBandKey(material, p);
    const auto field = normalBandField(material, key, preview != nullptr, cancel);
    if (preview)
        *preview = field;

    if (field)
        return normalFromBands(*field, levels, material.directX, cancel);
    // A batch operation can accumulate each band as soon as it is filtered.
    const auto &height = material[Map::Height];
    const auto &light = key.fromDiffuse ? material[Map::Source] : height;
    auto base = normalBandBase<Vec>(height, light, key, cancel);
    Grid<Vec> weighted = base;
    filterNormalBands(std::move(base), cancel, [&](int i, const Grid<Vec> &band) {
        rows(size, [&](int y) {
            if (cancel && cancel->load(std::memory_order_relaxed))
                return;
            const auto *input = band.line(y);
            auto *line = weighted.line(y);
            if (i == 1) {
                for (int x = 0; x < size.width(); ++x)
                    line[x] = NormalLevels::addBand(input[x] * levels.weights[1], line[x], levels.weights[0]);
            } else {
                for (int x = 0; x < size.width(); ++x)
                    line[x] = NormalLevels::addBand(line[x], input[x], levels.weights[i]);
            }
        }, 1, &mapFilterPool());
    });
    return rgbImage(size, [&](int x, int y) {
        return levels.apply(weighted.line(y)[x] * levels.inverseWeightSum, material.directX);
    }, cancel);
}

std::shared_ptr<const PreviewField> normalHeightField(const Material &material, const QJsonObject &p,
    const std::atomic_bool *cancel, const PreviewFieldUpdate &update = {}, const std::atomic_bool *sourceFlipped = nullptr,
    QSize targetSize = {})
{
    return integrateNormalHeight(material[Map::Normal], number(p, "Spread"), number(p, "SpreadBoost"),
        material.directX, cancel, update, sourceFlipped, targetSize);
}

HeightMaps normalHeightMaps(const PreviewField &height, const QJsonObject &p, const std::atomic_bool *cancel)
{
    const int width = height.size.width();
    const HeightLevels adjust(p);
    return heightMaps(height.size, [&](int x, int y) {
        return adjust.apply(height.values[std::size_t(y) * width + x]);
    }, cancel, 1);
}

HeightMaps heightFromNormal(const Material &material, const QJsonObject &p,
    std::shared_ptr<const PreviewField> *preview, const std::atomic_bool *cancel)
{
    const auto height = normalHeightField(material, p, cancel);
    if (preview)
        *preview = height;
    return normalHeightMaps(*height, p, cancel);
}

template<typename Pixel, typename Red, typename Green>
std::vector<qfloat16> edgeBandBase(const QImage &normal, float strength, bool directX,
    const std::atomic_bool *cancel, Red redChannel, Green greenChannel)
{
    Grid<qfloat16> result(normal.size());
    const auto scan = [&](int y) {
        return reinterpret_cast<const Pixel *>(normal.constScanLine(wrap(y, result.height)));
    };
    const float greenStrength = directX ? -strength : strength;
    rows(normal.size(), [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        const auto *line = scan(y);
        const auto *up = scan(y - 1);
        const auto *down = scan(y + 1);
        auto *edge = result.line(y);
        for (int x = 0; x < result.width; ++x) {
            const int left = x == 0 ? result.width - 1 : x - 1;
            const int right = x + 1 == result.width ? 0 : x + 1;
            // The neighbors at ±0.5 texels each interpolate halfway from the center sample.
            const float red = redChannel(line[x]), green = greenChannel(line[x]);
            const float rightNormal = (red + redChannel(line[right])) - 1;
            const float leftNormal = (red + redChannel(line[left])) - 1;
            const float upNormal = (green + greenChannel(up[x])) - 1;
            const float downNormal = (green + greenChannel(down[x])) - 1;
            const float dx = std::fma(rightNormal - leftNormal, strength, 0.5f);
            const float dy = (upNormal - downNormal) * greenStrength + 0.5f;
            edge[x] = qfloat16(dx * dy * 2);
        }
    }, 2, &mapFilterPool());
    checkMapPreview(cancel);
    return std::move(result.pixels);
}

std::vector<qfloat16> edgeBandBase(const QImage &input, float strength, bool directX, const std::atomic_bool *cancel)
{
    if (has16BitChannels(input.format())) {
        const auto normal = input.convertToFormat(QImage::Format_RGBA64);
        return edgeBandBase<QRgba64>(normal, strength, directX, cancel,
            [](QRgba64 value) { return value.red() / 65535.0f; },
            [](QRgba64 value) { return value.green() / 65535.0f; });
    }
    const auto normal = input.convertToFormat(QImage::Format_RGB32);
    return edgeBandBase<QRgb>(normal, strength, directX, cancel,
        [](QRgb value) { return qRed(value) / 255.0f; },
        [](QRgb value) { return qGreen(value) / 255.0f; });
}

void filterEdgeBandsCpu(QSize size, EdgeBands &bands, const std::atomic_bool *cancel)
{
    checkMapPreview(cancel);
    Grid<float> horizontal(size);
    const int width = size.width();
    const auto rowOffset = [width](int y) { return std::size_t(y) * width; };
    const auto packRow = [width](float *line, qfloat16 *packed, float inverseTotal) {
        // The original blur shader saturates its output before writing the RHalf target.
        for (int x = 0; x < width; ++x)
            line[x] = saturate(line[x] * inverseTotal);
        qFloatToFloat16(packed, line, width);
    };
    const auto wrappedTaps = [](float spread, int length, float &inverseTotal) {
        auto taps = blurTaps(spread, 4, &inverseTotal);
        for (auto &tap : taps)
            tap.offset = wrap(tap.offset, length);
        return taps;
    };
    for (std::size_t i = 1; i < bands.size(); ++i) {
        const float spread = float(1 << (i - 1));
        float horizontalScale, verticalScale;
        const auto horizontalTaps = wrappedTaps(spread, width, horizontalScale);
        const auto verticalTaps = wrappedTaps(-spread, size.height(), verticalScale);
        const auto &source = bands[i - 1];
        auto &band = bands[i];
        band.resize(source.size());

        // Unpack only the input row we need. The next band can hold the horizontal rounding step.
        rows(size, [&](int y) {
            if (cancel && cancel->load(std::memory_order_relaxed))
                return;
            const auto offset = rowOffset(y);
            std::vector<float> input(width);
            qFloatFromFloat16(input.data(), source.data() + offset, width);
            auto *line = horizontal.line(y);
            std::fill_n(line, width, 0.0f);
            accumulateIntegerBlurRow(input.data(), line, width, horizontalTaps);
            auto *packed = band.data() + offset;
            packRow(line, packed, horizontalScale);
            qFloatFromFloat16(line, packed, width);
        }, 4, &mapFilterPool());
        checkMapPreview(cancel);

        rows(size, [&](int y) {
            if (cancel && cancel->load(std::memory_order_relaxed))
                return;
            std::vector<float> line(width);
            accumulateIntegerBlur(horizontal, line.data(), y, false, verticalTaps);
            packRow(line.data(), band.data() + rowOffset(y), verticalScale);
        }, 4, &mapFilterPool());
        checkMapPreview(cancel);
    }
}

std::shared_ptr<const PreviewField> edgeBandField(const Material &material, float strength,
    const std::atomic_bool *cancel)
{
    struct Cache {
        qint64 image = 0;
        float strength = 0;
        bool directX = false;
        QByteArray renderer;
        std::weak_ptr<const PreviewField> field;
    };
    static std::mutex mutex;
    static Cache cache;
    const auto &normal = material[Map::Normal];
    const auto image = normal.cacheKey();
    const auto size = normal.size();
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    const std::scoped_lock lock(mutex);
    checkMapPreview(cancel);
    if (cache.image == image && cache.strength == strength && cache.directX == material.directX &&
        cache.renderer == renderer) {
        if (const auto field = cache.field.lock())
            return field;
    }

    cache = {};
    auto bands = std::make_shared<EdgeBands>();
    bands->front() = edgeBandBase(normal, strength, material.directX, cancel);
    if (!filterEdgeBandsGl(size, *bands, cancel))
        filterEdgeBandsCpu(size, *bands, cancel);
    checkMapPreview(cancel);
    auto field = std::make_shared<PreviewField>(PreviewField{size, FieldKind::Edge, {}});
    field->edge = std::move(bands);
    cache = {image, strength, material.directX, renderer, field};
    return field;
}

QImage edgeImage(QSize size, const EdgeLevels &levels, const EdgeBands *bands, const std::atomic_bool *cancel)
{
    const bool weighted = bands && levels.inverseWeightSum > 0;
    if (weighted) {
        if (auto image = applyEdgeBandsGl(size, *bands, levels, cancel); !image.isNull())
            return image;
        checkMapPreview(cancel);
    }
    // At zero total weight, the Windows shader's max with zero makes the undefined slope neutral.
    const float neutral = levels.apply(0.5f);
    auto result = grayImage(size, [&](int x, int y) {
        const auto pixel = std::size_t(y) * size.width() + x;
        return weighted ? levels.apply(levels.combine(*bands, pixel)) : neutral;
    }, false, cancel, 7);
    checkMapPreview(cancel);
    return result;
}

QImage edgeFromNormal(const Material &material, const QJsonObject &p, std::shared_ptr<const PreviewField> *preview,
    const std::atomic_bool *cancel)
{
    const EdgeLevels levels(p);
    const auto field = preview || levels.inverseWeightSum > 0 ?
        edgeBandField(material, number(p, "Blur0Contrast"), cancel) : nullptr;
    if (preview)
        *preview = field;
    return edgeImage(material[Map::Normal].size(), levels, field ? field->edge.get() : nullptr, cancel);
}

Grid<QVector2D> occlusionSlopes(const QImage &normal, bool directX)
{
    const auto decode = [directX](float red, float green) {
        const float y = green * 2 - 1;
        return QVector2D(red * 2 - 1, directX ? -y : y);
    };
    if (has16BitChannels(normal.format())) {
        return grid<QVector2D>(normal.size(), [&](int x, int y) {
            const auto color = normal.pixelColor(x, y);
            return decode(color.redF(), color.greenF());
        });
    }
    const auto rgb = normal.convertToFormat(QImage::Format_RGB32);
    if (rgb.isNull())
        throw Error("Could not prepare the occlusion normal map.");
    return grid<QVector2D>(rgb.size(), [&](int x, int y) {
        const auto color = reinterpret_cast<const QRgb *>(rgb.constScanLine(y))[x];
        return decode(qRed(color) / 255.0f, qGreen(color) / 255.0f);
    });
}

void integrateOcclusionCpu(const QImage &normalImage, const QImage &heightImage, const HeightField *detailHeight, QSize size,
    float spread, float depth, bool directX, std::vector<float> &result, const std::atomic_bool *cancel,
    const std::function<void()> &checkpoint, NormalIntegrationOrientation &orientation)
{
    const bool hasNormal = !normalImage.isNull(), hasHeight = !heightImage.isNull();
    if (!hasNormal && !hasHeight) {
        const float flatNormal = roundHalf(std::pow(0.5f, 0.1f));
        for (std::size_t i = 0; i < result.size(); i += 2) {
            result[i] = flatNormal;
            result[i + 1] = 1;
        }
        return;
    }
    const auto normal = hasNormal ? occlusionSlopes(normalImage, directX) : Grid<QVector2D>(QSize(0, 0));
    const bool uniformNormal = normal.pixels.size() == 1;
    const auto height = hasHeight ? heightSamples(heightImage, detailHeight) : Grid<float>(QSize(0, 0));
    const auto &rays = occlusionRays();
    std::array<float, occlusionSamples> importance, reach;
    std::array<float, occlusionSamples> reachSquared;
    std::array<float, normalIntegrationDirections> averageWeights;
    std::array<std::array<QVector2D, occlusionSamples>, normalIntegrationDirections> rayOffsets;
    float totalImportance = 0;
    for (int tap = 0; tap < occlusionSamples; ++tap) {
        const float progress = float(tap + 1) / occlusionSamples;
        importance[tap] = std::sqrt(1 - progress);
        reach[tap] = progress * spread;
        reachSquared[tap] = reach[tap] * reach[tap];
        totalImportance += importance[tap];
    }
    for (int ray = 0; ray < normalIntegrationDirections; ++ray) {
        const QVector2D direction(rays[ray * 2], rays[ray * 2 + 1]);
        averageWeights[ray] = 1.0f / (ray + 1);
        for (int tap = 0; tap < occlusionSamples; ++tap)
            rayOffsets[ray][tap] = direction * reach[tap];
    }

    const float inverseWidth = 1.0f / size.width(), inverseHeight = 1.0f / size.height();
    const float scaleX = height.width * inverseWidth, scaleY = height.height * inverseHeight;
    int first = 0;
    for (const int last : normalIntegrationPassEnds(checkpoint || orientation.live())) {
        const float sourceY = orientation.multiplier();
        rows(size, [&](int y) {
            auto *line = result.data() + std::size_t(y) * size.width() * 2;
            for (int x = 0; x < size.width(); ++x) {
                if (cancel && cancel->load(std::memory_order_relaxed))
                    return;
                const float u = (x + 0.5f) * inverseWidth, v = 1 - (y + 0.5f) * inverseHeight;
                const float seedX = u * 12.9898f + v * 78.233f;
                const float seedY = v * 12.9898f + u * 78.233f;
                std::array<QVector2D, occlusionSamples> jitter;
                for (int tap = 0; tap < occlusionSamples; ++tap) {
                    const float offset = (tap + 1) * 137.9462f;
                    const float progress = float(tap + 1) / occlusionSamples * 0.1f;
                    jitter[tap] = QVector2D(fraction(std::sin(seedX + offset) * 43758.5453f),
                        fraction(std::sin(seedY + offset) * 43758.5453f)) * progress;
                }

                const float heightX = (x + 0.5f) * scaleX - 0.5f;
                const float heightY = (y + 0.5f) * scaleY - 0.5f;
                const float center = hasHeight ? height.d3dSample(heightX, heightY) : 0;
                std::array<float, 2> averaged = first == 0 ? std::array<float, 2>{} :
                    std::array<float, 2>{line[x * 2], line[x * 2 + 1]};
                for (int ray = first; ray < last; ++ray) {
                    float slope = 0, horizon = 0;
                    for (int tap = 0; tap < occlusionSamples; ++tap) {
                        const auto offset = rayOffsets[ray][tap] + jitter[tap];
                        const float dx = offset.x(), dy = offset.y();
                        if (hasNormal) {
                            const auto normalSample = uniformNormal ? normal.pixels.front() : normal.d3dSample(x + dx, y - dy);
                            slope += (normalSample.x() * dx + normalSample.y() * sourceY * dy) * importance[tap] /
                                std::sqrt(dx * dx + dy * dy);
                        }
                        if (hasHeight) {
                            const float h = height.d3dSample(heightX + dx * scaleX, heightY - dy * scaleY);
                            const float rise = std::max(0.0f, (h - center) * depth);
                            const float distance = std::sqrt(reachSquared[tap] + rise * rise);
                            horizon = std::max(horizon, rise / std::max(10.0f, distance));
                        }
                    }
                    const float orientation = slope / totalImportance;
                    const float normalBase = saturate(orientation + 1);
                    const float normalSquared = normalBase * normalBase;
                    const float normalFifth = normalSquared * normalSquared * normalBase;
                    const float normalOcclusion = std::sqrt(normalFifth *
                        std::pow(saturate(orientation + 0.5f), 0.2f));
                    const float blend = averageWeights[ray];
                    averaged[0] = roundHalf(std::fma(normalOcclusion - averaged[0], blend, averaged[0]));
                    averaged[1] = roundHalf(std::fma((1 - horizon) - averaged[1], blend, averaged[1]));
                }
                line[x * 2] = averaged[0];
                line[x * 2 + 1] = averaged[1];
            }
        }, occlusionSamples * (last - first), &mapFilterPool());
        checkMapPreview(cancel);
        if (checkpoint && last != normalIntegrationDirections)
            checkpoint();
        first = last;
    }
}

bool hasDepthVariation(const QImage &height, const HeightField *detail)
{
    if (detail) {
        const auto first = detail->samples.front();
        return std::ranges::any_of(detail->samples, [first](qfloat16 value) { return value != first; });
    }
    const float first = height.pixelColor(0, 0).redF();
    for (int y = 0; y < height.height(); ++y) {
        for (int x = 0; x < height.width(); ++x) {
            if (height.pixelColor(x, y).redF() != first)
                return true;
        }
    }
    return false;
}

std::shared_ptr<const PreviewField> occlusionField(const Material &material, const QJsonObject &p,
    bool interactive, const std::atomic_bool *cancel, const PreviewFieldUpdate &update,
    const std::atomic_bool *sourceFlipped = nullptr)
{
    struct IntegrationKey {
        qint64 normal, height;
        std::shared_ptr<const HeightField> detailHeight;
        QSize size;
        float spread, depth;
        bool directX;
        QByteArray renderer;
        bool operator==(const IntegrationKey &) const = default;
    };
    struct CachedOcclusion {
        IntegrationKey key;
        PreviewField field;
    };
    static std::mutex mutex;
    static std::weak_ptr<const CachedOcclusion> cache;
    static const QImage defaultNormal = [] {
        // The released AO editor binds its flat_normal texture when no Normal map is present.
        QImage image(1, 1, QImage::Format_RGB32);
        image.fill(qRgb(127, 127, 255));
        return image;
    }();

    const auto &normalSource = material[Map::Normal], &heightSource = material[Map::Height];
    const QSize size = normalSource.isNull() ? heightSource.size() : normalSource.size();
    const OcclusionLevels levels(p);
    const float spread = number(p, "Spread"), depth = number(p, "Depth");
    QImage normal;
    if ((interactive || levels.blend < 1) && !size.isEmpty())
        normal = normalSource.isNull() ? defaultNormal : normalSource;
    QImage height = (interactive || levels.blend > 0) && depth > 0 ? heightSource : QImage();
    auto detail = height.isNull() ? nullptr : material.detailHeight();
    // A constant height has a zero rise at every offset and contributes a full white depth channel.
    if (!height.isNull() && !hasDepthVariation(height, detail.get())) {
        height = {};
        detail.reset();
    }
    NormalIntegrationOrientation orientation(normal.isNull() || normalSource.isNull() ? nullptr : sourceFlipped);
    const IntegrationKey key{normal.cacheKey(), height.cacheKey(), detail, size, spread, depth, material.directX,
        qgetenv("MATERIALIZE_RENDERER").toLower()};

    const std::scoped_lock lock(mutex);
    checkMapPreview(cancel);
    if (const auto cached = cache.lock(); cached && cached->key == key && !orientation.flipped())
        return {cached, &cached->field};

    const auto result = std::make_shared<CachedOcclusion>(CachedOcclusion{key, PreviewField{size, FieldKind::Occlusion,
        std::vector<float>(std::size_t(size.width()) * size.height() * 2)}});
    auto &field = result->field;
    std::function<void()> checkpoint;
    if (update) {
        checkpoint = [&] {
            checkMapPreview(cancel);
            update(std::make_shared<PreviewField>(field));
        };
    }
    if ((normal.isNull() && height.isNull()) ||
        !integrateOcclusionGl(normal, height, size, spread, depth, material.directX, field.values, cancel,
            checkpoint, orientation, detail.get())) {
        checkMapPreview(cancel);
        integrateOcclusionCpu(normal, height, detail.get(), size, spread, depth, material.directX,
            field.values, cancel, checkpoint, orientation);
    }
    checkMapPreview(cancel);
    if (!orientation.sampledFlippedNormal())
        cache = result;
    return {result, &field};
}

QImage occlusionImage(const PreviewField &field, const QJsonObject &p, const std::atomic_bool *cancel)
{
    const OcclusionLevels levels(p);
    auto image = grayImage(field.size, [&](int x, int y) {
        const auto offset = (std::size_t(y) * field.size.width() + x) * 2;
        return levels.apply(field.values[offset], field.values[offset + 1]);
    }, false, cancel);
    checkMapPreview(cancel);
    return image;
}

QImage ambientOcclusion(const Material &material, const QJsonObject &p, bool interactive,
    std::shared_ptr<const PreviewField> *preview, const std::atomic_bool *cancel, const PreviewFieldUpdate &update)
{
    const auto integrated = occlusionField(material, p, interactive, cancel, update);
    if (preview)
        *preview = integrated;
    return occlusionImage(*integrated, p, cancel);
}

std::shared_ptr<const PreviewField> propertyLayers(const Material &material, const QJsonObject &p, FieldKind kind,
    const std::atomic_bool *cancel)
{
    static std::mutex mutex;
    static qint64 previousImage = 0;
    static int previousDetail = 0, previousFilter = 0;
    static std::weak_ptr<const PreviewField> cache;

    const QImage &image = material.diffuse(!p.value("useAdjustedDiffuse").toBool());
    const QSize size = material[Map::Diffuse].isNull() ? image.size() : material[Map::Diffuse].size();
    const int detail = qRound(number(p, "OverlayBlurSize")), filter = qRound(number(p, "BlurSize"));
    const QImage metal = kind == FieldKind::Smoothness ? material[Map::Metallic] : QImage();
    const std::scoped_lock lock(mutex);
    checkMapPreview(cancel);
    const auto cached = cache.lock();
    const bool sameImage = cached && image.cacheKey() == previousImage && size == cached->size;
    const bool sameDetail = sameImage && detail == previousDetail;
    const bool sameFilter = sameImage && filter == previousFilter;
    if (sameDetail && sameFilter && cached->kind == kind && cached->diffuse.metallic.cacheKey() == metal.cacheKey())
        return cached;

    auto next = std::make_shared<PreviewField>(PreviewField{size, kind, {}});
    auto &layers = next->diffuse;
    layers.source = sameImage ? cached->diffuse.source : colorEditorSource(image);
    if (layers.source.isNull())
        throw Error("Could not prepare the diffuse source image.");
    layers.metallic = metal;
    if (sameDetail)
        layers.detail = cached->diffuse.detail;
    if (sameFilter)
        layers.filtered = cached->diffuse.filtered;
    const bool sameSize = layers.source.size() == size;
    // The Windows sample buffer is ARGB32 even when it is a copy of the source.
    if (sameSize && filter == 0)
        layers.filtered = layers.source.convertToFormat(QImage::Format_RGB32);
    if ((layers.detail.isNull() || layers.filtered.isNull()) &&
        !filterPropertyLayersGl(layers, size, detail, filter, cancel)) {
        checkMapPreview(cancel);
        const auto original = resampleGrid(rgbPreserving16Bits(layers.source), size, cancel, /*d3dSampling=*/true);
        if (layers.detail.isNull())
            layers.detail = colorBlurLayer(original, detail, BlurStorage::Byte, cancel);
        if (layers.filtered.isNull())
            layers.filtered = filter == detail ? layers.detail :
                colorBlurLayer(original, filter, BlurStorage::Byte, cancel);
    }
    checkMapPreview(cancel);
    cache = next;
    previousImage = image.cacheKey();
    previousDetail = detail;
    previousFilter = filter;
    return next;
}

QImage materialProperty(const Material &material, const QJsonObject &p, FieldKind kind,
    std::shared_ptr<const PreviewField> *preview, const std::atomic_bool *cancel)
{
    const auto field = propertyLayers(material, p, kind, cancel);
    if (preview)
        *preview = field;
    const auto &layers = field->diffuse;
    const auto metal = layers.metallic.isNull() ? Grid<float>(QSize(0, 0)) : redChannel(layers.metallic);
    const PropertyLevels levels(kind, p);
    if (auto edited = applyPropertyGl(*field, levels, metal.size(), metal.pixels, cancel); !edited.isNull())
        return edited;
    checkMapPreview(cancel);
    const QSize size = field->size;
    const auto source = layers.source.size() == size ? std::nullopt : std::optional{rgbPreserving16Bits(layers.source)};
    const bool resizeMetal = metal.size() != size;
    const auto result = grayImage(size, [&](int x, int y) {
        const float u = (x + 0.5f) / size.width(), v = (y + 0.5f) / size.height();
        const Vec origin = source ? source->d3dUv(u, v) : colorEditorPixel(layers.source, x, y);
        const float metallic = metal.width == 0 ? 0 : resizeMetal ? metal.d3dUv(u, v) : metal.line(y)[x];
        return levels.apply(origin, colorEditorPixel(layers.detail, x, y), colorEditorPixel(layers.filtered, x, y),
            metallic, false);
    }, false, cancel, 3);
    checkMapPreview(cancel);
    return result;
}

struct OverlapTile {
    template<class Coordinate>
    struct Axis {
        Coordinate first, second;
        float amount;
    };

    template<class T>
    struct Corners {
        T upperLeft, upperRight, lowerLeft, lowerRight;
    };

    const float overlapX, overlapY, falloff;
    const bool useHeight;
    const float inverseX = overlapX > 0 ? 1 / overlapX : 0;
    const float inverseY = overlapY > 0 ? 1 / overlapY : 0;
    const float inverseBlendWidth = 1 / (falloff + falloff);

    static float joinHeight(float a, float b, float amount)
    {
        return std::max(a + (1 - amount), b + amount) - 1 + std::min(amount, 1 - amount);
    }

    float weight(float a, float b, float amount) const
    {
        const float t = saturate(((b + amount) - (a + (1 - amount)) + falloff) * inverseBlendWidth);
        return t * t * (3 - 2 * t);
    }

    static Axis<float> axis(float uv, float overlap, float inverse)
    {
        const float crop = 1 - overlap;
        return {uv * crop, (fraction(uv - overlap) + overlap) * crop, saturate((1 - uv - crop) * inverse)};
    }

    Axis<float> column(float u) const { return axis(u, overlapX, inverseX); }

    Axis<float> row(float v) const
    {
        const auto y = axis(v, overlapY, inverseY);
        return {1 - y.first, 1 - y.second, y.amount};
    }

    template<class Coordinate, class Read>
    static auto corners(const Axis<Coordinate> &x, const Axis<Coordinate> &y, const Read &read)
    {
        return Corners{read(x.first, y.first), read(x.second, y.first),
            read(x.first, y.second), read(x.second, y.second)};
    }

    static float blendHeight(const Corners<float> &height, float mx, float my)
    {
        const float upper = joinHeight(height.upperLeft, height.upperRight, mx);
        const float lower = joinHeight(height.lowerLeft, height.lowerRight, mx);
        return joinHeight(upper, lower, my);
    }

    template<class T>
    T blend(const Corners<T> &color, const Corners<float> &height, float mx, float my) const
    {
        const float upperHeight = joinHeight(height.upperLeft, height.upperRight, mx);
        const float lowerHeight = joinHeight(height.lowerLeft, height.lowerRight, mx);
        const auto upper = mix(color.upperLeft, color.upperRight, weight(height.upperLeft, height.upperRight, mx));
        const auto lower = mix(color.lowerLeft, color.lowerRight, weight(height.lowerLeft, height.lowerRight, mx));
        return mix(upper, lower, weight(upperHeight, lowerHeight, my));
    }

    template<class Height>
    float sampleHeight(const Height &height, float u, float v) const
    {
        const auto x = column(u), y = row(v);
        return blendHeight(corners(x, y, height), x.amount, y.amount);
    }

    template<class Sample, class Height>
    auto sample(const Sample &image, const Height &height, float u, float v) const
    {
        const auto x = column(u), y = row(v);
        return blend(corners(x, y, image), corners(x, y, height), x.amount, y.amount);
    }
};

// Every pixel in a column or row uses the same lookups along that axis.
struct OverlapLookup {
    struct Axis {
        GridAxisSample first, second;
        float amount;
        bool sameSample;
    };
    std::vector<Axis> columns, rows;

    OverlapLookup(const OverlapTile &overlap, QSize target, QSize source)
        : columns(target.width()), rows(target.height())
    {
        for (int x = 0; x < target.width(); ++x)
            columns[x] = texels(overlap.column((x + 0.5f) / target.width()), source.width());
        for (int y = 0; y < target.height(); ++y)
            rows[y] = texels(overlap.row((target.height() - y - 0.5f) / target.height()), source.height());
    }

    template<class T>
    OverlapTile::Corners<T> corners(const Grid<T> &grid, int x, int y) const
    {
        return readCorners(x, y, [&](int sx, int sy) { return grid.line(sy)[sx]; });
    }

    template<class Pixel>
    auto readCorners(int x, int y, const Pixel &pixel) const
    {
        const auto sample = [&](GridAxisSample column, GridAxisSample row) {
            return sampleGrid(column, row, pixel);
        };
        const auto &column = columns[x];
        const auto &row = rows[y];
        // Snapped coordinates can coincide outside the seam. Reuse the sample and keep the blend order.
        const auto upperLeft = sample(column.first, row.first);
        const auto upperRight = column.sameSample ? upperLeft : sample(column.second, row.first);
        const auto lowerLeft = row.sameSample ? upperLeft : sample(column.first, row.second);
        const auto lowerRight = row.sameSample ? upperRight :
            column.sameSample ? lowerLeft : sample(column.second, row.second);
        return OverlapTile::Corners{upperLeft, upperRight, lowerLeft, lowerRight};
    }

private:
    static Axis texels(OverlapTile::Axis<float> uv, int length)
    {
        const float first = uv.first * length - 0.5f, second = uv.second * length - 0.5f;
#if defined(__SSE2__)
        const auto fixed = fixedLinearTexel(first, second);
        const auto a = fixedGridAxisSample(_mm_cvtsi128_si32(fixed), length);
        const auto b = fixedGridAxisSample(_mm_cvtsi128_si32(_mm_srli_si128(fixed, sizeof(int))), length);
#else
        const auto a = gridAxisSample(snapLinearTexel(first), length);
        const auto b = gridAxisSample(snapLinearTexel(second), length);
#endif
        // The first index determines the second at a fixed axis length.
        const bool sameSample = a.first == b.first &&
            std::bit_cast<quint32>(a.fraction) == std::bit_cast<quint32>(b.fraction);
        return {a, b, uv.amount, sameSample};
    }
};

struct SplatTile {
    std::vector<TileStamp> stamps;
    QVector2D sourceScale;
    float falloff;

    SplatTile(QSize sourceSize, QSize targetSize, const QJsonObject &p)
        : falloff(0.01f + 0.5f * number(p, "Falloff"))
    {
        const float source = float(sourceSize.width()) / sourceSize.height();
        const float target = float(targetSize.width()) / targetSize.height();
        const float wobble = number(p, "SplatWobble");
        sourceScale = QVector2D(std::min(1.0f, 1 / source), std::min(1.0f, source)) * (1 / (1 + wobble));
        const QVector2D targetAspect(std::min(1.0f, target), std::min(1.0f, 1 / target));
        const float rotation = number(p, "SplatRotation");
        const float rotationRandom = number(p, "SplatRotationRandom");
        const float scale = number(p, "SplatScale");
        const float seed = number(p, "SplatRandomize");
        const auto add = [&](float x, float y, float extent) {
            const float phase = seed + 1 + float(stamps.size());
            const float angle = std::fma(rotation, -2 * pi, rotationRandom * std::sin(phase * 472.361f) * (-2 * pi));
            stamps.push_back({{x, y}, {std::sin(phase * 128.352f) * wobble, std::cos(phase * 243.767f) * wobble},
                targetAspect * (1 / (scale * extent)), std::cos(angle), std::sin(angle)});
        };

        // The original chooses the staggered kernel from the target aspect ratio.
        const int shape = qBound(0, qRound(std::abs(std::log2(target))), 3);
        const auto stagger = [&](float x, float y, float extent) {
            if (target >= 1)
                add(x, y, extent);
            else
                add(y, x, extent);
        };
        if (shape == 0) {
            add(0, 0.25f, 0.8f);
            add(0.5f, 0.25f, 0.8f);
            add(0.25f, 0.75f, 0.8f);
            add(0.75f, 0.75f, 0.8f);
        } else if (shape == 1) {
            for (float x : {0.0f, 0.333f, 0.666f})
                stagger(x, 0.25f, 0.5f);
            for (float x : {0.166f, 0.5f, 0.833f})
                stagger(x, 0.75f, 0.5f);
        } else {
            const int count = shape == 2 ? 4 : 8;
            const float extent = count == 4 ? 0.4f : 0.25f;
            for (int i = 0; i < count; ++i)
                stagger(float(i) / count, i % 2 == 0 ? 0.375f : 0.625f, extent);
        }
    }

    static float roundedStamp(float value)
    {
        return renderTargetByte(value) / 255.0f;
    }

    static Vec roundedStamp(Vec value)
    {
        return {roundedStamp(value.x()), roundedStamp(value.y()), roundedStamp(value.z())};
    }

    static float multiplyAdd(float factor, float value, float offset)
    {
        // Keep the intermediate wide on software renderers without a hardware float FMA.
        return float(double(factor) * value + offset);
    }

    static float blendStamp(float patch, float current, float keep)
    {
        return multiplyAdd(keep, current - patch, patch);
    }

    static Vec blendStamp(Vec patch, Vec current, float keep)
    {
        return {blendStamp(patch.x(), current.x(), keep), blendStamp(patch.y(), current.y(), keep),
            blendStamp(patch.z(), current.z(), keep)};
    }

    template<class Sample, class Height>
    auto sample(const Sample &image, const Height &height, float u, float v, Map map, bool half, bool directX) const
    {
        using T = decltype(image(u, v));
        const float edge = map == Map::Height ? 0.26f : falloff;
        const float inverseBlendWidth = 1 / (edge + edge);
        const auto stored = [half](auto value) { return half ? roundHalf(value) : roundedStamp(value); };
        T output{};
        float targetHeight = 0;
        for (const auto &stamp : stamps) {
            for (int dy = 1; dy >= -1; --dy) {
                const float py = (v - stamp.center.y() + dy) * stamp.scale.y();
                for (int dx = 1; dx >= -1; --dx) {
                    const float px = (u - stamp.center.x() + dx) * stamp.scale.x();
                    const float x = multiplyAdd(stamp.cosine, px, -stamp.sine * py);
                    const float y = multiplyAdd(stamp.cosine, py, stamp.sine * px);
                    const float maskX = 1 - saturate(2 * std::abs(x));
                    const float maskY = 1 - saturate(2 * std::abs(y));
                    const float maskEdge = multiplyAdd(maskX, maskY, -0.1f);
                    if (maskEdge <= 0 && targetHeight >= edge)
                        continue;

                    const float su = multiplyAdd(x, sourceScale.x(), stamp.sampleOffset.x()) + 0.5f;
                    const float sv = multiplyAdd(y, sourceScale.y(), stamp.sampleOffset.y()) + 0.5f;
                    float patchHeight = 0;
                    if (maskEdge > 0) {
                        const float h = height(su, 1 - sv);
                        // Coverage reaches one at the threshold where a stamp starts adding height.
                        patchHeight = (h + 0.2f) * std::pow(saturate(maskEdge * 2), 0.3f);
                    }
                    const float t = saturate(((targetHeight - patchHeight) + edge) * inverseBlendWidth);
                    const float keep = t * t * multiplyAdd(-2.f, t, 3.f);
                    if (keep < 1) {
                        T patch = image(su, 1 - sv);
                        if constexpr (std::is_same_v<T, Vec>) {
                            if (map == Map::Normal) {
                                const float nx = patch.x() * 2 - 1, ny = patch.y() * 2 - 1;
                                const float sine = directX ? stamp.sine : -stamp.sine;
                                patch.setX(multiplyAdd(multiplyAdd(stamp.cosine, nx, -sine * ny), 0.5f, 0.5f));
                                patch.setY(multiplyAdd(multiplyAdd(stamp.cosine, ny, sine * nx), 0.5f, 0.5f));
                            }
                        }
                        output = blendStamp(patch, output, keep);
                    }
                    targetHeight = std::max(targetHeight, patchHeight);
                }
            }
            output = stored(output);
            // A Blit stores the height in the alpha channel after each stamp.
            targetHeight = 1 / stored(1 / (targetHeight + 1)) - 1;
        }
        return output;
    }
};

template<class Read>
auto probeTileImage(const QImage &image, float u, float v, const Read &read)
{
    const auto texel = snapLinearTexel(QVector2D(u * image.width() - 0.5f, v * image.height() - 0.5f));
    return sampleGrid(image.size(), texel.x(), texel.y(), [&](int x, int y) { return read(image.pixelColor(x, y)); });
}

template<class Sample>
bool tileReadbackMatches(const QImage &baked, const Sample &expected)
{
    constexpr int probes = 8;
    constexpr float tolerance = 0.08f;
    int differences = 0;
    for (int row = 0; row < probes; ++row) {
        const int y = (2 * row + 1) * baked.height() / (2 * probes);
        for (int column = 0; column < probes; ++column) {
            const int x = (2 * column + 1) * baked.width() / (2 * probes);
            const Vec want = clipped(expected(x, y));
            const auto pixel = baked.pixelColor(x, y);
            const auto delta = want - Vec(pixel.redF(), pixel.greenF(), pixel.blueF());
            if (std::max({std::abs(delta.x()), std::abs(delta.y()), std::abs(delta.z())}) > tolerance &&
                ++differences >= 4)
                return false;
        }
    }
    return true;
}

auto readTileBytes(const QImage &source)
{
    if (source.isNull())
        throw Error("Could not prepare the tile source image.");
    // Each byte always rounds to the same value in the player's half-float source pass.
    static const auto channels = [] {
        std::array<float, 256> values;
        for (int i = 0; i < int(values.size()); ++i)
            values[i] = roundHalf(i / 255.0f);
        return values;
    }();
    return [bits = source.constBits(), stride = source.bytesPerLine()](int x, int y) {
        const QRgb pixel = reinterpret_cast<const QRgb *>(bits + y * stride)[x];
        return Vec(channels[qRed(pixel)], channels[qGreen(pixel)], channels[qBlue(pixel)]);
    };
}

Grid<Vec> tileColors(const QImage &image)
{
    if (has16BitChannels(image.format())) {
        return grid<Vec>(image.size(), [&](int x, int y) {
            const auto color = image.pixelColor(x, y);
            return roundHalf(Vec(color.redF(), color.greenF(), color.blueF()));
        });
    }
    const QImage source = image.convertToFormat(QImage::Format_RGB32);
    return grid<Vec>(source.size(), readTileBytes(source));
}

void tileMaps(Material &material, const QJsonObject &p, const std::atomic_bool *cancel, int previewLimit = 0,
    TileComputeCache *cache = nullptr, TileBakeResult prepared = {})
{
    checkMapPreview(cancel);
    const auto detail = material.detailHeight();
    const auto &sourceHeight = material[Map::Height];
    const QSize sourceSize = sourceHeight.isNull() ? material.size() : sourceHeight.size();
    QImage heightImage = p.value("UseHeight").toBool() ? sourceHeight : QImage();
    const OverlapTile overlap{number(p, "OverlapX"), number(p, "OverlapY"),
        0.01f + number(p, "Falloff") * 0.5f, !heightImage.isNull()};
    const bool isSplat = p.value("Technique") == "Splat";
    const bool usePrepared = !isSplat && previewLimit == 0 && (prepared.detailHeight ||
        std::ranges::any_of(prepared.maps, [](const QImage &image) { return !image.isNull(); }));
    // Keep the original map keys for any GPU bakes after a prepared map is installed.
    const auto inputs = usePrepared ? std::optional(material) : std::nullopt;
    std::optional<TileCompute> compute;
    const auto ensureCompute = [&]() -> TileCompute & {
        if (!compute)
            compute.emplace(inputs ? *inputs : material, heightImage, isSplat, cancel, cache);
        return *compute;
    };
    if (!usePrepared)
        ensureCompute();
    const bool openGlOverlap = !isSplat && compute && compute->available();
    std::optional<Grid<float>> height;
    std::optional<OverlapLookup> heightLookup;
    QSize heightTarget;
    const auto prepareCpuSampling = [&](QSize target) {
        if (!heightImage.isNull()) {
            height.emplace(heightImage.size());
            rows(height->size(), [&](int y) {
                if (!cancel || !cancel->load(std::memory_order_relaxed))
                    readTileHeightRow(heightImage, y, height->line(y));
            }, 1, &mapFilterPool());
            checkMapPreview(cancel);
            heightImage = {};
        }
        if (!isSplat && height && heightTarget != target) {
            heightLookup.emplace(overlap, target, height->size());
            heightTarget = target;
        }
    };
    const auto sampleHeight = [&](float u, float v) {
        if (height)
            return height->d3dUv(u, v);
        if (heightImage.isNull())
            return 0.5f;
        return probeTileImage(heightImage, u, v, [](QColor color) { return blurByte(color.redF()); });
    };
    const auto cpuHeight = [&](int x, int y) {
        return OverlapTile::blendHeight(heightLookup->corners(*height, x, y),
            heightLookup->columns[x].amount, heightLookup->rows[y].amount);
    };
    const auto cpuOverlap = [&](const auto &colors, const OverlapLookup &sourceLookup, int x, int y) {
        constexpr OverlapTile::Corners<float> neutral{0.5f, 0.5f, 0.5f, 0.5f};
        const auto weights = heightLookup ? heightLookup->corners(*height, x, y) : neutral;
        return overlap.blend(colors, weights,
            sourceLookup.columns[x].amount, sourceLookup.rows[y].amount);
    };
    for (std::size_t i = 0; i < material.maps.size(); ++i) {
        checkMapPreview(cancel);
        QImage &image = material.maps[i];
        if (image.isNull())
            continue;
        const Map map = static_cast<Map>(i);
        const QSize fullSize = tileOutputSize(image.size(), p);
        const QSize targetSize = reducedTileSize(fullSize, previewLimit, openGlOverlap);
        const auto splat = isSplat ? std::optional{SplatTile(sourceSize, fullSize, p)} : std::nullopt;
        const auto stamps = splat ? std::span<const TileStamp>(splat->stamps) : std::span<const TileStamp>();
        const bool heightWeightsOnly = map == Map::Height && overlap.useHeight && !splat;
        const auto format = tileMapFormat(image, map, isSplat);
        const bool half = format == QImage::Format_Grayscale16;
        const bool singleChannel = format != QImage::Format_RGB32;
        const auto sample = [&](const auto &source, int x, int y) {
            const float u = (x + 0.5f) / targetSize.width(), v = (targetSize.height() - y - 0.5f) / targetSize.height();
            return splat ? splat->sample(source, sampleHeight, u, v, map, half, material.directX) :
                overlap.sample(source, sampleHeight, u, v);
        };
        const auto sampleOverlapHeight = [&](int x, int y) {
            const float u = (x + 0.5f) / targetSize.width(), v = (targetSize.height() - y - 0.5f) / targetSize.height();
            return overlap.sampleHeight(sampleHeight, u, v);
        };
        const auto expected = [&](int x, int y) {
            if (heightWeightsOnly)
                return uniform(sampleOverlapHeight(x, y));
            if (singleChannel) {
                const auto red = [&](float u, float v) {
                    return probeTileImage(image, u, v, [](QColor color) { return roundHalf(color.redF()); });
                };
                return uniform(sample(red, x, y));
            }
            const auto rgb = [&](float u, float v) {
                return probeTileImage(image, u, v, [](QColor color) {
                    return roundHalf(Vec(color.redF(), color.greenF(), color.blueF()));
                });
            };
            return sample(rgb, x, y);
        };
        if (usePrepared && !prepared.maps[i].isNull()) {
            auto candidate = std::move(prepared.maps[i]);
            if (candidate.size() == targetSize && candidate.format() == format && tileReadbackMatches(candidate, expected)) {
                image = std::move(candidate);
                continue;
            }
        }
        auto baked = ensureCompute().bake(image, map, targetSize, format, {overlap.overlapX, overlap.overlapY},
            overlap.falloff, splat ? splat->sourceScale : QVector2D(), stamps, material.directX, cancel);
        checkMapPreview(cancel);
        if (!baked.isNull()) {
            // Check distributed points before an incorrect GPU readback reaches the preview or project.
            if (tileReadbackMatches(baked, expected)) {
                image = std::move(baked);
                continue;
            }
            baked = {};
            compute->disable();
        }
        prepareCpuSampling(targetSize);
        const int work = splat ? int(stamps.size()) * 9 : 8;
        const auto sourceLookup = splat || heightWeightsOnly ? std::nullopt :
            std::optional{OverlapLookup(overlap, targetSize, image.size())};
        const auto sampleCpu = [&](const auto &data, int x, int y) {
            if (sourceLookup)
                return cpuOverlap(sourceLookup->corners(data, x, y), *sourceLookup, x, y);
            const auto source = [&](float u, float v) { return data.d3dUv(u, v); };
            return sample(source, x, y);
        };
        if (heightWeightsOnly) {
            image = grayImage<renderTargetByte>(targetSize, [&](int x, int y) {
                const float value = cpuHeight(x, y);
                return half ? roundHalf(value) : value;
            }, half, cancel, work);
        } else if (singleChannel) {
            auto data = redChannel(image);
            for (auto &value : data.pixels)
                value = roundHalf(value);
            image = grayImage<renderTargetByte>(targetSize, [&](int x, int y) {
                const float value = sampleCpu(data, x, y);
                return half && !isSplat ? roundHalf(value) : value;
            }, half, cancel, work);
        } else if (sourceLookup && !has16BitChannels(image.format())) {
            // Decode the sampled bytes in place, using the same half-float channel values.
            const QImage source = image.convertToFormat(QImage::Format_RGB32);
            const auto pixel = readTileBytes(source);
            image = rgbImage<renderTargetByte>(targetSize, [&](int x, int y) {
                return cpuOverlap(sourceLookup->readCorners(x, y, pixel), *sourceLookup, x, y);
            }, cancel, work);
        } else {
            const auto data = tileColors(image);
            image = rgbImage<renderTargetByte>(targetSize,
                [&](int x, int y) { return sampleCpu(data, x, y); }, cancel, work);
        }
    }
    if (detail) {
        checkMapPreview(cancel);
        const QSize fullSize = tileOutputSize(detail->size, p);
        const QSize size = reducedTileSize(fullSize, previewLimit, openGlOverlap);
        const auto splat = isSplat ? std::optional{SplatTile(sourceSize, fullSize, p)} : std::nullopt;
        const auto stamps = splat ? std::span<const TileStamp>(splat->stamps) : std::span<const TileStamp>();
        std::shared_ptr<HeightField> tiled;
        if (usePrepared && prepared.detailHeight && prepared.detailHeight->size == size &&
            prepared.detailHeight->samples.size() == std::size_t(size.width()) * size.height())
            tiled = std::move(prepared.detailHeight);
        if (!tiled) {
            tiled = ensureCompute().bakeDetailHeight(*detail, size, {overlap.overlapX, overlap.overlapY},
                overlap.falloff, splat ? splat->sourceScale : QVector2D(), stamps, cancel);
        }
        checkMapPreview(cancel);
        if (!tiled) {
            prepareCpuSampling(size);
            tiled = std::make_shared<HeightField>(HeightField{size,
                std::vector<qfloat16>(std::size_t(size.width()) * size.height())});
            const auto render = [&](const auto &sample) {
                rows(size, [&](int y) {
                    if (cancel && cancel->load(std::memory_order_relaxed))
                        return;
                    auto *line = tiled->samples.data() + std::size_t(y) * size.width();
                    for (int x = 0; x < size.width(); ++x)
                        line[x] = qfloat16(sample(x, y));
                }, splat ? int(stamps.size()) * 9 : 8, &mapFilterPool());
            };
            if (!splat && overlap.useHeight) {
                render(cpuHeight);
            } else {
                const auto data = heightSamples({}, detail.get());
                if (splat) {
                    const auto source = [&](float u, float v) { return data.d3dUv(u, v); };
                    render([&](int x, int y) {
                        const float u = (x + 0.5f) / size.width(), v = (size.height() - y - 0.5f) / size.height();
                        return splat->sample(source, sampleHeight, u, v, Map::Height, true, false);
                    });
                } else {
                    const OverlapLookup sourceLookup(overlap, size, data.size());
                    render([&](int x, int y) { return cpuOverlap(sourceLookup.corners(data, x, y), sourceLookup, x, y); });
                }
            }
        }
        checkMapPreview(cancel);
        material.setDetailHeight(std::move(tiled));
    } else {
        material.setDetailHeight({});
    }
    checkMapPreview(cancel);
}

template<class T, typename Sample>
Grid<T> alignmentPass(QSize size, Sample sample, bool half, const std::atomic_bool *cancel)
{
    Grid<T> output(size);
    rows(output.size(), [&](int y) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            return;
        const float v = (y + 0.5f) / output.height;
        auto *line = output.line(y);
        for (int x = 0; x < output.width; ++x) {
            const auto value = sample(x, y, (x + 0.5f) / output.width, v);
            line[x] = half ? roundHalf(value) : blurByte(value);
        }
    }, 5, &mapFilterPool());
    checkMapPreview(cancel);
    return output;
}

template<class T>
Grid<T> alignmentLens(const Grid<T> &source, const QImage &image, QSize size, float strength, float aspect,
    bool half, bool mipmapped,
    const std::atomic_bool *cancel)
{
    std::vector<Grid<T>> smaller;
    if (mipmapped && !half && (strength != 0 || size.width() < source.width || size.height() < source.height)) {
        for (const auto &level : previewMips(previewPixels(image, false))) {
            checkMapPreview(cancel);
            if constexpr (std::is_same_v<T, Vec>)
                smaller.push_back(rgbPreserving16Bits(level));
            else
                smaller.push_back(gray(level));
        }
    }
    const float scale = 1 - 0.5f * strength;
    const float slope = 2 * strength * scale;
    return alignmentPass<T>(size, [&](int, int, float u, float v) {
        const QVector2D offset(u - 0.5f, v - 0.5f);
        const float x = offset.x() * aspect, y = offset.y();
        const float correction = (1 + (x * x + y * y) * strength) * scale;
        const QVector2D at = QVector2D(0.5f, 0.5f) + offset * correction;
        if (half)
            return source.d3dClampedUv(at.x(), at.y());
        if (smaller.empty())
            return source.d3dUv(fraction(at.x()), fraction(at.y()));

        const QVector2D dx = (QVector2D(correction, 0) + offset * (slope * x * aspect)) / size.width();
        const QVector2D dy = (QVector2D(0, correction) + offset * (slope * y)) / size.height();
        return samplePreviewMip(source.size(), int(smaller.size()), at, dx, dy, [&](int level, QVector2D tap) {
            return (level == 0 ? source : smaller[level - 1]).d3dUv(fraction(tap.x()), fraction(tap.y()));
        });
    }, half, cancel);
}

template<class T>
Grid<T> alignmentWarp(const Grid<T> &lens, const AlignmentTransform &transform, bool half, const std::atomic_bool *cancel)
{
    const auto &corners = transform.corners;
    auto corrected = alignmentPass<T>(lens.size(), [&](int, int, float u, float v) {
        const auto at = mix(mix(corners[0], corners[1], u), mix(corners[2], corners[3], u), v);
        return lens.d3dClampedUv(at.x(), at.y());
    }, half, cancel);
    if (transform.perspectiveX != 0 || transform.perspectiveY != 0) {
        const auto columns = transform.perspectiveX != 0 ?
            alignmentPerspectiveCoordinates(lens.width, transform.perspectiveX) : std::vector<float>{};
        // The slider's vertical direction follows bottom-up UVs, while image rows run top-down.
        const auto rows = transform.perspectiveY != 0 ?
            alignmentPerspectiveCoordinates(lens.height, -transform.perspectiveY) : std::vector<float>{};
        corrected = alignmentPass<T>(lens.size(), [&](int x, int y, float u, float v) {
            return corrected.d3dClampedUv(columns.empty() ? u : columns[x], rows.empty() ? v : rows[y]);
        }, half, cancel);
    }
    return corrected;
}

void alignMaps(Material &material, const QJsonObject &settings, const std::atomic_bool *cancel)
{
    const auto reference = material[alignmentMap(material, settings.value("PreviewMap").toString())].size();
    const float aspect = float(reference.width()) / reference.height();
    const auto transform = alignmentTransform(settings);
    if (alignMapsGl(material, transform, aspect, cancel))
        return;
    for (std::size_t i = 0; i < material.maps.size(); ++i) {
        checkMapPreview(cancel);
        auto &image = material.maps[i];
        if (image.isNull())
            continue;
        const QSize size = image.size();
        const bool half = i == index(Map::Height) && image.format() == QImage::Format_Grayscale16;
        const bool mipmapped = material.hasPreviewMipmaps(static_cast<Map>(i));
        if (half || image.format() == QImage::Format_Grayscale8) {
            const auto lens = alignmentLens(gray(image), image, size, transform.lens, aspect, half, mipmapped, cancel);
            const auto aligned = alignmentWarp(lens, transform, half, cancel);
            image = grayImage(size, [&](int x, int y) { return aligned.line(y)[x]; }, half);
        } else {
            const auto lens = alignmentLens(rgbPreserving16Bits(image), image, size, transform.lens, aspect, false,
                mipmapped, cancel);
            const auto aligned = alignmentWarp(lens, transform, false, cancel);
            image = rgbImage(size, [&](int x, int y) { return aligned.line(y)[x]; });
        }
    }
}

struct LegacyAlignment {
    float offsetX, offsetY, scaleX, scaleY, cosine, sine, perspectiveX, perspectiveY, lens;
    QVector2D topLeft, topRight, bottomLeft, bottomRight;

    QVector2D coordinates(float u, float v, float aspect) const
    {
        const QVector2D corner = mix(mix(topLeft, topRight, u), mix(bottomLeft, bottomRight, u), v);
        const float x = corner.x() - 0.5f - offsetX, y = corner.y() - 0.5f - offsetY;
        const float rx = x * cosine + y * sine, ry = y * cosine - x * sine;
        const float perspective = std::max(0.1f, 1 + rx * perspectiveX + ry * perspectiveY);
        const float px = rx / (scaleX * perspective), py = ry / (scaleY * perspective);
        const float radiusSquared = px * px * aspect * aspect + py * py;
        const float correction = (1 + radiusSquared * lens) * (1 - 0.5f * lens);
        return {0.5f + px * correction, 0.5f + py * correction};
    }

    template<class T>
    T sample(const Grid<T> &image, float u, float v) const
    {
        const auto at = coordinates(u, v, float(image.width) / image.height);
        return image.uv(at.x(), at.y());
    }

    Vec normal(const Grid<Vec> &image, float u, float v) const
    {
        const float aspect = float(image.width) / image.height;
        const auto at = coordinates(u, v, aspect);
        const auto dx = (coordinates(u + 0.5f / image.width, v, aspect) -
                         coordinates(u - 0.5f / image.width, v, aspect)) * image.width;
        const auto dy = (coordinates(u, v + 0.5f / image.height, aspect) -
                         coordinates(u, v - 0.5f / image.height, aspect)) * image.height;
        const Vec n = image.uv(at.x(), at.y());
        return {n.x() * dx.x() - n.y() * dx.y() / aspect,
                n.y() * dy.y() - n.x() * dy.x() * aspect, n.z()};
    }
};

void remapLegacyAlignment(Material &material, const QJsonObject &p)
{
    const float angle = number(p, "Rotation") * pi / 180;
    const LegacyAlignment alignment{number(p, "OffsetX"), number(p, "OffsetY"),
        number(p, "ScaleX"), number(p, "ScaleY"), std::cos(angle), std::sin(angle),
        number(p, "PerspectiveX"), number(p, "PerspectiveY"), number(p, "Lens"),
        {number(p, "TopLeftX"), number(p, "TopLeftY")},
        {number(p, "TopRightX"), number(p, "TopRightY")},
        {number(p, "BottomLeftX"), number(p, "BottomLeftY")},
        {number(p, "BottomRightX"), number(p, "BottomRightY")}};
    const auto sample = [&](const auto &source, QSize size, int x, int y) {
        const float u = (x + 0.5f) / size.width(), v = (y + 0.5f) / size.height();
        return alignment.sample(source, u, v);
    };
    for (std::size_t i = 0; i < material.maps.size(); ++i) {
        QImage &image = material.maps[i];
        if (image.isNull())
            continue;
        const auto map = static_cast<Map>(i);
        const QSize size = image.size();
        if (map == Map::Height || map == Map::Metallic || map == Map::Smoothness ||
            map == Map::Roughness || map == Map::Edge || map == Map::Occlusion) {
            const auto source = gray(image);
            image = grayImage(size, [&](int x, int y) {
                return sample(source, size, x, y);
            }, map == Map::Height && image.format() == QImage::Format_Grayscale16);
        } else if (map == Map::Normal) {
            const auto source = decodeNormals(rgb(image), material.directX);
            image = rgbImage(size, [&](int x, int y) {
                const float u = (x + 0.5f) / size.width(), v = (y + 0.5f) / size.height();
                Vec n = alignment.normal(source, u, v);
                n.normalize();
                if (material.directX)
                    n.setY(-n.y());
                return n * 0.5f + uniform(0.5f);
            });
        } else {
            // Carry alpha through the identical coordinate and blend passes.
            const auto source = rgb(image);
            if (!image.hasAlphaChannel()) {
                image = rgbImage(size, [&](int x, int y) { return sample(source, size, x, y); });
                continue;
            }
            const QImage rgba = image.convertToFormat(QImage::Format_ARGB32);
            const auto alpha = grid<float>(rgba.size(), [&](int x, int y) {
                return qAlpha(reinterpret_cast<const QRgb *>(rgba.constScanLine(y))[x]) / 255.0f;
            });
            image = rgbImage(size, [&](int x, int y) { return sample(source, size, x, y); })
                .convertToFormat(QImage::Format_ARGB32);
            uchar *bits = image.bits();
            const auto stride = image.bytesPerLine();
            rows(size, [&](int y) {
                auto *line = reinterpret_cast<QRgb *>(bits + stride * y);
                for (int x = 0; x < size.width(); ++x)
                    line[x] = (line[x] & 0x00ffffffu) | (static_cast<QRgb>(byte(sample(alpha, size, x, y))) << 24);
            });
        }
    }
}

QImage pack(const Material &material, const QJsonObject &p)
{
    static const std::array<std::pair<QString, Map>, 6> channels = {{
        {"Height", Map::Height}, {"Metallic", Map::Metallic}, {"Smoothness", Map::Smoothness},
        {"Roughness", Map::Roughness}, {"Edge", Map::Edge}, {"Ao", Map::Occlusion}
    }};
    struct Sampler {
        struct Tap {
            int first, second;
            float firstWeight, secondWeight;
        };
        enum class Storage { Gray8, Gray16, Rgb32, Rgb64, Float };

        const uchar *bits;
        qsizetype stride;
        Storage storage;
        std::optional<Grid<float>> converted;
        std::vector<Tap> columns, rows;

        static std::vector<Tap> taps(int sourceLength, int outputLength)
        {
            std::vector<Tap> result;
            result.reserve(outputLength);
            for (int i = 0; i < outputLength; ++i) {
                const float uv = (i + 0.5f) / outputLength;
                const float texel = uv * sourceLength - 0.5f;
                // Direct3D's linear sampler snaps to a 16.8 texel coordinate before filtering.
                const float snapped = snapLinearTexel(texel);
                const int first = std::floor(snapped);
                const float weight = snapped - first;
                result.push_back({wrap(first, sourceLength), wrap(first + 1, sourceLength), 1 - weight, weight});
            }
            return result;
        }

        explicit Sampler(const QImage &image, QSize outputSize)
            : bits(image.constBits()), stride(image.bytesPerLine()),
              columns(taps(image.width(), outputSize.width())), rows(taps(image.height(), outputSize.height()))
        {
            switch (image.format()) {
            case QImage::Format_Grayscale8:
                storage = Storage::Gray8;
                break;
            case QImage::Format_Grayscale16:
                storage = Storage::Gray16;
                break;
            case QImage::Format_RGB32:
            case QImage::Format_ARGB32:
                storage = Storage::Rgb32;
                break;
            case QImage::Format_RGBX64:
            case QImage::Format_RGBA64:
                storage = Storage::Rgb64;
                break;
            default:
                storage = Storage::Float;
                converted.emplace(redChannel(image));
            }
        }

        float sample(int x, int y) const
        {
            const auto &u = columns[x];
            const auto &v = rows[y];
            const auto filter = [&](const auto *first, const auto *second, auto read) {
                return read(first[u.first]) * u.firstWeight * v.firstWeight +
                    read(second[u.first]) * u.firstWeight * v.secondWeight +
                    read(first[u.second]) * u.secondWeight * v.firstWeight +
                    read(second[u.second]) * u.secondWeight * v.secondWeight;
            };
            const auto samplePixels = [&](const auto *first, const auto *second, auto read) {
                if (u.secondWeight == 0 && v.secondWeight == 0)
                    return read(first[u.first]);
                return filter(first, second, read);
            };
            const auto *first = bits + stride * v.first;
            const auto *second = bits + stride * v.second;
            switch (storage) {
            case Storage::Float:
                return filter(converted->line(v.first), converted->line(v.second), [](float value) { return value; });
            case Storage::Gray16:
                return samplePixels(reinterpret_cast<const quint16 *>(first), reinterpret_cast<const quint16 *>(second),
                    [](quint16 value) { return value / 65535.0f; });
            case Storage::Rgb32:
                return samplePixels(reinterpret_cast<const QRgb *>(first), reinterpret_cast<const QRgb *>(second),
                    [](QRgb value) { return qRed(value) / 255.0f; });
            case Storage::Rgb64:
                return samplePixels(reinterpret_cast<const QRgba64 *>(first), reinterpret_cast<const QRgba64 *>(second),
                    [](QRgba64 value) { return value.red() / 65535.0f; });
            case Storage::Gray8: {
                // Retain the same float rounding as the luminance conversion in gray().
                static const auto gray8 = [] {
                    std::array<float, 256> values;
                    for (int i = 0; i < int(values.size()); ++i)
                        values[i] = luminance(uniform(i)) / 255.0f;
                    return values;
                }();
                return samplePixels(first, second, [](uchar value) { return gray8[value]; });
            }
            }
            Q_UNREACHABLE();
        }
    };
    struct Channel {
        const Sampler *base = nullptr;
        const Sampler *overlay = nullptr;
        float missingOverlay = 128.0f / 255;

        float sample(int x, int y) const
        {
            if (!base)
                return 0;
            const float edge = overlay ? overlay->sample(x, y) : missingOverlay;
            return base->sample(x, y) * (edge + 0.5f);
        }
    };
    const QSize size = material.referenceSize();
    std::array<std::optional<Sampler>, index(Map::Count)> redMaps;
    const auto readRed = [&](Map map) -> const Sampler * {
        if (material[map].isNull())
            return nullptr;
        auto &sampler = redMaps[index(map)];
        if (!sampler)
            sampler.emplace(material[map], size);
        return &*sampler;
    };
    const auto channel = [&](const QString &key) -> Channel {
        const auto selected = p.value(key).toString();
        for (const auto &[name, map] : channels) {
            if (name == selected)
                return {readRed(map)};
        }
        if (selected == "AoEdge") {
            // Unity binds its white fallback for the unset Edge sampler.
            if (const auto *ao = readRed(Map::Occlusion))
                return {ao, readRed(Map::Edge), 1.0f};
        }
        return {};
    };

    const auto red = channel("propRed"), green = channel("propGreen"), blue = channel("propBlue");
    return rgbImage(size, [&](int x, int y) {
        return Vec(red.sample(x, y), green.sample(x, y), blue.sample(x, y));
    });
}

} // namespace

Map alignmentMap(const Material &material, const QString &preferred)
{
    constexpr std::array order{Map::Source, Map::Height, Map::Metallic, Map::Smoothness, Map::Edge, Map::Occlusion,
        Map::Diffuse, Map::Normal, Map::Roughness, Map::Property};
    for (const Map map : order) {
        if (!material[map].isNull() && preferred == mapInfo(map).id)
            return map;
    }
    for (const Map map : order) {
        if (!material[map].isNull())
            return map;
    }
    return Map::Count;
}

AlignmentCorners alignmentCorners(const QJsonObject &p)
{
    return {QVector2D(number(p, "TopLeftX"), number(p, "TopLeftY")),
        QVector2D(number(p, "TopRightX"), number(p, "TopRightY")),
        QVector2D(number(p, "BottomLeftX"), number(p, "BottomLeftY")),
        QVector2D(number(p, "BottomRightX"), number(p, "BottomRightY"))};
}

AlignmentTransform alignmentTransform(const QJsonObject &settings)
{
    return {alignmentCorners(settings), number(settings, "Lens"),
        number(settings, "PerspectiveX"), number(settings, "PerspectiveY")};
}

std::vector<float> alignmentPerspectiveCoordinates(int length, float perspective)
{
    std::vector<float> coordinates(length);
    const float power = 1 + std::abs(perspective);
    for (int i = 0; i < length; ++i) {
        const float u = (i + 0.5f) / length;
        const float first = perspective > 0 ? 1 - std::pow(1 - u, 1 / power) : std::pow(u, 1 / power);
        const float second = perspective > 0 ? std::pow(u, power) : 1 - std::pow(1 - u, power);
        coordinates[i] = mix(first, second, 1 - u);
    }
    return coordinates;
}

bool usesLegacyAlignment(const QJsonObject &p)
{
    return number(p, "OffsetX") != 0 || number(p, "OffsetY") != 0 || number(p, "Rotation") != 0 ||
        number(p, "ScaleX") != 1 || number(p, "ScaleY") != 1;
}

AlignmentPreview previewAlignment(const QImage &image, const AlignmentTransform &transform, const QImage &cachedLens,
    const std::atomic_bool *cancel, QSize targetSize, bool mipmapped)
{
    checkMapPreview(cancel);
    if (image.isNull())
        return {};
    const float aspect = float(image.width()) / image.height();
    if (targetSize.isEmpty())
        targetSize = image.size();
    const bool reuseLens = cachedLens.size() == targetSize;
    const auto lens = reuseLens ? rgb(cachedLens) : alignmentLens(rgbPreserving16Bits(image), image, targetSize,
        transform.lens, aspect, false, mipmapped, cancel);
    const auto corrected = alignmentWarp(lens, transform, false, cancel);
    const auto toImage = [&](const Grid<Vec> &grid) {
        return rgbImage(grid.size(), [&](int x, int y) { return grid.line(y)[x]; }, cancel, 2);
    };
    AlignmentPreview result{toImage(corrected), reuseLens ? cachedLens : toImage(lens)};
    checkMapPreview(cancel);
    return result;
}

AlignmentPreview previewAlignment(const Material &material, const QJsonObject &settings, const std::atomic_bool *cancel)
{
    const auto p = parameters(Tool::Align, settings);
    const Map map = alignmentMap(material, p.value("PreviewMap").toString());
    if (map == Map::Count)
        return {};

    checkMapPreview(cancel);
    const auto &image = material[map];
    if (usesLegacyAlignment(p)) {
        Material preview;
        preview[map] = image;
        preview.directX = material.directX;
        remapLegacyAlignment(preview, p);
        checkMapPreview(cancel);
        return {preview[map], image};
    }

    return previewAlignment(image, alignmentTransform(p), {}, cancel, {}, material.hasPreviewMipmaps(map));
}

EdgeLevels::EdgeLevels(const QJsonObject &p)
    : edge(p.value("EdgeAmount").toDouble(1)), crevice(p.value("CreviceAmount").toDouble(1)),
      pinch(p.value("Pinch").toDouble(1)), pillow(p.value("Pillow").toDouble(1)),
      contrast(p.value("FinalContrast").toDouble(1)), bias(p.value("FinalBias").toDouble())
{
    float sum = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const float weight = number(p, QStringLiteral("Blur%1Weight").arg(i));
        weights[i] = weight * weight * weight;
        sum += weights[i];
    }
    if (sum > 0)
        inverseWeightSum = 1 / sum;
}

float EdgeLevels::combine(const EdgeBands &bands, std::size_t pixel) const
{
    return combine([&](std::size_t i) { return float(bands[i][pixel]); });
}

float EdgeLevels::apply(float value) const
{
    const float delta = std::fma(value, 2.0f, -1.0f);
    const float magnitude = std::abs(delta);
    const float pinched = pinch == 1 ? magnitude : std::pow(magnitude, pinch);
    const bool isEdge = delta > 0;
    const float shaped = std::fma(pinched * (isEdge ? edge : crevice), isEdge ? 0.5f : -0.5f, 0.5f);
    const float contrasted = std::fma(shaped - 0.5f, contrast, 0.5f);
    // HLSL saturate maps the NaN from a negative base in pow to zero.
    if (contrasted < 0)
        return 0;
    return saturate((pillow == 1 ? contrasted : std::pow(contrasted, pillow)) + bias);
}

OcclusionLevels::OcclusionLevels(const QJsonObject &p)
    : blend(p.value("Blend").toDouble(1)), contrast(p.value("FinalContrast").toDouble(1)),
      bias(p.value("FinalBias").toDouble())
{
}

float OcclusionLevels::apply(float normal, float depth) const
{
    const float shaped = mix(normal, depth, blend) + bias;
    // The Windows AO shader upper-clamps exp2(log2(shaped) * contrast) with D3D min.
    // A negative input or zero raised to zero produces NaN, so min returns 1.
    return shaped < 0 || contrast == 0 ? 1.0f : saturate(std::pow(shaped, contrast));
}

HeightLevels::HeightLevels(const QJsonObject &p)
    : contrast(p.value("FinalContrast").toDouble(1)), bias(number(p, "FinalBias")), invert(p.value("Invert").toBool())
{
    const float gain = number(p, "FinalGain");
    exponent = gain < 0 ? 1 / (1 - gain) : 1 + gain;
    if (p.contains("Blur0Weight")) {
        float total = 0;
        for (std::size_t i = 0; i < bandWeights.size(); ++i) {
            const auto prefix = QStringLiteral("Blur%1").arg(i);
            bandWeights[i] = number(p, prefix + "Weight");
            bandContrasts[i] = number(p, prefix + "Contrast");
            total += bandWeights[i];
        }
        hasFrequencyWeights = total > 0;
        inverseWeightSum = hasFrequencyWeights ? 1 / total : 0;
    }
}

NormalLevels::NormalLevels(const QJsonObject &p)
    : angularity(number(p, "Angularity")),
      angularIntensity(number(p, "AngularIntensity")), contrast(p.value("FinalContrast").toDouble(1))
{
    float total = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = number(p, QStringLiteral("Blur%1Weight").arg(i));
        total += weights[i];
    }
    hasFrequencyWeights = total > 0;
    inverseWeightSum = hasFrequencyWeights ? 1.0f / total : 0;
}

Vec NormalLevels::apply(Vec combined, bool directX) const
{
    // A zero blend divides by zero in the original shader. Direct3D writes black to the map.
    if (!hasFrequencyWeights)
        return {};
    constexpr float epsilon = 0.001f;
    const float strength = contrast;
    Vec n = combined * 2 - uniform(1);
    const float combinedLength = n.length();
    if (combinedLength == 0)
        return {};
    n /= combinedLength;
    if (angularity > 0) {
        Vec angular = Vec(n.x(), n.y(), epsilon).normalized() * angularIntensity;
        angular.setZ(std::max(1 - angularIntensity, epsilon));
        n = mix(n, angular.normalized(), angularity);
    }
    // The Windows export pass computes pow(0, 0) with log, multiply and exp, yielding black on conversion.
    if (strength == 0 && n.z() <= 0)
        return {};
    n = {n.x() * strength, n.y() * strength, std::pow(saturate(n.z()), strength)};
    const float adjustedLength = n.length();
    if (adjustedLength == 0)
        return {};
    n /= adjustedLength;
    if (directX)
        n.setY(-n.y());
    return n * 0.5f + uniform(0.5f);
}

float HeightLevels::combine(const std::array<float, 7> &bands, float average) const
{
    const float background = std::pow(saturate(average), 0.45f);
    const auto level = [&](std::size_t i) {
        const float detail = std::pow(saturate(bands[i]), 0.45f) - background;
        return std::fma(detail, bandContrasts[i], 0.5f);
    };
    // Apply contrast and the midpoint to each band before normalizing the weighted sum.
    float sum = level(0) * bandWeights[0] + level(1) * bandWeights[1];
    for (std::size_t i = 2; i < bandWeights.size(); ++i)
        sum = std::fma(level(i), bandWeights[i], sum);
    return sum * inverseWeightSum;
}

float HeightLevels::apply(float value) const
{
    // The original saturates the undefined weighted average to zero before applying gain.
    if (!hasFrequencyWeights)
        return invert ? 1.0f : 0.0f;
    const float adjusted = saturate(std::fma(value - 0.5f, contrast, bias) + 0.5f);
    const bool aboveMidpoint = adjusted > 0.5f;
    const float distance = 2 * (aboveMidpoint ? adjusted : 1 - adjusted) - 1;
    const float gained = std::fma(std::pow(distance, exponent), 0.5f, 0.5f);
    const float height = aboveMidpoint ? gained : 1 - gained;
    return invert ? 1 - height : height;
}

DiffuseLevels::DiffuseLevels(const QJsonObject &p)
    : detailContrast(10 * number(p, "BlurContrast")), lightAmount(number(p, "LightPow")),
      darkAmount(number(p, "DarkPow")), hot(number(p, "HotSpot")), dark(number(p, "DarkSpot")),
      contrast(p.value("FinalContrast").toDouble(1)), bias(number(p, "FinalBias")),
      colorBlend(p.value("ColorLerp").toDouble(0.5)), saturation(p.value("Saturation").toDouble(1))
{
    const auto exponent = [](float value) {
        const float mask = (value - 0.5f) * 2;
        return saturate(mask) + 1 / (saturate(-mask) + 1);
    };
    lightPower = exponent(p.value("LightMaskPow").toDouble(0.5));
    darkPower = exponent(p.value("DarkMaskPow").toDouble(0.5));
}

Vec DiffuseLevels::apply(Vec source, Vec detail, Vec average) const
{
    const float brightness = luminance(source);
    const float highlights = smooth(1 - hot, 1 - hot + std::sqrt(hot) + 0.01f, brightness);
    const float darkMask = smooth(dark - std::sqrt(dark) - 0.01f, dark, brightness);
    const float spotMask = 1 - (1 - highlights) * darkMask;
    Vec color = mix(source, average, spotMask) - average;
    const float light = luminance(color) * 2;
    const float high = std::pow(std::clamp(light, 0.001f, 0.99f), lightPower);
    const float low = std::pow(std::clamp(-light, 0.001f, 0.99f), darkPower);
    color += uniform(0.5f);
    color = mix(color, color * (1 - lightAmount), high);
    color = mix(color, uniform(1) - (uniform(1) - color) * (1 - darkAmount), low);

    const float colorMask = 1 - saturate(high * lightAmount + low * darkAmount * 2 + spotMask);
    const float overlayMask = saturate(2 * (1 - (1 - high * lightAmount) * (1 - low * darkAmount)) + 0.1f);
    color = clipped(multiply(color, mix(uniform(1), (source - detail) * detailContrast + uniform(1), overlayMask)));
    Vec restored = hsl(source);
    const float lightness = (std::max({color.x(), color.y(), color.z()}) + std::min({color.x(), color.y(), color.z()})) * 0.5f;
    restored.setZ(lightness);
    color = mix(color, fromHsl(restored), colorBlend * colorMask);
    color = clipped((color - uniform(0.5f)) * contrast + uniform(0.5f + bias));
    return clipped(mix(uniform(luminance(color)), color, saturation));
}

Vec halfRgbPixel(const QImage &image, int x, int y)
{
    const auto *pixel = reinterpret_cast<const qfloat16 *>(image.constScanLine(y)) + 4 * x;
    return {float(pixel[0]), float(pixel[1]), float(pixel[2])};
}

ColorMask::ColorMask(const QJsonObject &p, const QString &key, const QString &suffix)
    : weights(number(p, "HueWeight" + suffix), number(p, "SatWeight" + suffix), number(p, "LumWeight" + suffix)),
      low(number(p, "MaskLow" + suffix)), high(number(p, "MaskHigh" + suffix))
{
    reference = hsl(sampleColor(p.value(key)).toVector3D());
    const float total = weights.x() + weights.y() + weights.z();
    if (total > 0)
        weights /= total;
}

float ColorMask::apply(Vec hslColor) const
{
    if (weights.isNull())
        return 0;
    const float deltaHue = std::abs(hslColor.x() - reference.x());
    const Vec similarity(1 - 2 * std::min(deltaHue, 1 - deltaHue),
                         1 - std::abs(hslColor.y() - reference.y()),
                         1 - std::abs(hslColor.z() - reference.z()));
    const float value = dot(similarity, weights);
    if (high == low)
        return value > low ? 1 : 0;
    // The player's shader saturates a signed range, so swapping the endpoints reverses the mask.
    const float t = saturate((value - low) / (high - low));
    return t * t * (3 - 2 * t);
}

PropertyLevels::PropertyLevels(FieldKind type, const QJsonObject &p)
    : kind(type), first(p, type == FieldKind::Metallic ? "MetalColor" : "SampleColor1",
          type == FieldKind::Metallic ? "" : "1"),
      second(p, "SampleColor2", "2"),
      useFirst(type == FieldKind::Metallic ? p.value("UseColor").toBool(true) : p.value("UseSample1").toBool()),
      useSecond(type == FieldKind::Smoothness && p.value("UseSample2").toBool()),
      isolate(useFirst && p.value("IsolateSample1").toBool() ? 1 :
          useSecond && p.value("IsolateSample2").toBool() ? 2 : 0),
      base(number(p, type == FieldKind::Metallic ? "BaseMetallic" : "BaseSmoothness")),
      metalAmount(number(p, "MetalSmoothness")),
      firstAmount(type == FieldKind::Metallic ? 1 : number(p, "Sample1Smoothness")),
      secondAmount(number(p, "Sample2Smoothness")), overlay(number(p, "BlurOverlay")),
      contrast(p.value("FinalContrast").toDouble(1)), bias(number(p, "FinalBias"))
{
}

float PropertyLevels::apply(Vec source, Vec detail, Vec filtered, float metal, bool preview) const
{
    const Vec color = useFirst || useSecond ? hsl(filtered) : Vec();
    const float firstMask = useFirst ? first.apply(color) : 0;
    const float secondMask = useSecond ? second.apply(color) : 0;
    if (preview && isolate != 0)
        return isolate == 1 ? firstMask : secondMask;

    float result = mix(mix(base, secondAmount, secondMask), firstAmount, firstMask);
    if (kind == FieldKind::Smoothness)
        result = mix(result, metalAmount, metal);
    const float highPass = std::clamp(1 + luminance(source - detail) * overlay, 0.0f, 10.0f);
    const auto levels = [&](float value) {
        return saturate((value - 0.5f) * contrast + 0.5f + bias);
    };
    // Smoothness applies the high pass before the levels in its forward preview pass.
    return preview && kind == FieldKind::Smoothness ? levels(result * highPass) : saturate(levels(result) * highPass);
}

const MapInfo &mapInfo(Map map) { return maps.at(index(map)); }
const ToolInfo &toolInfo(Tool tool) { return tools.at(index(tool)); }

void Material::setMap(Map map, QImage image)
{
    (*this)[map] = std::move(image);
    if (map == Map::Height)
        setDetailHeight({});
}

std::shared_ptr<const HeightField> Material::detailHeight() const
{
    return detailHeightMapKey_ == (*this)[Map::Height].cacheKey() ? detailHeight_ : nullptr;
}

void Material::setDetailHeight(std::shared_ptr<const HeightField> height)
{
    if (height && (height->size != (*this)[Map::Height].size() ||
        height->samples.size() != std::size_t(height->size.width()) * height->size.height()))
        throw Error("The detailed height samples do not match the height map.");
    detailHeightMapKey_ = (*this)[Map::Height].cacheKey();
    detailHeight_ = std::move(height);
}

Map Material::diffuseMap(bool preferSource) const
{
    if ((preferSource && !(*this)[Map::Source].isNull()) || (*this)[Map::Diffuse].isNull())
        return Map::Source;
    return Map::Diffuse;
}

const QImage &Material::diffuse(bool preferSource) const { return (*this)[diffuseMap(preferSource)]; }

bool Material::hasPreviewMipmaps(Map map) const
{
    return (*this)[map].cacheKey() != baseLevelMaps_[index(map)];
}

void Material::useBaseLevelForPreview()
{
    for (std::size_t i = 0; i < maps.size(); ++i)
        baseLevelMaps_[i] = maps[i].cacheKey();
}

void Material::useBaseLevelForPreview(Map map)
{
    baseLevelMaps_[index(map)] = (*this)[map].cacheKey();
}

QSize Material::size() const
{
    if (!diffuse().isNull())
        return diffuse().size();
    for (const auto &map : maps) {
        if (!map.isNull())
            return map.size();
    }
    return {};
}

QSize Material::referenceSize() const
{
    // Packed property maps are output and cannot set the size of a new bake.
    constexpr std::array priority{Map::Height, Map::Diffuse, Map::Source, Map::Normal,
        Map::Metallic, Map::Smoothness, Map::Edge, Map::Occlusion, Map::Roughness};
    for (const auto map : priority) {
        if (!(*this)[map].isNull())
            return (*this)[map].size();
    }
    return {1024, 1024};
}

QJsonValue sampleColorSetting(QVector4D color)
{
    return QJsonArray{color.x(), color.y(), color.z(), color.w()};
}

QVector4D sampleColor(const QJsonValue &setting)
{
    if (setting.isArray()) {
        const auto rgba = setting.toArray();
        if (rgba.size() == 4 && std::all_of(rgba.begin(), rgba.end(), [](const QJsonValue &value) {
                return value.isDouble() && std::isfinite(value.toDouble());
            })) {
            const auto channel = [&](int index) { return float(std::clamp(rgba[index].toDouble(), 0.0, 1.0)); };
            return {channel(0), channel(1), channel(2), channel(3)};
        }
    } else if (setting.isString()) {
        const QColor color(setting.toString());
        if (color.isValid())
            return {color.redF(), color.greenF(), color.blueF(), color.alphaF()};
    }
    return {0, 0, 0, 1};
}

QJsonObject parameters(Tool tool, const QJsonObject &stored)
{
    QJsonObject result;
    for (const auto &parameter : toolInfo(tool).parameters) {
        const auto input = stored.value(parameter.key);
        auto value = parameter.initial;
        if (value.isBool() && input.isBool())
            value = input;
        else if (value.isDouble() && input.isDouble())
            value = std::clamp(input.toDouble(), parameter.minimum, parameter.maximum);
        else if (value.isArray())
            value = sampleColorSetting(sampleColor(input));
        else if (value.isObject()) {
            const auto uv = input.toObject();
            value = QJsonObject{{"x", uv.value("x").toDouble()}, {"y", uv.value("y").toDouble()}};
        } else if (input.isString() && parameter.choices.contains(input.toString()))
            value = input;
        result.insert(parameter.key, value);
    }
    return result;
}

QSize tileOutputSize(QSize input, const QJsonObject &settings)
{
    const int width = settings.value("SizeX").toString().toInt();
    const int height = settings.value("SizeY").toString().toInt();
    // Older native projects can keep an input map's dimension along either axis.
    return {width > 0 ? width : input.width(), height > 0 ? height : input.height()};
}

QSize reducedTileSize(QSize fullSize, int limit, bool openGlOverlap)
{
    if (limit == 0)
        return fullSize;
    // Keep the same power-of-two texture class as the settled bake, so drivers can reuse the shader.
    const bool powerOfTwo = std::has_single_bit(unsigned(fullSize.width())) &&
        std::has_single_bit(unsigned(fullSize.height()));
    const int longestSide = openGlOverlap && powerOfTwo ? 512 : limit;
    const QSize bounds(longestSide, longestSide);
    return fullSize.boundedTo(bounds) != fullSize ?
        fullSize.scaled(bounds, Qt::KeepAspectRatio).expandedTo({1, 1}) : fullSize;
}

QImage::Format tileMapFormat(const QImage &image, Map map, bool splat)
{
    if (map == Map::Height && image.format() == QImage::Format_Grayscale16)
        return QImage::Format_Grayscale16;
    // Splat can produce color when rotating a grayscale normal map.
    const bool rotatesNormal = splat && map == Map::Normal;
    if ((image.format() == QImage::Format_Grayscale8 && !rotatesNormal) || (map == Map::Height && !splat))
        return QImage::Format_Grayscale8;
    return QImage::Format_RGB32;
}

Material previewTileMaps(Material material, const QJsonObject &settings, const std::atomic_bool *cancel,
    TileComputeCache *cache, bool interactive, TileBakeResult prepared)
{
    const auto p = parameters(Tool::Seamless, settings);
    // Splat visits several candidate stamps per pixel.
    const int limit = p.value("Technique") == "Splat" ? 256 : 384;
    tileMaps(material, p, cancel, interactive ? limit : 0, cache, std::move(prepared));
    material.settings[index(Tool::Seamless)] = p;
    return material;
}

bool isAvailable(const Material &material, Tool tool)
{
    switch (tool) {
    case Tool::Diffuse:
    case Tool::Height:
    case Tool::Metallic:
    case Tool::Smoothness: return !material.diffuse().isNull();
    case Tool::NormalHeight:
    case Tool::Edge: return !material[Map::Normal].isNull();
    case Tool::Normal: return !material[Map::Height].isNull();
    case Tool::Occlusion: return !material[Map::Normal].isNull() || !material[Map::Height].isNull();
    case Tool::Roughness: return !material[Map::Smoothness].isNull();
    case Tool::Pack: return true;
    case Tool::Align:
    case Tool::Seamless: return material.size().isValid();
    case Tool::Count: return false;
    }
    return false;
}

std::shared_ptr<const PreviewField> previewHeight(const Material &material, Tool tool, const QJsonObject &settings,
    const std::atomic_bool *cancel, const PreviewFieldUpdate &update, const std::atomic_bool *sourceFlipped,
    QSize targetSize)
{
    const auto p = parameters(tool, settings);
    if (tool == Tool::Height)
        return diffuseHeightField(material.diffuse(p.value("useOriginalDiffuse").toBool()), p, cancel, targetSize);
    return normalHeightField(material, p, cancel, update, sourceFlipped, targetSize);
}

struct NormalPreviewCache {
    NormalPreviewGl gpu;
    std::optional<NormalBandKey> gpuKey;
    std::shared_ptr<const Grid<float>> lightBlur;
    std::shared_ptr<const PreviewField> fallbackField;
};

std::shared_ptr<NormalPreviewCache> makeNormalPreviewCache()
{
    return std::make_shared<NormalPreviewCache>();
}

Material previewNormalMap(Material material, const QJsonObject &settings, NormalPreviewCache &cache,
    const std::atomic_bool *cancel)
{
    const auto p = parameters(Tool::Normal, settings);
    const auto key = normalBandKey(material, p);
    const NormalLevels levels(p);
    const auto &height = material[Map::Height];
    const auto size = height.size();
    QImage image;
    if (cache.gpu.available(size)) {
        std::optional<Grid<NormalBandPixel>> base;
        if (cache.gpuKey != key) {
            const auto &light = key.fromDiffuse ? material[Map::Source] : height;
            base = normalBandBase<NormalBandPixel>(height, light, key, cancel, &cache.lightBlur);
        }
        image = cache.gpu.render(size, base ? &base->pixels : nullptr, levels, material.directX, cancel);
        if (image.isNull()) {
            cache.gpuKey.reset();
        } else {
            cache.gpuKey = key;
            cache.fallbackField.reset();
        }
    }
    if (image.isNull()) {
        checkMapPreview(cancel);
        cache.fallbackField = normalBandField(material, key, true, cancel);
        image = normalFromBands(*cache.fallbackField, levels, material.directX, cancel);
    }
    material.settings[index(Tool::Normal)] = p;
    material.setMap(Map::Normal, std::move(image));
    return material;
}

std::shared_ptr<const PreviewField> previewEdge(const Material &material, const QJsonObject &settings,
    const std::atomic_bool *cancel)
{
    return edgeBandField(material, number(parameters(Tool::Edge, settings), "Blur0Contrast"), cancel);
}

std::shared_ptr<const PreviewField> previewOcclusion(const Material &material, const QJsonObject &settings,
    const std::atomic_bool *cancel, const PreviewFieldUpdate &update, const std::atomic_bool *sourceFlipped)
{
    return occlusionField(material, parameters(Tool::Occlusion, settings), true, cancel, update, sourceFlipped);
}

Material applyPreparedMap(Material material, const QJsonObject &settings, const PreviewField &field,
    const std::atomic_bool *cancel)
{
    if (field.kind == FieldKind::Normal && field.normal) {
        const auto p = parameters(Tool::Normal, settings);
        material.settings[index(Tool::Normal)] = p;
        material.setMap(Map::Normal, normalFromBands(field, NormalLevels(p), material.directX, cancel));
        return material;
    }
    if (field.kind == FieldKind::NormalHeight || field.kind == FieldKind::DiffuseHeight) {
        const auto tool = field.kind == FieldKind::NormalHeight ? Tool::NormalHeight : Tool::Height;
        auto p = parameters(tool, settings);
        if (tool == Tool::Height)
            p.insert("useNormal", false);
        material.settings[index(tool)] = p;
        auto maps = tool == Tool::NormalHeight ? normalHeightMaps(field, p, cancel) :
            diffuseHeightMaps(field, p, nullptr, cancel);
        setHeightResult(material, tool, p, std::move(maps));
        return material;
    }
    if (field.kind != FieldKind::Edge && field.kind != FieldKind::Occlusion)
        throw Error("Expected a prepared Height, Normal, Edge, or AO preview.");

    const bool edge = field.kind == FieldKind::Edge;
    const auto tool = edge ? Tool::Edge : Tool::Occlusion;
    const auto p = parameters(tool, settings);
    material.setMap(toolInfo(tool).output,
        edge ? edgeImage(field.size, EdgeLevels(p), field.edge.get(), cancel) : occlusionImage(field, p, cancel));
    material.settings[index(tool)] = p;
    return material;
}

std::shared_ptr<const PreviewField> previewColorLayers(const Material &material, Tool tool,
    const QJsonObject &settings, const std::atomic_bool *cancel)
{
    const auto p = parameters(tool, settings);
    if (tool == Tool::Diffuse)
        return diffuseLayers(material.diffuse(true), p, cancel);
    return propertyLayers(material, p, tool == Tool::Metallic ? FieldKind::Metallic : FieldKind::Smoothness, cancel);
}

Material process(Material material, Tool tool, const QJsonObject &settings, QImage *displayPreview,
    const std::atomic_bool *cancel, std::shared_ptr<const PreviewField> *previewField,
    const PreviewFieldUpdate &fieldUpdate)
{
    if (!isAvailable(material, tool))
        throw Error(QStringLiteral("Import or generate the input map for %1 first.").arg(toolInfo(tool).label));
    auto p = parameters(tool, settings);
    if (tool == Tool::Occlusion && !settings.contains("Blend") && material[Map::Height].isNull())
        p.insert("Blend", 0.0);
    if (displayPreview)
        *displayPreview = {};
    if (previewField)
        previewField->reset();
    if (tool == Tool::Height)
        p.insert("useNormal", false);
    material.settings[index(tool)] = p;
    QImage result;
    switch (tool) {
    case Tool::Diffuse: result = editDiffuse(material.diffuse(true), p, previewField, cancel); break;
    case Tool::Height:
    case Tool::NormalHeight: {
        auto maps = tool == Tool::Height ?
            heightFromDiffuse(material.diffuse(p.value("useOriginalDiffuse").toBool()), p,
                displayPreview, previewField, cancel) : heightFromNormal(material, p, previewField, cancel);
        setHeightResult(material, tool, p, std::move(maps));
        return material;
    }
    case Tool::Normal:
        result = normalFromHeight(material, p, previewField, cancel);
        checkMapPreview(cancel);
        if (displayPreview)
            *displayPreview = result;
        break;
    case Tool::Metallic: result = materialProperty(material, p, FieldKind::Metallic, previewField, cancel); break;
    case Tool::Smoothness: result = materialProperty(material, p, FieldKind::Smoothness, previewField, cancel); break;
    case Tool::Roughness: {
        const auto source = gray(material[Map::Smoothness]);
        result = grayImage(source.size(), [&](int x, int y) { return 1 - source.line(y)[x]; });
        break;
    }
    case Tool::Edge: result = edgeFromNormal(material, p, previewField, cancel); break;
    case Tool::Occlusion:
        result = ambientOcclusion(material, p, displayPreview || previewField || fieldUpdate, previewField, cancel, fieldUpdate);
        break;
    case Tool::Pack: result = pack(material, p); break;
    case Tool::Seamless: tileMaps(material, p, cancel); return material;
    case Tool::Align:
        if (usesLegacyAlignment(p))
            remapLegacyAlignment(material, p);
        else
            alignMaps(material, p, cancel);
        // Alignment replaces the visible map and releases the working height in Materialize 1.78.
        material.setDetailHeight({});
        material.useBaseLevelForPreview();
        return material;
    case Tool::Count: break;
    }
    material[toolInfo(tool).output] = std::move(result);
    return material;
}

Material generateMissing(Material material)
{
    if (!material.size().isValid())
        throw Error("Import a diffuse, height, or normal map first.");
    const auto generate = [&](Tool tool, std::shared_ptr<const PreviewField> *prepared = nullptr) {
        if (material[toolInfo(tool).output].isNull() && isAvailable(material, tool)) {
            const auto settings = material.settings[index(tool)];
            material = process(std::move(material), tool, settings, nullptr, nullptr, prepared);
        }
    };
    if (material.settings[index(Tool::Height)].value("useNormal").toBool())
        generate(Tool::NormalHeight);
    generate(Tool::Height);
    generate(Tool::NormalHeight);
    generate(Tool::Normal);
    {
        // These two generators can share the diffuse blur layers during the batch.
        std::shared_ptr<const PreviewField> metallicLayers;
        generate(Tool::Metallic, &metallicLayers);
        generate(Tool::Smoothness);
    }
    generate(Tool::Roughness);
    generate(Tool::Edge);
    generate(Tool::Occlusion);
    return material;
}

void flipNormalY(Material &material)
{
    QImage &image = material[Map::Normal];
    if (image.isNull())
        return;
    const bool mipmapped = material.hasPreviewMipmaps(Map::Normal);
    const bool wide = has16BitChannels(image.format());
    auto format = image.hasAlphaChannel() ? QImage::Format_ARGB32 : QImage::Format_RGB32;
    if (wide)
        format = image.hasAlphaChannel() ? QImage::Format_RGBA64 : QImage::Format_RGBX64;
    image = image.convertToFormat(format);
    auto *pixels = image.bits();
    const auto stride = image.bytesPerLine();
    const int width = image.width();
    constexpr QRgb greenMask = 0x0000ff00u;
    rows(image.size(), [&](int y) {
        if (wide) {
            auto *line = reinterpret_cast<QRgba64 *>(pixels + y * stride);
            for (int x = 0; x < width; ++x)
                line[x].setGreen(65535 - line[x].green());
            return;
        }
        auto *line = reinterpret_cast<QRgb *>(pixels + y * stride);
        for (int x = 0; x < width; ++x)
            line[x] ^= greenMask;
    });
    if (!mipmapped)
        material.useBaseLevelForPreview(Map::Normal);
}

} // namespace materialize
