// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QFloat16>
#include <QImage>
#include <QJsonObject>
#include <QStringList>
#include <QVector2D>
#include <QVector3D>
#include <QVector4D>

#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace materialize {

enum class Map {
    Source, Diffuse, Height, Normal, Metallic, Smoothness, Roughness, Edge, Occlusion, Property, Count
};

enum class Tool {
    Diffuse, Height, NormalHeight, Normal, Metallic, Smoothness, Roughness, Edge, Occlusion,
    Seamless, Align, Pack, Count
};

constexpr auto index(auto value) { return static_cast<std::size_t>(value); }

struct MapInfo {
    const char *id;
    const char *label;
    const char *legacyElement;
};

struct Parameter {
    QString key;
    QString label;
    QJsonValue initial;
    double minimum = 0;
    double maximum = 1;
    double step = 0.01;
    QStringList choices;
};

struct ToolInfo {
    const char *id;
    const char *label;
    Map output;
    std::vector<Parameter> parameters;
};

enum class Relief { Off, Basic, Steep, Pom, Contact, Binary, Relaxed, Robust, Shell };
inline constexpr std::array reliefIds{"off", "basic", "steep", "pom", "contact", "binary", "relaxed", "robust", "shell"};
inline bool needsCone(Relief mode) { return mode == Relief::Relaxed || mode == Relief::Robust; }

struct PreviewSettings {
    float metallic = 1, smoothness = 1, parallax = 0.5f, edge = 1, occlusion = 1;
    float lightR = 1, lightG = 1, lightB = 1, intensity = 1;
    float tilingX = 1, tilingY = 1, offsetX = 0, offsetY = 0;

    // parallax is the historical displacement field in both project formats.
    Relief relief = Relief::Off;
    float strength = 0, samples = 32, refinement = 5, adaptive = 1;
    bool operator==(const PreviewSettings &) const = default;
};

using EdgeBands = std::array<std::vector<qfloat16>, 7>;

struct EdgeLevels {
    explicit EdgeLevels(const QJsonObject &settings = {});
    float combine(const EdgeBands &bands, std::size_t pixel) const;
    template<class Sample> float combine(Sample sample) const
    {
        // The shipped edge shader adds the first two products before the remaining fused operations.
        float sum = sample(0) * weights[0] + sample(1) * weights[1];
        for (std::size_t i = 2; i < weights.size(); ++i)
            sum = std::fma(sample(i), weights[i], sum);
        return sum * inverseWeightSum;
    }
    float apply(float value) const;
    bool operator==(const EdgeLevels &) const = default;

    float edge, crevice, pinch, pillow, contrast, bias;
    std::array<float, 7> weights{};
    float inverseWeightSum = 0;
};

struct OcclusionLevels {
    explicit OcclusionLevels(const QJsonObject &settings = {});
    float apply(float normal, float depth) const;
    bool operator==(const OcclusionLevels &) const = default;

    float blend, contrast, bias;
};

struct DiffuseLevels {
    explicit DiffuseLevels(const QJsonObject &settings = {});
    QVector3D apply(QVector3D source, QVector3D detail, QVector3D average) const;
    bool operator==(const DiffuseLevels &) const = default;

    float detailContrast, lightPower, lightAmount, darkPower, darkAmount;
    float hot, dark, contrast, bias, colorBlend, saturation;
};

struct ColorMask {
    ColorMask(const QJsonObject &settings, const QString &key, const QString &suffix);
    float apply(QVector3D color) const;
    bool operator==(const ColorMask &) const = default;

    QVector3D reference, weights;
    float low, high;
};

enum class FieldKind { Edge, Occlusion, Diffuse, Metallic, Smoothness, NormalHeight, DiffuseHeight, Normal };

struct HeightLevels {
    explicit HeightLevels(const QJsonObject &settings = {});
    float apply(float value) const;
    float combine(const std::array<float, 7> &bands, float average) const;
    bool operator==(const HeightLevels &) const = default;

    float contrast, bias, exponent;
    bool invert;
    bool hasFrequencyWeights = true;
    std::array<float, 7> bandWeights{};
    std::array<float, 7> bandContrasts{};
    float inverseWeightSum = 0;
};

struct NormalLevels {
    explicit NormalLevels(const QJsonObject &settings = {});
    QVector3D apply(QVector3D combined, bool directX) const;
    bool operator==(const NormalLevels &) const = default;

    static QVector3D addBand(QVector3D total, QVector3D sample, float weight)
    {
        return {std::fma(sample.x(), weight, total.x()), std::fma(sample.y(), weight, total.y()),
            std::fma(sample.z(), weight, total.z())};
    }

    template<class Sample> QVector3D combine(Sample sample) const
    {
        // The shipped shader starts with band 1 and divides after the last multiply-add.
        auto total = addBand(sample(1) * weights[1], sample(0), weights[0]);
        for (std::size_t i = 2; i < weights.size(); ++i)
            total = addBand(total, sample(i), weights[i]);
        return total * inverseWeightSum;
    }

    std::array<float, 7> weights;
    float inverseWeightSum;
    float angularity, angularIntensity, contrast;
    bool hasFrequencyWeights;
};

struct PropertyLevels {
    explicit PropertyLevels(FieldKind kind = FieldKind::Metallic, const QJsonObject &settings = {});
    float apply(QVector3D source, QVector3D detail, QVector3D filtered, float metal, bool preview) const;
    bool operator==(const PropertyLevels &) const = default;

    FieldKind kind;
    ColorMask first, second;
    bool useFirst, useSecond;
    int isolate;
    float base, metalAmount, firstAmount, secondAmount, overlay, contrast, bias;
};

struct DiffuseLayers {
    QImage source, detail, filtered, metallic;
};

struct DiffuseHeightLayers {
    std::array<std::vector<float>, 7> bands;
    QSize averageSize;
    std::vector<float> average;
    bool isolate = false;
};

using NormalBandPixel = std::array<qfloat16, 3>;
using NormalBands = std::array<std::vector<NormalBandPixel>, 7>;

QVector3D halfRgbPixel(const QImage &image, int x, int y);

struct PreviewField {
    QSize size;
    FieldKind kind;
    std::vector<float> values;
    DiffuseLayers diffuse{};
    std::shared_ptr<const DiffuseHeightLayers> height{};
    std::shared_ptr<const NormalBands> normal{};
    std::shared_ptr<const EdgeBands> edge{};

    bool hasColorLayers() const
    {
        return kind == FieldKind::Diffuse || kind == FieldKind::Metallic || kind == FieldKind::Smoothness;
    }
};

using PreviewFieldUpdate = std::function<void(std::shared_ptr<const PreviewField>)>;

struct HeightField {
    QSize size;
    std::vector<qfloat16> samples;
};

using MapImages = std::array<QImage, index(Map::Count)>;

struct Material {
    MapImages maps;
    std::array<QJsonObject, index(Tool::Count)> settings;
    bool directX = false;
    PreviewSettings preview;

    QImage &operator[](Map map) { return maps[index(map)]; }
    const QImage &operator[](Map map) const { return maps[index(map)]; }
    void setMap(Map map, QImage image);
    std::shared_ptr<const HeightField> detailHeight() const;
    void setDetailHeight(std::shared_ptr<const HeightField> height);
    Map diffuseMap(bool preferSource = false) const;
    const QImage &diffuse(bool preferSource = false) const;
    QSize size() const;
    QSize referenceSize() const;
    bool hasPreviewMipmaps(Map map) const;
    void useBaseLevelForPreview();
    void useBaseLevelForPreview(Map map);

private:
    std::shared_ptr<const HeightField> detailHeight_;
    qint64 detailHeightMapKey_ = 0;
    // Replacing or editing a map restores its default mip chain. Copies used for Undo retain the setting.
    std::array<qint64, index(Map::Count)> baseLevelMaps_{};
};

using AlignmentCorners = std::array<QVector2D, 4>;

struct AlignmentTransform {
    AlignmentCorners corners;
    float lens = 0;
    float perspectiveX = 0;
    float perspectiveY = 0;

    bool operator==(const AlignmentTransform &) const = default;
};

struct AlignmentPreview {
    QImage corrected, lens;
};

class Error : public std::runtime_error {
public:
    explicit Error(const QString &message) : std::runtime_error(message.toStdString()) {}
};

const MapInfo &mapInfo(Map map);
const ToolInfo &toolInfo(Tool tool);
constexpr bool has16BitChannels(QImage::Format format)
{
    return format == QImage::Format_Grayscale16 || format == QImage::Format_RGBX64 ||
        format == QImage::Format_RGBA64 || format == QImage::Format_RGBA64_Premultiplied;
}
QJsonValue sampleColorSetting(QVector4D color);
QVector4D sampleColor(const QJsonValue &setting);
QJsonObject parameters(Tool tool, const QJsonObject &stored = {});

struct TilePreview {
    QJsonObject settings;
    bool interactive = true;
    bool operator==(const TilePreview &) const = default;
};

struct TileBakeResult {
    MapImages maps;
    std::shared_ptr<HeightField> detailHeight;
};

QSize tileOutputSize(QSize input, const QJsonObject &settings);
QSize reducedTileSize(QSize fullSize, int limit, bool openGlOverlap);
QImage::Format tileMapFormat(const QImage &image, Map map, bool splat);
class TileComputeCache;
struct NormalPreviewCache;
std::shared_ptr<NormalPreviewCache> makeNormalPreviewCache();
Material previewTileMaps(Material material, const QJsonObject &settings, const std::atomic_bool *cancel,
    TileComputeCache *cache, bool interactive, TileBakeResult prepared = {});
bool isAvailable(const Material &material, Tool tool);
std::shared_ptr<const PreviewField> previewHeight(const Material &material, Tool tool, const QJsonObject &settings,
    const std::atomic_bool *cancel, const PreviewFieldUpdate &update = {}, const std::atomic_bool *sourceFlipped = nullptr,
    QSize targetSize = {});
Material previewNormalMap(Material material, const QJsonObject &settings, NormalPreviewCache &cache,
    const std::atomic_bool *cancel);
std::shared_ptr<const PreviewField> previewEdge(const Material &material, const QJsonObject &settings,
    const std::atomic_bool *cancel);
std::shared_ptr<const PreviewField> previewOcclusion(const Material &material, const QJsonObject &settings,
    const std::atomic_bool *cancel, const PreviewFieldUpdate &update, const std::atomic_bool *sourceFlipped = nullptr);
Material applyPreparedMap(Material material, const QJsonObject &settings, const PreviewField &field,
    const std::atomic_bool *cancel = nullptr);
std::shared_ptr<const PreviewField> previewColorLayers(const Material &material, Tool tool,
    const QJsonObject &settings, const std::atomic_bool *cancel);
Material process(Material material, Tool tool, const QJsonObject &settings, QImage *displayPreview = nullptr,
    const std::atomic_bool *cancel = nullptr, std::shared_ptr<const PreviewField> *previewField = nullptr,
    const PreviewFieldUpdate &fieldUpdate = {});
Material generateMissing(Material material);
Map alignmentMap(const Material &material, const QString &preferred = {});
AlignmentCorners alignmentCorners(const QJsonObject &settings);
AlignmentTransform alignmentTransform(const QJsonObject &settings);
std::vector<float> alignmentPerspectiveCoordinates(int length, float perspective);
bool usesLegacyAlignment(const QJsonObject &settings);
AlignmentPreview previewAlignment(const QImage &image, const AlignmentTransform &transform,
    const QImage &cachedLens = {}, const std::atomic_bool *cancel = nullptr, QSize targetSize = {}, bool mipmapped = true);
AlignmentPreview previewAlignment(const Material &material, const QJsonObject &settings,
    const std::atomic_bool *cancel = nullptr);
void flipNormalY(Material &material);

} // namespace materialize
