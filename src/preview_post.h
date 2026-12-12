// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "preview_geometry.h"

#include <array>
#include <optional>
#include <span>

namespace materialize {

struct PostProcessSettings {
    bool enabled = true;
    bool autofocus = true;
    float threshold = 0.8f;
    float bloom = 1;
    float lensFlare = 0.5f;
    float lensDirt = 1;
    float vignette = 0.2f;
    float maxBlur = 0;
    float focalDepth = 10;
    float maxDistance = 50;

    bool operator==(const PostProcessSettings &) const = default;
};

namespace preview_post {

struct FocusSettings {
    int radius = 0;
    float blurAmount = 0;
    float depth = 0;
    float distance = 0;
    QSize viewport;

    bool operator==(const FocusSettings &) const = default;
};

struct MaskLevel {
    QSize size;
    std::vector<QVector3D> pixels;
};
using Mask = std::vector<MaskLevel>;

struct Masks {
    Mask dirt;
    Mask flare;
    Mask vignette;
};

const Masks &masks();
int maskLevel(const Mask &mask, QSize target);
inline QVector3D roundHdr(QVector3D color)
{
    return {float(qfloat16(color.x())), float(qfloat16(color.y())), float(qfloat16(color.z()))};
}
inline QVector2D screenUv(int x, int y, QSize size)
{
    return {(x + 0.5f) * (1.0f / size.width()), (size.height() - y - 0.5f) * (1.0f / size.height())};
}
float shaderNoise(QVector2D uv);
FocusSettings focusSettings(const PostProcessSettings &settings, float focalDepth, QSize viewport);
QSize downsampleSize(QSize size, int factor);

} // namespace preview_post

struct PostExposure {
    float scale;
    float threshold;
    bool adapting;
};

class PreviewPostProcess {
public:
    std::vector<QVector3D> focus(QSize viewport, std::span<const QVector3D> pixels,
        const preview_geometry::Raster &raster, const PostProcessSettings &settings, float focalDepth,
        const std::atomic_bool *cancel = nullptr);
    bool compose(QImage &output, QSize viewport, std::span<const QVector3D> pixels,
        const PostProcessSettings &settings, bool reuseSource = false, const std::atomic_bool *cancel = nullptr,
        qint64 exposureSteps = 1);
    bool composeScene(QImage &output, QSize viewport, std::span<const QVector3D> pixels,
        const preview_geometry::Raster &raster, const PostProcessSettings &settings, float focalDepth, bool reuseScene,
        const std::atomic_bool *cancel = nullptr, qint64 exposureSteps = 1);
    void resetExposure() { hasAverage_ = false; }
    void copyExposureFrom(const PreviewPostProcess &source);
    std::optional<QVector3D> exposureAverage() const
    {
        return hasAverage_ ? std::optional(average_) : std::nullopt;
    }
    QSize exposureStride(QSize viewport) const;
    bool exposureNeedsSample(QSize viewport) const;
    PostExposure expose(QSize viewport, const PostProcessSettings &settings, std::optional<QVector3D> average,
        qint64 steps = 1);

private:
    struct Dither {
        QSize size;
        std::vector<float> pixels;
    };

    QSize exposureViewport_;
    QSize exposureTargetStride_;
    QSize ditherViewport_;
    std::array<Dither, 2> dither_;
    preview_post::FocusSettings lastFocus_;
    std::vector<QVector3D> focused_;
    std::optional<float> bloomThreshold_;
    std::vector<QVector3D> bloom_, flare_;
    QVector3D average_{};
    QVector3D targetAverage_{};
    bool hasAverage_ = false;
};

} // namespace materialize
