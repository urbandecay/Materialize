// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "preview_geometry.h"

#include <span>

namespace materialize {

struct TemporalTransforms {
    preview_geometry::Camera camera;
    preview_geometry::Rotation model;
    preview_geometry::Rotation environment;
    QVector3D light;
};

struct TemporalDepth {
    float reciprocal = 0;
    bool frame = false;
    bool light = false;
};

class PreviewTemporal {
public:
    void reset();
    QVector2D jitter() const;
    std::span<const QVector3D> accumulate(std::span<const QVector3D> pixels,
        const preview_geometry::Raster &raster, const TemporalTransforms &transforms, bool moving);
    bool needsMoreSamples() const { return stationarySamples_ < sampleCount; }
    QSize viewport() const { return viewport_; }
    std::span<const QVector3D> resolved() const { return history_; }

private:
    static constexpr int sampleCount = 17;
    QSize viewport_;
    TemporalTransforms previous_{};
    std::vector<QVector3D> history_;
    std::vector<QVector3D> resolved_;
    std::vector<QVector3D> currentColors_;
    std::vector<TemporalDepth> depth_;
    int sample_ = 1;
    int stationarySamples_ = 0;
};

} // namespace materialize
