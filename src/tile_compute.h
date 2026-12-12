// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "material.h"

#include <mutex>
#include <span>

namespace materialize {

struct TileStamp {
    QVector2D center, sampleOffset, scale;
    float cosine, sine;
};

void readTileHeightRow(const QImage &height, int row, float *output);

class TileCompute {
public:
    TileCompute(const Material &source, const QImage &height, bool splat, const std::atomic_bool *cancel,
        TileComputeCache *cache = nullptr);
    ~TileCompute();
    bool available() const { return bool(state_); }
    void disable();

    QImage bake(const QImage &image, Map map, QSize target, QImage::Format format, QVector2D overlap, float falloff,
                QVector2D sourceScale, std::span<const TileStamp> stamps, bool directX,
                const std::atomic_bool *cancel);
    std::shared_ptr<HeightField> bakeDetailHeight(const HeightField &height, QSize target, QVector2D overlap,
                float falloff, QVector2D sourceScale, std::span<const TileStamp> stamps, const std::atomic_bool *cancel);

private:
    friend class TileComputeCache;
    friend class TilePreviewTextures;
    struct State;
    std::unique_ptr<State> state_;
    TileComputeCache *cache_;
};

// One Tile Maps editor shares its input textures across preview jobs.
class TileComputeCache {
public:
    TileComputeCache();
    ~TileComputeCache();
    void releaseImages();

private:
    friend class TileCompute;
    std::mutex mutex_;
    std::unique_ptr<TileCompute::State> state_;
    bool releaseImagesOnReturn_ = false;
};

// These textures are created, sampled, and released in the viewport's current context.
class TilePreviewTextures {
public:
    TilePreviewTextures();
    ~TilePreviewTextures();

    bool render(const Material &source, const TilePreview &preview, const std::atomic_bool *cancel,
        bool retainScratchOnRelease = false);
    bool hasScratchSource() const;
    void releaseScratchSource();
    unsigned int texture(Map map) const;
    std::shared_ptr<HeightField> bakeDetailHeight(const HeightField &height, const QJsonObject &settings);
    MapImages readImages();
    void release();

private:
    bool renderMaps(const Material &source, const TilePreview &preview, const std::atomic_bool *cancel,
        bool retainScratchOnRelease);
    std::unique_ptr<TileCompute::State> state_;
};

} // namespace materialize
