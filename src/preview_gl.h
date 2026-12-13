// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "preview_environment.h"
#include "preview_geometry.h"

#include <array>
#include <memory>
#include <optional>

namespace materialize {

class PreviewPostProcess;
struct PostProcessSettings;

struct AlignmentGuides {
    AlignmentTransform transform;
    int highlighted = -1;
    QSize targetSize;
    bool mipmapped = false;
    bool operator==(const AlignmentGuides &) const = default;
};

struct NormalComparison {
    QImage applied;
    float reveal;
    bool mipmapped;

    bool operator==(const NormalComparison &other) const
    {
        return applied.cacheKey() == other.applied.cacheKey() && reveal == other.reveal && mipmapped == other.mipmapped;
    }
};

struct PreviewScene {
    QSize viewport;
    View view;
    preview_geometry::Camera camera;
    preview_geometry::Pose pose;
    preview_geometry::Pose framePose;
    preview_geometry::Rotation environmentRotation;
    QVector3D lightPosition;
    QVector3D lightColor;
    const PreviewSettings &settings;
    const Material &material;
    const PreviewEnvironment &environment;
    const QImage &texture;
    const QImage &comparison;
    const std::shared_ptr<const PreviewField> &previewField;
    EdgeLevels edgeLevels;
    OcclusionLevels occlusionLevels;
    DiffuseLevels diffuseLevels;
    PropertyLevels propertyLevels;
    std::optional<AlignmentGuides> alignment;
    float reveal;
    bool moving;
    bool multisample = false;
    float fallbackSmoothness = preview_geometry::flatHeight;
    bool textureMipmaps = false;
    HeightLevels heightLevels{};
    NormalLevels normalLevels{};
    QQuaternion lightOrientation{};
    const NormalComparison *normalComparison = nullptr;
    QImage cone;

    bool hasLiveAlignment() const;
};

class PreviewGl {
public:
    PreviewGl();
    ~PreviewGl();

    bool available();
    bool isSoftware() const;
    QString renderer() const;
    bool canDisplay(bool postProcess) const;
    bool canPreviewTiles() const;
    class TileFrameContext {
    public:
        TileFrameContext(const TileFrameContext &) = delete;
        TileFrameContext &operator=(const TileFrameContext &) = delete;
        ~TileFrameContext();
        explicit operator bool() const { return viewport_ != nullptr; }

    private:
        friend class PreviewGl;
        explicit TileFrameContext(PreviewGl *viewport = nullptr, bool armScratchRelease = false)
            : viewport_(viewport), armScratchRelease_(armScratchRelease) {}
        PreviewGl *viewport_;
        bool armScratchRelease_;
    };
    // Keep the viewport context current through the draw that consumes the tiled textures.
    TileFrameContext prepareTileFrame(const Material &material, const TilePreview &preview, quint64 revision,
        const std::atomic_bool *cancel);
    TileBakeResult readTilePreview(quint64 revision, const QJsonObject &settings, const HeightField *detail);
    void clearTilePreview();
    QSize maximumViewportSize() const;
    bool render(const PreviewScene &scene, preview_geometry::Raster &raster, std::vector<QVector3D> &hdr,
        const std::atomic_bool *cancel = nullptr);
    // A null scene applies the effects to the last HDR render.
    std::optional<bool> display(const PreviewScene *scene, QImage &image, QSize viewport, PreviewPostProcess &post,
        const PostProcessSettings &settings, float focalDepth, const std::atomic_bool *cancel = nullptr,
        qint64 exposureSteps = 1);

private:
    struct State;
    std::unique_ptr<State> state_;
    bool attempted_ = false;
};

} // namespace materialize
