// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "preview_gl.h"
#include "preview_post.h"
#include "preview_temporal.h"

#include <QObject>
#include <memory>
#include <optional>

namespace materialize {

struct PreviewMipFootprint;

struct PreviewMotion {
    QVector3D cameraOffset;
    QVector2D model;
    QVector2D light;

    bool operator==(const PreviewMotion &) const = default;
};

struct PreviewRequest {
    QSize viewport;
    View view;
    PreviewMotion motion;
    PreviewSettings settings;
    PostProcessSettings postProcess;
    Material material;
    QImage texture;
    QImage comparison;
    std::shared_ptr<const PreviewField> previewField;
    EdgeLevels edgeLevels;
    OcclusionLevels occlusionLevels;
    DiffuseLevels diffuseLevels;
    PropertyLevels propertyLevels;
    std::optional<AlignmentGuides> alignment;
    float reveal;
    int environment;
    bool moving;
    quint64 revision;
    // Motion and post-process settings can change without replacing the scene.
    quint64 sceneRevision;
    quint64 materialRevision;
    quint64 viewRevision;
    QSize referenceSize{};
    float fallbackSmoothness = preview_geometry::flatHeight;
    bool textureMipmaps = false;
    std::optional<preview_geometry::SurfaceProjection> surfaceProjection;
    HeightLevels heightLevels{};
    NormalLevels normalLevels{};
    bool newView = false;
    qint64 exposureSteps = 1;
    bool temporalAntialiasing = false;
    std::optional<TilePreview> tilePreview;
    std::optional<NormalComparison> normalComparison;
    QImage cone;
};

struct PreviewPick {
    preview_geometry::Camera camera;
    preview_geometry::Pose pose;
    QVector3D lightPosition;

    bool operator==(const PreviewPick &) const = default;
};

struct PreviewFrame {
    QImage image;
    // Texture picking and alignment use the geometry of this displayed frame.
    std::optional<PreviewPick> pick;
    bool refine = false;
    bool provisional = false;
    QString renderer;
    bool hardwareAccelerated = false;
    bool canPreviewTiles = false;
};

class PreviewRenderer final : public QObject {
public:
    bool initializeTilePreview() { return gl_.available() && gl_.canPreviewTiles(); }
    PreviewFrame render(const PreviewRequest &request, const std::atomic_bool *cancel = nullptr);
    TileBakeResult readTilePreview(quint64 revision, const QJsonObject &settings, const HeightField *detail)
    {
        return gl_.readTilePreview(revision, settings, detail);
    }

private:
    PreviewFrame renderFrame(const PreviewRequest &request, const std::atomic_bool *cancel);
    QString rendererDescription(bool openGl, bool cpuComposition = false) const;
    void prepareInputs(const PreviewRequest &request);
    void prepareSoftwareGeometry(const PreviewScene &scene, const QImage &height, QVector3D illumination,
        const std::atomic_bool *cancel);
    void renderSoftware(const PreviewScene &scene, QImage &image, const std::atomic_bool *cancel);

    struct PreviewImage {
        void update(const QImage &source, bool preserveGrayscale = false);
        QImage image;
        qint64 key = -1;
        bool grayscale = false;
    };

    struct FilteredMap {
        void update(const QImage &source, bool useMipmaps);
        template<typename Read>
        auto filter(QVector2D uv, QVector2D dx, QVector2D dy, Read read) const;
        template<typename Read>
        auto filter(QVector2D uv, const PreviewMipFootprint &footprint, Read read) const;

        qint64 key = -1;
        bool mipmapped = false;
        QImage base;
        std::vector<QImage> smaller;
    };

    struct HdrScene {
        QSize size;
        PreviewMotion motion;
        quint64 viewRevision;
        bool moving;
        bool onGpu;
        QString renderer;
    };

    struct SoftwareGeometryKey {
        QSize viewport;
        View view;
        preview_geometry::Camera camera;
        preview_geometry::Pose pose;
        float displacement;
        qint64 heightImage;
        QVector4D heightTransform;
        QVector3D lightPosition, frameIllumination;
        QQuaternion lightOrientation;
        bool moving, textureMipmaps, multisample;

        bool operator==(const SoftwareGeometryKey &) const = default;
    };

    Material material_;
    std::optional<quint64> tileFallbackRevision_;
    std::array<FilteredMap, index(Map::Count)> filteredMaps_;
    FilteredMap filteredTexture_;
    FilteredMap filteredAppliedNormal_;
    std::optional<quint64> materialRevision_;
    quint64 sceneRevision_ = 0;
    QSize requestedViewport_;
    std::optional<HdrScene> lastHdrScene_;
    std::optional<quint64> lastTemporalRevision_;
    int environmentIndex_ = -1;
    PreviewImage texture_;
    PreviewImage comparison_;
    AlignmentPreview softwareAlignment_;
    qint64 alignmentSource_ = -1;
    bool alignmentMipmapped_ = false;
    AlignmentTransform lastAlignment_;
    PreviewEnvironment environment_;
    PreviewGl gl_;
    preview_geometry::Raster raster_;
    std::optional<SoftwareGeometryKey> softwareGeometry_;
    std::unique_ptr<preview_geometry::SpatialRaster> spatialRaster_;
    PreviewPostProcess postProcess_;
    PreviewTemporal temporal_;
    float autoFocalDepth_ = 0;
    std::vector<QVector3D> hdr_;
};

} // namespace materialize
