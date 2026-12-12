// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "material.h"

#include <QQuaternion>
#include <QSize>
#include <QVector2D>
#include <QVector3D>
#include <QVector4D>

#include <array>
#include <atomic>
#include <optional>
#include <vector>

namespace materialize {

enum class View { Sphere, Plane, Cube, Cylinder, Texture };
constexpr int previewSpatialSamples = 4;

inline bool previewCancelled(const std::atomic_bool *cancel)
{
    return cancel && cancel->load(std::memory_order_relaxed);
}

namespace preview_geometry {

struct Rotation {
    float cy, sy, cx, sx;

    static Rotation fromAngles(float yaw, float pitch);
    QVector3D forward(QVector3D vector) const;
    QVector3D inverse(QVector3D vector) const;
    bool operator==(const Rotation &) const = default;
};

struct Camera {
    static constexpr float nearClip = 0.3f;
    static constexpr float farClip = 1000.0f;
    // Main Camera background color in the shipped scene.
    static constexpr QVector3D clearColor{0.14908722f, 0.16633457f, 0.16896552f};

    // Camera position relative to the parent of the mesh in the shipped scene.
    QVector3D position{-2.0f, 0.5f, -10.0f};
    QVector2D jitter{};
    static float focalLength(QSize viewport);
    QVector3D ray(QSize viewport, QVector2D pixel) const;
    bool operator==(const Camera &) const = default;
};

// The scene's sky sphere sits at world origin, left of the model parent.
constexpr QVector3D skyCenter{-2.86f, 0, 0};
constexpr float skyRadius = 500;

struct SurfaceProjection {
    float displacementOffset = 1.0f;
    bool top = false;
    bool operator==(const SurfaceProjection &) const = default;
};

struct Pose {
    Rotation rotation;
    Rotation authored;
    QVector3D scale;
    SurfaceProjection projection;

    QVector3D position(QVector3D point) const;
    QVector3D direction(QVector3D vector) const;
    QVector3D normal(QVector3D vector) const;
    bool operator==(const Pose &) const = default;
};

struct MeshVertex {
    QVector3D position;
    QVector3D normal;
    QVector3D tangent;
    float handedness;
    QVector2D uv;
};

struct Mesh {
    std::vector<MeshVertex> vertices;
    std::vector<quint16> indices;
};

struct TangentFrame {
    QVector3D tangent, bitangent, normal;
};

struct ProjectionTangents {
    QVector3D tangent, bitangent;
};

struct Fragment {
    QVector3D position;
    TangentFrame basis;
    QVector2D uv;
    float localNormalY = 0;
    // Positive for the model and light, negative for the backdrop, zero for the camera clear.
    float reciprocalDepth = 0;
    bool frame = false;
    QVector3D vertexLight;
    bool light = false;
};

struct TextureGradients {
    // Each derivative contains mesh UV and the X/Z coordinates used for top projection.
    QVector4D dx, dy;
};

struct Raster {
    QSize size;
    std::vector<Fragment> fragments;
    std::vector<TextureGradients> gradients;
    std::vector<ProjectionTangents> projectionTangents;
    const Fragment &pixel(int x, int y) const;
};

// Direct3D's standard four-sample rotated grid, relative to the pixel center.
constexpr std::array<QVector2D, previewSpatialSamples> spatialSampleOffsets = {{
    {-0.125f, -0.375f}, {0.375f, -0.125f}, {-0.375f, 0.125f}, {0.125f, 0.375f}
}};

struct SampleAttributes {
    Fragment surface;
    TextureGradients gradients;
    ProjectionTangents projectionTangents;
    bool atPixelCenter = true;
};

struct ProjectedTriangle;

class SpatialRaster {
public:
    struct Sample {
        quint32 triangle = 0;
        float reciprocalDepth = 0;
    };

    using Pixel = std::array<Sample, previewSpatialSamples>;

    SpatialRaster(QSize viewport, View view, const Camera &camera, const Pose &pose, const QImage &height,
        const PreviewSettings &settings, bool interactive, bool textureMipmaps,
        QVector3D lightPosition, QVector3D illumination, const std::atomic_bool *cancel = nullptr,
        QQuaternion lightOrientation = {});
    ~SpatialRaster();

    const Pixel &pixel(std::size_t i) const { return pixels_[i]; }
    SampleAttributes attributes(const Sample &sample, QVector2D pixelCenter, QVector2D sampleOffset) const;

private:
    std::vector<Pixel> pixels_;
    std::vector<ProjectedTriangle> triangles_;
};

Pose modelPose(View view, Rotation rotation, float textureAspect, std::optional<SurfaceProjection> projection = {});
Pose planeFramePose(View view, const Pose &plane, const PreviewSettings &settings);
QVector3D initialLightEulerDegrees();
QQuaternion lightRotation(QVector2D orbit);
QVector3D lightPosition(QVector2D orbit);
const Mesh &sceneSphereMesh();
bool lightMarkerInView(QSize viewport, const Camera &camera, QVector3D light);
const Mesh &previewMesh(View view, bool frame = false);
std::optional<QVector2D> textureUvAt(QSize viewport, const Camera &camera, const Pose &pose, QVector2D pixel,
    std::optional<QVector3D> light = {});
std::optional<float> autofocusDepth(QSize viewport, const Camera &camera, View view, const Pose &pose,
    QVector3D light);
constexpr float displacementEdgePixels = 3;
constexpr float flatHeight = 128.0f / 255;
float displacementScale(View view, const PreviewSettings &settings);
QVector2D uvTransform(QVector2D uv, const PreviewSettings &settings);
QVector2D projectionUv(QVector3D position, const PreviewSettings &settings);
float heightSample(const QImage &height, QVector2D uv);
float smoothstep(float low, float high, float value);

void rasterize(Raster &target, QSize viewport, View view, const Camera &camera, const Pose &pose,
    const QImage &height, const PreviewSettings &settings, bool interactive, bool textureMipmaps,
    QVector3D lightPosition, QVector3D illumination, const std::atomic_bool *cancel = nullptr,
    QQuaternion lightOrientation = {});

} // namespace preview_geometry
} // namespace materialize
