// SPDX-License-Identifier: GPL-3.0-only
#include "preview_renderer.h"
#include "parallel_rows.h"
#include "preview_light.h"
#include "preview_texture.h"

#include <QDebug>
#include <QStringList>

#include <algorithm>
#include <cmath>
#include <limits>

namespace materialize {
namespace {

using Vec = QVector3D;
using preview_geometry::flatHeight;
constexpr int softwareFirstFrameLimit = 384;
constexpr int softwareInteractionLimit = 640;
float unit(float v) { return std::clamp(v, 0.0f, 1.0f); }
float dot(Vec a, Vec b) { return Vec::dotProduct(a, b); }
Vec mult(Vec a, Vec b) { return {a.x()*b.x(), a.y()*b.y(), a.z()*b.z()}; }
Vec flat(float v) { return {v, v, v}; }

bool grayscaleFormat(QImage::Format format)
{
    return format == QImage::Format_Grayscale8 || format == QImage::Format_Grayscale16;
}

template<typename Pixel>
auto sampleWrapped(QSize size, float u, float v, Pixel pixel)
{
    return wrappedBilinear(size, u, v)(pixel);
}

Vec sample(const QImage &image, float u, float v, Vec defaultValue, bool grayscaleAsRgb = false)
{
    if (image.isNull())
        return defaultValue;
    const auto format = image.format();
    if (grayscaleAsRgb && format == QImage::Format_Grayscale8) {
        // Match the interpolation of the same samples expanded to RGB32.
        return flat(sampleWrapped(image.size(), u, v, [&](int x, int y) { return image.constScanLine(y)[x] / 255.0f; }));
    }
    if (grayscaleFormat(format))
        return flat(preview_geometry::heightSample(image, {u, v}));
    if (format == QImage::Format_RGBX64 || format == QImage::Format_RGBA64) {
        return sampleWrapped(image.size(), u, v, [&](int px, int py) {
            const auto color = reinterpret_cast<const QRgba64 *>(image.constScanLine(py))[px];
            return Vec(color.red(), color.green(), color.blue()) / 65535.0f;
        });
    }
    return sampleWrapped(image.size(), u, v, [&](int px, int py) {
        const QRgb color = reinterpret_cast<const QRgb *>(image.constScanLine(py))[px];
        return Vec(qRed(color), qGreen(color), qBlue(color)) / 255.0f;
    });
}

Vec sampleDiffuseBlur(const QImage &image, float u, float v)
{
    return sampleWrapped(image.size(), u, v, [&](int x, int y) { return halfRgbPixel(image, x, y); });
}

float sampleRed(const QImage &image, float u, float v)
{
    if (image.isNull())
        return 0;
    if (image.format() == QImage::Format_Grayscale8)
        return sampleWrapped(image.size(), u, v, [&](int x, int y) { return image.constScanLine(y)[x] / 255.0f; });
    return sampleWrapped(image.size(), u, v, [&](int x, int y) { return image.pixelColor(x, y).redF(); });
}

Vec sampleClamped(const QImage &image, float u, float v)
{
    if (image.isNull())
        return flat(0.5f);
    const float x = 0.5f / image.width(), y = 0.5f / image.height();
    return sample(image, std::clamp(u, x, 1 - x), std::clamp(v, y, 1 - y), {});
}

float alignmentLineDistance(QVector2D p, QVector2D a, QVector2D b)
{
    const QVector2D edge = b - a;
    const float length = edge.lengthSquared();
    const float t = length == 0 ? 0 : unit(QVector2D::dotProduct(p - a, edge) / length);
    return (p - a - edge * t).length();
}

Vec alignmentColor(const QImage &texture, const QImage &comparison, const AlignmentGuides &guides,
    float u, float v, float scale, float reveal)
{
    const auto scaled = [scale](QVector2D p) { return QVector2D(p.x() * scale, p.y() / scale); };
    const auto point = scaled({u, v});
    const auto &c = guides.transform.corners;
    const std::array<QVector2D, 4> corners{scaled(c[0]), scaled(c[1]), scaled(c[2]), scaled(c[3])};
    float closest = std::numeric_limits<float>::max();
    for (const auto &corner : corners)
        closest = std::min(closest, (corner - point).length());
    const float distance = std::min({alignmentLineDistance(point, corners[0], corners[1]),
        alignmentLineDistance(point, corners[1], corners[3]), alignmentLineDistance(point, corners[3], corners[2]),
        alignmentLineDistance(point, corners[2], corners[0])});
    const float dots = 1 - preview_geometry::smoothstep(0.024f, 0.025f, closest);
    const float line = 1 - preview_geometry::smoothstep(0.004f, 0.005f, distance);
    const float marker = guides.highlighted < 0 ? 0 : 1 - preview_geometry::smoothstep(0.009f, 0.010f,
        (point - corners[guides.highlighted]).length());
    const auto overlay = [&](Vec color, float dotOpacity, float lineOpacity, float markerOpacity) {
        color += (flat(1) - color) * (dots * dotOpacity);
        color += (flat(1) - color) * (line * lineOpacity);
        return color + (Vec(1, 0.5f, 0) - color) * (marker * markerOpacity);
    };
    const Vec original = overlay(sampleClamped(comparison, u, v), 0.5f, 0.3f, 1);
    const Vec corrected = overlay(sampleClamped(texture, u, v), 0.2f, 0.2f, 0.5f);
    const float blend = preview_geometry::smoothstep(reveal - 0.01f, reveal + 0.01f, u);
    return original + (corrected - original) * blend;
}

using preview_geometry::Camera;
using preview_geometry::Fragment;
using preview_geometry::ProjectionTangents;
using preview_geometry::Rotation;
using preview_geometry::SpatialRaster;
using preview_geometry::TextureGradients;
using preview_geometry::heightSample;
using preview_geometry::modelPose;
using preview_geometry::planeFramePose;
using preview_geometry::projectionUv;
using preview_geometry::smoothstep;
using preview_geometry::spatialSampleOffsets;
using preview_geometry::uvTransform;

struct SurfaceMaterial {
    Vec albedo;
    Vec normal;
    float metallic;
    float smoothness;
    float occlusion;
    float edge;
};

float fifthPower(float v)
{
    const float squared = v * v;
    return squared * squared * v;
}

Vec lightSurface(Vec albedo, Vec normal, Vec view, Vec diffuseLighting, Vec reflection,
    float metallic, float smoothness, Vec ray, Vec illumination)
{
    constexpr float dielectric = gammaDielectricReflectance;
    const Vec specColor = albedo * metallic + flat(dielectric * (1 - metallic));
    const float transmission = (1 - dielectric) * (1 - metallic);
    const Vec diffuse = albedo * transmission;
    const float perceptual = 1 - smoothness;
    const float roughness = std::max(perceptual * perceptual, 0.002f);

    const float nv = unit(std::abs(dot(normal, view)));
    const float grazing = unit(smoothness + 1 - transmission);
    const Vec probeFresnel = specColor + (flat(grazing) - specColor) * fifthPower(1 - nv);
    const float surfaceReduction = 1 - 0.28f * roughness * perceptual;
    const Vec indirect = mult(diffuse, diffuseLighting) + mult(reflection, probeFresnel) * surfaceReduction;
    if (illumination.isNull())
        return indirect;
    const float squared = std::max(ray.lengthSquared(), 1e-6f);
    const Vec light = ray / std::sqrt(squared);
    const float nl = unit(dot(normal, light));
    if (nl <= 0)
        return indirect;

    // Unity Standard in gamma space, mirrored in material.frag.
    const Vec h = (light + view).normalized();
    const float nh = unit(dot(normal, h));
    const float lh = unit(dot(light, h));
    const float scatter = 2 * perceptual * lh * lh - 0.5f;
    const float disney = (1 + scatter * fifthPower(1 - nl)) * (1 + scatter * fifthPower(1 - nv));
    const float a2 = roughness * roughness;
    const float d = nh * nh * (a2 - 1) + 1;
    const float visibility = 0.5f / (2 * nl * nv * (1 - roughness) + (nl + nv) * roughness + 1e-5f);
    const float ggx = std::sqrt(std::max(1e-4f, visibility * a2 / (d * d + 1e-7f)));
    const Vec fresnel = specColor + (flat(1) - specColor) * fifthPower(1 - lh);
    const Vec radiance = illumination * (nl / (1 + vertexLightAttenuation * squared));
    return indirect + mult(radiance, diffuse * disney + fresnel * ggx);
}

} // namespace

void PreviewRenderer::PreviewImage::update(const QImage &source, bool preserveGrayscale)
{
    const bool preserve = preserveGrayscale && grayscaleFormat(source.format());
    if (source.cacheKey() != key || grayscale != preserve) {
        key = source.cacheKey();
        grayscale = preserve;
        image = previewSurfacePixels(source, preserveGrayscale);
    }
}

void PreviewRenderer::FilteredMap::update(const QImage &source, bool useMipmaps)
{
    if (key == source.cacheKey() && mipmapped == useMipmaps)
        return;
    key = source.cacheKey();
    mipmapped = useMipmaps;
    base = previewSurfacePixels(source, true);
    smaller = mipmapped ? previewMips(base) : std::vector<QImage>{};
}

template<typename Read>
auto PreviewRenderer::FilteredMap::filter(QVector2D uv, QVector2D dx, QVector2D dy, Read read) const
{
    return filter(uv, previewMipFootprint(base.size(), int(smaller.size()), dx, dy), read);
}

template<typename Read>
auto PreviewRenderer::FilteredMap::filter(QVector2D uv, const PreviewMipFootprint &footprint, Read read) const
{
    return footprint.sample(uv, [&](int level, QVector2D at) {
        return read(level == 0 ? base : smaller[level - 1], at);
    });
}

void PreviewRenderer::prepareInputs(const PreviewRequest &request)
{
    if (request.materialRevision != materialRevision_) {
        materialRevision_ = request.materialRevision;
        material_ = request.material;
        for (std::size_t i = 0; i < filteredMaps_.size(); ++i) {
            auto &filtered = filteredMaps_[i];
            if (!filtered.base.isNull() && filtered.key != material_.maps[i].cacheKey())
                filtered = {};
        }
    }
    if (environmentIndex_ != request.environment) {
        static const QStringList names = {"Buildings", "Church", "Forest", "Room", "Shipyard", "Terrace", "Bridge"};
        environment_.load(names[request.environment]);
        environmentIndex_ = request.environment;
    }
    const bool textureView = request.view == View::Texture;
    if (!textureView || texture_.key != request.texture.cacheKey())
        texture_ = {};
    if (!textureView || comparison_.key != request.comparison.cacheKey())
        comparison_ = {};
    if (!request.textureMipmaps || filteredTexture_.key != texture_.image.cacheKey())
        filteredTexture_ = {};
    if (!request.normalComparison)
        filteredAppliedNormal_ = {};
    if (!request.alignment && alignmentSource_ != -1) {
        softwareAlignment_ = {};
        alignmentSource_ = -1;
    }
    if (sceneRevision_ != request.sceneRevision || requestedViewport_ != request.viewport || !request.postProcess.enabled) {
        temporal_.reset();
        sceneRevision_ = request.sceneRevision;
        requestedViewport_ = request.viewport;
    }
}

PreviewFrame PreviewRenderer::render(const PreviewRequest &request, const std::atomic_bool *cancel)
try
{
    if (previewCancelled(cancel))
        return {};

    PreviewPostProcess previousExposure;
    if (cancel)
        previousExposure.copyExposureFrom(postProcess_);
    const float previousFocus = autoFocalDepth_;
    PreviewFrame frame;
    bool fallbackTiles = false;
    if (request.tilePreview && request.view != View::Texture) {
        const bool cachedFallback = tileFallbackRevision_ == request.materialRevision &&
            materialRevision_ == request.materialRevision;
        if (!cachedFallback) {
            const auto context = gl_.prepareTileFrame(request.material, *request.tilePreview, request.materialRevision, cancel);
            if (context) {
                tileFallbackRevision_.reset();
                frame = renderFrame(request, cancel);
            }
        }
        if (frame.image.isNull() && !previewCancelled(cancel)) {
            gl_.clearTilePreview();
            auto fallback = request;
            fallback.tilePreview.reset();
            if (cachedFallback) {
                fallback.material = material_;
            } else {
                fallback.material = previewTileMaps(request.material, request.tilePreview->settings, cancel, nullptr,
                    request.tilePreview->interactive);
                fallback.material.useBaseLevelForPreview();
                materialRevision_.reset();
            }
            frame = renderFrame(fallback, cancel);
            tileFallbackRevision_ = request.materialRevision;
            fallbackTiles = true;
        }
    } else {
        if (tileFallbackRevision_) {
            tileFallbackRevision_.reset();
            materialRevision_.reset();
        }
        gl_.clearTilePreview();
        frame = renderFrame(request, cancel);
    }
    if (previewCancelled(cancel)) {
        // Work already submitted to OpenGL may finish after the view that requested it has changed.
        postProcess_.copyExposureFrom(previousExposure);
        autoFocalDepth_ = previousFocus;
        lastHdrScene_.reset();
        lastTemporalRevision_.reset();
        temporal_.reset();
        return {};
    }
    frame.canPreviewTiles = !fallbackTiles && gl_.canPreviewTiles();
    return frame;
} catch (const Error &error) {
    if (!previewCancelled(cancel))
        qWarning().noquote() << "Materialize viewport:" << error.what();
    return {};
}

QString PreviewRenderer::rendererDescription(bool openGl, bool cpuComposition) const
{
    if (!openGl)
        return QStringLiteral("Software (CPU)");
    if (gl_.isSoftware())
        return QStringLiteral("Software OpenGL (CPU) — %1").arg(gl_.renderer());
    if (cpuComposition)
        return QStringLiteral("OpenGL — %1 (CPU compositing)").arg(gl_.renderer());
    return QStringLiteral("OpenGL — %1").arg(gl_.renderer());
}

PreviewFrame PreviewRenderer::renderFrame(const PreviewRequest &request, const std::atomic_bool *cancel)
try {
    const bool sameScene = sceneRevision_ == request.sceneRevision && requestedViewport_ == request.viewport &&
        materialRevision_ == request.materialRevision && environmentIndex_ == request.environment;
    prepareInputs(request);
    if (previewCancelled(cancel))
        return {};

    const auto &effects = request.postProcess;
    const auto &motion = request.motion;
    // Use the viewport's pixel grid for post-processing even when motion reduces scene resolution.
    const QSize viewport = request.viewport;
    const bool accumulating = effects.enabled && request.temporalAntialiasing;
    const bool cacheScene = effects.enabled && !accumulating;
    const bool useGl = gl_.available();
    const bool gpuDisplay = !accumulating && gl_.canDisplay(effects.enabled);
    bool accelerated = gpuDisplay && !gl_.isSoftware();
    const int longestSide = std::max(viewport.width(), viewport.height());
    const bool needsFirstPass = request.newView && !request.moving &&
        longestSide > softwareFirstFrameLimit;
    bool provisional = needsFirstPass && !accelerated;
    bool interactive = request.moving || provisional;
    // A reduced first frame can use the current exposure without advancing the full view's adaptation.
    PreviewPostProcess firstPassPost;
    if (provisional)
        firstPassPost.copyExposureFrom(postProcess_);

    const View view = request.view;
    const QImage empty;
    const auto &texture = view == View::Texture ? request.texture : empty;
    const auto &comparison = view == View::Texture ? request.comparison : empty;
    const QSize previewSize = request.previewField ? request.previewField->size : texture.size();
    const QSize reference = !request.referenceSize.isEmpty() ? request.referenceSize :
        view == View::Texture ? previewSize : material_.referenceSize();
    const float aspect = reference.isEmpty() ? 1 : float(reference.width()) / reference.height();
    const auto rotation = Rotation::fromAngles(motion.model.x(), motion.model.y());
    const auto pose = modelPose(view, rotation, aspect, request.surfaceProjection);
    const Camera camera{Camera{}.position + motion.cameraOffset};
    const auto lightPosition = preview_geometry::lightPosition(motion.light);

    std::optional<PreviewPick> pick;
    if (view == View::Texture && (!texture.isNull() || request.previewField))
        pick = PreviewPick{camera, pose, lightPosition};

    const bool reuseScene = !provisional && cacheScene && sameScene && lastHdrScene_ &&
        lastHdrScene_->viewRevision == request.viewRevision && lastHdrScene_->motion == motion &&
        lastHdrScene_->moving == interactive;
    if (reuseScene) {
        QImage image(lastHdrScene_->size, QImage::Format_RGB32);
        if (image.isNull())
            return {};
        const float focalDepth = effects.autofocus ? autoFocalDepth_ : effects.focalDepth;
        if (!lastHdrScene_->onGpu) {
            const bool adapting = postProcess_.composeScene(image, viewport, hdr_, raster_, effects, focalDepth, true, cancel,
                request.exposureSteps);
            return {std::move(image), pick, !interactive && adapting, false, lastHdrScene_->renderer};
        }
        if (const auto adapting = gl_.display(nullptr, image, viewport, postProcess_, effects, focalDepth, cancel,
                request.exposureSteps))
            return {std::move(image), pick, !interactive && *adapting, false, lastHdrScene_->renderer, accelerated};
    }

    if (accumulating && !interactive && sameScene && lastTemporalRevision_ == request.revision &&
        !temporal_.needsMoreSamples()) {
        QImage image(raster_.size, QImage::Format_RGB32);
        if (image.isNull())
            return {};
        const bool adapting = postProcess_.compose(image, viewport, temporal_.resolved(), effects, true, cancel);
        return {std::move(image), pick, adapting, false, rendererDescription(useGl, true)};
    }
    lastHdrScene_.reset();
    if (!accumulating && lastTemporalRevision_) {
        lastTemporalRevision_.reset();
        temporal_.reset();
    }

    const auto environmentRotation = Rotation::fromAngles(0, 0);
    const auto &settings = request.settings;
    const auto framePose = planeFramePose(view, pose, settings);

    const Vec lightColor(settings.lightR, settings.lightG, settings.lightB);
    const bool textureMipmaps = view == View::Texture && request.textureMipmaps && !texture.isNull() &&
        !request.alignment && !request.previewField;
    PreviewScene scene{{}, view, camera,
        pose, framePose, environmentRotation, lightPosition, lightColor, settings, material_,
        environment_, texture, comparison, request.previewField, request.edgeLevels, request.occlusionLevels,
        request.diffuseLevels, request.propertyLevels, request.alignment,
        request.reveal, interactive, !effects.enabled, request.fallbackSmoothness,
        textureMipmaps, request.heightLevels, request.normalLevels, preview_geometry::lightRotation(motion.light),
        view != View::Texture && request.normalComparison ? &*request.normalComparison : nullptr, request.cone};
    const auto useCpuQuality = [&] {
        accelerated = false;
        provisional = needsFirstPass;
        interactive = request.moving || provisional;
        scene.moving = interactive;
        if (provisional)
            firstPassPost.copyExposureFrom(postProcess_);
    };
    const auto configureFrame = [&](bool openGl) {
        QSize limit = openGl ? gl_.maximumViewportSize() : QSize(1920, 1920);
        // Keep full resolution during interaction when OpenGL can produce the display image.
        if (interactive && !accelerated) {
            const int interactiveLimit = provisional ? softwareFirstFrameLimit : softwareInteractionLimit;
            limit = limit.boundedTo({interactiveLimit, interactiveLimit});
        }
        scene.viewport = viewport.boundedTo(limit) == viewport ? viewport :
            viewport.scaled(limit, Qt::KeepAspectRatio).expandedTo({1, 1});
        scene.camera.jitter = accumulating ? temporal_.jitter() : QVector2D();
        return QImage(scene.viewport, QImage::Format_RGB32);
    };

    if (useGl) {
        softwareGeometry_.reset();
        spatialRaster_.reset();
    }
    auto image = configureFrame(useGl);
    if (image.isNull())
        return {};
    float autoDepth = autoFocalDepth_;
    if (effects.enabled)
        autoDepth = autofocusDepth(viewport, scene.camera, view, pose, lightPosition).value_or(autoDepth);
    const float focalDepth = effects.autofocus ? autoDepth : effects.focalDepth;
    if (previewCancelled(cancel))
        return {};
    if (gpuDisplay) {
        auto &post = provisional ? firstPassPost : postProcess_;
        if (const auto adapting = gl_.display(&scene, image, viewport, post, effects, focalDepth, cancel)) {
            auto renderer = rendererDescription(true);
            if (!provisional) {
                autoFocalDepth_ = autoDepth;
                if (cacheScene)
                    lastHdrScene_ = HdrScene{scene.viewport, motion, request.viewRevision, interactive, true, renderer};
            }
            return {std::move(image), pick, !interactive && *adapting, provisional, std::move(renderer), accelerated};
        }
    }
    if (previewCancelled(cancel))
        return {};
    if (gpuDisplay && accelerated) {
        // Readback and composition may fall back to CPU even if OpenGL can still draw the scene.
        useCpuQuality();
        if (interactive) {
            image = configureFrame(true);
            if (image.isNull())
                return {};
        }
    }
    const bool renderedWithGl = useGl && gl_.render(scene, raster_, hdr_, cancel);
    if (previewCancelled(cancel))
        return {};
    if (!renderedWithGl) {
        if (request.tilePreview && request.view != View::Texture)
            return {};
        if (useGl) {
            temporal_.reset();
            image = configureFrame(false);
            if (image.isNull())
                return {};
        }
        if (scene.multisample) {
            // The resolved 8-bit frame needs neither an HDR buffer nor a post-process cache.
            hdr_ = std::vector<Vec>{};
            postProcess_ = {};
        }
        renderSoftware(scene, image, cancel);
        if (previewCancelled(cancel))
            return {};
        if (scene.multisample)
            return {std::move(image), pick, false, provisional, rendererDescription(false)};
    }

    if (!provisional)
        autoFocalDepth_ = autoDepth;
    auto &post = provisional ? firstPassPost : postProcess_;
    auto renderer = rendererDescription(renderedWithGl, true);
    if (cacheScene) {
        const bool adapting = post.composeScene(image, viewport, hdr_, raster_, effects, focalDepth, false, cancel);
        if (!provisional)
            lastHdrScene_ = HdrScene{scene.viewport, motion, request.viewRevision, interactive, false, renderer};
        return {std::move(image), pick, !interactive && adapting, provisional, std::move(renderer)};
    }

    const auto focused = post.focus(viewport, hdr_, raster_, effects, focalDepth, cancel);
    if (previewCancelled(cancel))
        return {};
    std::span<const Vec> pixels = focused.empty() ? hdr_ : focused;
    if (accumulating) {
        pixels = temporal_.accumulate(pixels, raster_, {scene.camera, rotation, environmentRotation, lightPosition}, interactive);
        lastTemporalRevision_ = request.revision;
    }
    const bool adapting = post.compose(image, viewport, pixels, effects, false, cancel);

    return {std::move(image), pick, accumulating && !interactive && (adapting || temporal_.needsMoreSamples()),
        provisional, std::move(renderer)};
} catch (const std::exception &error) {
    if (!previewCancelled(cancel))
        qWarning().noquote() << "Materialize viewport:" << error.what();
    return {};
}

void PreviewRenderer::prepareSoftwareGeometry(const PreviewScene &scene, const QImage &height, Vec illumination,
    const std::atomic_bool *cancel)
{
    const auto &settings = scene.settings;
    const float displacement = preview_geometry::displacementScale(scene.view, settings);
    const bool usesHeight = displacement != 0 && !height.isNull();
    const bool frame = scene.view == View::Plane || scene.view == View::Texture;
    const bool marker = preview_geometry::lightMarkerInView(scene.viewport, scene.camera, scene.lightPosition);
    // The backing frame stores vertex lighting. A visible light marker is part of the geometry.
    const SoftwareGeometryKey key{
        scene.viewport, scene.view, scene.camera, scene.pose, displacement,
        usesHeight ? height.cacheKey() : 0,
        usesHeight ? QVector4D(settings.tilingX, settings.tilingY, settings.offsetX, settings.offsetY) : QVector4D(),
        frame || marker ? scene.lightPosition : Vec(), frame ? illumination : Vec(),
        marker ? scene.lightOrientation : QQuaternion(),
        scene.moving, scene.textureMipmaps, scene.multisample,
    };
    if (softwareGeometry_ == key)
        return;

    softwareGeometry_.reset();
    spatialRaster_.reset();
    if (scene.multisample) {
        raster_ = {};
        spatialRaster_ = std::make_unique<SpatialRaster>(scene.viewport, scene.view, scene.camera, scene.pose,
            height, settings, scene.moving, scene.textureMipmaps, scene.lightPosition, illumination, cancel,
            scene.lightOrientation);
    } else {
        rasterize(raster_, scene.viewport, scene.view, scene.camera, scene.pose, height, settings,
            scene.moving, scene.textureMipmaps, scene.lightPosition, illumination, cancel, scene.lightOrientation);
    }
    if (previewCancelled(cancel)) {
        spatialRaster_.reset();
        return;
    }
    softwareGeometry_ = key;
}

void PreviewRenderer::renderSoftware(const PreviewScene &scene, QImage &image, const std::atomic_bool *cancel)
{
    const auto &[display, view, camera, pose, framePose, environmentRotation, lightPosition, lightColor,
        settings, material, environment, rawSource, rawComparison, previewField, edgeLevels, occlusionLevels, diffuseLevels,
        propertyLevels, alignment, reveal, interacting, multisample, fallbackSmoothness, textureMipmaps,
        heightLevels, normalLevels, lightOrientation, normalComparison, cone] = scene;
    const bool previewMap = view == View::Texture;
    if (previewMap) {
        // Convert only for software sampling. OpenGL prepares its own upload from the original map.
        const bool plain = !previewField && !alignment && rawComparison.isNull();
        texture_.update(rawSource, plain);
        comparison_.update(rawComparison);
    }
    const auto &source = texture_.image;
    const bool liveAlignment = scene.hasLiveAlignment();
    if (liveAlignment) {
        const auto key = source.cacheKey();
        const auto &transform = alignment->transform;
        const QSize size = alignment->targetSize.isEmpty() ? source.size() : alignment->targetSize;
        const bool sameSource = key == alignmentSource_ && alignmentMipmapped_ == alignment->mipmapped &&
            softwareAlignment_.lens.size() == size;
        if (!sameSource || transform != lastAlignment_) {
            const bool reuseLens = sameSource && transform.lens == lastAlignment_.lens;
            softwareAlignment_ = previewAlignment(source, transform, reuseLens ? softwareAlignment_.lens : QImage(),
                cancel, size, alignment->mipmapped);
            lastAlignment_ = transform;
            alignmentSource_ = key;
            alignmentMipmapped_ = alignment->mipmapped;
        }
    }
    const auto &texture = liveAlignment ? softwareAlignment_.corrected : source;
    const FilteredMap *mapMips = nullptr;
    if (textureMipmaps) {
        const auto shared = std::ranges::find_if(filteredMaps_, [&](const FilteredMap &filtered) {
            return filtered.key == texture_.key && filtered.mipmapped && filtered.base.format() == texture.format();
        });
        if (shared != filteredMaps_.end()) {
            filteredTexture_ = {};
            mapMips = &*shared;
        } else {
            filteredTexture_.update(texture, true);
            mapMips = &filteredTexture_;
        }
    }
    const auto &comparison = liveAlignment ? softwareAlignment_.lens : comparison_.image;
    const float alignmentScale = alignment && !source.isNull() ?
        std::sqrt(float(source.width()) / source.height()) : 1;
    const Vec illumination = lightColor * settings.intensity;
    constexpr float neutralSlope = -1.0f / 255;
    const SurfaceMaterial frameMaterial{flat(flatHeight), Vec(neutralSlope, material.directX ? -neutralSlope : neutralSlope, 1),
        0, flatHeight, 1, flatHeight};
    const Map diffuse = material.diffuseMap();
    const std::array shadingMaps{diffuse, Map::Normal, Map::Metallic, Map::Smoothness, Map::Occlusion, Map::Edge};
    std::array<std::size_t, index(Map::Count)> footprintGroup{};
    std::vector<std::pair<QSize, int>> footprintSizes(1); // Group zero samples the base level.
    if (normalComparison)
        filteredAppliedNormal_.update(normalComparison->applied, normalComparison->mipmapped);
    if (!previewMap) {
        for (Map map : {Map::Source, Map::Diffuse, Map::Height, Map::Normal, Map::Metallic,
                        Map::Smoothness, Map::Occlusion, Map::Edge}) {
            if (previewCancelled(cancel))
                return;
            const bool diffuseInput = map == Map::Source || map == Map::Diffuse;
            const bool hiddenDiffuse = diffuseInput && map != diffuse;
            filteredMaps_[index(map)].update(hiddenDiffuse ? QImage{} : material[map],
                !hiddenDiffuse && material.hasPreviewMipmaps(map));
        }
        // Matching sizes and mip counts use the same filter footprint at a given pixel.
        for (Map map : shadingMaps) {
            const auto &filtered = filteredMaps_[index(map)];
            if (filtered.smaller.empty())
                continue;
            const std::pair size{filtered.base.size(), int(filtered.smaller.size())};
            const auto group = std::find(footprintSizes.begin() + 1, footprintSizes.end(), size);
            footprintGroup[index(map)] = group - footprintSizes.begin();
            if (group == footprintSizes.end())
                footprintSizes.push_back(size);
        }
    }
    const auto &filteredHeight = filteredMaps_[index(Map::Height)];
    const auto read = [&](QVector2D uv, QVector2D dx, QVector2D dy, float draftAmount) {
        std::array<PreviewMipFootprint, shadingMaps.size() + 1> footprints;
        for (std::size_t group = 1; group < footprintSizes.size(); ++group) {
            const auto &[size, levels] = footprintSizes[group];
            footprints[group] = previewMipFootprint(size, levels, dx, dy);
        }
        const auto filtered = [&](Map map, Vec fallback) {
            const auto &footprint = footprints[footprintGroup[index(map)]];
            const bool rgb = map == diffuse || map == Map::Normal;
            return filteredMaps_[index(map)].filter(uv, footprint, [&](const QImage &image, QVector2D at) {
                return sample(image, at.x(), at.y(), fallback, rgb);
            });
        };
        constexpr float normalGray = 127.0f / 255;
        const Vec flatNormal(normalGray, normalGray, 1);
        Vec normal = draftAmount > 0 ? filtered(Map::Normal, flatNormal) : Vec();
        if (draftAmount < 1) {
            const Vec applied = filteredAppliedNormal_.filter(uv, dx, dy, [&](const QImage &image, QVector2D at) {
                return sample(image, at.x(), at.y(), flatNormal);
            });
            normal = applied * (1 - draftAmount) + normal * draftAmount;
        }
        Vec tangentNormal = normal * 2 - flat(1);
        if (material.directX)
            tangentNormal.setY(-tangentNormal.y());
        return SurfaceMaterial{
            filtered(diffuse, flat(flatHeight)), tangentNormal,
            filtered(Map::Metallic, {}).x(),
            filtered(Map::Smoothness, flat(fallbackSmoothness)).x(),
            filtered(Map::Occlusion, flat(1)).x(),
            filtered(Map::Edge, flat(flatHeight)).x(),
        };
    };

    const QVector2D uvScale(settings.tilingX, -settings.tilingY);
    const Vec markerEmission = lightColor * 5;
    const Vec neutralEdge = flat(edgeLevels.apply(0.5f));
    const auto shade = [&](const Fragment &surface, const TextureGradients &gradients,
        const ProjectionTangents &projected, QVector2D pixelCenter) -> Vec {
        if (surface.reciprocalDepth < 0)
            return environment.background(environmentRotation.inverse(surface.basis.normal));
        if (surface.reciprocalDepth == 0)
            return Camera::clearColor;
        if (surface.light) {
            const Vec incident = camera.ray(display, pixelCenter).normalized();
            const Vec normal = surface.basis.normal;
            const Vec reflected = environmentRotation.inverse(incident - normal * (2 * dot(incident, normal)));
            return markerEmission + environment.reflection(reflected, 1) * lightMarkerReflectionWeight;
        }
        if (previewMap && !surface.frame) {
            const float u = surface.uv.x(), v = 1 - surface.uv.y();
            if (alignment)
                return alignmentColor(texture, comparison, *alignment, u, v, alignmentScale, reveal);
            if (previewField && previewField->hasColorLayers()) {
                const auto &layers = previewField->diffuse;
                const Vec source = sample(layers.source, u, v, {});
                const float blend = smoothstep(reveal - 0.01f, reveal + 0.01f, u);
                if (blend > 0) {
                    Vec edited;
                    if (previewField->kind == FieldKind::Diffuse) {
                        edited = diffuseLevels.apply(source, sampleDiffuseBlur(layers.detail, u, v),
                            sampleDiffuseBlur(layers.filtered, u, v));
                    } else {
                        edited = flat(propertyLevels.apply(source, sample(layers.detail, u, v, {}),
                            sample(layers.filtered, u, v, {}), sampleRed(layers.metallic, u, v), true));
                    }
                    return source + (edited - source) * blend;
                }
                return source;
            }
            if (previewField && previewField->edge) {
                if (edgeLevels.inverseWeightSum == 0)
                    return neutralEdge;
                const auto size = previewField->size;
                const auto sampleBand = wrappedBilinear(size, u, v);
                const float weighted = edgeLevels.combine([&](std::size_t i) {
                    const auto &band = (*previewField->edge)[i];
                    return sampleBand([&](int px, int py) { return float(band[std::size_t(py) * size.width() + px]); });
                });
                return flat(edgeLevels.apply(weighted));
            }
            if (previewField && previewField->normal) {
                const float blend = comparison.isNull() ? 1 : smoothstep(reveal - 0.01f, reveal + 0.01f, u);
                const Vec before = blend < 1 ? sample(comparison, u, v, {}) : Vec{};
                if (blend == 0 || !normalLevels.hasFrequencyWeights)
                    return before * (1 - blend);
                const auto size = previewField->size;
                const auto combined = normalLevels.combine([&](std::size_t i) {
                    const auto &band = (*previewField->normal)[i];
                    return sampleWrapped(size, u, v, [&](int x, int y) {
                        const auto &pixel = band[std::size_t(y) * size.width() + x];
                        return Vec(float(pixel[0]), float(pixel[1]), float(pixel[2]));
                    });
                });
                return before * (1 - blend) + normalLevels.apply(combined, material.directX) * blend;
            }
            if (previewField && (previewField->kind == FieldKind::NormalHeight || previewField->height)) {
                const float blend = comparison.isNull() ? 1 : smoothstep(reveal - 0.01f, reveal + 0.01f, u);
                if (blend == 0)
                    return sample(comparison, u, v, {});
                const auto bandAt = [&](const std::vector<float> &values, QSize size) {
                    return sampleWrapped(size, u, v, [&](int px, int py) {
                        return values[std::size_t(py) * size.width() + px];
                    });
                };
                float gray;
                if (const auto &layers = previewField->height) {
                    if (layers->isolate) {
                        const float average = bandAt(layers->average, layers->averageSize);
                        gray = bandAt(layers->bands[0], previewField->size) - std::pow(unit(average), 0.45f) + 0.5f;
                    } else if (heightLevels.hasFrequencyWeights) {
                        const float average = bandAt(layers->average, layers->averageSize);
                        std::array<float, 7> bands;
                        for (std::size_t i = 0; i < bands.size(); ++i)
                            bands[i] = bandAt(layers->bands[i], previewField->size);
                        gray = heightLevels.apply(heightLevels.combine(bands, average));
                    } else {
                        gray = heightLevels.apply(0);
                    }
                } else {
                    gray = heightLevels.apply(bandAt(previewField->values, previewField->size));
                }
                const Vec height = flat(gray);
                const Vec source = sample(comparison, u, v, height);
                return source + (height - source) * blend;
            }
            if (previewField) {
                const auto occlusion = sampleWrapped(previewField->size, u, v, [&](int px, int py) {
                    const auto offset = (std::size_t(py) * previewField->size.width() + px) * 2;
                    return QVector2D(previewField->values[offset], previewField->values[offset + 1]);
                });
                return flat(occlusionLevels.apply(occlusion.x(), occlusion.y()));
            }
            Vec rgb = mapMips ? mapMips->filter({u, v}, {gradients.dx.x(), -gradients.dx.y()},
                    {gradients.dy.x(), -gradients.dy.y()}, [](const QImage &image, QVector2D at) {
                        return sample(image, at.x(), at.y(), flat(0.5f));
                    }) : sample(texture, u, v, flat(0.5f));
            if (!comparison.isNull()) {
                const float blend = smoothstep(reveal - 0.01f, reveal + 0.01f, u);
                rgb = rgb * blend + sample(comparison, u, v, rgb) * (1 - blend);
            }
            return rgb;
        }

        const Vec cameraRay = camera.ray(display, pixelCenter);
        const Vec eye = -cameraRay.normalized();
        const auto &basis = surface.basis;
        const QVector2D uv = uvTransform(surface.uv, settings);
        const QVector2D dx = gradients.dx.toVector2D() * uvScale;
        const QVector2D dy = gradients.dy.toVector2D() * uvScale;
        const float draftAmount = normalComparison ?
            smoothstep(normalComparison->reveal - 0.01f, normalComparison->reveal + 0.01f, surface.uv.x()) : 1;
        SurfaceMaterial surfaceValues = surface.frame ? frameMaterial : read(uv, dx, dy, draftAmount);
        const Vec n = (basis.tangent * surfaceValues.normal.x() + basis.bitangent * surfaceValues.normal.y() +
            basis.normal * surfaceValues.normal.z()).normalized();
        // Use the surface normal where the shipped shader has no finite emission direction.
        Vec emissionDirection = n;
        if (!surface.frame && pose.projection.top) {
            const float ny = surface.localNormalY;
            const auto uvTop = projectionUv(surface.position, settings);
            const QVector2D topDx = QVector2D(gradients.dx.z(), gradients.dx.w()) * uvScale * 0.14f;
            const QVector2D topDy = QVector2D(gradients.dy.z(), gradients.dy.w()) * uvScale * 0.14f;
            const float baseHeight = filteredHeight.filter(uv, dx, dy, heightSample);
            const float topBias = std::abs(ny * 3) - 1.5f;
            const float topHeight = filteredHeight.filter(uvTop, topDx, topDy, heightSample) + topBias;
            const float blend = smoothstep(-0.11f, 0.11f, baseHeight - topHeight);
            if (blend < 1) {
                const auto top = read(uvTop, topDx, topDy, draftAmount);
                const float side = ny <= 0 ? 1 : -1;
                const Vec projectedDirection = projected.tangent * (top.normal.x() * side) +
                    projected.bitangent * top.normal.y();
                if (!projectedDirection.isNull())
                    emissionDirection = projectedDirection;
                surfaceValues.albedo = surfaceValues.albedo * blend + top.albedo * (1 - blend);
                surfaceValues.metallic = std::lerp(top.metallic, surfaceValues.metallic, blend);
                surfaceValues.smoothness = std::lerp(top.smoothness, surfaceValues.smoothness, blend);
                surfaceValues.occlusion = std::lerp(top.occlusion, surfaceValues.occlusion, blend);
                surfaceValues.edge = std::lerp(top.edge, surfaceValues.edge, blend);
            }
        }

        const float edgePower = surface.frame ? 1 : settings.edge;
        const Vec color = surfaceValues.albedo * (1 + (surfaceValues.edge - 0.5f) * edgePower);
        const Vec albedo(unit(color.x()), unit(color.y()), unit(color.z()));
        const float metal = unit(surfaceValues.metallic * settings.metallic);
        const float smooth = unit(surfaceValues.smoothness * (surface.frame ? 1 : settings.smoothness));
        const float occlusion = std::pow(unit(surfaceValues.occlusion * (surfaceValues.edge + 0.5f)),
                                         std::max(settings.occlusion, 0.001f));
        const Vec reflected = environmentRotation.inverse(n * (2 * dot(n, eye)) - eye);
        const Vec reflection = environment.reflection(reflected, 1 - smooth) * occlusion;
        const Vec emission = emissionDirection.isNull() ? Vec() :
            environment.ambientEmission(environmentRotation.inverse(emissionDirection));
        const Vec diffuseLighting = surface.frame ? gammaVertexLighting(surface.vertexLight) * occlusion : Vec();
        const Vec lightRay = lightPosition - camera.position - cameraRay / surface.reciprocalDepth;
        return lightSurface(albedo, n, eye, diffuseLighting, reflection, metal, smooth,
            lightRay, surface.frame ? Vec() : illumination) + mult(albedo, emission) * (occlusion * 0.5f);
    };

    if (previewCancelled(cancel))
        return;
    prepareSoftwareGeometry(scene, filteredHeight.base, illumination, cancel);
    if (previewCancelled(cancel))
        return;
    // The small interaction viewport still shades multiple maps and environment taps per pixel.
    constexpr int shadingWorkPerPixel = 4;
    if (multisample) {
        const auto &spatial = *spatialRaster_;
        const auto unorm8 = [](float value) { return qRound(unit(value) * 255.0f); };
        const auto resolve = [](int sum) { return (sum + previewSpatialSamples / 2) / previewSpatialSamples; };
        auto *pixels = image.bits();
        const qsizetype stride = image.bytesPerLine();
        rows(display, [&](int y) {
            if (previewCancelled(cancel))
                return;
            const auto start = std::size_t(y) * display.width();
            auto *line = reinterpret_cast<QRgb *>(pixels + y * stride);
            for (int x = 0; x < display.width(); ++x) {
                const QVector2D pixelCenter(x + 0.5f, y + 0.5f);
                const auto &samples = spatial.pixel(start + x);

                // Coverage is per sample, while a triangle's pixel-center color is shared.
                std::array<bool, previewSpatialSamples> shaded{};
                int red = 0, green = 0, blue = 0;
                for (int s = 0; s < previewSpatialSamples; ++s) {
                    if (shaded[s])
                        continue;
                    const auto sample = spatial.attributes(samples[s], pixelCenter, spatialSampleOffsets[s]);
                    const Vec color = shade(sample.surface, sample.gradients, sample.projectionTangents, pixelCenter);
                    int coverage = 1;
                    if (sample.atPixelCenter) {
                        for (int next = s + 1; next < previewSpatialSamples; ++next) {
                            if (samples[next].triangle == samples[s].triangle) {
                                shaded[next] = true;
                                ++coverage;
                            }
                        }
                    }
                    red += unorm8(color.x()) * coverage;
                    green += unorm8(color.y()) * coverage;
                    blue += unorm8(color.z()) * coverage;
                }
                line[x] = qRgb(resolve(red), resolve(green), resolve(blue));
            }
        }, shadingWorkPerPixel);
        return;
    }

    hdr_.resize(std::size_t(display.width()) * display.height());
    const TextureGradients noGradients;
    const ProjectionTangents noProjection;
    rows(display, [&](int y) {
        if (previewCancelled(cancel))
            return;
        const auto start = std::size_t(y) * display.width();
        for (int x = 0; x < display.width(); ++x) {
            const auto i = start + x;
            const auto &surface = raster_.fragments[i];
            const auto &gradients = raster_.gradients.empty() || surface.frame ? noGradients : raster_.gradients[i];
            const auto &projection = raster_.projectionTangents.empty() ? noProjection : raster_.projectionTangents[i];
            hdr_[i] = preview_post::roundHdr(shade(surface, gradients, projection, {x + 0.5f, y + 0.5f}));
        }
    }, shadingWorkPerPixel);
}

} // namespace materialize
