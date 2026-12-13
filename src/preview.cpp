// SPDX-License-Identifier: GPL-3.0-only
#include "preview.h"
#include "file_browser.h"
#include "gui_style.h"

#include <QApplication>
#include <QtConcurrentRun>
#include <QFileInfo>
#include <QKeyEvent>
#include <QLoggingCategory>
#include <QMouseEvent>
#include <QPainter>
#include <QPromise>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QWindow>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>

namespace materialize {
namespace {

using Vec = QVector3D;
Q_LOGGING_CATEGORY(tileProfileLog, "materialize.tileprofile", QtWarningMsg)
constexpr float pi = std::numbers::pi_v<float>;
constexpr float radiansPerDegree = pi / 180;

double displayRefreshRate(const QWidget &widget)
{
    const auto *display = widget.screen();
    const double refresh = display ? display->refreshRate() : 60;
    return std::isfinite(refresh) && refresh >= 1 ? refresh : 60;
}

bool advanceOrbit(QVector2D &angle, QVector2D target, double elapsed)
{
    const auto remaining = target - angle;
    const double distance = remaining.length();
    if (distance == 0)
        return false;

    // ObjRotator.Update retains 95% per frame at the reference 60 Hz.
    // For the last fraction of a degree, let the residual follow a cubic
    // matching the incoming speed and reaching zero with zero velocity.
    constexpr double finishAngle = 0.002; // radians
    static const double decay = -60.0 * std::log(0.95);
    double fraction = std::exp(-decay * elapsed);
    if (distance * fraction < finishAngle) {
        // Account for a tick that crosses the start of the final curve.
        const double tailTime = elapsed - std::max(0.0, std::log(distance / finishAngle) / decay);
        const double phase = std::cbrt(std::min(distance / finishAngle, 1.0));
        const double left = std::max(0.0, phase - decay * tailTime / 3);
        fraction = finishAngle * left * left * left / distance;
    }
    const auto next = angle + remaining * float(1.0 - fraction);
    angle = next == angle || fraction == 0 ? target : next;
    return angle != target;
}

QVector4D sampleTextureColor(const QImage &image, QVector2D uv)
{
    const int width = image.width(), height = image.height();
    // Unity's CPU picker anchors UV (0,0) to the bottom-left texel.
    const float x = (uv.x() - std::floor(uv.x())) * width;
    const float y = (uv.y() - std::floor(uv.y())) * height;
    const int ix = int(x), iy = int(y);
    const float fx = x - ix, fy = y - iy;
    const auto pixel = [&](int px, int py) {
        const auto color = image.pixelColor(px % width, height - 1 - py % height);
        return QVector4D(color.redF(), color.greenF(), color.blueF(), color.alphaF());
    };
    const auto lower = pixel(ix, iy) * (1 - fx) + pixel(ix + 1, iy) * fx;
    const auto upper = pixel(ix, iy + 1) * (1 - fx) + pixel(ix + 1, iy + 1) * fx;
    return lower * (1 - fy) + upper * fy;
}

} // namespace

Preview::Preview(QWidget *parent) : QWidget(parent)
{
    coneDelay_.setSingleShot(true);
    connect(&coneDelay_, &QTimer::timeout, this, &Preview::startCone);
    connect(&coneWorker_, &QFutureWatcher<ConeMap>::finished, this, [this] {
        const bool stale = *coneCancel_;
        coneCancel_.reset();
        if (stale) {
            if (!coneDelay_.isActive())
                startCone();
            return;
        }
        cone_ = coneWorker_.result();
        redraw();
    });
    setFocusPolicy(Qt::StrongFocus);
    setToolTip("Right mouse button: rotate · Middle mouse button: move · Scroll: zoom");
    qApp->installEventFilter(this);
    motionTimer_.setTimerType(Qt::PreciseTimer);
    connect(&motionTimer_, &QTimer::timeout, this, [this] {
        // A stalled video driver must never freeze navigation.
        if (waitingForRefresh_) {
            waitingForRefresh_ = false;
            videoSync_.kill();
        }
        advanceMotion();
    });
    connect(&videoSync_, &QProcess::readyReadStandardOutput, this, [this] {
        videoSync_.readAllStandardOutput();
        // Consume delayed signals together, never replay stale frames.
        if (!waitingForRefresh_)
            return;
        motionTimer_.start();
        advanceMotion();
    });

    refineTimer_.setSingleShot(true);
    refineTimer_.setTimerType(Qt::PreciseTimer);
    connect(&refineTimer_, &QTimer::timeout, this, [this] {
        dirty_ = true;
        update();
    });

    renderer_ = new PreviewRenderer;
    renderer_->moveToThread(&renderThread_);
    connect(&renderThread_, &QThread::finished, renderer_, &QObject::deleteLater);
    renderThread_.setObjectName("Materialize viewport");
    QMetaObject::invokeMethod(renderer_, [this, renderer = renderer_] {
        const bool supported = renderer->initializeTilePreview();
        QMetaObject::invokeMethod(this, [this, supported] {
            tilePreviewSupported_ = supported;
            if (tileBackendReady_)
                tileBackendReady_();
        }, Qt::QueuedConnection);
    }, Qt::QueuedConnection);
    renderThread_.start();
}

Preview::~Preview()
{
    stopMotion();
    if (videoSync_.state() != QProcess::NotRunning) {
        videoSync_.closeWriteChannel();
        if (!videoSync_.waitForFinished(100))
            videoSync_.kill();
    }
    if (coneCancel_) *coneCancel_ = true;
    qApp->removeEventFilter(this);
    // Keep the widget alive until the last render can no longer post a result.
    cancelFrame();
    renderThread_.requestInterruption();
    renderThread_.quit();
    renderThread_.wait();
}

void Preview::setFileBrowser(FileBrowser *browser)
{
    fileBrowser_ = browser;
}

void Preview::scheduleCone()
{
    const auto &height = material_[Map::Height];
    const auto mode = view_ != View::Texture && !tilePreview_ && frame_.renderer != "Software (CPU)"
        && needsCone(settings_.relief)
        && settings_.strength > 0 && !height.isNull() ? settings_.relief : Relief::Off;
    const auto key = mode == Relief::Off ? 0 : height.cacheKey();
    if (mode == coneMode_ && key == coneHeight_) return;
    coneMode_ = mode;
    coneHeight_ = key;
    if (coneCancel_) *coneCancel_ = true;
    cone_ = {};
    coneDelay_.stop();
    if (needsCone(mode)) coneDelay_.start(180);
}

void Preview::startCone()
{
    if (coneCancel_ || !needsCone(coneMode_)) return;
    coneCancel_ = std::make_shared<std::atomic_bool>(false);
    coneWorker_.setFuture(QtConcurrent::run([height = material_[Map::Height], mode = coneMode_, cancel = coneCancel_] {
        return generateCone(height, mode, cancel.get());
    }));
}

QString Preview::reliefStatus() const
{
    if (settings_.relief == Relief::Off) return "Parallax off";
    if (material_[Map::Height].isNull()) return "Off — add a height map";
    if (tilePreview_) return "Off — apply live tiling first";
    if (frame_.renderer == "Software (CPU)") return "Off — requires OpenGL";
    if (settings_.strength <= 0)
        return needsCone(settings_.relief) ? "Cone required — strength is zero" : "Strength is zero";
    if (!needsCone(settings_.relief)) return "Relief adds to displacement";
    if (!cone_.error.isEmpty()) return "Off — " + cone_.error;
    if (cone_.image.isNull()) return "Generating cone — relief off";
    return cone_.cached ? "Cone ready (cached)" : QString("Cone ready (%1 ms)").arg(cone_.milliseconds);
}

void Preview::redraw()
{
    scheduleCone();
    if (sliderDown_) {
        adjustingSlider_ = true;
        if (rendering_ && !renderingInteractive_)
            cancelFrame();
    }
    ++sceneRevision_;
    redrawFrame();
}

void Preview::redrawFrame(bool submitNow)
{
    refineTimer_.stop();
    refineClock_.invalidate();
    ++renderRevision_;
    dirty_ = true;
    // When a render is in flight, present() will schedule the pending redraw.
    // Repainting now would only rescale and blit the previous frame again.
    if (submitNow)
        startFrame();
    else if (!rendering_)
        update();
}

void Preview::invalidateView()
{
    ++viewRevision_;
    cancelFrame();
}

void Preview::cancelFrame()
{
    frameCancel_.store(true, std::memory_order_relaxed);
}

void Preview::setMaterial(const Material &material, float fallbackSmoothness,
    const std::optional<TilePreview> &tilePreview, const std::optional<NormalComparison> &normalComparison)
{
    std::array<qint64, index(Map::Count)> keys;
    bool sameFiltering = true;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = material.maps[i].cacheKey();
        const auto map = static_cast<Map>(i);
        sameFiltering &= material_.hasPreviewMipmaps(map) == material.hasPreviewMipmaps(map);
    }
    const bool comparisonChanged = normalComparison_ != normalComparison;
    if (comparisonChanged)
        normalComparison_ = normalComparison;
    if (mapKeys_ == keys && sameFiltering && material_.directX == material.directX &&
        fallbackSmoothness_ == fallbackSmoothness && tilePreview_ == tilePreview) {
        if (comparisonChanged)
            redraw();
        return;
    }

    if (tilePreview && tileProfileLog().isInfoEnabled()) {
        const bool wasDragging = tilePreview_ && tilePreview_->interactive;
        if (tilePreview->interactive && !wasDragging)
            tileDragClock_.start();
        const auto &parameters = tilePreview->settings;
        tileInputTiming_ = TileFrameTiming{{}, tilePreview->interactive ? tileDragClock_ : QElapsedTimer{},
            materialRevision_ + 1, parameters.value("OverlapX").toDouble(), parameters.value("OverlapY").toDouble(),
            parameters.value("Falloff").toDouble(), tilePreview->interactive, wasDragging && !tilePreview->interactive};
        tileInputTiming_->edit.start();
    } else {
        tileInputTiming_.reset();
    }

    const bool replacingExactTiles = tilePreview_ && !tilePreview_->interactive;
    const bool enteringTilesBeforeFirstFrame = !tilePreview_ && tilePreview && frame_.image.isNull();
    if (rendering_ && (replacingExactTiles || enteringTilesBeforeFirstFrame) && tilePreview_ != tilePreview)
        cancelFrame();
    mapKeys_ = keys;
    material_ = material;
    tilePreview_ = tilePreview;
    fallbackSmoothness_ = fallbackSmoothness;
    ++materialRevision_;
    redraw();
}

QFuture<TileBakeResult> Preview::readTilePreview(const TilePreview &preview, std::shared_ptr<const HeightField> detail)
{
    if (preview.interactive || tilePreview_ != preview || hasUnsubmittedMaterial())
        return {};

    QPromise<TileBakeResult> readback;
    readback.start();
    auto result = readback.future();
    QMetaObject::invokeMethod(renderer_, [renderer = renderer_, revision = materialRevision_,
        settings = preview.settings, detail = std::move(detail),
        readback = std::move(readback)]() mutable {
        readback.addResult(renderer->readTilePreview(revision, settings, detail.get()));
        readback.finish();
    }, Qt::QueuedConnection);
    return result;
}

void Preview::setReferenceSize(QSize size)
{
    if (size == referenceSize_)
        return;
    referenceSize_ = size;
    invalidateView();
    redraw();
}

void Preview::showTexture(const QImage &texture, const QImage &comparison, float reveal, bool mipmapped)
{
    if (!previewField_ && !alignment_ && texture_.cacheKey() == texture.cacheKey() &&
        comparison_.cacheKey() == comparison.cacheKey() && reveal_ == reveal && textureMipmaps_ == mipmapped)
        return;
    previewField_.reset();
    alignment_.reset();
    texture_ = texture;
    comparison_ = comparison;
    reveal_ = reveal;
    textureMipmaps_ = mipmapped;
    if (view_ == View::Texture)
        redraw();
}

void Preview::showField(const std::shared_ptr<const PreviewField> &field, const QJsonObject &parameters,
                        float reveal, const QImage &comparison)
{
    const EdgeLevels edge(parameters);
    const OcclusionLevels occlusion(parameters);
    const DiffuseLevels diffuse(parameters);
    const PropertyLevels property(field->kind, parameters);
    const HeightLevels height(parameters);
    const NormalLevels normal(field->normal ? parameters : QJsonObject{});
    if (previewField_ == field && edgeLevels_ == edge && occlusionLevels_ == occlusion &&
        diffuseLevels_ == diffuse && propertyLevels_ == property && heightLevels_ == height &&
        normalLevels_ == normal && comparison_.cacheKey() == comparison.cacheKey() && reveal_ == reveal)
        return;
    texture_ = {};
    comparison_ = comparison;
    textureMipmaps_ = false;
    previewField_ = field;
    alignment_.reset();
    edgeLevels_ = edge;
    occlusionLevels_ = occlusion;
    diffuseLevels_ = diffuse;
    propertyLevels_ = property;
    heightLevels_ = height;
    normalLevels_ = normal;
    reveal_ = reveal;
    if (view_ == View::Texture)
        redraw();
}

void Preview::showAlignment(const QImage &texture, const QImage &lens, const AlignmentTransform &transform,
                            float reveal, QSize targetSize, bool mipmapped)
{
    const AlignmentGuides guides{transform, alignment_ ? alignment_->highlighted : -1, targetSize, mipmapped};
    if (alignment_ == guides && texture_.cacheKey() == texture.cacheKey() &&
        comparison_.cacheKey() == lens.cacheKey() && reveal_ == reveal)
        return;
    previewField_.reset();
    texture_ = texture;
    comparison_ = lens;
    textureMipmaps_ = false;
    alignment_ = guides;
    reveal_ = reveal;
    if (view_ == View::Texture)
        redraw();
}

void Preview::setAlignmentEditor(std::function<void(int, QVector2D)> moved)
{
    alignmentMoved_ = std::move(moved);
    grabbedCorner_ = -1;
    setMouseTracking(bool(alignmentMoved_));
}

void Preview::setView(View view)
{
    // Selecting another map can leave the same projection and aspect ratio in use.
    view_ = view;
    invalidateView();
    redraw();
}

void Preview::setSurfaceProjection(preview_geometry::SurfaceProjection projection)
{
    if (surfaceProjection_ == projection)
        return;
    surfaceProjection_ = projection;
    redraw();
}

void Preview::setSettings(const PreviewSettings &settings)
{
    if (settings_ == settings)
        return;
    settings_ = settings;
    redraw();
}

void Preview::setSliderDown(bool down, bool refineOnRelease)
{
    sliderDown_ = down;
    if (refineOnRelease)
        finishSliderPreview();
}

void Preview::finishSliderPreview()
{
    if (sliderDown_ || !std::exchange(adjustingSlider_, false))
        return;
    if (rendering_ && renderingInteractive_ && !moving())
        cancelFrame();
    redrawFrame();
}

void Preview::setPostProcess(const PostProcessSettings &settings)
{
    if (postSettings_ == settings)
        return;
    postSettings_ = settings;
    redrawFrame();
}

void Preview::nextEnvironment()
{
    environmentIndex_ = (environmentIndex_ + 1) % 7;
    redraw();
}

void Preview::setMaterialSubmittedCallback(std::function<void()> callback)
{
    materialSubmitted_ = std::move(callback);
}

void Preview::setTileBackendReadyCallback(std::function<void()> callback)
{
    tileBackendReady_ = std::move(callback);
}

void Preview::afterFramePresented(std::function<void()> callback)
{
    if (!frame_.image.isNull() && displayedViewRevision_ == viewRevision_)
        callback();
    else
        framePresented_ = std::move(callback);
}

void Preview::restoreNavigation(const PreviewMotion &motion, int environment)
{
    stopMotion();
    motion_ = targetMotion_ = motion;
    environmentIndex_ = environment;
    redraw();
}

void Preview::resetView()
{
    stopMotion();
    motion_ = {};
    targetMotion_ = {};
    if (dragButtons_)
        moveTowardInput();
    cancelFrame();
    redraw();
}

void Preview::resetModelRotation()
{
    motion_.model = {};
    targetMotion_.model = {};
    redraw();
}

void Preview::stopMotion()
{
    motionTimer_.stop();
    if (std::exchange(waitingForRefresh_, false) && videoSync_.state() == QProcess::Running)
        videoSync_.write("0", 1);
}

void Preview::moveTowardInput()
{
    if (!motionTimer_.isActive()) {
        motionClock_.start();
        lastMotionTime_ = 0;
        const int period = std::max(1, qRound(1000 / displayRefreshRate(*this)));
        waitingForRefresh_ = frame_.hardwareAccelerated && videoSync_.state() == QProcess::Running &&
            videoSync_.write("1", 1) == 1;
        motionTimer_.start(waitingForRefresh_ ? std::max(100, 4 * period) : period);
    }
}

void Preview::advanceMotion()
{
    // Present the completed orbit image on the display tick while the
    // render thread starts the next pose. GPU completion times can vary.
    if (std::exchange(orbitFrameReady_, false))
        update();
    const double refresh = displayRefreshRate(*this);
    const double now = motionClock_.nsecsElapsed() * 1e-9;
    const double elapsed = std::min(now - lastMotionTime_, 0.1);
    lastMotionTime_ = now;
    const float frames = elapsed * refresh;
    const bool ease = dragButtons_ || frame_.hardwareAccelerated;
    const float step = 1 - std::pow(ease ? 0.95f : 0.75f, frames);
    const auto approach = [](auto &value, const auto &target, float amount) {
        const auto difference = target - value;
        const auto next = value + difference * amount;
        constexpr float settleDistance = 0.0001f;
        if (difference.lengthSquared() <= settleDistance * settleDistance || next == value) {
            value = target;
            return false;
        }
        value = next;
        return true;
    };
    const auto previous = motion_;
    const bool camera = approach(motion_.cameraOffset, targetMotion_.cameraOffset, step);
    // Quantize orbit time to display frames. Millisecond timer jitter must
    // not accelerate and decelerate the plane on successive refreshes.
    const double orbitTime = frame_.hardwareAccelerated ? 1.0 / refresh : elapsed;
    const bool model = advanceOrbit(motion_.model, targetMotion_.model, orbitTime);
    const bool light = approach(motion_.light, targetMotion_.light, step);
    if (!dragButtons_ && !camera && !model && !light) {
        stopMotion();
    } else if (!waitingForRefresh_) {
        // Anchor ticks to the display period. Repeated 17 ms waits drift at 60 Hz.
        const double nextTick = std::floor(now * refresh + 0.5) + 1;
        const int interval = std::max(1, qRound((nextTick / refresh - now) * 1000));
        if (interval != motionTimer_.interval())
            motionTimer_.setInterval(interval);
    }
    if (motion_ != previous) {
        // The old settled pose cannot show this motion. Let moving frames finish
        // so a stream of input cannot keep the preview from presenting.
        const bool finalPose = !moving() && !adjustingSlider_;
        if (rendering_ && (!renderingInteractive_ || finalPose))
            cancelFrame();
        // Submit directly so we only repaint when a new frame is available.
        redrawFrame(true);
    }
}

bool Preview::moving() const
{
    // Render at full quality once the camera reaches its final pose.
    return dragButtons_ || grabbedCorner_ >= 0 || motion_ != targetMotion_;
}

QSize Preview::pixelViewport() const
{
    return size() * devicePixelRatioF();
}

void Preview::startFrame()
{
    if (rendering_ || !dirty_ || size().isEmpty())
        return;

    const bool showPickSource = showsPickSource();
    const bool newView = frame_.image.isNull() || displayedViewRevision_ != viewRevision_;
    qint64 exposureSteps = 1;
    if (refineClock_.isValid()) {
        const auto tick = qint64(refineClock_.nsecsElapsed() * 1e-9 * refineRefresh_);
        exposureSteps = std::max<qint64>(1, tick - refineTick_);
        refineTick_ += exposureSteps;
    }
    PreviewRequest request{pixelViewport(), showPickSource ? View::Texture : view_, motion_, settings_, postSettings_,
        material_, showPickSource ? picking_ : texture_, showPickSource ? QImage() : comparison_,
        showPickSource ? nullptr : previewField_, edgeLevels_, occlusionLevels_, diffuseLevels_, propertyLevels_,
        showPickSource ? std::nullopt : alignment_,
        reveal_, environmentIndex_,
        moving() || adjustingSlider_, renderRevision_, sceneRevision_, materialRevision_, viewRevision_,
        referenceSize_, fallbackSmoothness_, textureMipmaps_ && !showPickSource, surfaceProjection_, heightLevels_, normalLevels_,
        newView, exposureSteps, false, tilePreview_, showPickSource ? std::nullopt : normalComparison_, cone_.image};
    if (tilePreview_) request.settings.relief = Relief::Off;
    const bool newMaterial = request.materialRevision != submittedMaterialRevision_;
    submittedMaterialRevision_ = request.materialRevision;
    dirty_ = false;
    rendering_ = true;
    renderingInteractive_ = request.moving;
    frameCancel_.store(false, std::memory_order_relaxed);
    const auto tileTiming = request.tilePreview && request.view != View::Texture &&
        request.materialRevision != profiledTileRevision_ ? tileInputTiming_ : std::nullopt;

    // A snapshot is sent only when the renderer is idle. Input replaces pending work in the widget.
    QMetaObject::invokeMethod(renderer_, [this, renderer = renderer_, request, tileTiming] {
        if (QThread::currentThread()->isInterruptionRequested())
            return;
        auto frame = renderer->render(request, &frameCancel_);
        if (QThread::currentThread()->isInterruptionRequested())
            return;
        QMetaObject::invokeMethod(this, [this, viewport = request.viewport, revision = request.revision,
            viewRevision = request.viewRevision, frame = std::move(frame), tileTiming]() mutable {
            present(std::move(frame), viewport, revision, viewRevision, tileTiming);
        }, Qt::QueuedConnection);
    }, Qt::QueuedConnection);
    if (newMaterial && materialSubmitted_)
        materialSubmitted_();
}

void Preview::present(PreviewFrame frame, QSize viewport, quint64 revision, quint64 viewRevision,
    std::optional<TileFrameTiming> tileTiming)
{
    rendering_ = false;
    if (!previewCancelled(&frameCancel_) && viewRevision == viewRevision_ && viewport == pixelViewport() &&
        !frame.image.isNull()) {
        const bool pickGeometryChanged = frame_.pick != frame.pick || frame_.image.size() != frame.image.size();
        displayedViewRevision_ = viewRevision;
        tilePreviewSupported_ = frame.canPreviewTiles;
        frame_ = std::move(frame);
        if (!syncStarted_ && frame_.hardwareAccelerated && QGuiApplication::platformName() == "xcb") {
            syncStarted_ = true;
            const auto helper = QCoreApplication::applicationDirPath() + "/materialize-video-sync";
            if (QFileInfo(helper).isExecutable())
                videoSync_.start(helper, QStringList{});
        }
        scheduleCone();
        tilePaintTiming_ = tileTiming;
        if (frame_.provisional) {
            dirty_ = true;
        } else if (frame_.refine && revision == renderRevision_ && !dirty_) {
            // Start the display clock when the first frame of this refinement becomes visible.
            if (!refineClock_.isValid()) {
                refineRefresh_ = displayRefreshRate(*this);
                refineTick_ = 0;
                refineClock_.start();
            }
            const double remaining = (refineTick_ + 1) * (1000 / refineRefresh_) - refineClock_.nsecsElapsed() / 1e6;
            if (remaining > 0)
                refineTimer_.start(int(std::ceil(remaining)));
            else
                dirty_ = true;
        } else {
            refineClock_.invalidate();
        }
        orbitFrameReady_ = frame_.hardwareAccelerated && renderingInteractive_ &&
            motionTimer_.isActive() && orbiting() && !dirty_ && !pendingPick_ && !framePresented_;
        if (!orbitFrameReady_)
            update();
        if (const auto presented = std::exchange(framePresented_, {}))
            presented();
        if (pendingPick_ && frame_.pick) {
            const QPointF point = *pendingPick_;
            pendingPick_.reset();
            sampleColor(point);
        } else if (pickGeometryChanged && editorPointer_) {
            // Camera easing can move the surface under a stationary mouse.
            if (colorPickPressed_)
                queueColorPick(*editorPointer_);
            else if (alignmentMoved_ && alignment_)
                updateAlignmentPointer(*editorPointer_, QApplication::keyboardModifiers());
        }
    } else if (dirty_) {
        update();
    }
}

bool Preview::colorPickActive() const
{
    return !colorPickSuspended_ && !picking_.isNull();
}

bool Preview::showsPickSource() const
{
    return colorPickActive() && (view_ != View::Texture || (texture_.isNull() && !previewField_));
}

void Preview::pickColor(const QImage &texture, std::function<void(QVector4D, QVector2D)> picked)
{
    if (texture.isNull() || !picked)
        return;
    picking_ = texture;
    pendingPick_.reset();
    picked_ = std::move(picked);
    colorPickPressed_ = false;
    if (colorPickActive())
        setFocus();
    // An active editor already has the plane geometry needed to sample the source pixels.
    if (showsPickSource()) {
        invalidateView();
        redraw();
    }
}

void Preview::setColorPickSuspended(bool suspended)
{
    if (colorPickSuspended_ == suspended)
        return;

    const bool showedSource = showsPickSource();
    colorPickSuspended_ = suspended;
    if (picking_.isNull())
        return;

    pendingPick_.reset();
    colorPickPressed_ = false;

    if (showedSource != showsPickSource()) {
        invalidateView();
        redraw();
    }
}

void Preview::cancelPick()
{
    if (picking_.isNull())
        return;
    const bool restoreView = showsPickSource();
    picking_ = {};
    pendingPick_.reset();
    picked_ = {};
    colorPickPressed_ = false;
    if (restoreView) {
        invalidateView();
        redraw();
    }
}

void Preview::sampleColor(QPointF position)
{
    const auto hit = displayedTextureUv(position);
    if (!hit) {
        if (!colorPickPressed_)
            cancelPick();
        return;
    }
    const QVector2D uv(hit->x(), 1 - hit->y());
    const auto color = sampleTextureColor(picking_, uv);
    const auto callback = picked_;
    if (!colorPickPressed_)
        cancelPick();
    callback(color, uv);
}

void Preview::queueColorPick(QPointF position)
{
    if (size().isEmpty())
        return;
    const QPointF relative(position.x() / width(), position.y() / height());
    if (displayedViewRevision_ == viewRevision_ && frame_.pick)
        sampleColor(relative);
    else
        pendingPick_ = relative;
}

std::optional<QVector2D> Preview::displayedTextureUv(QPointF relative) const
{
    if (!frame_.pick || relative.x() < 0 || relative.x() >= 1 || relative.y() < 0 || relative.y() >= 1)
        return {};
    // The render thread can be a frame behind camera input or a window resize.
    const auto &pick = *frame_.pick;
    const QSize viewport = frame_.image.size();
    const QVector2D pixel(relative.x() * viewport.width(), relative.y() * viewport.height());
    return preview_geometry::textureUvAt(viewport, pick.camera, pick.pose, pixel, pick.lightPosition);
}

std::optional<QVector2D> Preview::alignmentUv(QPointF position) const
{
    if (view_ != View::Texture || colorPickActive() || displayedViewRevision_ != viewRevision_ || size().isEmpty())
        return {};
    return displayedTextureUv({position.x() / width(), position.y() / height()});
}

void Preview::highlightAlignmentCorner(QVector2D uv)
{
    const auto &corners = alignment_->transform.corners;
    int index = 0;
    float best = (uv - corners.front()).lengthSquared();
    for (int i = 1; i < int(corners.size()); ++i) {
        const float distance = (uv - corners[i]).lengthSquared();
        if (distance < best) {
            best = distance;
            index = i;
        }
    }
    if (best > 0.1f * 0.1f)
        index = -1;
    if (index != alignment_->highlighted) {
        alignment_->highlighted = index;
        redraw();
    }
}

void Preview::updateAlignmentPointer(QPointF position, Qt::KeyboardModifiers modifiers)
{
    const auto uv = alignmentUv(position);
    // Keep the last marker and drag position until the ray hits the texture again.
    if (!uv)
        return;
    if (grabbedCorner_ < 0) {
        highlightAlignmentCorner(*uv);
    } else {
        const float scale = modifiers.testFlag(Qt::ShiftModifier) ? fineAdjustmentScale : 1.0f;
        const QVector2D movement = (*uv - previousAlignmentUv_) * scale;
        previousAlignmentUv_ = *uv;
        if (!movement.isNull())
            alignmentMoved_(grabbedCorner_, movement);
    }
}

void Preview::interruptEditorDrag()
{
    editorPointer_.reset();
    if (std::exchange(colorPickPressed_, false))
        pendingPick_.reset();
    if (std::exchange(grabbedCorner_, -1) >= 0)
        redrawFrame();
}

void Preview::paintEvent(QPaintEvent *)
{
    orbitFrameReady_ = false;
    startFrame();
    QPainter painter(this);
    painter.setRenderHint(QPainter::SmoothPixmapTransform);
    painter.drawImage(rect(), frame_.image);
    if (const auto timing = std::exchange(tilePaintTiming_, std::nullopt);
        timing && timing->materialRevision != profiledTileRevision_ && (timing->interactive || !frame_.provisional)) {
        profiledTileRevision_ = timing->materialRevision;
        qCInfo(tileProfileLog).nospace().noquote()
            << "mode=" << (timing->interactive ? "drag" : timing->release ? "release" : "exact")
            << " revision=" << timing->materialRevision << " input_to_paint_ms=" << timing->edit.elapsed()
            << " drag_to_paint_ms=" << (timing->dragStart.isValid() ? timing->dragStart.elapsed() : -1)
            << " overlap_x=" << timing->overlapX << " overlap_y=" << timing->overlapY << " falloff=" << timing->falloff
            << " frame=" << frame_.image.width() << 'x' << frame_.image.height();
    }
}

void Preview::resizeEvent(QResizeEvent *event)
{
    QWidget::resizeEvent(event);
    cancelFrame();
    redrawFrame();
}

bool Preview::eventFilter(QObject *object, QEvent *event)
{
    const auto type = event->type();
    bool scaleChanged = type == QEvent::ScreenChangeInternal;
#if QT_VERSION >= QT_VERSION_CHECK(6, 6, 0)
    scaleChanged |= type == QEvent::DevicePixelRatioChange;
#endif
    if (scaleChanged && (object == this || object == window() || object == window()->windowHandle())) {
        cancelFrame();
        redrawFrame();
    }
    if (type == QEvent::UngrabMouse) {
        const bool windowGrab = object == window()->windowHandle();
        if (dragSource_ && (object == dragSource_ || windowGrab))
            clearReleasedDragButtons(Qt::NoButton);
        if (object == this || windowGrab)
            interruptEditorDrag();
    }
    if (type == QEvent::WindowDeactivate && object == window()) {
        lightHeld_ = false;
        backgroundKeyHeld_ = false;
        deferredMenu_.reset();
        rightDragged_ = false;
        clearReleasedDragButtons(Qt::NoButton);
        interruptEditorDrag();
    }
    if (colorPickPressed_ || grabbedCorner_ >= 0) {
        // A release sent to another widget can leave the editor without its normal release event.
        const bool releaseElsewhere = type == QEvent::MouseButtonRelease && object != this &&
            qobject_cast<QWidget *>(object);
        if ((type == QEvent::MouseMove || releaseElsewhere) &&
            !static_cast<QMouseEvent *>(event)->buttons().testFlag(Qt::LeftButton))
            interruptEditorDrag();
    }
    if (!event->isInputEvent())
        return QWidget::eventFilter(object, event);
    auto *widget = qobject_cast<QWidget *>(object);
    if (widget && widget->window() == window()) {
        if (type == QEvent::KeyPress || type == QEvent::KeyRelease) {
            const auto *key = static_cast<QKeyEvent *>(event);
            if (!key->isAutoRepeat() && key->key() == Qt::Key_L)
                lightHeld_ = type == QEvent::KeyPress;
            if (!key->isAutoRepeat() && key->key() == Qt::Key_B)
                backgroundKeyHeld_ = type == QEvent::KeyPress;
        }
        if (navigationEvent(widget, event)) {
            event->accept();
            return true;
        }
    }
    return QWidget::eventFilter(object, event);
}

bool Preview::navigationEvent(QWidget *target, QEvent *event)
{
    switch (event->type()) {
    case QEvent::Wheel: {
        if (fileBrowser_ && fileBrowser_->isOpen())
            return false;
        const auto *wheel = static_cast<QWheelEvent *>(event);
        const int angle = wheel->angleDelta().y(), pixels = wheel->pixelDelta().y();
        if (!angle && !pixels)
            return false;
        // A short window can clip the editor. Give its scrollbar the wheel before zooming.
        for (auto *widget = target; widget; widget = widget->parentWidget()) {
            auto *area = qobject_cast<QScrollArea *>(widget);
            if (!area)
                continue;
            auto *bar = area->verticalScrollBar();
            if (!bar->isVisible() || !bar->isEnabled() || bar->minimum() == bar->maximum())
                break;
            if (pixels) {
                bar->setValue(bar->value() - pixels);
                return true;
            }
            if (target == bar)
                return false;
            QWheelEvent scroll(bar->mapFromGlobal(wheel->globalPosition()), wheel->globalPosition(),
                QPoint(), QPoint(0, angle), wheel->buttons(), wheel->modifiers(), wheel->phase(),
                wheel->inverted(), wheel->source(), wheel->pointingDevice());
            QApplication::sendEvent(bar, &scroll);
            return true;
        }
        // Qt can provide both deltas. Use the angle when available, and map pixel-only input to an equivalent detent.
        const float detents = angle ? angle / 120.0f :
            float(pixels) / (std::max(1, QApplication::wheelScrollLines()) * fontMetrics().lineSpacing());
        targetMotion_.cameraOffset.setZ(targetMotion_.cameraOffset.z() + detents * 0.3f);
        moveTowardInput();
        return true;
    }
    case QEvent::MouseButtonPress:
    case QEvent::MouseButtonDblClick: {
        const auto *mouse = static_cast<QMouseEvent *>(event);
        const auto button = mouse->button();
        if (button != Qt::RightButton && button != Qt::MiddleButton)
            return false;
        // A fresh press should anchor even if Qt missed the previous release.
        clearReleasedDragButtons(mouse->buttons() & ~Qt::MouseButtons(button));
        updateDragPosition(mouse->globalPosition());
        if (!dragButtons_)
            dragSource_ = target;
        if (button == Qt::RightButton) {
            rightDragged_ = false;
            deferredMenu_.reset();
        }
        if (target == this)
            setFocus();
        dragButtons_ |= button;
        if (button == Qt::RightButton && !orbiting())
            update(); // Populate the control panel caches before the first moving frame.
        moveTowardInput();
        return true;
    }
    case QEvent::MouseMove: {
        const auto *mouse = static_cast<QMouseEvent *>(event);
        clearReleasedDragButtons(mouse->buttons());
        if (!dragButtons_)
            return false;
        updateDragPosition(mouse->globalPosition());
        const bool editing = colorPickPressed_ || grabbedCorner_ >= 0;
        return !(target == this && (alignmentMoved_ || (editing && mouse->buttons().testFlag(Qt::LeftButton))));
    }
    case QEvent::MouseButtonRelease: {
        const auto *mouse = static_cast<QMouseEvent *>(event);
        const auto button = mouse->button();
        clearReleasedDragButtons(mouse->buttons() | button);
        if (!dragButtons_.testFlag(button))
            return false;
        updateDragPosition(mouse->globalPosition());
        dragButtons_.setFlag(button, false);
        if (!dragButtons_)
            dragSource_.clear();
        if (rendering_ && renderingInteractive_ && !moving() && !adjustingSlider_)
            cancelFrame();
        // During the glide the next tick already schedules a new pose.
        // Rendering the release itself would repeat the preceding angle.
        if (!orbiting())
            redrawFrame();
        if (button == Qt::RightButton) {
            const auto menu = std::exchange(deferredMenu_, {});
            if (menu && menu->target && !rightDragged_) {
                QContextMenuEvent context(QContextMenuEvent::Mouse, menu->target->mapFromGlobal(menu->position),
                    menu->position, menu->modifiers);
                QApplication::sendEvent(menu->target, &context);
            }
            if (rightDragged_) {
                QTimer::singleShot(0, this, [this] {
                    if (!dragButtons_.testFlag(Qt::RightButton))
                        rightDragged_ = false;
                });
            }
        }
        return true;
    }
    case QEvent::ContextMenu: {
        const auto *context = static_cast<QContextMenuEvent *>(event);
        if (context->reason() != QContextMenuEvent::Mouse)
            return false;
        if (dragButtons_.testFlag(Qt::RightButton)) {
            // Qt can request a menu on press. Wait to see whether the user drags.
            deferredMenu_ = DeferredMenu{target, context->globalPos(), context->modifiers()};
            return true;
        }
        return rightDragged_;
    }
    default:
        return false;
    }
}

void Preview::clearReleasedDragButtons(Qt::MouseButtons held)
{
    const auto released = dragButtons_ & ~held;
    if (!released)
        return;
    dragButtons_ &= held;
    if (!dragButtons_) {
        dragSource_.clear();
        // Qt can release the mouse grab without delivering a button release.
        if (!moving())
            redrawFrame();
    }
    if (released.testFlag(Qt::RightButton)) {
        deferredMenu_.reset();
        rightDragged_ = false;
    }
}

void Preview::keyPressEvent(QKeyEvent *event)
{
    if (event->key() == Qt::Key_Escape && colorPickActive())
        cancelPick();
    else
        QWidget::keyPressEvent(event);
}

void Preview::mousePressEvent(QMouseEvent *event)
{
    const QPointF position = event->position();
    if (colorPickActive()) {
        if (event->button() == Qt::LeftButton) {
            colorPickPressed_ = true;
            editorPointer_ = position;
            queueColorPick(position);
        }
        return;
    }

    if (alignmentMoved_ && alignment_ && event->button() == Qt::LeftButton) {
        editorPointer_.reset();
        const auto uv = alignmentUv(position);
        if (!uv)
            return;
        highlightAlignmentCorner(*uv);
        if (alignment_->highlighted >= 0) {
            editorPointer_ = position;
            grabbedCorner_ = alignment_->highlighted;
            previousAlignmentUv_ = *uv;
            setFocus();
        }
    }
}

void Preview::mouseMoveEvent(QMouseEvent *event)
{
    if (colorPickPressed_ && event->buttons().testFlag(Qt::LeftButton)) {
        editorPointer_ = event->position();
        queueColorPick(*editorPointer_);
        return;
    }
    if (alignmentMoved_ && alignment_) {
        if (grabbedCorner_ < 0 && event->buttons().testFlag(Qt::LeftButton))
            return;
        editorPointer_ = event->position();
        updateAlignmentPointer(*editorPointer_, event->modifiers());
    }
}

void Preview::updateDragPosition(QPointF position)
{
    const QPointF offset = position - dragPoint_;
    dragPoint_ = position;
    if (!dragButtons_ || offset.isNull())
        return;

    const auto delta = offset * devicePixelRatioF();
    constexpr float radiansPerPixel = 0.3f * radiansPerDegree;
    constexpr float maximumPitch = 80 * radiansPerDegree;
    const auto rotate = [&](QVector2D &target, float initialPitch) {
        target.setX(target.x() - float(delta.x()) * radiansPerPixel);
        target.setY(std::clamp(target.y() - float(delta.y()) * radiansPerPixel,
            -maximumPitch - initialPitch, maximumPitch - initialPitch));
    };
    if (dragButtons_.testFlag(Qt::RightButton)) {
        rightDragged_ = true;
        rotate(targetMotion_.model, 0);
        // Keep float precision after repeated turns. Shift both endpoints
        // together so a fast spin still travels through every requested turn.
        const float yaw = motion_.model.x();
        if (std::abs(yaw) > 2 * pi) {
            const float turns = yaw - std::remainder(yaw, 2 * pi);
            motion_.model.setX(yaw - turns);
            targetMotion_.model.setX(targetMotion_.model.x() - turns);
        }
    }
    if (dragButtons_.testFlag(Qt::MiddleButton)) {
        if (lightHeld_)
            rotate(targetMotion_.light, preview_geometry::initialLightEulerDegrees().x() * radiansPerDegree);
        // The background rotator is disabled in the shipped 1.78 scene.
        else if (!backgroundKeyHeld_)
            targetMotion_.cameraOffset += Vec(-delta.x() * 0.025f, delta.y() * 0.025f, 0);
    }
}

void Preview::mouseReleaseEvent(QMouseEvent *event)
{
    if (colorPickPressed_ && event->button() == Qt::LeftButton) {
        colorPickPressed_ = false;
        // A press can still be waiting for the first frame of the texture view.
        if (!pendingPick_)
            cancelPick();
        return;
    }
    if (alignmentMoved_ && alignment_ && event->button() == Qt::LeftButton) {
        const bool wasDragging = grabbedCorner_ >= 0;
        grabbedCorner_ = -1;
        editorPointer_ = event->position();
        updateAlignmentPointer(*editorPointer_, event->modifiers());
        if (wasDragging)
            redrawFrame();
    }
}

void Preview::leaveEvent(QEvent *event)
{
    if (!colorPickPressed_ && grabbedCorner_ < 0)
        editorPointer_.reset();
    QWidget::leaveEvent(event);
}

} // namespace materialize
