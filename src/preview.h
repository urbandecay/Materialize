// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "preview_renderer.h"
#include "cone.h"
#include <QFutureWatcher>

#include <QElapsedTimer>
#include <QFuture>
#include <QPointF>
#include <QPointer>
#include <QProcess>
#include <QThread>
#include <QTimer>
#include <QWidget>

#include <atomic>
#include <functional>
#include <optional>

namespace materialize {

class FileBrowser;

class Preview : public QWidget {
public:
    explicit Preview(QWidget *parent = nullptr);
    ~Preview() override;
    void setFileBrowser(FileBrowser *browser);
    void setMaterial(const Material &material, float fallbackSmoothness = preview_geometry::flatHeight,
        const std::optional<TilePreview> &tilePreview = {}, const std::optional<NormalComparison> &normalComparison = {});
    void setReferenceSize(QSize size);
    void showTexture(const QImage &texture, const QImage &comparison = {}, float reveal = 1, bool mipmapped = false);
    void showField(const std::shared_ptr<const PreviewField> &field, const QJsonObject &parameters,
                   float reveal = 1, const QImage &comparison = {});
    void showAlignment(const QImage &texture, const QImage &lens, const AlignmentTransform &transform,
                       float reveal, QSize targetSize = {}, bool mipmapped = false);
    void setAlignmentEditor(std::function<void(int, QVector2D)> moved);
    void setView(View view);
    void setSurfaceProjection(preview_geometry::SurfaceProjection projection);
    void setSettings(const PreviewSettings &settings);
    void setSliderDown(bool down, bool refineOnRelease = true);
    void finishSliderPreview();
    void setPostProcess(const PostProcessSettings &settings);
    void nextEnvironment();
    void setMaterialSubmittedCallback(std::function<void()> callback);
    void setTileBackendReadyCallback(std::function<void()> callback);
    void afterFramePresented(std::function<void()> callback);
    void resetView();
    bool cacheOrbitPanels() const { return orbiting() || dragButtons_.testFlag(Qt::RightButton); }
    bool orbiting() const { return motion_.model != targetMotion_.model; }
    PreviewMotion navigation() const { return targetMotion_; }
    int environmentIndex() const { return environmentIndex_; }
    void restoreNavigation(const PreviewMotion &motion, int environment);
    void resetModelRotation();
    void pickColor(const QImage &texture, std::function<void(QVector4D, QVector2D)> picked);
    void setColorPickSuspended(bool suspended);
    void cancelPick();
    QString reliefStatus() const;
    QString rendererDescription() const { return frame_.renderer; }
    bool tileBackendKnown() const { return tilePreviewSupported_.has_value(); }
    bool canPreviewTiles() const { return tilePreviewSupported_.value_or(false); }
    QFuture<TileBakeResult> readTilePreview(const TilePreview &preview, std::shared_ptr<const HeightField> detail);
    bool hasUnsubmittedMaterial() const { return materialRevision_ != submittedMaterialRevision_; }

protected:
    bool eventFilter(QObject *object, QEvent *event) override;
    void paintEvent(QPaintEvent *) override;
    void resizeEvent(QResizeEvent *) override;
    void keyPressEvent(QKeyEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void leaveEvent(QEvent *event) override;

private:
    struct TileFrameTiming {
        QElapsedTimer edit, dragStart;
        quint64 materialRevision;
        double overlapX, overlapY, falloff;
        bool interactive, release;
    };

    void redraw();
    void redrawFrame(bool submitNow = false);
    void invalidateView();
    void cancelFrame();
    QSize pixelViewport() const;
    void startFrame();
    void scheduleCone();
    void startCone();
    QTimer coneDelay_;
    QFutureWatcher<ConeMap> coneWorker_;
    std::shared_ptr<std::atomic_bool> coneCancel_;
    Relief coneMode_ = Relief::Off;
    qint64 coneHeight_ = 0;
    ConeMap cone_;
    void present(PreviewFrame frame, QSize viewport, quint64 revision, quint64 viewRevision,
                 std::optional<TileFrameTiming> tileTiming);
    bool colorPickActive() const;
    bool showsPickSource() const;
    void sampleColor(QPointF position);
    void queueColorPick(QPointF position);
    std::optional<QVector2D> displayedTextureUv(QPointF relative) const;
    std::optional<QVector2D> alignmentUv(QPointF position) const;
    void highlightAlignmentCorner(QVector2D uv);
    void updateAlignmentPointer(QPointF position, Qt::KeyboardModifiers modifiers);
    void interruptEditorDrag();
    bool navigationEvent(QWidget *target, QEvent *event);
    void clearReleasedDragButtons(Qt::MouseButtons held);
    void updateDragPosition(QPointF position);
    void moveTowardInput();
    void advanceMotion();
    bool moving() const;

    struct DeferredMenu {
        QPointer<QWidget> target;
        QPoint position;
        Qt::KeyboardModifiers modifiers;
    };

    QPointer<FileBrowser> fileBrowser_;
    std::optional<DeferredMenu> deferredMenu_;
    Material material_;
    std::optional<TilePreview> tilePreview_;
    std::optional<NormalComparison> normalComparison_;
    std::optional<TileFrameTiming> tileInputTiming_, tilePaintTiming_;
    QElapsedTimer tileDragClock_;
    quint64 profiledTileRevision_ = 0;
    QSize referenceSize_;
    float fallbackSmoothness_ = preview_geometry::flatHeight;
    std::optional<preview_geometry::SurfaceProjection> surfaceProjection_;
    std::array<qint64, index(Map::Count)> mapKeys_{};
    QImage texture_;
    QImage comparison_;
    QImage picking_;
    std::shared_ptr<const PreviewField> previewField_;
    EdgeLevels edgeLevels_;
    OcclusionLevels occlusionLevels_;
    DiffuseLevels diffuseLevels_;
    PropertyLevels propertyLevels_;
    HeightLevels heightLevels_;
    NormalLevels normalLevels_;
    std::optional<AlignmentGuides> alignment_;
    std::function<void(int, QVector2D)> alignmentMoved_;
    int grabbedCorner_ = -1;
    QVector2D previousAlignmentUv_;
    PreviewFrame frame_;
    std::optional<bool> tilePreviewSupported_;
    std::function<void()> materialSubmitted_;
    std::function<void()> tileBackendReady_;
    std::function<void()> framePresented_;
    std::optional<QPointF> editorPointer_;
    std::optional<QPointF> pendingPick_;
    std::function<void(QVector4D, QVector2D)> picked_;
    PreviewSettings settings_;
    PostProcessSettings postSettings_;
    quint64 renderRevision_ = 0;
    quint64 sceneRevision_ = 0;
    quint64 materialRevision_ = 0;
    quint64 submittedMaterialRevision_ = 0;
    quint64 viewRevision_ = 0;
    quint64 displayedViewRevision_ = 0;
    View view_ = View::Plane;
    QPointer<QWidget> dragSource_;
    QPointF dragPoint_;
    PreviewMotion motion_;
    PreviewMotion targetMotion_;
    QElapsedTimer motionClock_;
    double lastMotionTime_ = 0;
    QElapsedTimer refineClock_;
    double refineRefresh_ = 60;
    qint64 refineTick_ = 0;
    QTimer motionTimer_;
    QProcess videoSync_;
    bool syncStarted_ = false;
    bool waitingForRefresh_ = false;
    void stopMotion();
    QTimer refineTimer_;
    std::atomic_bool frameCancel_ = false;
    QThread renderThread_;
    PreviewRenderer *renderer_ = nullptr;
    float reveal_ = 1;
    bool textureMipmaps_ = false;
    int environmentIndex_ = 0;
    bool dirty_ = true;
    bool orbitFrameReady_ = false;
    bool rendering_ = false;
    bool renderingInteractive_ = false;
    bool sliderDown_ = false;
    bool adjustingSlider_ = false;
    bool lightHeld_ = false;
    bool backgroundKeyHeld_ = false;
    bool colorPickSuspended_ = false;
    bool colorPickPressed_ = false;
    Qt::MouseButtons dragButtons_ = Qt::NoButton;
    bool rightDragged_ = false;
};

} // namespace materialize
