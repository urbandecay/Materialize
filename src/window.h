// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "preview.h"
#include "project.h"

#include <QFutureWatcher>
#include <QMainWindow>
#include <QPointer>
#include <QTimer>

#include <functional>
#include <memory>
#include <optional>

class QDir;
class QAction;
class QButtonGroup;
class QCheckBox;
class QLabel;
class QPlainTextEdit;
class QPushButton;
class QScrollArea;

namespace materialize {

class FileBrowser;
class MaterialSlider;
struct SliderInput;

class Window : public QMainWindow {
public:
    Window();
    ~Window() override;
    void playWelcome();
    void restoreSession(const QDir &session);
    void openPath(const QString &path);

protected:
    bool eventFilter(QObject *object, QEvent *event) override;
    void changeEvent(QEvent *event) override;
    void closeEvent(QCloseEvent *event) override;
    void dragEnterEvent(QDragEnterEvent *event) override;
    void dropEvent(QDropEvent *event) override;

private:
    enum class CommandSource { Manual, Clipboard, StartupClipboard };
    struct CardThumbnail {
        Map card;
        QImage image;
    };
    struct WorkResult {
        Material material;
        QString error;
        QImage displayPreview{};
        std::shared_ptr<const PreviewField> previewField{};
        AlignmentPreview alignment{};
        std::optional<CommandState> commandState{};
        QStringList unreadableMaps{};
        CommandSource commandSource = CommandSource::Manual;
        std::vector<CardThumbnail> cardThumbnails{};
        bool retryClipboard = false;
        bool fullMaterialDraft = false;
    };
    struct Revision {
        Material material;
        int id = 0;
    };
    struct Preferences {
        QString format;
        QJsonObject channels;
        bool directX = true;
        bool postProcessEnabled = true;
    };
    struct MapCard {
        Map map = Map::Source;
        Tool tool = Tool::Diffuse;
        QLabel *thumbnail = nullptr;
        QPushButton *copy = nullptr, *save = nullptr, *quickSave = nullptr;
        QPushButton *preview = nullptr, *previewFull = nullptr, *create = nullptr, *clear = nullptr;
        qint64 cacheKey = 0;
        bool mipmapped = false;

        void setThumbnail(const QImage &map, bool useMipmaps, const QImage &image);
    };
    enum class JobPreview { Cancel, KeepVisible, Continue };

    void buildMapCards(QWidget *row);
    void buildSavingOptions(QWidget *row);
    void buildAuxiliaryPanels(QWidget *workspace);
    void buildSuggestionPanel(QWidget *workspace);
    void buildMenus();
    bool welcomeBlocksInput() const;
    void layoutScene();
    std::optional<QPoint> &editorPosition();
    void installCardThumbnails(const Material &material, const std::vector<CardThumbnail> &thumbnails);
    void refresh();
    void updateTitle();
    void updateRenderSettings();
    void refreshPreview();
    void rebuildParameters();
    void setParameterContent(QWidget *content);
    void showMapEditorActions(const QString &applyLabel);
    void rebuildHeightParameters();
    void rebuildDiffuseParameters();
    void rebuildPropertyParameters();
    MaterialSlider *placeRevealControl(QWidget *content, int y, const QString &label, bool updatesPreview = true);
    void rebuildNormalParameters();
    void rebuildEdgeParameters();
    void rebuildOcclusionParameters();
    void rebuildTilingParameters();
    void rebuildAlignmentParameters();
    SliderInput placeParameter(QWidget *content, int y, const QString &label, const char *key, double minimum,
                               double maximum, double step = 0.01, double displayScale = 1, bool showLabel = true);
    QWidget *parameterRow(const QString &label, const char *key, double minimum, double maximum,
                          int height = 40, double step = 0.01);
    void notify(const QString &message, int milliseconds = 0);
    void setChannelPicker(int channel);
    void updateChannelButtons();

    void setView(View view, QSize referenceSize = {});
    void showMap(Map map, QSize referenceSize = {});
    void showMaterialView();
    void showFullMaterial();
    void showPostProcess();
    void openTool(Tool tool, bool previewFull = false);
    bool editingFullMaterial() const;
    bool hasCurrentMaterialDraft() const;
    bool canApplyNormalDraft() const;
    void updateNormalDraft();
    void selectHeightSource(Map source);
    float &toolReveal();
    void closePanel(bool keepView = false);
    void pickSampleColor(Map map, const QString &colorKey, const QString &uvKey,
                         const std::function<void(QVector4D)> &showColor);
    void setParameter(const QString &key, const QJsonValue &value);
    void applyFrequencyPreset(const QJsonObject &values);
    void rememberToolSettings();
    void invalidatePreview(bool cancelRunning = true);
    void queuePreview(bool cancelRunning = true);
    void schedulePreview();
    bool waitsForTileSubmission() const;
    void cancelObsoleteColorPreview();
    void startPreview();
    bool canRunPreview() const { return !busy_ || jobPreview_ == JobPreview::Continue; }
    bool previewPending() const;
    void toggleConvention(bool directX);
    void showPreferences();
    void savePreferences(bool applyNormalMode);
    void recordRevision(Material material);
    void commit(Material material, std::optional<WorkResult> preview = {});
    void clearProject();
    void restart();
    void openProject();
    void importMap(Map map);
    void loadMap(Map map, const QString &path);
    void pasteMap(Map map);
    void pasteClipboardMap(Map map, quint64 clipboardRevision, std::size_t firstEncoding);
    void clearMap(Map map);
    void flipNormal();
    void exportMap(Map map, bool quick = false);
    void saveMapAt(Map map, const QString &path, Material material, QJsonObject channels);
    void exportAll();
    void saveProject(bool saveAs);
    Revision projectSaveRevision(const QString &path) const;
    void saveProjectAt(const QString &path, const QString &extension, Revision snapshot, const QString &destination = {});
    void commands(bool clipboard);
    void runCommandList(const QString &path, const QString &clipboardText = {}, CommandSource source = CommandSource::Manual);
    void checkClipboardCommands();
    void applyTool();
    void generate();
    void stepHistory(bool undo);
    void startJob(const QString &message, std::function<Material()> work,
                  std::function<void(Material)> finished, JobPreview preview = JobPreview::Cancel);
    void startMapJob(const QString &message, std::function<WorkResult()> work,
                     std::function<void(WorkResult)> finished, JobPreview preview = JobPreview::Cancel);
    void startWorker(const QString &message, std::function<WorkResult()> work,
                     std::function<void(WorkResult)> finished, JobPreview preview = JobPreview::Cancel);
    Material materialForTool() const;
    static WorkResult runTool(Material material, Tool tool, const QJsonObject &settings,
                              const std::atomic_bool *cancel = nullptr);
    bool hasUnsavedChanges() const;
    bool discardChanges();

    Revision revision_;
    std::vector<Revision> undo_;
    std::vector<Revision> redo_;
    int nextRevision_ = 1;
    int saved_ = 0;
    std::optional<QJsonObject> savedPropertyChannels_;
    QString projectPath_;
    QJsonObject draft_;
    QJsonObject alternateHeightDraft_;
    std::optional<Tool> activeTool_;
    std::optional<WorkResult> draftPreview_;
    std::optional<TilePreview> liveOverlap_;
    std::optional<Material> commandPreview_;
    std::shared_ptr<const PreviewField> partialPreview_;
    std::shared_ptr<std::atomic_bool> previewCancel_;
    std::shared_ptr<std::atomic_bool> previewNormalFlipped_;
    std::shared_ptr<TileComputeCache> tileComputeCache_;
    std::shared_ptr<NormalPreviewCache> normalPreviewCache_;
    QSize heightTargetSize_;
    int requestedPreview_ = 0;
    int runningPreview_ = 0;
    int draftPreviewRequest_ = 0;
    std::array<float, index(Tool::Count)> reveals_;
    bool previewRequested_ = false;
    bool tileSliderDown_ = false;
    bool runningTilePreview_ = false;
    bool busy_ = false;
    JobPreview jobPreview_ = JobPreview::Cancel;
    View view_ = View::Plane;
    View materialView_ = View::Plane;
    float materialDisplacementOffset_ = 0.5f;
    Map selectedMap_ = Map::Diffuse;
    bool fullMaterialDefaults_ = false;
    PreviewSettings appliedPreview_{.parallax = 0};
    PostProcessSettings postSettings_;
    QSize alignmentTargetSize_;
    Preferences preferences_;
    QJsonObject channelSettings_;
    QString extension_;
    bool exportCone_ = false;
    QString lastClipboardCommand_;
    quint64 clipboardRevision_ = 0;
    bool clipboardCommandsPending_ = false;
    bool startupClipboardCheckPending_ = false;
    QuickSavePaths quickSavePaths_;
    bool sessionDirectX_ = true;
    std::array<MapCard, 7> cards_;
    bool guiHidden_ = false;
    bool controlsOpen_ = false;
    bool preferencesOpen_ = false;
    bool suggestionOpen_ = false;
    bool postProcessPanel_ = false;
    bool clearConfirmationOpen_ = false;
    int selectedChannel_ = -1;
    std::array<std::optional<QPoint>, index(Tool::Count)> toolPositions_;
    std::optional<QPoint> materialPosition_;
    QPoint panelDrag_;
    QPointer<QWidget> draggedPanel_;
    std::optional<QPoint> postPosition_;
    std::optional<QPoint> suggestionPosition_;
    int panelHeight_ = 0;
    int messageRevision_ = 0;

    QFutureWatcher<WorkResult> worker_;
    QFutureWatcher<WorkResult> previewWorker_;
    QTimer previewTimer_;
    std::function<void(WorkResult)> finished_;

    QAction *undoAction_ = nullptr;
    QAction *redoAction_ = nullptr;
    QScrollArea *header_ = nullptr;
    QWidget *viewButtons_ = nullptr;
    QWidget *panel_ = nullptr;
    QWidget *postPanel_ = nullptr;
    QWidget *controlsPanel_ = nullptr;
    QWidget *preferencesPanel_ = nullptr;
    QWidget *clearConfirmation_ = nullptr;
    QWidget *savingOptions_ = nullptr;
    QWidget *channelPicker_ = nullptr;
    QWidget *suggestionPanel_ = nullptr;
    QPointer<QWidget> welcome_;
    QLabel *panelTitle_ = nullptr;
    QWidget *materialShapes_ = nullptr;
    QButtonGroup *materialShapeButtons_ = nullptr;
    QPlainTextEdit *suggestionText_ = nullptr;
    QCheckBox *postEnabled_ = nullptr;
    QCheckBox *defaultPostEnabled_ = nullptr;
    QCheckBox *maxStyle_ = nullptr;
    QCheckBox *mayaStyle_ = nullptr;
    QLabel *message_ = nullptr;
    Preview *preview_ = nullptr;
    FileBrowser *browser_ = nullptr;
    QScrollArea *parameterArea_ = nullptr;
    QWidget *mapFooter_ = nullptr;
    QWidget *normalRevealRow_ = nullptr;
    MaterialSlider *normalReveal_ = nullptr;
    QPushButton *bypass_ = nullptr;
    QPushButton *previewSettings_ = nullptr;
    QPushButton *mapApply_ = nullptr;
    QPushButton *apply_ = nullptr;
    QPushButton *editorApply_ = nullptr;
    QPushButton *flip_ = nullptr;
    QPushButton *tile_ = nullptr;
    QPushButton *align_ = nullptr;
    QPushButton *clearAll_ = nullptr;
    QPushButton *saveProperty_ = nullptr;
    QPushButton *quickProperty_ = nullptr;
    QPushButton *hideGui_ = nullptr;
    QPushButton *settings_ = nullptr;
    QPushButton *controls_ = nullptr;
    QPushButton *fullScreen_ = nullptr;
    QString executablePath_;
    QPushButton *restart_ = nullptr;
    QPushButton *quit_ = nullptr;
    QPushButton *suggestion_ = nullptr;
    std::array<QPushButton *, 3> channelButtons_{};
};

} // namespace materialize
