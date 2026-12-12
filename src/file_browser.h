// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "project.h"

#include <QFutureWatcher>
#include <QHash>
#include <QPointer>
#include <QRect>
#include <QTimer>
#include <QWidget>

#include <functional>

class QBoxLayout;
class QEvent;
class QLabel;
class QLineEdit;
class QListWidget;
class QListWidgetItem;
class QPlainTextEdit;
class QPushButton;
class QResizeEvent;
class QScrollArea;
class QVBoxLayout;

namespace materialize {

class FileBrowser : public QWidget {
public:
    struct SavePlan {
        QStringList paths;
        std::function<void()> write;
        bool usesTextureFormat = false;
    };

    struct Request {
        QString title;
        QStringList extensions;
        QString initialPath;
        QString outputExtension;
        bool useSelectedFormat = false;
        std::function<SavePlan(const QString &)> prepareSave;
    };

    explicit FileBrowser(QWidget *parent);
    ~FileBrowser() override;
    void open(Request request, std::function<void(const QString &)> selection = {});
    void setTextureExportFormat(const QString &extension);
    void dismiss();
    bool isOpen() const { return !isHidden(); }

protected:
    bool eventFilter(QObject *object, QEvent *event) override;
    bool focusNextPrevChild(bool next) override;
    void resizeEvent(QResizeEvent *event) override;

private:
    enum class Location { Directory, Drives, Favorites };

    struct Thumbnail {
        QString path;
        QImage image;
    };
    struct Details {
        ImagePreview image;
        QString text;
        QString error;
    };

    void arrange();
    void buildPlaces(QVBoxLayout &layout);
    void rebuildBreadcrumbs();
    void navigate(const QString &path);
    void browsePlace(Location place);
    void populate();
    void selectDirectory(QListWidgetItem *item);
    void selectFile(QListWidgetItem *item);
    void editFilename(const QString &name);
    void requestPreview(const QString &path);
    void startPreview();
    void showPreview(const Details &details);
    void resizePreview();
    void loadThumbnails();
    bool matches(const QString &suffix) const;
    bool saving() const { return !request_.outputExtension.isEmpty(); }
    QString selectedPath() const;
    void updateSelect();
    void choose();
    void finish(const QString &path, std::function<void()> write = {});
    void pasteDirectory();
    void addFavorite();
    void createFolder();
    bool removeSelection();
    void message(const QString &text);
    void ask(const QString &title, const QString &description, const QString &initialValue,
        std::function<void(const QString &)> confirmed);
    void closePrompt();

    Request request_;
    std::function<void(const QString &)> selection_;

    QString directory_;
    QString lastDirectory_;
    Location location_ = Location::Directory;
    QRect position_;
    QRect pressedRect_;
    QPoint mouseDown_;
    QPointer<QWidget> dragTarget_;
    bool resizing_ = false;
    bool populating_ = false;

    QWidget *panel_ = nullptr;
    QWidget *body_ = nullptr;
    QBoxLayout *bottom_ = nullptr;
    QLabel *title_ = nullptr;
    QLabel *resizeHandle_ = nullptr;
    QScrollArea *breadcrumbs_ = nullptr;
    QListWidget *directories_ = nullptr;
    QListWidget *files_ = nullptr;
    QLabel *info_ = nullptr;
    QLabel *time_ = nullptr;
    QLabel *image_ = nullptr;
    QScrollArea *imageScroll_ = nullptr;
    QPlainTextEdit *text_ = nullptr;
    QLineEdit *filename_ = nullptr;
    QPushButton *select_ = nullptr;
    QPushButton *create_ = nullptr;
    QPushButton *addFavorite_ = nullptr;
    QWidget *prompt_ = nullptr;
    bool confirmingFormatDependentOverwrite_ = false;

    QString previewPath_;
    QImage previewImage_;
    QFutureWatcher<Details> previewWorker_;
    quint64 previewRevision_ = 0;
    quint64 activePreview_ = 0;
    quint64 listingId_ = 0;
    quint64 thumbnailListing_ = 0;
    int thumbnailFirstRow_ = 0;
    int thumbnailLastRow_ = 0;
    bool loadingThumbnails_ = false;
    QHash<QString, QListWidgetItem *> fileRows_;
    QTimer thumbnailTimer_;
    QFutureWatcher<Thumbnail> thumbnails_;
};

} // namespace materialize
