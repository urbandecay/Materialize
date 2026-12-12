// SPDX-License-Identifier: GPL-3.0-only
#include "file_browser.h"
#include "parallel_rows.h"

#include <QAbstractButton>
#include <QApplication>
#include <QClipboard>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QLocale>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPlainTextEdit>
#include <QPromise>
#include <QPushButton>
#include <QScrollArea>
#include <QScrollBar>
#include <QSettings>
#include <QShortcut>
#include <QSignalBlocker>
#include <QStandardPaths>
#include <QStorageInfo>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrentRun>
#include <QtWidgets/qdrawutil.h>

#include <algorithm>
#include <utility>

namespace materialize {
namespace {

constexpr int pathRole = Qt::UserRole;
constexpr int thumbnailRole = Qt::UserRole + 1;
constexpr int fileRowHeight = 52;
constexpr QSize thumbnailSize(128, fileRowHeight);
constexpr QSize initialMinimum(800, 480);
constexpr QSize resizeMinimum(500, 400);
constexpr QSize resizeMaximum(1600, 1200);
constexpr int resizeGrip = 25;

QString asset(const char *name)
{
    return QStringLiteral(":/materialize/browser/%1.png").arg(QString::fromLatin1(name));
}

class BrowserPanel final : public QWidget {
public:
    using QWidget::QWidget;

protected:
    void paintEvent(QPaintEvent *) override
    {
        // Preserve the header and the corner widths from the Windows browser skin when resizing.
        constexpr QMargins border(8, 28, 8, 8);
        QPainter painter(this);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        qDrawBorderPixmap(&painter, rect(), border, background_);
    }

private:
    QPixmap background_{QStringLiteral(":/materialize/window_background.png")};
};

QPushButton *button(const QString &text, int width)
{
    auto *item = new QPushButton(text);
    item->setFixedWidth(width);
    item->setMinimumHeight(22);
    return item;
}

QLabel *plainLabel(const QString &text = {})
{
    auto *label = new QLabel(text);
    label->setTextFormat(Qt::PlainText);
    return label;
}

void clearSelection(QListWidget *list)
{
    list->setCurrentItem(nullptr);
}

QIcon fileListIcon(const QPixmap &image)
{
    QIcon icon(image);
    icon.addPixmap(image, QIcon::Selected);
    return icon;
}

QListWidgetItem *insertRow(QListWidget *list, const QIcon &icon, const QString &name, const QString &path, int height)
{
    auto *item = new QListWidgetItem(icon, name, list);
    item->setData(pathRole, path);
    item->setToolTip(path);
    item->setSizeHint({0, height});
    return item;
}

QString normalizedPath(const QString &text, const QString &directory)
{
    if (text.trimmed().isEmpty())
        return {};
    const QUrl url(text);
    if (url.isLocalFile())
        return QDir::cleanPath(url.toLocalFile());
    if (text == "~")
        return QDir::homePath();
    if (text.startsWith("~/"))
        return QDir::cleanPath(QDir::homePath() + text.mid(1));
    return QDir::cleanPath(QDir(directory).absoluteFilePath(text));
}

QStringList driveDirectories()
{
    const auto root = QStorageInfo::root();
    const auto rootPath = QDir::rootPath();
    const QByteArray rootSubvolume = root.subvolume() == "/" ? QByteArray{} : root.subvolume();
    QStringList directories;
    for (const auto &volume : QStorageInfo::mountedVolumes()) {
        const QString path = volume.rootPath();
        const auto inDirectory = [&](const QString &directory) { return path == directory || path.startsWith(directory + u'/'); };
        if (!volume.isReady() || path == rootPath || inDirectory("/dev") || inDirectory("/proc") || inDirectory("/sys"))
            continue;
        const auto type = volume.fileSystemType();
        if ((type == "tmpfs" && inDirectory("/run")) || (type == "squashfs" && inDirectory("/snap")))
            continue;
        // An identity bind mount on the root volume is already reachable at this path from /.
        if (volume.device() == root.device() && type == root.fileSystemType() &&
            volume.subvolume() == rootSubvolume + QFile::encodeName(path))
            continue;
        const QFileInfo info(path);
        if (info.isDir() && info.isReadable() && info.isExecutable() && !info.isHidden())
            directories.append(path);
    }
    directories.sort(Qt::CaseInsensitive);
    directories.removeDuplicates();
    directories.prepend(rootPath);
    return directories;
}

} // namespace

FileBrowser::FileBrowser(QWidget *parent) : QWidget(parent)
{
    setObjectName("materializeFileBrowser");
    setStyleSheet(R"(
        QListWidget {
            color: #e6e6e6; background: rgba(0, 0, 0, 102); border: 1px solid rgba(0, 0, 0, 204);
            border-radius: 4px; outline: none;
        }
        QListWidget::item { border: 4px solid transparent; }
        QListWidget::item:hover {
            border-image: url(:/materialize/browser/listItemHover.png) 4 4 4 4 stretch stretch;
        }
        QListWidget::item:selected {
            border-image: url(:/materialize/browser/listItemSelected.png) 4 4 4 4 stretch stretch;
        }
        QListWidget QScrollBar:vertical, QScrollArea#browserPreviewScroll QScrollBar:vertical {
            width: 14px; background: rgba(0, 0, 0, 85); border: 1px solid #101010; border-radius: 4px;
        }
        QListWidget QScrollBar::handle:vertical, QScrollArea#browserPreviewScroll QScrollBar::handle:vertical {
            min-height: 20px; margin: 0 1px; border: 1px solid #090909; border-radius: 4px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #666666, stop:0.4 #333333, stop:0.45 #111111, stop:0.75 #111111, stop:1 #333333);
        }
        QLineEdit, QPlainTextEdit {
            color: white; background: #303030; border: 1px solid #666; border-radius: 3px; padding: 2px;
        }
        QLabel#browserGrip { background: transparent; }
    )");

    panel_ = new BrowserPanel(this);
    panel_->setObjectName("browserPanel");
    auto *outer = new QVBoxLayout(panel_);
    outer->setContentsMargins(11, 5, 11, 10);
    outer->setSpacing(5);

    title_ = plainLabel();
    title_->setProperty("panelTitle", true);
    title_->setFixedHeight(18);
    title_->setAlignment(Qt::AlignCenter);
    title_->setCursor(Qt::SizeAllCursor);
    outer->addWidget(title_);

    body_ = new QWidget;
    auto *main = new QVBoxLayout(body_);
    main->setContentsMargins(0, 1, 0, 0);
    main->setSpacing(6);
    outer->addWidget(body_, 1);

    breadcrumbs_ = new QScrollArea;
    breadcrumbs_->setObjectName("browserPath");
    breadcrumbs_->setFrameShape(QFrame::NoFrame);
    breadcrumbs_->setWidgetResizable(false);
    breadcrumbs_->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    breadcrumbs_->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    breadcrumbs_->viewport()->setAutoFillBackground(false);
    breadcrumbs_->setFixedHeight(32);
    main->addWidget(breadcrumbs_);

    auto *columns = new QHBoxLayout;
    columns->setSpacing(6);
    main->addLayout(columns, 1);
    auto *places = new QWidget;
    auto *placesLayout = new QVBoxLayout(places);
    placesLayout->setContentsMargins(0, 0, 0, 0);
    placesLayout->setSpacing(4);
    buildPlaces(*placesLayout);
    auto *placesScroll = new QScrollArea;
    placesScroll->setObjectName("browserPlaces");
    placesScroll->setFixedWidth(62);
    placesScroll->setFrameShape(QFrame::NoFrame);
    placesScroll->setWidgetResizable(true);
    placesScroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    placesScroll->setWidget(places);
    places->setAutoFillBackground(false);
    placesScroll->viewport()->setAutoFillBackground(false);
    columns->addWidget(placesScroll);

    directories_ = new QListWidget;
    directories_->setObjectName("browserDirectories");
    directories_->setIconSize({16, 16});
    directories_->setSpacing(2);
    directories_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    directories_->setUniformItemSizes(true);
    files_ = new QListWidget;
    files_->setObjectName("browserFiles");
    files_->setIconSize(thumbnailSize);
    files_->setSpacing(2);
    files_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    files_->setUniformItemSizes(true);
    columns->addWidget(directories_, 2);
    columns->addWidget(files_, 3);

    auto *right = new QWidget;
    auto *preview = new QVBoxLayout(right);
    preview->setContentsMargins(2, 0, 3, 0);
    preview->setSpacing(3);
    info_ = plainLabel("Nothing to preview");
    info_->setAlignment(Qt::AlignHCenter | Qt::AlignTop);
    info_->setWordWrap(true);
    info_->setMinimumWidth(0);
    time_ = plainLabel();
    time_->setAlignment(Qt::AlignHCenter | Qt::AlignTop);
    image_ = plainLabel();
    image_->setObjectName("browserImagePreview");
    image_->setAlignment(Qt::AlignCenter);
    image_->resize(1, 1);
    imageScroll_ = new QScrollArea;
    imageScroll_->setObjectName("browserPreviewScroll");
    imageScroll_->setFrameShape(QFrame::NoFrame);
    imageScroll_->setWidgetResizable(false);
    imageScroll_->setAlignment(Qt::AlignCenter);
    imageScroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    imageScroll_->setWidget(image_);
    imageScroll_->viewport()->setAutoFillBackground(false);
    image_->setAutoFillBackground(false);
    text_ = new QPlainTextEdit;
    text_->setReadOnly(true);
    text_->hide();
    preview->addWidget(info_);
    preview->addWidget(time_);
    preview->addWidget(imageScroll_, 1);
    preview->addWidget(text_, 1);
    columns->addWidget(right, 3);

    bottom_ = new QBoxLayout(QBoxLayout::LeftToRight);
    bottom_->setSpacing(8);
    auto *paste = button("Paste Directory", 120);
    create_ = button("Create New Folder", 120);
    filename_ = new QLineEdit;
    filename_->setObjectName("browserFilename");
    auto *name = plainLabel("Filename:");
    auto *cancel = button("Cancel", 80);
    select_ = button("Select", 80);
    select_->setObjectName("browserSelect");
    auto *folderActions = new QHBoxLayout;
    folderActions->setSpacing(8);
    folderActions->addWidget(paste);
    folderActions->addWidget(create_);
    auto *fileActions = new QHBoxLayout;
    fileActions->setSpacing(8);
    fileActions->addWidget(name);
    fileActions->addWidget(filename_, 1);
    fileActions->addSpacing(10);
    fileActions->addWidget(cancel);
    fileActions->addWidget(select_);
    bottom_->addLayout(folderActions);
    bottom_->setAlignment(folderActions, Qt::AlignLeft);
    bottom_->addLayout(fileActions, 1);
    main->addLayout(bottom_);

    resizeHandle_ = plainLabel();
    resizeHandle_->setParent(panel_);
    resizeHandle_->setObjectName("browserGrip");
    resizeHandle_->setPixmap(QPixmap(asset("resizeHandle")));
    resizeHandle_->setCursor(Qt::SizeFDiagCursor);

    connect(paste, &QPushButton::clicked, this, &FileBrowser::pasteDirectory);
    connect(create_, &QPushButton::clicked, this, &FileBrowser::createFolder);
    connect(cancel, &QPushButton::clicked, this, &FileBrowser::dismiss);
    connect(select_, &QPushButton::clicked, this, &FileBrowser::choose);
    connect(filename_, &QLineEdit::textEdited, this, &FileBrowser::editFilename);
    connect(filename_, &QLineEdit::returnPressed, this, &FileBrowser::choose);
    connect(directories_, &QListWidget::currentItemChanged, this, &FileBrowser::selectDirectory);
    connect(directories_, &QListWidget::itemActivated, this, [this](const QListWidgetItem *item) {
        navigate(item->data(pathRole).toString());
    });
    connect(files_, &QListWidget::currentItemChanged, this, &FileBrowser::selectFile);
    connect(files_, &QListWidget::itemActivated, this, [this](const QListWidgetItem *) { choose(); });

    auto *escape = new QShortcut(QKeySequence(Qt::Key_Escape), this);
    escape->setContext(Qt::WidgetWithChildrenShortcut);
    connect(escape, &QShortcut::activated, this, [this] {
        if (prompt_)
            closePrompt();
        else
            dismiss();
    });

    thumbnailTimer_.setSingleShot(true);
    thumbnailTimer_.setInterval(80);
    connect(&thumbnailTimer_, &QTimer::timeout, this, &FileBrowser::loadThumbnails);
    connect(files_->verticalScrollBar(), &QScrollBar::valueChanged, this, [this] { thumbnailTimer_.start(); });
    connect(&thumbnails_, &QFutureWatcher<Thumbnail>::resultReadyAt, this, [this](int index) {
        if (!isOpen() || thumbnailListing_ != listingId_ || thumbnails_.isCanceled())
            return;
        const auto thumbnail = thumbnails_.resultAt(index);
        if (auto *item = fileRows_.value(thumbnail.path)) {
            item->setData(thumbnailRole, true);
            if (!thumbnail.image.isNull())
                item->setIcon(fileListIcon(QPixmap::fromImage(thumbnail.image)));
        }
    });
    connect(&thumbnails_, &QFutureWatcher<Thumbnail>::finished, this, [this] {
        if (!loadingThumbnails_)
            return;
        loadingThumbnails_ = false;
        thumbnails_.setFuture({});
        if (isOpen())
            thumbnailTimer_.start();
    });

    connect(&previewWorker_, &QFutureWatcher<Details>::finished, this, [this] {
        const quint64 revision = std::exchange(activePreview_, 0);
        if (revision == 0)
            return;
        const bool ready = isOpen() && revision == previewRevision_ && !previewWorker_.isCanceled();
        if (ready)
            showPreview(previewWorker_.result());
        previewWorker_.setFuture({});
        if (isOpen() && !ready)
            startPreview();
    });
    hide();
}

FileBrowser::~FileBrowser()
{
    // Finish any active decode before application-owned rendering pools can be destroyed.
    thumbnails_.cancel();
    previewWorker_.cancel();
    thumbnails_.waitForFinished();
    previewWorker_.waitForFinished();
}

void FileBrowser::buildPlaces(QVBoxLayout &layout)
{
    const auto add = [&](const QString &label, const char *icon, const std::function<void()> &action) {
        auto *b = new QPushButton(QIcon(asset(icon)), QString());
        b->setFixedSize(48, 48);
        b->setIconSize({38, 38});
        b->setAccessibleName(label);
        b->setToolTip(label);
        auto *name = plainLabel(label);
        name->setAlignment(Qt::AlignLeft | Qt::AlignTop);
        if (!label.contains(u'\n'))
            name->setFixedHeight(18);
        layout.addWidget(b, 0, Qt::AlignLeft);
        layout.addWidget(name);
        connect(b, &QPushButton::clicked, this, action);
        return b;
    };
    add("Drives", "placesHD", [this] { browsePlace(Location::Drives); });
    add("Desktop", "placesDesktop", [this] { navigate(QStandardPaths::writableLocation(QStandardPaths::DesktopLocation)); });
    add("My Docs", "placesMyDocs", [this] { navigate(QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation)); });
    add("My Pics", "placesMyPics", [this] { navigate(QStandardPaths::writableLocation(QStandardPaths::PicturesLocation)); });
    add("Favorites", "placesFavorites", [this] { browsePlace(Location::Favorites); });
    addFavorite_ = add("Add To\nFavorites", "addToFavorites", [this] { addFavorite(); });
    layout.addStretch();
}

void FileBrowser::open(Request request, std::function<void(const QString &)> selection)
{
    if (isOpen())
        dismiss();
    request_ = std::move(request);
    selection_ = std::move(selection);
    title_->setText(request_.title);
    const QFileInfo initial(request_.initialPath);
    const QString preferred = initial.isDir() ? initial.absoluteFilePath() : initial.absolutePath();
    QString path = request_.initialPath.isEmpty() || !initial.isAbsolute() ? lastDirectory_ : preferred;
    if (!QFileInfo(path).isDir())
        path = QDir::currentPath();
    filename_->setText(saving() && !initial.isDir() ? initial.fileName() : QString());
    show();
    raise();
    qApp->installEventFilter(this);
    arrange();
    navigate(path);
    filename_->setFocus(Qt::OtherFocusReason);
    filename_->selectAll();
}

void FileBrowser::setTextureExportFormat(const QString &extension)
{
    const bool updateFilename = request_.useSelectedFormat && request_.outputExtension != extension;
    if (updateFilename)
        request_.outputExtension = extension;
    if (confirmingFormatDependentOverwrite_)
        closePrompt();
    if (updateFilename)
        updateSelect();
}

void FileBrowser::dismiss()
{
    finish({});
}

void FileBrowser::arrange()
{
    if (!isOpen())
        return;
    if (!position_.isValid()) {
        const QSize initial = QSize(width() / 3 * 2, height() / 3 * 2).expandedTo(initialMinimum).boundedTo(size());
        position_ = QRect(QPoint((width() - initial.width()) / 2, (height() - initial.height()) / 2), initial);
    }
    const QSize fitted = position_.size().expandedTo(resizeMinimum).boundedTo(size());
    const int w = fitted.width();
    const int h = fitted.height();
    const auto margins = panel_->layout()->contentsMargins();
    constexpr int left = 60;
    constexpr int right = 23;
    const int rowWidth = bottom_->itemAt(0)->minimumSize().width() + bottom_->spacing() +
        bottom_->itemAt(1)->minimumSize().width() + left + right;
    const bool compact = w - margins.left() - margins.right() < rowWidth;
    bottom_->setDirection(compact ? QBoxLayout::TopToBottom : QBoxLayout::LeftToRight);
    bottom_->setContentsMargins(compact ? 0 : left, 0, compact ? 18 : right, 0);
    panel_->setGeometry(std::clamp(position_.x(), 0, width() - w), std::clamp(position_.y(), 0, height() - h), w, h);
    resizeHandle_->setGeometry(w - 32, h - 32, 32, 32);
    resizeHandle_->raise();
    resizePreview();
    if (prompt_) {
        prompt_->adjustSize();
        prompt_->move((w - prompt_->width()) / 2, (h - prompt_->height()) / 2);
        prompt_->raise();
    }
}

void FileBrowser::resizeEvent(QResizeEvent *event)
{
    QWidget::resizeEvent(event);
    arrange();
}

bool FileBrowser::focusNextPrevChild(bool next)
{
    if (!isOpen())
        return QWidget::focusNextPrevChild(next);

    QWidget *start = QApplication::focusWidget();
    if (!start || !isAncestorOf(start))
        start = this;
    QWidget *item = start;
    do {
        item = next ? item->nextInFocusChain() : item->previousInFocusChain();
        if (isAncestorOf(item) && item->isVisibleTo(this) && item->isEnabled() && (item->focusPolicy() & Qt::TabFocus)) {
            item->setFocus(next ? Qt::TabFocusReason : Qt::BacktabFocusReason);
            return true;
        }
    } while (item != start);
    return true;
}

bool FileBrowser::eventFilter(QObject *object, QEvent *event)
{
    const auto type = event->type();
    if (imageScroll_ && object == imageScroll_->viewport() && type == QEvent::Resize)
        resizePreview();
    if ((type == QEvent::KeyPress || type == QEvent::KeyRelease) && isOpen() && !prompt_) {
        const auto *widget = qobject_cast<QWidget *>(object);
        const auto *key = static_cast<QKeyEvent *>(event);
        if (widget && (widget == this || isAncestorOf(widget)) &&
            (key->modifiers() & ~Qt::KeypadModifier) == Qt::NoModifier) {
            // Let a Delete press edit the filename and update the selection before asking to remove an item.
            if (type == QEvent::KeyRelease)
                return key->key() == Qt::Key_Delete && !key->isAutoRepeat() && removeSelection();
            if (key->key() == Qt::Key_Up || key->key() == Qt::Key_Down) {
                auto *list = files_->currentRow() >= 0 ? files_ : directories_;
                if (list->currentRow() >= 0) {
                    if (key->isAutoRepeat())
                        return true;
                    const int step = key->key() == Qt::Key_Up ? -1 : 1;
                    list->setCurrentRow(std::clamp(list->currentRow() + step, 0, list->count() - 1));
                    list->scrollToItem(list->currentItem());
                    return true;
                }
            }
            // A directory can activate on Enter and then propagate that key to its parents.
            if ((key->key() == Qt::Key_Return || key->key() == Qt::Key_Enter) && widget == QApplication::focusWidget() &&
                !qobject_cast<const QPushButton *>(widget) && widget != directories_ &&
                !directories_->isAncestorOf(widget) && select_->isEnabled()) {
                choose();
                return true;
            }
        }
    }
    if (object == dragTarget_ && event->type() == QEvent::MouseMove) {
        const auto *mouse = static_cast<QMouseEvent *>(event);
        if (mouse->buttons() & Qt::LeftButton) {
            const QPoint delta = mouse->globalPosition().toPoint() - mouseDown_;
            position_ = pressedRect_;
            if (resizing_) {
                const QSize remaining = size() - QSize(pressedRect_.x(), pressedRect_.y());
                const QSize target = pressedRect_.size() + QSize(delta.x(), delta.y());
                position_.setSize(target.expandedTo(resizeMinimum).boundedTo(resizeMaximum).boundedTo(remaining));
            } else {
                position_.translate(delta);
            }
            arrange();
            return true;
        }
        dragTarget_.clear();
    } else if (object == dragTarget_) {
        if (event->type() == QEvent::MouseButtonRelease &&
            static_cast<QMouseEvent *>(event)->button() == Qt::LeftButton) {
            position_ = panel_->geometry();
            dragTarget_.clear();
            return true;
        }
        if (event->type() == QEvent::UngrabMouse || event->type() == QEvent::Hide)
            dragTarget_.clear();
    }
    if (event->type() == QEvent::MouseButtonPress && !prompt_ && isOpen()) {
        const auto *mouse = static_cast<QMouseEvent *>(event);
        auto *widget = qobject_cast<QWidget *>(object);
        if (mouse->button() != Qt::LeftButton || !widget || (widget != panel_ && !panel_->isAncestorOf(widget)))
            return QWidget::eventFilter(object, event);
        const QPoint global = mouse->globalPosition().toPoint();
        for (auto *child = widget; child != panel_; child = child->parentWidget()) {
            if (qobject_cast<QAbstractButton *>(child) || qobject_cast<QLineEdit *>(child) ||
                qobject_cast<QPlainTextEdit *>(child) || qobject_cast<QScrollBar *>(child))
                return QWidget::eventFilter(object, event);
            if (auto *list = qobject_cast<QListWidget *>(child);
                list && list->indexAt(list->viewport()->mapFromGlobal(global)).flags().testFlag(Qt::ItemIsEnabled))
                return QWidget::eventFilter(object, event);
        }
        const QPoint corner = panel_->rect().bottomRight() - panel_->mapFromGlobal(global);
        resizing_ = corner.x() >= 0 && corner.x() < resizeGrip && corner.y() >= 0 && corner.y() < resizeGrip;
        mouseDown_ = global;
        pressedRect_ = panel_->geometry();
        dragTarget_ = widget;
        return true;
    }
    return QWidget::eventFilter(object, event);
}

void FileBrowser::navigate(const QString &path)
{
    const QFileInfo info(resolveExistingPath(path));
    if (!info.isDir() || !info.isReadable()) {
        message(path.isEmpty() ? QStringLiteral("This directory is unavailable.") :
            QStringLiteral("Unable to open directory\n%1").arg(path));
        return;
    }
    location_ = Location::Directory;
    directory_ = QDir::cleanPath(info.absoluteFilePath());
    populate();
}

void FileBrowser::browsePlace(Location place)
{
    location_ = place;
    populate();
}

void FileBrowser::rebuildBreadcrumbs()
{
    auto *strip = new QWidget;
    auto *path = new QHBoxLayout(strip);
    path->setContentsMargins(0, 0, 0, 0);
    path->setSpacing(3);
    if (location_ != Location::Directory) {
        path->addWidget(plainLabel(location_ == Location::Drives ? "Drives" : "Favorites"));
    } else {
        QString current = QDir::rootPath();
        const auto pieces = directory_.split('/', Qt::SkipEmptyParts);
        const auto add = [&](const QString &label, const QString &absolute, bool last) {
            if (last) {
                path->addWidget(plainLabel(label));
            } else {
                auto *part = new QPushButton(label);
                part->setMinimumHeight(20);
                part->setFixedWidth(part->fontMetrics().horizontalAdvance(label) + 20);
                path->addWidget(part);
                connect(part, &QPushButton::clicked, this, [this, absolute] { navigate(absolute); });
            }
        };
        add("/", current, pieces.isEmpty());
        for (qsizetype i = 0; i < pieces.size(); ++i) {
            current = QDir(current).filePath(pieces[i]);
            add(pieces[i], current, i == pieces.size() - 1);
        }
    }
    strip->adjustSize();
    breadcrumbs_->setWidget(strip);
    strip->setAutoFillBackground(false);
    const auto bar = breadcrumbs_->horizontalScrollBar();
    bar->setValue(bar->maximum());
}

void FileBrowser::populate()
{
    populating_ = true;
    thumbnails_.cancel();
    ++listingId_;
    fileRows_.clear();
    directories_->clear();
    files_->clear();
    if (!saving())
        filename_->clear();

    const auto folder = fileListIcon(QPixmap(asset("folderIcon")));
    if (location_ == Location::Drives) {
        for (const auto &path : driveDirectories())
            insertRow(directories_, folder, path, path, 22);
    } else if (location_ == Location::Favorites) {
        const QStringList favorites = QSettings().value("browser/favorites").toStringList();
        for (const auto &favorite : favorites)
            insertRow(directories_, folder, favorite, favorite, 22);
    } else {
        const QDir here(directory_);
        if (!here.isRoot())
            insertRow(directories_, folder, "..", QDir::cleanPath(here.filePath("..")), 22);
        const auto folders = here.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name | QDir::IgnoreCase);
        for (const auto &item : folders)
            insertRow(directories_, folder, item.fileName(), item.absoluteFilePath(), 22);

        const auto icon = fileListIcon(QPixmap(asset("fileIcon")));
        const auto entries = here.entryInfoList(QDir::Files, QDir::Name | QDir::IgnoreCase);
        for (const auto &entry : entries) {
            if (!matches(entry.suffix()))
                continue;
            const auto path = entry.absoluteFilePath();
            auto *item = insertRow(files_, icon, entry.fileName(), path, fileRowHeight);
            fileRows_.insert(path, item);
        }
    }

    if (fileRows_.isEmpty()) {
        auto *empty = new QListWidgetItem("No entries", files_);
        empty->setFlags(Qt::NoItemFlags);
        empty->setTextAlignment(Qt::AlignCenter);
        empty->setSizeHint({0, 22});
    }

    const bool realDirectory = location_ == Location::Directory;
    create_->setEnabled(realDirectory);
    addFavorite_->setEnabled(realDirectory);
    rebuildBreadcrumbs();
    populating_ = false;
    requestPreview({});
    updateSelect();
    thumbnailTimer_.start();
}

void FileBrowser::selectDirectory(QListWidgetItem *item)
{
    if (populating_ || !item)
        return;
    const QSignalBlocker block(files_);
    clearSelection(files_);
    if (!saving())
        filename_->clear();
    requestPreview({});
    updateSelect();
}

void FileBrowser::selectFile(QListWidgetItem *item)
{
    if (populating_ || !item)
        return;
    const QString path = item->data(pathRole).toString();
    if (path.isEmpty())
        return;
    const QSignalBlocker block(directories_);
    clearSelection(directories_);
    filename_->setText(QFileInfo(path).fileName());
    requestPreview(path);
    updateSelect();
}

void FileBrowser::editFilename(const QString &name)
{
    QString path = resolveExistingPath(normalizedPath(name, directory_));
    if (saving() && !QFileInfo(path).isFile())
        path = resolveExistingPath(selectedPath());
    auto *item = fileRows_.value(path);
    const QFileInfo entered(path);
    if (!item && !saving() && !entered.exists() && !matches(entered.suffix()) && entered.absolutePath() == directory_) {
        for (int row = 0; row < files_->count(); ++row) {
            auto *candidate = files_->item(row);
            const QFileInfo listed(candidate->data(pathRole).toString());
            if (listed.completeBaseName().compare(entered.fileName(), Qt::CaseInsensitive) == 0) {
                item = candidate;
                break;
            }
        }
    }
    {
        const QSignalBlocker filesBlock(files_);
        const QSignalBlocker dirBlock(directories_);
        clearSelection(directories_);
        files_->setCurrentItem(item);
        if (item)
            files_->scrollToItem(item);
    }
    requestPreview(item ? item->data(pathRole).toString() :
        entered.isFile() && matches(entered.suffix()) ? path : QString());
    updateSelect();
}

void FileBrowser::requestPreview(const QString &path)
{
    if (path == previewPath_ && !path.isEmpty())
        return;

    previewWorker_.cancel();
    previewPath_ = path;
    ++previewRevision_;
    previewImage_ = QImage();
    image_->setPixmap({});
    image_->setToolTip({});
    image_->resize(1, 1);
    imageScroll_->verticalScrollBar()->setValue(0);
    imageScroll_->show();
    text_->clear();
    text_->hide();
    time_->clear();
    info_->setText("Nothing to preview");
    if (!path.isEmpty()) {
        const QFileInfo file(path);
        info_->setText(QStringLiteral("%1 (%2 KB)").arg(file.fileName()).arg(file.size() / 1000));
        time_->setText(QLocale().toString(file.lastModified(), QLocale::ShortFormat));
        startPreview();
    }
}

void FileBrowser::startPreview()
{
    if (previewPath_.isEmpty() || activePreview_)
        return;

    activePreview_ = previewRevision_;
    previewWorker_.setFuture(QtConcurrent::run(&backgroundJobPool(), [path = previewPath_](QPromise<Details> &promise) {
        if (promise.isCanceled())
            return;
        Details result;
        try {
            if (QFileInfo(path).suffix().compare("xml", Qt::CaseInsensitive) == 0) {
                QFile file(path);
                if (!file.open(QIODevice::ReadOnly))
                    throw Error(file.errorString());
                result.text = QString::fromUtf8(file.read(2048));
            } else {
                result.image = readImagePreview(path, 512, [&promise] { return promise.isCanceled(); });
            }
        } catch (const std::exception &error) {
            result.error = QString::fromUtf8(error.what());
        }
        if (!promise.isCanceled())
            promise.addResult(std::move(result));
    }));
}

void FileBrowser::showPreview(const Details &details)
{
    if (!details.image.image.isNull()) {
        previewImage_ = details.image.image;
        const QFileInfo file(previewPath_);
        info_->setText(QStringLiteral("%1 (%2 KB, %3 x %4)").arg(file.fileName()).arg(file.size() / 1000)
            .arg(details.image.originalSize.width()).arg(details.image.originalSize.height()));
        resizePreview();
    } else if (!details.text.isEmpty()) {
        imageScroll_->hide();
        text_->setPlainText(details.text);
        text_->show();
    } else if (!details.error.isEmpty()) {
        image_->setText("Unable to preview");
        image_->adjustSize();
        image_->setToolTip(details.error);
    }
}

void FileBrowser::resizePreview()
{
    if (previewImage_.isNull())
        return;
    // Keep the image at the column width and reserve the scrollbar's space for tall images.
    const int width = imageScroll_->maximumViewportSize().width() - imageScroll_->verticalScrollBar()->sizeHint().width();
    if (width <= 0 || image_->pixmap().width() == width)
        return;
    const auto scaled = previewImage_.scaledToWidth(width, Qt::SmoothTransformation);
    image_->setPixmap(QPixmap::fromImage(scaled));
    image_->resize(scaled.size());
}

void FileBrowser::loadThumbnails()
{
    if (!isOpen() || fileRows_.isEmpty() || request_.extensions == QStringList{"xml"})
        return;

    const auto first = files_->indexAt({4, 5});
    const int start = std::max(0, first.row());
    const int extent = std::max(14, files_->viewport()->height() / fileRowHeight + 5);
    const int end = std::min(files_->count(), start + extent);
    if (loadingThumbnails_) {
        if (thumbnailLastRow_ < start || thumbnailFirstRow_ >= end)
            thumbnails_.cancel();
        return;
    }

    QStringList paths;
    for (int row = start; row < end; ++row) {
        auto *item = files_->item(row);
        if (item->data(thumbnailRole).toBool())
            continue;
        const auto path = item->data(pathRole).toString();
        if (path.isEmpty())
            continue;
        if (paths.isEmpty())
            thumbnailFirstRow_ = row;
        thumbnailLastRow_ = row;
        paths.append(path);
        if (paths.size() == 8)
            break;
    }
    if (paths.isEmpty())
        return;

    thumbnailListing_ = listingId_;
    loadingThumbnails_ = true;
    thumbnails_.setFuture(QtConcurrent::run(&backgroundJobPool(), [paths](QPromise<Thumbnail> &promise) {
        for (const auto &path : paths) {
            if (promise.isCanceled())
                return;
            QImage image;
            try {
                const auto preview = readImagePreview(path, thumbnailSize.width(),
                    [&promise] { return promise.isCanceled(); }).image;
                if (promise.isCanceled())
                    return;
                if (!preview.isNull())
                    image = preview.scaled(thumbnailSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
            } catch (const std::exception &) {
                // An unreadable preview keeps the normal file icon.
            }
            promise.addResult(Thumbnail{path, std::move(image)});
        }
    }));
}

bool FileBrowser::matches(const QString &suffix) const
{
    return request_.extensions.contains(suffix, Qt::CaseInsensitive);
}

QString FileBrowser::selectedPath() const
{
    const auto *item = files_->currentItem();
    const auto selected = item ? item->data(pathRole).toString() : QString();
    const auto typed = filename_->text();
    QString path = !selected.isEmpty() && (!saving() || typed == QFileInfo(selected).fileName()) ?
        selected : normalizedPath(typed, directory_);
    if (!saving())
        return resolveExistingPath(path);

    const QString name = QFileInfo(typed).fileName();
    if (path.isEmpty() || name.isEmpty() || name == "." || name == ".." || typed == "~")
        return {};

    if (request_.useSelectedFormat)
        path = textureExportPath(path, request_.outputExtension);
    else if (!matches(QFileInfo(path).suffix()))
        path += u'.' + request_.outputExtension;
    return QDir::cleanPath(path);
}

void FileBrowser::updateSelect()
{
    const auto typed = filename_->text();
    const bool hasName = location_ == Location::Directory && !typed.trimmed().isEmpty() && !typed.contains(QChar::Null);
    const QString path = hasName ? selectedPath() : QString();
    bool available = !path.isEmpty();
    if (available && !saving()) {
        const QFileInfo file(path);
        available = file.isReadable() && (file.isDir() || (file.isFile() && matches(file.suffix())));
    }
    select_->setEnabled(available);
}

void FileBrowser::choose()
{
    if (!select_->isEnabled() || prompt_)
        return;
    QString path = selectedPath();
    if (!saving()) {
        const QFileInfo file(path);
        if (file.isDir()) {
            navigate(path);
            return;
        }
        if (!file.isFile() || !file.isReadable() || !matches(file.suffix())) {
            message(QStringLiteral("Choose a readable file of the requested type.\n%1").arg(path));
            return;
        }
        finish(path);
        return;
    }

    SavePlan plan;
    try {
        path = resolveSavePath(path);
        const QFileInfo output(path);
        if (!output.dir().exists()) {
            message(QStringLiteral("The selected directory does not exist.\n%1").arg(output.absolutePath()));
            return;
        }
        plan = request_.prepareSave ? request_.prepareSave(path) : SavePlan{{path}, {}};
    } catch (const Error &error) {
        message(QString::fromUtf8(error.what()));
        return;
    }
    QStringList existing;
    for (const auto &target : plan.paths) {
        const QFileInfo output(target);
        if (output.isDir()) {
            message(QStringLiteral("A folder already uses this output name.\n%1").arg(target));
            return;
        }
        if (output.exists() || output.isSymLink())
            existing.append(output.fileName());
    }
    if (existing.isEmpty()) {
        finish(path, std::move(plan.write));
    } else {
        const QString warning = existing.size() == 1 ? QStringLiteral("Overwrite %1?").arg(existing.first()) :
            QStringLiteral("Overwrite %1 existing files?\n%2").arg(existing.size()).arg(existing.join(", "));
        ask("Overwrite", warning, {}, [this, path, write = std::move(plan.write)](const QString &) mutable {
            finish(path, std::move(write));
        });
        confirmingFormatDependentOverwrite_ = request_.useSelectedFormat || plan.usesTextureFormat;
    }
}

void FileBrowser::finish(const QString &path, std::function<void()> write)
{
    if (!isOpen())
        return;
    closePrompt();
    dragTarget_.clear();
    qApp->removeEventFilter(this);
    hide();
    thumbnails_.cancel();
    fileRows_.clear();
    directories_->clear();
    files_->clear();
    thumbnailTimer_.stop();
    requestPreview({});
    ++listingId_;
    if (!path.isEmpty())
        lastDirectory_ = QFileInfo(path).absolutePath();
    auto callback = std::exchange(selection_, {});
    request_ = {};
    if (write)
        write();
    else if (callback)
        callback(path);
}

void FileBrowser::pasteDirectory()
{
    const auto *clipboard = QApplication::clipboard()->mimeData();
    QString path;
    if (clipboard) {
        auto urls = clipboard->urls();
        if (urls.isEmpty() && clipboard->hasFormat("x-special/gnome-copied-files")) {
            auto lines = clipboard->data("x-special/gnome-copied-files").split('\n');
            const auto operation = lines.takeFirst().trimmed();
            if (operation == "copy" || operation == "cut") {
                for (const auto &line : lines)
                    urls.append(QUrl::fromEncoded(line.trimmed()));
            }
        }
        const auto local = std::ranges::find_if(urls, &QUrl::isLocalFile);
        if (local != urls.end()) {
            path = local->toLocalFile();
        } else {
            const QString text = clipboard->text();
            path = resolveExistingPath(normalizedPath(text, directory_));
            if (!QFileInfo::exists(path)) {
                const QString trimmed = text.trimmed();
                path = resolveExistingPath(normalizedPath(trimmed, directory_));
                if (trimmed.size() >= 2 && (trimmed.front() == u'\'' || trimmed.front() == u'"') &&
                    trimmed.front() == trimmed.back() && !QFileInfo::exists(path))
                    path = normalizedPath(trimmed.mid(1, trimmed.size() - 2), directory_);
            }
        }
    }
    path = resolveExistingPath(path);
    if (QFileInfo(path).isFile())
        path = QFileInfo(path).absolutePath();
    navigate(path);
}

void FileBrowser::addFavorite()
{
    if (location_ != Location::Directory)
        return;
    QSettings settings;
    auto favorites = settings.value("browser/favorites").toStringList();
    if (!favorites.contains(directory_)) {
        favorites.append(directory_);
        settings.setValue("browser/favorites", favorites);
    }
}

void FileBrowser::createFolder()
{
    if (location_ != Location::Directory)
        return;
    ask("Create New Folder", {}, "NewFolder", [this](const QString &entered) {
        const QString name = entered.trimmed();
        const bool valid = !name.isEmpty() && name != "." && name != ".." && !name.contains('/') &&
            !name.contains(QChar::Null);
        if (!valid || !QDir(directory_).mkdir(name)) {
            message(QStringLiteral("Unable to create folder\n%1").arg(name));
            return;
        }
        populate();
    });
}

bool FileBrowser::removeSelection()
{
    const auto *item = files_->currentItem();
    if (!item)
        item = directories_->currentItem();
    if (!item || item->text() == ".." || location_ == Location::Drives)
        return false;
    const auto path = item->data(pathRole).toString();
    if (path.isEmpty())
        return false;
    if (location_ == Location::Favorites) {
        ask("Remove Favorite", QStringLiteral("Remove %1 from Favorites?").arg(path), {},
            [this, path](const QString &) {
                QSettings settings;
                auto favorites = settings.value("browser/favorites").toStringList();
                favorites.removeAll(path);
                settings.setValue("browser/favorites", favorites);
                populate();
            });
    } else {
        ask("Move to Trash", QStringLiteral("Move %1 to Trash?").arg(path), {}, [this, path](const QString &) {
            QFile file(path);
            if (!file.moveToTrash()) {
                message(QStringLiteral("Unable to move this item to Trash.\n%1").arg(file.errorString()));
                return;
            }
            populate();
        });
    }
    return true;
}

void FileBrowser::message(const QString &text)
{
    ask("Error", text, {}, {});
}

void FileBrowser::ask(const QString &title, const QString &description, const QString &initialValue,
    std::function<void(const QString &)> confirmed)
{
    closePrompt();
    title_->setEnabled(false);
    body_->setEnabled(false);
    resizeHandle_->setEnabled(false);

    prompt_ = new BrowserPanel(panel_);
    prompt_->setObjectName("browserPrompt");
    prompt_->setFixedWidth(std::min(400, panel_->width() - 20));
    auto *layout = new QVBoxLayout(prompt_);
    layout->setContentsMargins(15, 8, 15, 12);
    auto *heading = plainLabel(title);
    heading->setProperty("panelTitle", true);
    heading->setAlignment(Qt::AlignCenter);
    layout->addWidget(heading);
    if (!description.isEmpty()) {
        auto *message = plainLabel(description);
        message->setAlignment(Qt::AlignCenter);
        message->setWordWrap(true);
        layout->addWidget(message);
    }

    QLineEdit *entry = nullptr;
    if (!initialValue.isNull()) {
        entry = new QLineEdit(initialValue);
        layout->addWidget(entry);
    }

    auto *buttons = new QHBoxLayout;
    buttons->addStretch();
    auto *ok = button(confirmed ? "Confirm" : "OK", 80);
    const auto accept = [this, entry, confirmed = std::move(confirmed)] {
        const QString value = entry ? entry->text() : QString();
        closePrompt();
        if (confirmed)
            confirmed(value);
    };
    connect(ok, &QPushButton::clicked, this, accept);
    buttons->addWidget(ok);
    if (ok->text() == "Confirm") {
        auto *cancel = button("Cancel", 80);
        connect(cancel, &QPushButton::clicked, this, &FileBrowser::closePrompt);
        buttons->addWidget(cancel);
    }
    buttons->addStretch();
    layout->addLayout(buttons);
    prompt_->show();
    arrange();
    if (entry) {
        connect(entry, &QLineEdit::returnPressed, this, accept);
        entry->setFocus();
        entry->selectAll();
    } else {
        ok->setFocus();
    }
}

void FileBrowser::closePrompt()
{
    if (!prompt_)
        return;
    auto *closed = std::exchange(prompt_, nullptr);
    confirmingFormatDependentOverwrite_ = false;
    closed->hide();
    closed->deleteLater();
    title_->setEnabled(true);
    body_->setEnabled(true);
    resizeHandle_->setEnabled(true);
    filename_->setFocus();
}

} // namespace materialize
