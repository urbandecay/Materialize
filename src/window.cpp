// SPDX-License-Identifier: GPL-3.0-only
#include "window.h"
#include "file_browser.h"
#include "gui_style.h"
#include "parallel_rows.h"
#include "preview_texture.h"
#include "tile_compute.h"

#include <QAction>
#include <QApplication>
#include <QBuffer>
#include <QCheckBox>
#include <QButtonGroup>
#include <QClipboard>
#include <QCloseEvent>
#include <QColorDialog>
#include <QComboBox>
#include <QDesktopServices>
#include <QDataStream>
#include <QDir>
#include <QProcess>
#include <QTemporaryDir>
#include <QDoubleSpinBox>
#include <QDoubleValidator>
#include <QDragEnterEvent>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGraphicsEffect>
#include <QHBoxLayout>
#include <QImageWriter>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMessageBox>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QScrollBar>
#include <QRadioButton>
#include <QScreen>
#include <QSemaphore>
#include <QSettings>
#include <QShortcut>
#include <QSignalBlocker>
#include <QSlider>
#include <QStyle>
#include <QThread>
#include <QUrl>
#include <QUrlQuery>
#include <QVBoxLayout>
#include <QtConcurrentRun>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <utility>

namespace materialize {

struct SliderInput {
    MaterialSlider *slider;
    QDoubleSpinBox *number;
};

namespace {

constexpr int historySize = 6;
constexpr int parameterWidth = 280;
constexpr int numberWidth = 50;
constexpr int fractionalSliderScale = 1'000'000;
constexpr float defaultReveal = 0.5f;
constexpr int panelTitleHeight = 15;
constexpr int panelContentTop = 5 + panelTitleHeight + 6;
constexpr QMargins panelMargins(10, 5, 10, 9);
constexpr QSize playerWindowSize(1600, 1000);
constexpr QSize minimumWindowSize(800, 550);
// The scrollbar fits in the right gutter beside 280 pixels of fixed controls.
constexpr QMargins fixedPanelMargins(10, 5, 1, 9);

// Reuse the transparent panels across orbit frames. Drop the snapshot on
// panel updates, pointer interaction or the first settled pose.
class PanelCache final : public QGraphicsEffect {
public:
    PanelCache(QWidget *panel, Preview *preview) : panel_(panel), preview_(preview) {}

private:
    void sourceChanged(ChangeFlags flags) override
    {
        snapshot_ = {};
        QGraphicsEffect::sourceChanged(flags);
    }

    void draw(QPainter *painter) override
    {
        if (!preview_->cacheOrbitPanels() || panel_->underMouse()) {
            snapshot_ = {};
            drawSource(painter);
            return;
        }
        if (snapshot_.isNull())
            snapshot_ = sourcePixmap(Qt::LogicalCoordinates, &offset_, NoPad);
        painter->drawPixmap(offset_, snapshot_);
    }

    QWidget *panel_;
    Preview *preview_;
    QPixmap snapshot_;
    QPoint offset_;
};

class MapClipboardData final : public QMimeData {
public:
    explicit MapClipboardData(const QImage &image)
    {
        setImageData(imageWithoutColorProfile(image));
    }

    QStringList formats() const override
    {
        auto offered = QMimeData::formats();
        offered.prepend(QStringLiteral("image/png"));
        return offered;
    }

protected:
    QVariant retrieveData(const QString &mimeType, QMetaType type) const override
    {
        // Qt uses PNG for byte requests for its native image target as well.
        const bool qtImageBytes = mimeType == QLatin1String("application/x-qt-image") && type.id() == QMetaType::QByteArray;
        if (mimeType != QLatin1String("image/png") && !qtImageBytes)
            return QMimeData::retrieveData(mimeType, type);
        if (png_.isEmpty()) {
            QByteArray bytes;
            QBuffer buffer(&bytes);
            if (!buffer.open(QIODevice::WriteOnly))
                return {};
            QImageWriter writer(&buffer, "PNG");
            writer.setCompression(15); // Use fast lossless compression for clipboard transfers.
            if (!writer.write(qvariant_cast<QImage>(imageData())))
                return {};
            png_ = std::move(bytes);
        }
        return png_;
    }

private:
    mutable QByteArray png_;
};

int previewDelay(Tool tool)
{
    switch (tool) {
    case Tool::Seamless: return 0;
    case Tool::Align:
    case Tool::Diffuse:
    case Tool::Metallic:
    case Tool::Smoothness:
    case Tool::Height:
    case Tool::NormalHeight:
    case Tool::Occlusion:
    case Tool::Normal: return 16;
    default: return 160;
    }
}

void initializeOcclusionBlend(Material &material)
{
    // Materialize initializes the AO editor on its first open or when saving a project.
    auto &settings = material.settings[index(Tool::Occlusion)];
    if (!settings.contains("Blend"))
        settings.insert("Blend", material[Map::Height].isNull() ? 0.0 : 1.0);
}

class WelcomeScreen : public QWidget {
public:
    explicit WelcomeScreen(QWidget *parent, std::function<void()> revealWorkspace)
        : QWidget(parent), revealWorkspace_(std::move(revealWorkspace))
    {
        setObjectName("welcomeScreen");
        setFocusPolicy(Qt::StrongFocus);
        elapsed_.start();
        timer_.setInterval(16);
        connect(&timer_, &QTimer::timeout, this, [this] {
            const auto milliseconds = elapsed_.elapsed();
            if (milliseconds >= 4000 && revealWorkspace_) {
                setAttribute(Qt::WA_TransparentForMouseEvents);
                setFocusPolicy(Qt::NoFocus);
                std::exchange(revealWorkspace_, {})();
            }
            if (milliseconds >= 5000) {
                deleteLater();
            } else if (milliseconds >= 3000) {
                update();
            }
        });
        timer_.start();
    }

protected:
    bool focusNextPrevChild(bool next) override
    {
        return !testAttribute(Qt::WA_TransparentForMouseEvents) || QWidget::focusNextPrevChild(next);
    }

    void paintEvent(QPaintEvent *) override
    {
        const double seconds = elapsed_.elapsed() / 1000.0;
        QPainter painter(this);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.setOpacity(std::clamp(5.0 - seconds, 0.0, 1.0));
        painter.drawImage(rect(), background_);
        if (seconds < 4) {
            const int logoWidth = width() * 3 / 4;
            const int logoHeight = logoWidth / 2;
            painter.setOpacity(std::clamp(4.0 - seconds, 0.0, 1.0));
            painter.drawImage(QRect((width() - logoWidth) / 2, (height() - logoHeight) / 2, logoWidth, logoHeight), logo_);
        }
    }

private:
    QImage background_{":/materialize/startup/background.png"};
    QImage logo_{":/materialize/startup/logo.png"};
    QElapsedTimer elapsed_;
    QTimer timer_;
    std::function<void()> revealWorkspace_;
};

QString browserMapName(Map map)
{
    switch (map) {
    case Map::Diffuse: return QStringLiteral("Diffuse Map");
    case Map::Occlusion: return QStringLiteral("AO Map");
    case Map::Property: return QStringLiteral("Property Map");
    default: return QStringLiteral("%1 Map").arg(mapInfo(map).label);
    }
}

QPushButton *button(const QString &text, QWidget *parent = nullptr)
{
    auto *result = new QPushButton(text, parent);
    result->setMinimumHeight(30);
    return result;
}

QLabel *panelHeading(const QString &text, QWidget *parent)
{
    auto *label = new QLabel(text, parent);
    label->setProperty("panelTitle", true);
    label->setAlignment(Qt::AlignCenter);
    if (dynamic_cast<MaterialPanel *>(parent))
        label->setContentsMargins(0, 0, 0, 6);
    return label;
}

QPushButton *placeButton(QWidget *parent, const QString &text, const QRect &geometry)
{
    auto *control = new QPushButton(text, parent);
    control->setGeometry(geometry);
    return control;
}

template<typename Button> class MaterialToggle final : public Button {
public:
    using Button::Button;

protected:
    bool hitButton(const QPoint &position) const override
    {
        // In Materialize, the whole toggle rectangle accepts a click.
        return this->rect().contains(position);
    }
};

using MaterialCheckBox = MaterialToggle<QCheckBox>;
using MaterialRadioButton = MaterialToggle<QRadioButton>;

QColor swatchColor(QVector4D color)
{
    return QColor::fromRgbF(color.x(), color.y(), color.z(), color.w());
}

void showSampleColor(QWidget *swatch, QVector4D value)
{
    const QColor color = swatchColor(value);
    swatch->setStyleSheet(QStringLiteral("background-color: %1; border: none;").arg(color.name(QColor::HexArgb)));
    swatch->setToolTip(color.name());
}

class CompactNumber final : public QDoubleSpinBox {
public:
    using QDoubleSpinBox::QDoubleSpinBox;

    void setValueFromSlider(double value)
    {
        compactReadout_ = decimals() > 0 && !hasFocus();
        setValue(value);
    }

protected:
    void focusInEvent(QFocusEvent *event) override
    {
        if (compactReadout_) {
            compactReadout_ = false;
            const QSignalBlocker blocked(lineEdit());
            lineEdit()->setText(textFromValue(value()));
        }
        QDoubleSpinBox::focusInEvent(event);
    }

    void focusOutEvent(QFocusEvent *event) override
    {
        QDoubleSpinBox::focusOutEvent(event);
        if (decimals() > 0 && text().size() > 6) {
            compactReadout_ = true;
            const QSignalBlocker blocked(lineEdit());
            lineEdit()->setText(textFromValue(value()));
        }
    }

    QValidator::State validate(QString &text, int &position) const override
    {
        if (compactReadout_ && text == textFromValue(value()))
            return QValidator::Acceptable;
        if (usesExponent(text)) {
            // Accept a partially typed exponent while preserving the current value.
            QDoubleValidator scientific;
            scientific.setLocale(locale());
            const auto state = scientific.validate(text, position);
            return state == QValidator::Acceptable && outsideRange(text) ? QValidator::Intermediate : state;
        }
        const auto state = QDoubleSpinBox::validate(text, position);
        if (state != QValidator::Invalid)
            return state;
        const auto sign = locale().negativeSign();
        const auto point = locale().decimalPoint();
        // Keep numeric text available for clamping when the edit is confirmed.
        if (text == sign || (decimals() > 0 && text == sign + point) || outsideRange(text))
            return QValidator::Intermediate;
        return state;
    }

    void fixup(QString &text) const override
    {
        if (const auto value = outsideRange(text))
            text = textFromValue(std::clamp(*value, minimum(), maximum()));
        else
            QDoubleSpinBox::fixup(text);
    }

    QString textFromValue(double value) const override
    {
        if (decimals() == 0)
            return QDoubleSpinBox::textFromValue(value);
        auto displayLocale = locale();
        if (!isGroupSeparatorShown())
            displayLocale.setNumberOptions(displayLocale.numberOptions() | QLocale::OmitGroupSeparator);
        auto text = displayLocale.toString(compactReadout_ ? float(value) : value, 'G', 7);
        if (!compactReadout_)
            return text;
        if (!usesExponent(text))
            return text.left(6);

        // A shortened scientific readout must keep its sign and exponent.
        displayLocale.setNumberOptions(displayLocale.numberOptions() | QLocale::OmitLeadingZeroInExponent);
        const auto *editor = lineEdit();
        const int textWidth = editor->contentsRect().marginsRemoved(editor->textMargins()).width() - 4;
        for (int digits = 7; digits >= 1; --digits) {
            text = displayLocale.toString(float(value), 'G', digits);
            if (editor->fontMetrics().horizontalAdvance(text) <= textWidth)
                break;
        }
        return text;
    }

    double valueFromText(const QString &text) const override
    {
        if (text == textFromValue(value()))
            return value();
        if (usesExponent(text))
            return locale().toDouble(text);
        return QDoubleSpinBox::valueFromText(text);
    }

private:
    bool usesExponent(const QString &text) const
    {
        return decimals() > 0 && text.contains(locale().exponential(), Qt::CaseInsensitive);
    }

    std::optional<double> outsideRange(const QString &text) const
    {
        bool valid = false;
        const double value = decimals() == 0 ? double(locale().toLongLong(text, &valid)) :
            locale().toDouble(text, &valid);
        if (valid && std::isfinite(value) && (value < minimum() || value > maximum()))
            return value;
        return {};
    }

    bool compactReadout_ = false;
};

void commitNumberEntry(QWidget *focused)
{
    if (auto *number = qobject_cast<QDoubleSpinBox *>(focused))
        number->interpretText();
}

SliderInput makeSliderInput(QWidget *parent, const QString &label, double minimum, double maximum, double step,
                           double value, const std::function<void(double)> &changed)
{
    auto *slider = new MaterialSlider(Qt::Horizontal, parent);
    slider->setAccessibleName(label);
    const bool wholeNumbers = step >= 1;
    const double scale = wholeNumbers ? 1 : fractionalSliderScale;
    // GuiHelper's integer overload casts the mouse-derived value before drawing the next frame.
    slider->setTruncateMouseValues(wholeNumbers);
    slider->setRange(qRound(minimum * scale), qRound(maximum * scale));
    slider->setSingleStep(qRound(step * scale));
    slider->setPageStep(slider->singleStep() * 10);
    slider->setValue(qRound(value * scale));
    auto *number = new CompactNumber(parent);
    number->setAccessibleName(label);
    // Store small values as entered. The displayed precision is independent of the spin box's decimal places.
    constexpr int floatDecimalPlaces = std::numeric_limits<float>::max_digits10 - std::numeric_limits<float>::min_exponent10;
    number->setDecimals(wholeNumbers ? 0 : floatDecimalPlaces);
    // Show the applied value from an older project until the user changes the control.
    const bool outsideSliderRange = value < minimum || value > maximum;
    number->setRange(std::min(minimum, value), std::max(maximum, value));
    number->setSingleStep(step);
    number->setValue(value);
    number->setButtonSymbols(QAbstractSpinBox::NoButtons);
    number->setFixedWidth(numberWidth);
    QObject::connect(slider, &QSlider::valueChanged, number, [number, scale](int position) {
        number->setValueFromSlider(position / scale);
    });
    QObject::connect(number, &QDoubleSpinBox::valueChanged, slider,
                     [number, slider, scale, changed, minimum, maximum, restoreRange = outsideSliderRange](double input) mutable {
        if (restoreRange) {
            restoreRange = false;
            const QSignalBlocker blocked(number);
            number->setRange(minimum, maximum);
            input = number->value();
        }
        const QSignalBlocker blocked(slider);
        slider->setValue(qRound(input * scale));
        changed(input);
    });
    return {slider, number};
}

QWidget *sliderControl(const QString &label, double minimum, double maximum, double step,
                       double value, const std::function<void(double)> &changed)
{
    auto *control = new QWidget;
    auto *layout = new QVBoxLayout(control);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    layout->addWidget(new QLabel(label));
    const auto [slider, number] = makeSliderInput(control, label, minimum, maximum, step, value, changed);
    auto *row = new QHBoxLayout;
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(10);
    row->addWidget(slider, 1);
    row->addWidget(number);
    layout->addLayout(row);
    layout->addSpacing(4);
    return control;
}

SliderInput placePanelSlider(QWidget *content, int y, const QString &label, double minimum, double maximum,
                             double value, const std::function<void(double)> &changed,
                             double step = 0.01, bool showLabel = true)
{
    constexpr int gap = 10;
    constexpr int sliderWidth = parameterWidth - numberWidth - gap;
    if (showLabel) {
        auto *caption = new QLabel(label, content);
        caption->setAttribute(Qt::WA_TransparentForMouseEvents);
        caption->setGeometry(0, y, sliderWidth, 20);
        y += 20;
    }
    const auto [slider, number] = makeSliderInput(content, label, minimum, maximum, step, value, changed);
    slider->setGeometry(0, y - 5, sliderWidth, 20);
    number->setGeometry(sliderWidth + gap, y - 5, numberWidth, 20);
    return {slider, number};
}

MaterialSlider *placeColorSlider(QWidget *fields, const QString &text, int x, int height, bool valueColumn)
{
    auto *label = new QLabel(text, fields);
    const int labelX = x - (valueColumn ? 15 : 5);
    const int availableWidth = parameterWidth - labelX;
    const int textWidth = label->sizeHint().width();
    if (textWidth > availableWidth) {
        auto font = label->font();
        font.setStretch(100 * availableWidth / textWidth);
        label->setFont(font);
    }
    label->setGeometry(labelX, 0, std::min(label->sizeHint().width(), availableWidth), 20);
    auto *slider = new MaterialSlider(Qt::Vertical, fields);
    slider->setGeometry(x - 4, 30, 18, height);
    return slider;
}

void configureFractionalSlider(QSlider *slider, int minimum, int maximum, double value)
{
    const int position = qRound(value * fractionalSliderScale);
    slider->setRange(std::min(minimum * fractionalSliderScale, position),
        std::max(maximum * fractionalSliderScale, position));
    slider->setSingleStep(fractionalSliderScale / 100);
    slider->setPageStep(fractionalSliderScale / 10);
    slider->setValue(position);
}

using FrequencyPreset = std::pair<const char *, std::array<double, 7>>;

bool isColorEditor(Tool tool)
{
    return tool == Tool::Diffuse || tool == Tool::Metallic || tool == Tool::Smoothness;
}

QWidget *frequencyEqualizer(const char *label, const char *suffix, std::span<const FrequencyPreset> presets,
    int minimum, int maximum, int barHeight, const QJsonObject &draft,
    const std::function<void(const QString &, double)> &changed,
    const std::function<void(QJsonObject, int)> &selectPreset)
{
    auto *row = new QWidget;
    row->setFixedHeight(barHeight + 50);
    auto *title = new QLabel(label, row);
    title->setGeometry(0, 0, 215, 30);
    title->setContentsMargins(0, 0, 0, 10);
    auto *presetsTitle = new QLabel("Presets", row);
    presetsTitle->setGeometry(225, 0, 55, 30);
    presetsTitle->setContentsMargins(0, 0, 0, 10);

    std::array<QSlider *, 7> sliders;
    std::array<QString, 7> keys;
    for (int band = 0; band < 7; ++band) {
        auto *slider = new MaterialSlider(Qt::Vertical, row);
        const QString key = QStringLiteral("Blur%1%2").arg(band).arg(suffix);
        keys[band] = key;
        // Center the painted widget on the original 10-pixel input strip.
        slider->setGeometry(6 + (6 - band) * 30, 30, 18, barHeight);
        slider->setAccessibleName(QStringLiteral("%1, band %2").arg(label).arg(band + 1));
        configureFractionalSlider(slider, minimum, maximum, draft.value(key).toDouble());
        QObject::connect(slider, &QSlider::valueChanged, row, [changed, key](int position) {
            changed(key, double(position) / fractionalSliderScale);
        });
        sliders[band] = slider;
    }

    for (int i = 0; i < int(presets.size()); ++i) {
        const auto &[text, values] = presets[i];
        auto *preset = placeButton(row, text, {215, 30 + i * 30, 60, 20});
        QObject::connect(preset, &QPushButton::clicked, row, [sliders, keys, values, selectPreset, i] {
            QJsonObject settings;
            for (int band = 0; band < 7; ++band) {
                const QSignalBlocker block(sliders[band]);
                sliders[band]->setValue(qRound(values[band] * fractionalSliderScale));
                settings.insert(keys[band], values[band]);
            }
            selectPreset(std::move(settings), i);
        });
    }
    if (minimum < 0 && maximum > 0) {
        for (int i = 0; i < 8; ++i) {
            auto *zero = new QLabel("-", row);
            zero->setGeometry(30 * i, 51, 10, 20);
            zero->setAttribute(Qt::WA_TransparentForMouseEvents);
        }
    }
    return row;
}

constexpr std::array<const char *, 3> channelKeys = {"propRed", "propGreen", "propBlue"};
constexpr std::array<const char *, 3> channelNames = {"Red", "Green", "Blue"};
constexpr std::array<std::pair<const char *, const char *>, 7> channelChoices = {{
    {"None", "None"}, {"Height", "Height"}, {"Metallic", "Metallic"}, {"Smoothness", "Smoothness"},
    {"Edge", "Edge"}, {"Ao", "Ambient Occlusion"}, {"AoEdge", "AO + Edge"}
}};

Map displayedCardMap(const Material &material, Map map)
{
    return map == Map::Diffuse ? material.diffuseMap() : map;
}

const QImage &imageFor(const Material &material, Map map)
{
    return material[displayedCardMap(material, map)];
}

QImage mapThumbnail(const QImage &map, QSize size, bool mipmapped)
{
    if (map.isNull() || map.size() == size)
        return map;

    if (!mipmapped) {
        // Adjust Alignment creates textures with a single level, including on the map cards.
        QImage image(size, QImage::Format_ARGB32);
        if (image.isNull())
            return {};
        const auto pixel = [&](int x, int y) {
            const auto color = map.pixelColor(x, y);
            return QVector4D(color.redF(), color.greenF(), color.blueF(), color.alphaF());
        };
        for (int y = 0; y < size.height(); ++y) {
            auto *row = reinterpret_cast<QRgb *>(image.scanLine(y));
            const float v = (y + 0.5f) / size.height();
            for (int x = 0; x < size.width(); ++x) {
                const float u = (x + 0.5f) / size.width();
                const auto c = wrappedBilinear(map.size(), u, v)(pixel);
                row[x] = QColor::fromRgbF(c.x(), c.y(), c.z(), c.w()).rgba();
            }
        }
        return image;
    }

    const auto scaled = [size](const QImage &image) {
        return image.scaled(size, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    };
    if (!map.hasAlphaChannel())
        return scaled(map);

    // The Unity GUI shader samples straight RGBA before blending the result over the card.
    const auto alpha = scaled(map.convertToFormat(QImage::Format_Alpha8));
    auto color = scaled(previewPixels(map, false));
    color.setAlphaChannel(alpha);
    return color;
}

bool isHeightTool(Tool tool)
{
    return tool == Tool::Height || tool == Tool::NormalHeight;
}

bool hasProgressivePreview(Tool tool)
{
    return tool == Tool::NormalHeight || tool == Tool::Occlusion;
}

bool waitsForPreview(Tool tool)
{
    return tool == Tool::Height || hasProgressivePreview(tool);
}

Tool otherHeightTool(Tool tool)
{
    return tool == Tool::Height ? Tool::NormalHeight : Tool::Height;
}

} // namespace

Window::Window()
{
    reveals_.fill(defaultReveal);
    setWindowTitle("Materialize");
    setWindowIcon(QIcon(":/materialize/icon.png"));
    QSize available = playerWindowSize;
    if (const auto *display = screen()) {
        const int frame = style()->pixelMetric(QStyle::PM_MdiSubWindowFrameWidth);
        const int title = style()->pixelMetric(QStyle::PM_TitleBarHeight);
        available = (display->availableGeometry().size() - QSize(2 * frame, title + 2 * frame)).expandedTo({1, 1});
    }
    setMinimumSize(minimumWindowSize.boundedTo(available));
    resize(playerWindowSize.boundedTo(available));
    setAcceptDrops(true);
    setStyleSheet(R"(
        QMainWindow, QWidget#workspace { background: #373737; }
        QWidget[mapControls="true"] {
            background-color: rgba(0, 0, 0, 102);
            border: 1px solid rgba(0, 0, 0, 204);
            border-radius: 4px;
        }
        QLabel, QRadioButton, QCheckBox { color: #e6e6e6; }
        QLabel[panelTitle="true"] { color: white; background: transparent; }
        QWidget[mapControls="true"] QLabel[panelTitle="true"] { color: #ccc; }
        QPushButton { color: #e6e6e6; padding: 2px 4px; }
        QPushButton:disabled { color: rgba(220,220,220,130); }
        QComboBox {
            color: white; padding: 1px 3px;
            border: 1px solid #232323; border-radius: 5px;
            background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #696969,stop:.49 #525252,stop:.5 #464646,stop:1 #414141);
        }
        QComboBox:hover { border-color: #a2a2a2; }
        QComboBox:disabled { color: #aaa; background: #464646; }
        QAbstractSpinBox {
            color: #e6e6e6; background: rgba(0,0,0,136);
            border: 1px solid rgba(170,170,170,204); border-radius: 4px;
        }
        QAbstractSpinBox:focus { border-color: #ccc; }
        QComboBox QAbstractItemView, QMenu { background: #4b4b4b; color: white; selection-background-color: #696969; }
        QScrollArea, QWidget#parameters, QWidget#toolFooter { background: transparent; border: 0; }
        QScrollBar:vertical { width: 9px; background: #424242; }
        QScrollBar::handle:vertical { background: #848484; min-height: 25px; border-radius: 4px; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        QScrollBar:horizontal { height: 14px; background: #424242; }
        QScrollBar::handle:horizontal { background: #848484; min-width: 25px; border-radius: 4px; }
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
    )");

    const QSettings stored;
    preferences_.format = stored.value("fileFormat", "bmp").toString();
    preferences_.directX = stored.value("normalMapMaxStyle", true).toBool();
    preferences_.postProcessEnabled = stored.value("postProcessEnabled", true).toBool();
    for (const auto *key : channelKeys)
        preferences_.channels.insert(key, stored.value(key, "None").toString());
    extension_ = preferences_.format;
    channelSettings_ = preferences_.channels;
    sessionDirectX_ = revision_.material.directX = preferences_.directX;
    postSettings_.enabled = preferences_.postProcessEnabled;

    auto *workspace = new QWidget;
    workspace->setObjectName("workspace");
    setCentralWidget(workspace);

    preview_ = new Preview(workspace);
    preview_->setObjectName("materialPreview");
    preview_->setView(view_);
    preview_->setPostProcess(postSettings_);

    header_ = new QScrollArea(workspace);
    header_->setGraphicsEffect(new PanelCache(header_, preview_));
    header_->setObjectName("mapStrip");
    header_->setFrameShape(QFrame::NoFrame);
    header_->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    header_->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    header_->viewport()->setAutoFillBackground(false);
    header_->setStyleSheet("QScrollArea#mapStrip { background: transparent; border: 0; }");
    auto *row = new QWidget;
    row->setFixedSize(1140, 250);
    header_->setWidget(row);
    row->setAutoFillBackground(false);
    header_->viewport()->setAutoFillBackground(false);
    buildMapCards(row);
    buildSavingOptions(row);
    connect(header_->horizontalScrollBar(), &QScrollBar::valueChanged, this, [this] {
        if (selectedChannel_ >= 0)
            layoutScene();
    });

    viewButtons_ = new QWidget(workspace);
    viewButtons_->setGraphicsEffect(new PanelCache(viewButtons_, preview_));
    int left = 0;
    const auto viewButton = [&](const QString &label, int width, auto action) {
        auto *control = placeButton(viewButtons_, label, {left, 0, width, 40});
        left += width + 10;
        connect(control, &QPushButton::clicked, this, action);
        return control;
    };
    viewButton("Post Process", 100, [this] { showPostProcess(); });
    viewButton("Show Full\nMaterial", 80, [this] { showFullMaterial(); });
    viewButton("Next\nCube Map", 80, [this] { preview_->nextEnvironment(); });
    tile_ = viewButton("Tile\nMaps", 60, [this] { openTool(Tool::Seamless); });
    align_ = viewButton("Adjust\nAlignment", 90, [this] { openTool(Tool::Align); });
    clearAll_ = viewButton("Clear All\nTexture Maps", 120, [this] {
        clearConfirmationOpen_ = true;
        layoutScene();
    });
    viewButtons_->setFixedSize(left - 10, 40);

    clearConfirmation_ = new QWidget(workspace);
    clearConfirmation_->setObjectName("clearConfirmation");
    clearConfirmation_->setProperty("mapControls", true);
    clearConfirmation_->setFixedSize(120, 60);
    panelHeading("Are You Sure?", clearConfirmation_)->setGeometry(0, 2, 120, 20);
    auto *yes = placeButton(clearConfirmation_, "Yes", {10, 30, 45, 20});
    auto *no = placeButton(clearConfirmation_, "No", {65, 30, 45, 20});
    connect(yes, &QPushButton::clicked, this, [this] {
        clearConfirmationOpen_ = false;
        layoutScene();
        if (busy_)
            return;
        fullMaterialDefaults_ = false;
        closePanel();
        setView(View::Plane);
        if (revision_.material.size().isValid()) {
            auto material = revision_.material;
            material.maps = {};
            material.setDetailHeight({});
            commit(std::move(material));
        }
    });
    connect(no, &QPushButton::clicked, this, [this] {
        clearConfirmationOpen_ = false;
        layoutScene();
    });
    clearConfirmation_->hide();

    panel_ = new MaterialPanel(workspace);
    panel_->setGraphicsEffect(new PanelCache(panel_, preview_));
    panel_->setObjectName("toolPanel");
    auto *panelLayout = new QVBoxLayout(panel_);
    panelLayout->setContentsMargins(panelMargins);
    panelLayout->setSpacing(6);
    panelTitle_ = panelHeading("", panel_);
    panelTitle_->setFixedSize(parameterWidth, panelTitleHeight);
    panelTitle_->setCursor(Qt::SizeAllCursor);
    panelLayout->addWidget(panelTitle_, 0, Qt::AlignLeft);
    materialShapes_ = new QWidget(panel_);
    materialShapes_->setFixedSize(parameterWidth, 30);
    materialShapeButtons_ = new QButtonGroup(materialShapes_);
    const std::array<std::pair<const char *, View>, 4> shapes = {
        {{"Plane", View::Plane}, {"Cube", View::Cube}, {"Cylinder", View::Cylinder}, {"Sphere", View::Sphere}}};
    int shapeX = 0;
    for (const auto &[label, view] : shapes) {
        const int width = view == View::Cylinder ? 70 : 60;
        auto *shape = placeButton(materialShapes_, label, {shapeX, 0, width, 30});
        shape->setCheckable(true);
        materialShapeButtons_->addButton(shape, int(view));
        shapeX += width + 10;
    }
    connect(materialShapeButtons_, &QButtonGroup::idClicked, this, [this](int id) {
        const auto view = static_cast<View>(id);
        materialView_ = view;
        materialDisplacementOffset_ = view == View::Plane ? 1.0f : 0.25f;
        preview_->setSurfaceProjection({materialDisplacementOffset_, view != View::Plane});
        setView(view);
    });
    panelLayout->addWidget(materialShapes_, 0, Qt::AlignLeft);
    materialShapes_->hide();
    parameterArea_ = new QScrollArea;
    parameterArea_->setWidgetResizable(true);
    parameterArea_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    parameterArea_->viewport()->setAutoFillBackground(false);
    panelLayout->addWidget(parameterArea_, 1);

    mapFooter_ = new QWidget(panel_);
    mapFooter_->setObjectName("mapFooter");
    mapFooter_->setFixedWidth(parameterWidth);
    auto *mapActions = new QVBoxLayout(mapFooter_);
    mapActions->setContentsMargins(0, 0, 0, 0);
    mapActions->setSpacing(6);
    previewSettings_ = button("Preview Settings", mapFooter_);
    previewSettings_->setFixedWidth(130);
    previewSettings_->setToolTip("Preview the current settings in the full material.");
    mapActions->addWidget(previewSettings_, 0, Qt::AlignRight);
    auto *mapButtons = new QHBoxLayout;
    mapButtons->setSpacing(20);
    bypass_ = button("Bypass", mapFooter_);
    bypass_->setAccessibleName("Bypass");
    bypass_->setCheckable(true);
    bypass_->setToolTip("Compare with the applied map and keep your draft settings.");
    mapApply_ = button({}, mapFooter_);
    mapButtons->addWidget(bypass_, 1);
    mapButtons->addWidget(mapApply_, 1);
    mapActions->addLayout(mapButtons);
    panelLayout->addWidget(mapFooter_, 0, Qt::AlignLeft);
    mapFooter_->hide();
    connect(mapApply_, &QPushButton::clicked, this, &Window::applyTool);
    connect(bypass_, &QPushButton::toggled, this, [this](bool bypassed) {
        bypass_->setText(bypassed ? "Bypassed" : "Bypass");
        if (activeTool_) {
            preview_->cancelPick();
            refreshPreview();
        }
    });
    connect(previewSettings_, &QPushButton::clicked, this, [this] {
        if (!editingFullMaterial())
            return;
        bypass_->setChecked(false);
        if (activeTool_ == Tool::Normal && toolReveal() >= 1)
            normalReveal_->setValue(0);
        if (!hasCurrentMaterialDraft() && !previewPending())
            queuePreview(false);
    });
    auto *footer = new QWidget;
    footer->setObjectName("toolFooter");
    auto *toolButtons = new QHBoxLayout(footer);
    toolButtons->setContentsMargins(0, 0, 0, 0);
    auto *close = button("Close");
    apply_ = button("Set as Height Map");
    toolButtons->addWidget(close, 1);
    toolButtons->addWidget(apply_, 1);
    panelLayout->addWidget(footer);
    connect(close, &QPushButton::clicked, this, [this] { closePanel(); });
    connect(apply_, &QPushButton::clicked, this, &Window::applyTool);
    panel_->hide();

    hideGui_ = placeButton(workspace, "Hide Gui", {0, 0, 100, 30});
    connect(hideGui_, &QPushButton::clicked, this, [this] {
        guiHidden_ = !guiHidden_;
        preview_->setColorPickSuspended(guiHidden_);
        hideGui_->setText(guiHidden_ ? "Show Gui" : "Hide Gui");
        layoutScene();
    });
    buildAuxiliaryPanels(workspace);
    buildSuggestionPanel(workspace);
    fullScreen_ = placeButton(workspace, "Full Screen", {0, 0, 100, 30});
    fullScreen_->setEnabled(false);
    auto *fullscreenShortcut = new QShortcut(this);
    fullscreenShortcut->setKeys({QKeySequence(Qt::ALT | Qt::Key_Return), QKeySequence(Qt::ALT | Qt::Key_Enter)});
    fullscreenShortcut->setAutoRepeat(false);
    connect(fullscreenShortcut, &QShortcut::activated, this, [this] {
        setWindowState(windowState() ^ Qt::WindowFullScreen);
        show();
    });
    // Resolve the live path before a rebuild replaces the running executable.
    executablePath_ = QCoreApplication::applicationFilePath();
    restart_ = placeButton(workspace, "Restart", {0, 0, 75, 30});
    restart_->setToolTip("Restart with this project and view. Unsaved changes stay unsaved. Undo history resets.");
    connect(restart_, &QPushButton::clicked, this, &Window::restart);
    quit_ = placeButton(workspace, "Quit", {0, 0, 70, 30});
    connect(quit_, &QPushButton::clicked, this, &Window::close);
    message_ = new QLabel(workspace);
    message_->setStyleSheet("color: white; background: #5c000000; padding: 3px 7px;");
    message_->hide();
    browser_ = new FileBrowser(workspace);
    preview_->setFileBrowser(browser_);
    connect(QApplication::clipboard(), &QClipboard::dataChanged, this, [this] {
        ++clipboardRevision_;
        lastClipboardCommand_.clear();
        clipboardCommandsPending_ = false;
        startupClipboardCheckPending_ = false;
    });
    connect(qApp, &QGuiApplication::applicationStateChanged, this, [this](Qt::ApplicationState state) {
        if (state == Qt::ApplicationActive)
            QTimer::singleShot(0, this, &Window::checkClipboardCommands);
    });
    QTimer::singleShot(0, this, &Window::checkClipboardCommands);

    buildMenus();
    previewTimer_.setSingleShot(true);
    connect(&previewTimer_, &QTimer::timeout, this, &Window::startPreview);
    preview_->setMaterialSubmittedCallback([this] {
        if (activeTool_ == Tool::Seamless && tileSliderDown_)
            schedulePreview();
    });
    preview_->setTileBackendReadyCallback([this] {
        if (previewRequested_ && activeTool_ == Tool::Seamless && draft_.value("Technique") == "Overlap")
            queuePreview();
    });
    connect(&previewWorker_, &QFutureWatcher<WorkResult>::finished, this, [this] {
        if (previewWorker_.isCanceled())
            return;
        auto result = previewWorker_.result();
        // The draft owns the displayed result, and Set Maps keeps its own future while applying a bake.
        previewWorker_.setFuture({});
        bool alignedCurrentImage = false;
        if (activeTool_ == Tool::Align && !result.alignment.corrected.isNull()) {
            const auto preferred = draft_.value("PreviewMap").toString();
            const Map map = alignmentMap(revision_.material, preferred);
            const Map rendered = alignmentMap(result.material, result.material.settings[index(Tool::Align)].value("PreviewMap").toString());
            alignedCurrentImage = map != Map::Count && map == rendered &&
                revision_.material[map].cacheKey() == result.material[map].cacheKey();
        }
        const bool pendingResult = previewRequested_ && previewCancel_ && !previewCancel_->load(std::memory_order_relaxed);
        const bool normalInProgress = pendingResult && activeTool_ == Tool::Normal && result.fullMaterialDraft &&
            revision_.material[Map::Height].cacheKey() == result.material[Map::Height].cacheKey() &&
            revision_.material.detailHeight() == result.material.detailHeight() &&
            revision_.material[Map::Source].cacheKey() == result.material[Map::Source].cacheKey();
        const bool colorInProgress = pendingResult && result.previewField && activeTool_ && isColorEditor(*activeTool_) &&
            result.previewField->hasColorLayers();
        const bool tilingInProgress = previewRequested_ && activeTool_ == Tool::Seamless &&
            tileSliderDown_ && runningTilePreview_ && result.error.isEmpty() &&
            previewCancel_ && !previewCancel_->load(std::memory_order_relaxed);
        const bool materialInProgress = editingFullMaterial() && previewRequested_ && result.fullMaterialDraft &&
            previewCancel_ && !previewCancel_->load(std::memory_order_relaxed);
        if ((runningPreview_ == requestedPreview_ || alignedCurrentImage || normalInProgress ||
                colorInProgress || tilingInProgress || materialInProgress) &&
            canRunPreview() && activeTool_) {
            if (activeTool_ == Tool::Seamless && !runningTilePreview_)
                preview_->finishSliderPreview();
            if (!editingFullMaterial() && waitsForPreview(*activeTool_) && editorApply_)
                editorApply_->setEnabled(true);
            if (result.error.isEmpty()) {
                result.material.directX = revision_.material.directX;
                if (activeTool_ == Tool::Seamless) {
                    liveOverlap_.reset();
                    auto &settings = result.material.settings[index(Tool::Seamless)];
                    for (const auto *key : {"PreviewTiling", "PreviewOffsetX", "PreviewOffsetY"})
                        settings.insert(key, draft_.value(key));
                }
                partialPreview_.reset();
                draftPreview_ = std::move(result);
                // A reduced preview is only for display. Applying requires the requested full-size result.
                draftPreviewRequest_ = runningTilePreview_ ? 0 : runningPreview_;
                refreshPreview();
            } else {
                notify(result.error, 4500);
            }
        }
        schedulePreview();
    });
    connect(&worker_, &QFutureWatcher<WorkResult>::finished, this, [this] {
        if (worker_.isCanceled())
            return;
        auto result = worker_.result();
        worker_.setFuture({});
        busy_ = false;
        jobPreview_ = JobPreview::Cancel;
        auto complete = std::move(finished_);
        const auto error = result.error;
        const bool commandList = result.commandState.has_value();
        const bool startupCommand = result.commandSource == CommandSource::StartupClipboard;
        // A command list can have completed operations even when a later command fails.
        if (error.isEmpty() || commandList) {
            notify({});
            complete(std::move(result));
        }
        if (!busy_ && activeTool_ == Tool::Seamless && !previewPending())
            preview_->finishSliderPreview();
        if (!error.isEmpty()) {
            const bool showDialog = !startupCommand || isActiveWindow();
            if (showDialog)
                QMessageBox::warning(this, "Materialize", error);
            notify(error, showDialog ? 6000 : 0);
        }
        refresh();
        if (clipboardCommandsPending_)
            checkClipboardCommands();
    });
    qApp->installEventFilter(this);
    layoutScene();
    refresh();
}


Window::~Window()
{
    qApp->removeEventFilter(this);
    invalidatePreview();
    worker_.waitForFinished();
    previewWorker_.waitForFinished();
}

void Window::buildMapCards(QWidget *row)
{
    const std::array<Map, 7> maps = {Map::Height, Map::Diffuse, Map::Normal, Map::Metallic,
                                    Map::Smoothness, Map::Edge, Map::Occlusion};
    const std::array<Tool, 7> tools = {Tool::Height, Tool::Diffuse, Tool::Normal, Tool::Metallic,
                                     Tool::Smoothness, Tool::Edge, Tool::Occlusion};
    const std::array<const char *, 7> labels = {"Height Map", "Diffuse Map", "Normal Map",
        "Metallic Map", "Smoothness Map", "Edge Map", "AO Map"};
    for (std::size_t i = 0; i < maps.size(); ++i) {
        const Map map = maps[i];
        const Tool tool = tools[i];
        auto &card = cards_[i];
        auto *box = new QWidget(row);
        box->setObjectName(QStringLiteral("%1Card").arg(mapInfo(map).id));
        box->setProperty("mapControls", true);
        box->setGeometry(130 * int(i), 0, 110, 250);
        panelHeading(labels[i], box)->setGeometry(0, 2, 110, 20);
        card = {map, tool};
        card.thumbnail = new QLabel(box);
        card.thumbnail->setObjectName("thumbnail");
        card.thumbnail->setAlignment(Qt::AlignCenter);
        card.thumbnail->setGeometry(5, 25, 100, 100);
        card.thumbnail->setToolTip(labels[i]);

        auto *paste = placeButton(box, "P", {5, 130, 20, 20});
        auto *open = placeButton(box, "O", {60, 130, 20, 20});
        card.copy = placeButton(box, "C", {30, 130, 20, 20});
        card.save = placeButton(box, "S", {85, 130, 20, 20});
        card.quickSave = placeButton(box, "Quick Save", {15, 160, 80, 20});
        card.preview = placeButton(box, "Preview", {15, 183, 80, 20});
        card.previewFull = placeButton(box, "Preview Full", {9, 206, 92, 20});
        card.create = placeButton(box, map == Map::Diffuse ? "Edit" : "Create", {5, 229, 50, 20});
        card.clear = placeButton(box, "Clear", {60, 229, 45, 20});
        paste->setToolTip(QStringLiteral("Paste %1").arg(labels[i]));
        card.copy->setToolTip(QStringLiteral("Copy %1").arg(labels[i]));
        open->setToolTip(QStringLiteral("Open %1").arg(labels[i]));
        card.save->setToolTip(QStringLiteral("Save %1").arg(labels[i]));
        connect(paste, &QPushButton::clicked, this, [this, map] { pasteMap(map); });
        connect(open, &QPushButton::clicked, this, [this, map] { importMap(map); });
        connect(card.copy, &QPushButton::clicked, this, [this, map] {
            const auto &image = imageFor(revision_.material, map);
            if (!image.isNull())
                QApplication::clipboard()->setMimeData(new MapClipboardData(image));
        });
        connect(card.save, &QPushButton::clicked, this, [this, map] { exportMap(map); });
        connect(card.quickSave, &QPushButton::clicked, this, [this, map] { exportMap(map, true); });
        card.preview->setToolTip("Preview the map. Hold Shift or Ctrl to preview the full material.");
        card.previewFull->setToolTip("Adjust this map with the full material visible.");
        connect(card.preview, &QPushButton::clicked, this, [this, map, tool] {
            if (QApplication::keyboardModifiers() & (Qt::ShiftModifier | Qt::ControlModifier))
                openTool(tool, true);
            else
                showMap(map);
        });
        connect(card.previewFull, &QPushButton::clicked, this, [this, tool] { openTool(tool, true); });
        connect(card.create, &QPushButton::clicked, this, [this, tool] {
            openTool(tool, fullMaterialDefaults_ && view_ != View::Texture && activeTool_ != Tool::Seamless);
        });
        connect(card.clear, &QPushButton::clicked, this, [this, map] { clearMap(map); });
    }
}

void Window::buildSavingOptions(QWidget *row)
{
    auto *box = new QWidget(row);
    savingOptions_ = box;
    box->setObjectName("savingOptions");
    box->setProperty("mapControls", true);
    box->setGeometry(910, 0, 230, 250);
    panelHeading("Saving Options", box)->setGeometry(0, 2, 230, 20);
    auto *formatLabel = new QLabel("File Format", box);
    formatLabel->setGeometry(20, 20, 100, 25);
    auto *propertyLabel = new QLabel("Property Map", box);
    propertyLabel->setGeometry(130, 20, 100, 25);
    int y = 40;
    for (const auto *type : {"bmp", "jpg", "png", "tga", "tiff"}) {
        auto *format = new MaterialRadioButton(QString::fromLatin1(type).toUpper(), box);
        format->setObjectName(QStringLiteral("fileFormat_") + QString::fromLatin1(type));
        format->setGeometry(30, y, 80, 20);
        format->setChecked(extension_ == type);
        connect(format, &QRadioButton::toggled, this, [this, type](bool checked) {
            if (checked) {
                extension_ = type;
                if (browser_)
                    browser_->setTextureExportFormat(extension_);
            }
        });
        y += 20;
    }
    flip_ = placeButton(box, "Flip Normal Y", {10, 145, 100, 25});
    connect(flip_, &QPushButton::clicked, this, &Window::flipNormal);
    connect(placeButton(box, "Save Project", {10, 180, 100, 25}), &QPushButton::clicked, this,
            [this] { saveProject(true); });
    connect(placeButton(box, "Load Project", {10, 215, 100, 25}), &QPushButton::clicked, this,
            &Window::openProject);

    for (std::size_t i = 0; i < channelKeys.size(); ++i) {
        const auto name = QString::fromLatin1(channelNames[i]);
        auto *label = new QLabel(name.left(1) + ':', box);
        label->setAttribute(Qt::WA_TransparentForMouseEvents);
        const int y = 45 + 35 * int(i);
        label->setGeometry(100, y, 20, 20);
        auto *channel = placeButton(box, {}, {120, y, 100, 25});
        channel->setObjectName(QString::fromLatin1(channelKeys[i]));
        channel->setToolTip(name + " property-map channel");
        channelButtons_[i] = channel;
        connect(channel, &QPushButton::clicked, this, [this, i] { setChannelPicker(int(i)); });
    }
    updateChannelButtons();

    channelPicker_ = new QWidget(centralWidget());
    channelPicker_->setObjectName("propertyChannelPicker");
    channelPicker_->setProperty("mapControls", true);
    channelPicker_->setFixedSize(150, 245);
    channelPicker_->setFocusPolicy(Qt::StrongFocus);
    panelHeading("Map for Channel", channelPicker_)->setGeometry(0, 2, 150, 20);
    int choiceY = 30;
    for (const auto &[value, text] : channelChoices) {
        auto *choice = placeButton(channelPicker_, QString::fromLatin1(text), {10, choiceY, 130, 25});
        connect(choice, &QPushButton::clicked, this, [this, value] {
            if (selectedChannel_ < 0)
                return;
            channelSettings_.insert(QString::fromLatin1(channelKeys[selectedChannel_]), QString::fromLatin1(value));
            updateChannelButtons();
            setChannelPicker(-1);
            updateTitle();
        });
        choiceY += 30;
    }
    auto *escape = new QShortcut(QKeySequence(Qt::Key_Escape), channelPicker_);
    escape->setContext(Qt::WidgetWithChildrenShortcut);
    connect(escape, &QShortcut::activated, this, [this] { setChannelPicker(-1); });
    channelPicker_->hide();

    saveProperty_ = placeButton(box, "Save\nProperty Map", {120, 150, 100, 40});
    quickProperty_ = placeButton(box, "Quick Save\nProperty Map", {120, 200, 100, 40});
    connect(saveProperty_, &QPushButton::clicked, this, [this] { exportMap(Map::Property); });
    connect(quickProperty_, &QPushButton::clicked, this, [this] { exportMap(Map::Property, true); });
}

void Window::setChannelPicker(int channel)
{
    const int previous = selectedChannel_;
    selectedChannel_ = channel;
    updateChannelButtons();
    layoutScene();
    if (channel >= 0)
        channelPicker_->setFocus(Qt::OtherFocusReason);
    else if (previous >= 0)
        channelButtons_[previous]->setFocus(Qt::OtherFocusReason);
}

void Window::updateChannelButtons()
{
    for (std::size_t i = 0; i < channelButtons_.size(); ++i) {
        const auto value = channelSettings_.value(QString::fromLatin1(channelKeys[i])).toString("None");
        const auto choice = std::find_if(channelChoices.begin(), channelChoices.end(),
            [&](const auto &item) { return value == QLatin1String(item.first); });
        const auto name = QString::fromLatin1(channelNames[i]);
        QString label = value;
        if (value == "None")
            label = name + " None";
        else if (value == "Ao")
            label = "Ambient Occ";
        else if (choice != channelChoices.end())
            label = QString::fromLatin1(choice->second);
        channelButtons_[i]->setText(label);
        channelButtons_[i]->setAccessibleName(name + " property-map channel, " + label);
        channelButtons_[i]->setEnabled(int(i) != selectedChannel_);
    }
}

void Window::buildAuxiliaryPanels(QWidget *workspace)
{
    controls_ = placeButton(workspace, "Controls", {0, 0, 80, 30});
    controlsPanel_ = new MaterialPanel(workspace);
    controlsPanel_->setObjectName("controlsPanel");
    controlsPanel_->setFixedSize(170, 280);
    panelHeading("Controls", controlsPanel_)->setGeometry(0, 4, 170, 20);
    const std::array<std::pair<const char *, const char *>, 5> gestures = {{
        {"Rotate Model", "Right Mouse Button"},
        {"Move Model", "Middle Mouse Button"},
        {"Zoom In/Out", "Mouse Scroll Wheel"},
        {"Rotate Light", "Middle Mouse Button + L"},
        {"Rotate Background", "Middle Mouse Button + B"},
    }};
    int y = 28;
    for (const auto &[action, gesture] : gestures) {
        (new QLabel(action, controlsPanel_))->setGeometry(10, y, 150, 20);
        (new QLabel(gesture, controlsPanel_))->setGeometry(10, y + 20, 150, 20);
        y += 50;
    }
    connect(controls_, &QPushButton::clicked, this, [this] {
        controlsOpen_ = !controlsOpen_;
        layoutScene();
        controlsPanel_->raise();
    });
    controlsPanel_->hide();

    settings_ = placeButton(workspace, "Settings", {0, 0, 80, 30});
    settings_->setToolTip("Settings. Right-click for project and automation commands.");
    preferencesPanel_ = new MaterialPanel(workspace);
    preferencesPanel_->setObjectName("preferencesPanel");
    preferencesPanel_->setFixedSize(280, 230);
    panelHeading("Setting and Preferences", preferencesPanel_)->setGeometry(0, 4, 280, 20);
    (new QLabel("Normal Map Style", preferencesPanel_))->setGeometry(10, 30, 250, 25);
    maxStyle_ = new MaterialCheckBox("Max Style", preferencesPanel_);
    mayaStyle_ = new MaterialCheckBox("Maya Style", preferencesPanel_);
    maxStyle_->setGeometry(10, 60, 100, 25);
    mayaStyle_->setGeometry(110, 60, 100, 25);
    connect(maxStyle_, &QCheckBox::toggled, mayaStyle_, [this](bool checked) { mayaStyle_->setChecked(!checked); });
    connect(mayaStyle_, &QCheckBox::toggled, maxStyle_, [this](bool checked) { maxStyle_->setChecked(!checked); });

    defaultPostEnabled_ = new MaterialCheckBox("Enable Post Process By Default", preferencesPanel_);
    defaultPostEnabled_->setGeometry(10, 90, 260, 25);
    connect(placeButton(preferencesPanel_, "Set Default Property Map Channels", {10, 120, 260, 25}),
        &QPushButton::clicked, this, [this] { preferences_.channels = channelSettings_; });
    connect(placeButton(preferencesPanel_, "Set Default File Format", {10, 150, 260, 25}),
        &QPushButton::clicked, this, [this] { preferences_.format = extension_; });
    connect(placeButton(preferencesPanel_, "Save and Close", {150, 190, 120, 30}),
        &QPushButton::clicked, this, [this] { savePreferences(true); });
    connect(settings_, &QPushButton::clicked, this, &Window::showPreferences);
    preferencesPanel_->hide();
}

void Window::buildSuggestionPanel(QWidget *workspace)
{
    suggestion_ = placeButton(workspace, "Make Suggestion", {0, 0, 140, 30});
    suggestionPanel_ = new MaterialPanel(workspace);
    suggestionPanel_->setObjectName("suggestionPanel");
    suggestionPanel_->setFixedSize(300, 280);
    auto *heading = panelHeading("Make A Suggestion!", suggestionPanel_);
    heading->setGeometry(0, 4, 300, 20);
    heading->setCursor(Qt::SizeAllCursor);
    (new QLabel("Got a suggestion? Send it to us!", suggestionPanel_))->setGeometry(10, 30, 280, 30);
    suggestionText_ = new QPlainTextEdit(suggestionPanel_);
    suggestionText_->setObjectName("suggestionText");
    suggestionText_->setAccessibleName("Suggestion");
    suggestionText_->setGeometry(10, 60, 280, 170);
    suggestionText_->setStyleSheet("QPlainTextEdit { background: #303030; color: white; border: 1px solid #666; }");

    auto *compose = placeButton(suggestionPanel_, "Open Email Draft", {160, 240, 130, 30});
    compose->setEnabled(false);
    connect(suggestionText_, &QPlainTextEdit::textChanged, this, [this, compose] {
        compose->setEnabled(!suggestionText_->toPlainText().trimmed().isEmpty());
    });
    connect(compose, &QPushButton::clicked, this, [this] {
        QUrl draft(QStringLiteral("mailto:support@boundingboxsoftware.com"));
        QUrlQuery query;
        query.addQueryItem("subject", "Materialize suggestion");
        query.addQueryItem("body", suggestionText_->toPlainText());
        draft.setQuery(query);
        if (!QDesktopServices::openUrl(draft))
            notify("No email application could open the suggestion draft", 4000);
    });
    connect(placeButton(suggestionPanel_, "Close", {10, 240, 130, 30}), &QPushButton::clicked, this, [this] {
        suggestionOpen_ = false;
        layoutScene();
    });
    connect(suggestion_, &QPushButton::clicked, this, [this] {
        if (!suggestionPosition_)
            suggestionPosition_ = QPoint(centralWidget()->width() - 310, 50);
        suggestionOpen_ = true;
        layoutScene();
        suggestionPanel_->raise();
        suggestionText_->setFocus(Qt::OtherFocusReason);
    });
    suggestionPanel_->hide();
}

void Window::playWelcome()
{
    if (welcome_)
        return;
    welcome_ = new WelcomeScreen(centralWidget(), [this] {
        if (focusWidget() == welcome_)
            preview_->setFocus(Qt::OtherFocusReason);
        // The player checks the clipboard once after startup, even in the background.
        QTimer::singleShot(100, this, [this] {
            startupClipboardCheckPending_ = true;
            checkClipboardCommands();
        });
    });
    layoutScene();
    welcome_->show();
    welcome_->setFocus(Qt::OtherFocusReason);
}

bool Window::welcomeBlocksInput() const
{
    return welcome_ && !welcome_->testAttribute(Qt::WA_TransparentForMouseEvents);
}

void Window::layoutScene()
{
    if (!preview_ || !browser_)
        return;

    const QRect area = centralWidget()->rect();
    preview_->setGeometry(area);
    browser_->setGeometry(area);
    const auto mapStripSize = header_->widget()->size();
    const int stripWidth = std::clamp(area.width() - 40, 0, mapStripSize.width());
    const bool overflow = stripWidth < mapStripSize.width();
    hideGui_->move(area.width() - 110, 10);
    QRect suggestionButton(QPoint(area.width() - 260, 10), suggestion_->size());
    // Reserve space above the maps when the top buttons would cover a card.
    const bool compact = suggestionButton.left() < 20 + stripWidth;
    const int stripY = compact ? hideGui_->geometry().bottom() + 11 : 20;
    const int stripHeight = mapStripSize.height() + (overflow ? header_->horizontalScrollBar()->sizeHint().height() : 0);
    header_->setGeometry(20, stripY, stripWidth, stripHeight);
    viewButtons_->move(std::max(20, std::min(430, area.width() - viewButtons_->width() - 20)),
                       stripY + stripHeight + (overflow ? 8 : 10));
    const int belowActions = viewButtons_->geometry().bottom() + 11;
    clearConfirmation_->move(viewButtons_->pos() + clearAll_->pos() + QPoint(0, 60));
    if (selectedChannel_ >= 0 && !guiHidden_) {
        const QPoint savingPosition = savingOptions_->mapTo(centralWidget(), QPoint());
        const int maxX = std::max(0, area.width() - channelPicker_->width() - 10);
        const int minX = std::min(10, maxX);
        const int maxY = std::max(0, area.height() - channelPicker_->height() - 40);
        const int rightOfSaving = savingPosition.x() + savingOptions_->width() + 20;
        int x = std::clamp(rightOfSaving, minX, maxX);
        int y = savingPosition.y();
        if (rightOfSaving > maxX) {
            const QRect below(QPoint(x, belowActions), channelPicker_->size());
            if (belowActions <= maxY && (!clearConfirmationOpen_ || !below.intersects(clearConfirmation_->geometry())))
                y = belowActions;
            else
                x = std::clamp(savingPosition.x() - channelPicker_->width() - 20, minX, maxX);
        }
        if (QRect(QPoint(x, y), channelPicker_->size()).intersects(hideGui_->geometry()))
            y = hideGui_->geometry().bottom() + 1;
        channelPicker_->move(x, std::clamp(y, 0, maxY));
    }
    channelPicker_->setVisible(!guiHidden_ && selectedChannel_ >= 0);
    const auto fittedPanelPosition = [&](const std::optional<QPoint> &moved, QPoint initial) {
        QPoint position = moved.value_or(initial);
        if (compact && !moved)
            position.setY(std::max(initial.y(), belowActions));
        return QPoint(std::clamp(position.x(), 0, std::max(0, area.width() - 300)),
            std::clamp(position.y(), 0, std::max(0, area.height() - 170)));
    };
    const int panelBottom = area.height() - (compact ? 50 : 8);
    if (panelHeight_ > 0) {
        QPoint position = fittedPanelPosition(editorPosition(), {30, 300});
        const bool mapEditor = !mapFooter_->isHidden();
        const int minimumHeight = mapEditor ? std::max(100, panel_->layout()->minimumSize().height()) : 100;
        const int preferredHeight = panelHeight_ + (mapEditor && editingFullMaterial() ? 72 : 0);
        const int height = std::min(preferredHeight, std::max(minimumHeight, panelBottom - position.y()));
        if (mapEditor)
            position.setY(std::min(position.y(), std::max(0, panelBottom - height)));
        panel_->setGeometry(QRect(position, QSize(300, height)));
    }
    if (channelPicker_->isVisible() && suggestionButton.intersects(channelPicker_->geometry()))
        suggestionButton.moveTop(viewButtons_->y());
    suggestion_->move(suggestionButton.topLeft());
    if (suggestionOpen_) {
        const QPoint position = *suggestionPosition_;
        suggestionPanel_->move(std::clamp(position.x(), 0, std::max(0, area.width() - suggestionPanel_->width())),
            std::clamp(position.y(), 0, std::max(0, area.height() - suggestionPanel_->height())));
    }
    suggestionPanel_->setVisible(suggestionOpen_);
    const int bottom = area.height() - 40;
    controls_->move(area.width() - 455, bottom);
    settings_->move(area.width() - 365, bottom);
    controlsPanel_->move(area.width() - 480, area.height() - 370);
    preferencesPanel_->move(area.width() - 300, area.height() - 320);
    fullScreen_->move(area.width() - 275, bottom);
    restart_->move(area.width() - 165, bottom);
    quit_->move(area.width() - 80, bottom);
    message_->move(20, bottom);
    header_->setVisible(!guiHidden_);
    viewButtons_->setVisible(!guiHidden_);
    clearConfirmation_->setVisible(!guiHidden_ && clearConfirmationOpen_);
    controlsPanel_->setVisible(controlsOpen_);
    preferencesPanel_->setVisible(preferencesOpen_);
    panel_->setVisible(panelHeight_ > 0 && (!guiHidden_ || activeTool_ == Tool::Align));
    if (postPanel_) {
        const QPoint position = fittedPanelPosition(postPosition_, {360, 330});
        postPanel_->setGeometry(QRect(position, QSize(300, std::min(510, panelBottom - position.y()))));
        postPanel_->setVisible(!guiHidden_ && postProcessPanel_);
    }
    hideGui_->raise();
    suggestion_->raise();
    if (channelPicker_->isVisible())
        channelPicker_->raise();
    message_->raise();
    if (browser_->isOpen())
        browser_->raise();
    if (welcome_) {
        welcome_->setGeometry(area);
        welcome_->raise();
    }
}

std::optional<QPoint> &Window::editorPosition()
{
    if (!activeTool_)
        return materialPosition_;
    const Tool tool = *activeTool_;
    return toolPositions_[index(isHeightTool(tool) ? Tool::Height : tool)];
}

bool Window::eventFilter(QObject *object, QEvent *event)
{
    if (object == centralWidget() && event->type() == QEvent::Resize)
        layoutScene();

    if (event->type() == QEvent::Shortcut && welcomeBlocksInput()) {
        const auto *action = qobject_cast<QAction *>(object);
        if (action && action->associatedObjects().contains(this))
            return true;
    }

    if (object == browser_ && event->type() == QEvent::Hide && clipboardCommandsPending_) {
        // The browser's selection callback may start a job after the browser hides.
        QTimer::singleShot(0, this, [this] {
            if (clipboardCommandsPending_)
                checkClipboardCommands();
        });
    }

    if (event->type() == QEvent::MouseButtonPress && !browser_->isOpen() &&
        static_cast<QMouseEvent *>(event)->button() == Qt::LeftButton) {
        if (auto *widget = qobject_cast<QWidget *>(object)) {
            const std::array floatingPanels{panel_, postPanel_, suggestionPanel_, preferencesPanel_, controlsPanel_};
            for (auto *panel : floatingPanels) {
                if (panel && panel->isVisible() && (panel == widget || panel->isAncestorOf(widget))) {
                    panel->raise();
                    break;
                }
            }
        }
    }

    if (object == panel_ || object == postPanel_ || object == suggestionPanel_) {
        auto *panel = static_cast<QWidget *>(object);
        // Input controls handle their own clicks. The panel receives presses over unused space.
        if (event->type() == QEvent::MouseButtonPress) {
            auto *mouse = static_cast<QMouseEvent *>(event);
            if (mouse->button() == Qt::LeftButton) {
                panelDrag_ = mouse->globalPosition().toPoint() - panel->pos();
                draggedPanel_ = panel;
                mouse->accept();
                return true;
            }
        }
        if (draggedPanel_ == panel) {
            if (event->type() == QEvent::MouseMove) {
                auto *mouse = static_cast<QMouseEvent *>(event);
                if (mouse->buttons().testFlag(Qt::LeftButton)) {
                    const auto position = mouse->globalPosition().toPoint() - panelDrag_;
                    if (panel == postPanel_)
                        postPosition_ = position;
                    else if (panel == suggestionPanel_)
                        suggestionPosition_ = position;
                    else
                        editorPosition() = position;
                    layoutScene();
                    mouse->accept();
                    return true;
                }
                draggedPanel_.clear();
            } else if (event->type() == QEvent::MouseButtonRelease
                       && static_cast<QMouseEvent *>(event)->button() == Qt::LeftButton) {
                draggedPanel_.clear();
                event->accept();
                return true;
            } else if (event->type() == QEvent::Hide || event->type() == QEvent::UngrabMouse) {
                draggedPanel_.clear();
            }
        }
    }
    return QMainWindow::eventFilter(object, event);
}

void Window::notify(const QString &text, int milliseconds)
{
    ++messageRevision_;
    message_->setText(text);
    message_->adjustSize();
    message_->setVisible(!text.isEmpty());
    if (milliseconds > 0) {
        QTimer::singleShot(milliseconds, this, [this, revision = messageRevision_] {
            if (messageRevision_ == revision)
                message_->hide();
        });
    }
}

void Window::buildMenus()
{
    auto *menu = new QMenu(settings_);
    settings_->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(settings_, &QPushButton::customContextMenuRequested, this, [this, menu](const QPoint &position) {
        menu->popup(settings_->mapToGlobal(position));
    });
    auto *file = menu->addMenu("Project");
    file->addAction("New Project", QKeySequence(QKeySequence::New), this, &Window::clearProject);
    file->addAction("Load Project…", QKeySequence(QKeySequence::Open), this, &Window::openProject);
    file->addAction("Save Project", QKeySequence(QKeySequence::Save), this, [this] { saveProject(false); });
    file->addAction("Save Project As…", QKeySequence(QKeySequence::SaveAs), this, [this] { saveProject(true); });
    file->addAction("Export All Maps…", this, &Window::exportAll);

    undoAction_ = menu->addAction("Undo", QKeySequence(QKeySequence::Undo), this, [this] { stepHistory(true); });
    redoAction_ = menu->addAction("Redo", QKeySequence(QKeySequence::Redo), this, [this] { stepHistory(false); });
    auto *automation = menu->addMenu("Automation");
    automation->addAction("Run XML File…", this, [this] { commands(false); });
    automation->addAction("Run XML from Clipboard…", this, [this] { commands(true); });
    automation->addAction("Generate Missing Maps", this, &Window::generate);
    menu->addAction("Reset View", preview_, &Preview::resetView);
    menu->addAction("About Materialize", this, [this] {
        const QString renderer = preview_->rendererDescription();
        auto text = QStringLiteral(
            "Native C++ Linux port of Bounding Box Software’s Materialize.\nGNU General Public License v3.");
        if (!renderer.isEmpty())
            text += QStringLiteral("\n\nViewport renderer: %1").arg(renderer);
        QMessageBox::about(this, "Materialize", text);
    });

    for (auto *action : file->actions())
        addAction(action);
    addAction(undoAction_);
    addAction(redoAction_);
}

void Window::setView(View view, QSize referenceSize)
{
    view_ = view;
    preview_->setReferenceSize(referenceSize);
    preview_->setView(view);
    refreshPreview();
}

void Window::showMap(Map map, QSize referenceSize)
{
    closePanel();
    selectedMap_ = map;
    setView(View::Texture, referenceSize);
}

void Window::closePanel(bool keepView)
{
    if (activeTool_ == Tool::Seamless) {
        preview_->setSliderDown(false);
        preview_->setReferenceSize({});
    }
    activeTool_.reset();
    tileSliderDown_ = false;
    liveOverlap_.reset();
    tileComputeCache_.reset();
    normalPreviewCache_.reset();
    heightTargetSize_ = {};
    editorApply_ = nullptr;
    normalReveal_ = nullptr;
    mapFooter_->hide();
    delete std::exchange(normalRevealRow_, nullptr);
    panelHeight_ = 0;
    materialShapes_->hide();
    bypass_->setChecked(false);
    panel_->hide();
    panel_->layout()->setContentsMargins(panelMargins);
    postProcessPanel_ = false;
    if (postPanel_)
        postPanel_->hide();
    preview_->cancelPick();
    preview_->setAlignmentEditor({});
    invalidatePreview();
    draftPreview_.reset();
    if (!keepView && view_ != View::Plane && view_ != View::Texture) {
        preview_->resetModelRotation();
        setView(View::Plane);
    } else {
        refreshPreview();
    }
}

void Window::showMaterialView()
{
    fullMaterialDefaults_ = true;
    appliedPreview_ = revision_.material.preview;
    preview_->setSurfaceProjection({materialDisplacementOffset_, materialView_ != View::Plane});
    materialShapeButtons_->button(int(materialView_))->setChecked(true);
    materialShapes_->show();
    if (view_ == materialView_) {
        preview_->setReferenceSize({});
        refreshPreview();
    } else {
        setView(materialView_);
    }
}

void Window::showFullMaterial()
{
    closePanel(view_ == materialView_ && fullMaterialDefaults_ && activeTool_ != Tool::Seamless);
    showMaterialView();
    panelTitle_->setText("Full Material");
    apply_->parentWidget()->hide();
    panel_->layout()->setContentsMargins(fixedPanelMargins);
    auto *content = new QWidget;
    content->setObjectName("parameters");
    int y = 30 - panelContentTop;
    const auto control = [&](const QString &label, float PreviewSettings::*member, double min, double max,
                             int spacing = 40) {
        placePanelSlider(content, y, label, min, max, revision_.material.preview.*member,
            [this, member](double value) {
                revision_.material.preview.*member = value;
                updateRenderSettings();
            });
        y += spacing;
    };
    control("Metallic Multiplier", &PreviewSettings::metallic, 0, 2);
    control("Smoothness Multiplier", &PreviewSettings::smoothness, 0, 2);
    control("Displacement", &PreviewSettings::parallax, 0, 2);
    auto *algorithm = new QComboBox(content);
    algorithm->setAccessibleName("Parallax Algorithm");
    algorithm->addItems({"Off / Normal Mapping Only", "Basic Parallax", "Steep Parallax",
        "Parallax Occlusion (POM)", "Contact Refinement (CRPM)", "Relief Mapping",
        "Relaxed Cone Step (RCSM)", "Robust Cone Step (2024)", "Silhouette Parallax (SPOM)"});
    const auto &settings = revision_.material.preview;
    algorithm->setCurrentIndex(int(settings.relief));
    const auto strength = placePanelSlider(content, y, "Parallax (0–1)", 0, 1, settings.strength,
        [this, algorithm](double value) {
            auto &s = revision_.material.preview;
            const bool enable = s.strength == 0 && value > 0 && s.relief == Relief::Off;
            s.strength = value;
            if (enable)
                algorithm->setCurrentIndex(int(Relief::Pom));
            else
                updateRenderSettings();
        });
    strength.slider->setToolTip("Adds fine relief to Displacement. Set Displacement to zero to compare techniques.");
    y += 40;
    (new QLabel("Parallax Algorithm", content))->setGeometry(0, y, parameterWidth, 20);
    algorithm->setGeometry(0, y + 20, parameterWidth, 26);
    y += 50;
    auto *status = new QLabel(content);
    status->setGeometry(0, y, parameterWidth, 22);
    status->setText(preview_->reliefStatus());
    auto *timer = new QTimer(status);
    connect(timer, &QTimer::timeout, status, [this, status] {
        const auto text = preview_->reliefStatus();
        status->setToolTip(text);
        status->setText(status->fontMetrics().elidedText(text, Qt::ElideRight, parameterWidth));
    });
    timer->start(200);
    y += 24;
    const auto quality = [&](const QString &name, int minimum, int maximum, float PreviewSettings::*member) {
        auto input = placePanelSlider(content, y, name, minimum, maximum, settings.*member,
            [this, member](double value) {
                revision_.material.preview.*member = value;
                updateRenderSettings();
            }, 1);
        y += 40;
        return input;
    };
    const auto samples = quality("Maximum samples", 8, 128, &PreviewSettings::samples);
    const auto refine = quality("Refinement steps", 1, 16, &PreviewSettings::refinement);
    auto *adaptive = new MaterialCheckBox("Adaptive samples", content);
    adaptive->setChecked(settings.adaptive >= 0.5f);
    adaptive->setGeometry(0, y, parameterWidth, 22);
    connect(adaptive, &QCheckBox::toggled, this, [this](bool enabled) {
        revision_.material.preview.adaptive = enabled;
        updateRenderSettings();
    });
    auto *exportMap = new MaterialCheckBox("Include cone in Export All Maps", content);
    exportMap->setGeometry(0, y + 24, parameterWidth, 22);
    y += 52;
    connect(exportMap, &QCheckBox::toggled, this, [this](bool enabled) { exportCone_ = enabled; });
    const auto refresh = [this, samples, refine, adaptive, exportMap](Relief mode) {
        const bool march = mode != Relief::Off && mode != Relief::Basic;
        samples.slider->setEnabled(march);
        samples.number->setEnabled(march);
        adaptive->setEnabled(march);
        const bool refineHit = mode == Relief::Contact || mode == Relief::Binary ||
            needsCone(mode) || mode == Relief::Shell;
        refine.slider->setEnabled(refineHit);
        refine.number->setEnabled(refineHit);
        exportMap->setEnabled(needsCone(mode) && !revision_.material[Map::Height].isNull());
        exportMap->setChecked(exportMap->isEnabled() && exportCone_);
    };
    refresh(settings.relief);
    connect(algorithm, &QComboBox::currentIndexChanged, this, [this, refresh](int value) {
        revision_.material.preview.relief = Relief(value);
        refresh(Relief(value));
        updateRenderSettings();
    });
    control("Edge Amount", &PreviewSettings::edge, 0, 2);
    control("Ambient Occlusion Power", &PreviewSettings::occlusion, 0, 2);
    auto *lighting = new QWidget(content);
    lighting->setGeometry(0, y, parameterWidth, 160);
    (new QLabel("Light Color", lighting))->setGeometry(0, 0, 130, 20);
    // An opaque auto-filled child splits each plane repaint around the swatch.
    auto *swatch = new QLabel(lighting);
    swatch->setGeometry(170, 25, 100, 100);
    const auto updateSwatch = [this, swatch] {
        const auto &values = revision_.material.preview;
        QPixmap color(swatch->size());
        color.fill(QColor::fromRgbF(values.lightR, values.lightG, values.lightB));
        swatch->setPixmap(color);
    };
    updateSwatch();
    const auto lightSlider = [&](const QString &label, float PreviewSettings::*member, int x, float maximum,
                                 int labelOffset = 0) {
        auto *slider = new MaterialSlider(Qt::Vertical, lighting);
        slider->setAccessibleName(label);
        slider->setProperty("fullWidthHitArea", true);
        slider->setGeometry(x, 25, 30, 100);
        slider->setRange(0, qRound(maximum * fractionalSliderScale));
        slider->setSingleStep(fractionalSliderScale / 100);
        slider->setPageStep(fractionalSliderScale / 10);
        slider->setValue(qRound(revision_.material.preview.*member * fractionalSliderScale));
        auto *name = new QLabel(label, lighting);
        name->setGeometry(x + labelOffset, 130, 60, 20);
        connect(slider, &QSlider::valueChanged, this, [this, member, updateSwatch](int value) {
            revision_.material.preview.*member = value / float(fractionalSliderScale);
            updateSwatch();
            updateRenderSettings();
        });
    };
    lightSlider("R", &PreviewSettings::lightR, 10, 1);
    lightSlider("G", &PreviewSettings::lightG, 40, 1);
    lightSlider("B", &PreviewSettings::lightB, 70, 1);
    lightSlider("Intensity", &PreviewSettings::intensity, 120, 3, -20);
    y += lighting->height();
    control("Texture Tiling X", &PreviewSettings::tilingX, 0.1, 5, 30);
    control("Texture Tiling Y", &PreviewSettings::tilingY, 0.1, 5, 50);
    control("Texture Offset X", &PreviewSettings::offsetX, -1, 1, 30);
    control("Texture Offset Y", &PreviewSettings::offsetY, -1, 1, 50);

    content->setFixedSize(parameterWidth, y);
    setParameterContent(content);
    panelHeight_ = y + panelContentTop + 46;
    layoutScene();
}

void Window::showPostProcess()
{
    postProcessPanel_ = !postProcessPanel_;
    if (postPanel_) {
        layoutScene();
        if (postProcessPanel_)
            postPanel_->raise();
        return;
    }

    postPanel_ = new MaterialPanel(centralWidget());
    postPanel_->setGraphicsEffect(new PanelCache(postPanel_, preview_));
    postPanel_->setObjectName("postProcessPanel");
    auto *outer = new QVBoxLayout(postPanel_);
    outer->setContentsMargins(10, 5, 1, 10);
    outer->setSpacing(6);
    auto *heading = panelHeading("Post Process", postPanel_);
    heading->setFixedSize(parameterWidth, panelTitleHeight);
    heading->setCursor(Qt::SizeAllCursor);
    outer->addWidget(heading, 0, Qt::AlignLeft);

    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto *content = new QWidget;
    content->setObjectName("parameters");
    content->setFixedSize(parameterWidth, 460 - panelContentTop);
    postEnabled_ = new MaterialCheckBox("Enable Post Process", content);
    postEnabled_->setChecked(postSettings_.enabled);
    postEnabled_->setGeometry(0, 30 - panelContentTop, parameterWidth, 20);
    connect(postEnabled_, &QCheckBox::toggled, this, [this](bool enabled) {
        postSettings_.enabled = enabled;
        preview_->setPostProcess(postSettings_);
    });
    int y = 70 - panelContentTop;
    const auto control = [&](const QString &label, float PostProcessSettings::*member, double min, double max,
                             const QString &tip, int spacing = 40) {
        const auto input = placePanelSlider(content, y, label, min, max, postSettings_.*member,
            [this, member](double value) {
                postSettings_.*member = value;
                preview_->setPostProcess(postSettings_);
            });
        input.slider->setToolTip(tip);
        input.number->setToolTip(tip);
        y += spacing;
    };
    control("Bloom Threshold", &PostProcessSettings::threshold, 0, 2,
        "Lower the threshold to include dimmer highlights in bloom and lens flare.");
    control("Bloom Amount", &PostProcessSettings::bloom, 0, 8,
        "Controls the glow around highlights above the bloom threshold.", 60);
    control("Lens Flare Amount", &PostProcessSettings::lensFlare, 0, 4,
        "Controls flare from highlights above the bloom threshold.");
    control("Lens Dirt Amount", &PostProcessSettings::lensDirt, 0, 2,
        "Adds a lens dirt pattern to bloom and lens flare.");
    control("Vignette Amount", &PostProcessSettings::vignette, 0, 1,
        "Darkens the edges of the preview.", 60);
    control("DOF Max Blur", &PostProcessSettings::maxBlur, 0, 16,
        "Controls out-of-focus blur. Set it to zero to turn depth of field off.");
    control("DOF Focal Depth", &PostProcessSettings::focalDepth, 1, 50,
        "Sets the focus distance when Use Auto Focus is off.");
    control("DOF Max Distance", &PostProcessSettings::maxDistance, 5, 200,
        "Lower this to make objects blur sooner as they move away from the focus distance.", 50);
    auto *autofocus = new MaterialCheckBox("Use Auto Focus", content);
    autofocus->setChecked(postSettings_.autofocus);
    autofocus->setGeometry(0, y, 150, 20);
    connect(autofocus, &QCheckBox::toggled, this, [this](bool enabled) {
        postSettings_.autofocus = enabled;
        preview_->setPostProcess(postSettings_);
    });
    scroll->setWidget(content);
    scroll->viewport()->setAutoFillBackground(false);
    content->setAutoFillBackground(false);
    outer->addWidget(scroll, 1);
    auto *close = button("Close");
    close->setFixedWidth(130);
    connect(close, &QPushButton::clicked, this, &Window::showPostProcess);
    auto *footer = new QHBoxLayout;
    footer->setContentsMargins(0, 0, panelMargins.right() - fixedPanelMargins.right(), 0);
    footer->addStretch();
    footer->addWidget(close);
    outer->addLayout(footer);
    layoutScene();
    postPanel_->raise();
}

bool Window::editingFullMaterial() const
{
    return activeTool_ && view_ != View::Texture && activeTool_ != Tool::Seamless;
}

bool Window::hasCurrentMaterialDraft() const
{
    return draftPreview_ && draftPreview_->fullMaterialDraft && draftPreviewRequest_ == requestedPreview_;
}

bool Window::canApplyNormalDraft() const
{
    const bool viewingDraft = !bypass_->isChecked() && (editingFullMaterial() || reveals_[index(Tool::Normal)] < 1);
    const bool baking = previewRequested_ || (runningPreview_ == requestedPreview_ && previewWorker_.future().isValid());
    return viewingDraft && (draftPreview_ || baking);
}

void Window::openTool(Tool tool, bool previewFull)
{
    if (busy_)
        return;
    auto &material = revision_.material;
    auto &heightSettings = material.settings[index(Tool::Height)];
    const bool preferNormal = heightSettings.value("useNormal").toBool();
    if (tool == Tool::Height && isAvailable(material, Tool::NormalHeight) &&
        (preferNormal || !isAvailable(material, tool)))
        tool = Tool::NormalHeight;
    if (!isAvailable(material, tool)) {
        if (previewFull)
            showFullMaterial();
        return;
    }
    if (previewFull && activeTool_ == tool && editingFullMaterial()) {
        panel_->raise();
        return;
    }

    closePanel(previewFull);
    activeTool_ = tool;
    if (tool == Tool::Seamless)
        tileComputeCache_ = std::make_shared<TileComputeCache>();
    if (tool == Tool::Normal)
        normalPreviewCache_ = makeNormalPreviewCache();
    auto &settings = material.settings[index(tool)];
    // Opening an editor updates its saved input choice when the preferred map is unavailable.
    if (isHeightTool(tool)) {
        const bool fromNormal = tool == Tool::NormalHeight;
        const bool preferOriginal = !preferNormal && heightSettings.value("useOriginalDiffuse").toBool();
        const Map source = fromNormal ? Map::Normal : material.diffuseMap(preferOriginal);
        heightSettings.insert("useNormal", fromNormal);
        heightSettings.insert("useOriginalDiffuse", source == Map::Source);
        const Tool other = otherHeightTool(tool);
        alternateHeightDraft_ = parameters(other, material.settings[index(other)]);
        // The Height editor shares render targets across source choices until it closes.
        heightTargetSize_ = material[source].size();
    } else if ((tool == Tool::Metallic || tool == Tool::Smoothness) && material[Map::Diffuse].isNull()) {
        settings.insert("useAdjustedDiffuse", false);
    } else if (tool == Tool::Normal && material[Map::Source].isNull()) {
        settings.insert("UseDiffuse", false);
    } else if (tool == Tool::Occlusion) {
        initializeOcclusionBlend(material);
    }
    draft_ = parameters(tool, settings);
    if (tool == Tool::Align) {
        // Materialize chooses the reference anew on open and keeps the correction controls.
        const auto reference = alignmentMap(material);
        draft_.insert("PreviewMap", QString::fromLatin1(mapInfo(reference).id));
    }
    const Map output = toolInfo(tool).output;
    if (output != Map::Count)
        selectedMap_ = output;
    const bool hasAppliedNormal = tool == Tool::Normal && !material[Map::Normal].isNull();
    if (tool == Tool::Normal)
        toolReveal() = !previewFull && hasAppliedNormal ? 1 : 0;
    if (previewFull) {
        showMaterialView();
    } else if (tool == Tool::Normal) {
        if (view_ == View::Texture) {
            preview_->setReferenceSize({});
            refreshPreview();
        } else {
            setView(View::Texture);
        }
    } else {
        setView(tool == Tool::Seamless ? View::Plane : View::Texture, material.referenceSize());
    }
    rebuildParameters();
    if (!previewFull && !hasAppliedNormal)
        queuePreview();
}

void Window::selectHeightSource(Map source)
{
    const Tool tool = source == Map::Normal ? Tool::NormalHeight : Tool::Height;
    if (activeTool_ == tool && (tool == Tool::NormalHeight ||
        draft_.value("useOriginalDiffuse").toBool() == (source == Map::Source)))
        return;
    preview_->cancelPick();
    if (activeTool_ != tool) {
        auto next = std::move(alternateHeightDraft_);
        for (const auto *key : {"FinalGain", "FinalContrast", "FinalBias", "Invert"})
            next.insert(key, draft_.value(key));
        alternateHeightDraft_ = std::move(draft_);
        draft_ = std::move(next);
        activeTool_ = tool;
    }
    if (tool == Tool::Height) {
        draft_.insert("useOriginalDiffuse", source == Map::Source);
        draft_.insert("useNormal", false);
    }
    rememberToolSettings();
    draftPreview_.reset();
    if (!editingFullMaterial())
        preview_->setView(View::Texture);
    rebuildParameters();
    queuePreview();
}

float &Window::toolReveal()
{
    return reveals_[index(*activeTool_ == Tool::NormalHeight ? Tool::Height : *activeTool_)];
}

void Window::updateTitle()
{
    const QString name = projectPath_.isEmpty() ? QString() : QFileInfo(projectPath_).completeBaseName() + " — ";
    setWindowTitle(name + "Materialize" + (hasUnsavedChanges() ? " *" : ""));
}

void Window::updateRenderSettings()
{
    revision_.id = nextRevision_++;
    appliedPreview_ = revision_.material.preview;
    preview_->setSettings(appliedPreview_);
    updateTitle();
}

void Window::MapCard::setThumbnail(const QImage &map, bool useMipmaps, const QImage &image)
{
    cacheKey = map.cacheKey();
    mipmapped = useMipmaps;
    thumbnail->setPixmap(QPixmap::fromImage(image));
}

void Window::installCardThumbnails(const Material &material, const std::vector<CardThumbnail> &thumbnails)
{
    for (const auto &[map, image] : thumbnails) {
        const auto card = std::ranges::find(cards_, map, &MapCard::map);
        if (card == cards_.end())
            continue;
        const auto displayed = displayedCardMap(material, map);
        card->setThumbnail(material[displayed], material.hasPreviewMipmaps(displayed), image);
    }
}

void Window::refresh()
{
    const auto &material = commandPreview_ ? *commandPreview_ : revision_.material;
    restart_->setEnabled(!busy_);
    header_->setEnabled(!busy_);
    panel_->setEnabled(!busy_);
    preferencesPanel_->setEnabled(!busy_);
    channelPicker_->setEnabled(!busy_);
    for (auto &card : cards_) {
        const Map displayed = displayedCardMap(material, card.map);
        const auto &map = material[displayed];
        const bool mipmapped = material.hasPreviewMipmaps(displayed);
        if (card.cacheKey != map.cacheKey() || card.mipmapped != mipmapped)
            card.setThumbnail(map, mipmapped, mapThumbnail(map, card.thumbnail->size(), mipmapped));
        const bool exists = !map.isNull();
        card.copy->setEnabled(exists);
        card.save->setEnabled(exists);
        card.preview->setEnabled(exists);
        card.clear->setEnabled(exists);
        card.quickSave->setEnabled(exists && !quickSavePaths_[index(card.map)].isEmpty());
        const bool canCreate = card.tool == Tool::Diffuse ? !material[Map::Source].isNull() :
            isAvailable(material, card.tool) || (card.tool == Tool::Height && isAvailable(material, Tool::NormalHeight));
        card.create->setEnabled(canCreate);
        card.previewFull->setEnabled(canCreate || exists);
    }
    flip_->setEnabled(!material[Map::Normal].isNull());
    undoAction_->setEnabled(!busy_ && !undo_.empty());
    redoAction_->setEnabled(!busy_ && !redo_.empty());
    tile_->setEnabled(!busy_ && !material[Map::Height].isNull());
    constexpr std::array alignmentReferences{Map::Source, Map::Height, Map::Metallic, Map::Smoothness,
        Map::Edge, Map::Occlusion};
    align_->setEnabled(!busy_ && std::ranges::any_of(alignmentReferences,
        [&](Map map) { return !material[map].isNull(); }));
    clearAll_->setEnabled(!busy_);
    clearConfirmation_->setEnabled(!busy_);
    saveProperty_->setEnabled(!busy_);
    quickProperty_->setEnabled(!busy_ && !quickSavePaths_[index(Map::Property)].isEmpty());
    if (activeTool_ && !editingFullMaterial() && activeTool_ != Tool::Normal) {
        (editorApply_ ? editorApply_ : apply_)->setEnabled(isAvailable(material, *activeTool_) &&
            !(waitsForPreview(*activeTool_) && previewPending()));
    }
    updateTitle();
    refreshPreview();
}

void Window::refreshPreview()
{
    const auto &original = commandPreview_ ? *commandPreview_ : revision_.material;
    const bool bypassed = bypass_->isChecked();
    const auto &material = !bypassed && draftPreview_ ? draftPreview_->material : original;
    if (activeTool_ == Tool::Normal && editorApply_)
        editorApply_->setEnabled(canApplyNormalDraft());
    else if (editingFullMaterial() && editorApply_)
        editorApply_->setEnabled(!bypassed && hasCurrentMaterialDraft() && isAvailable(original, *activeTool_));
    auto settings = appliedPreview_;
    if (activeTool_ == Tool::Seamless) {
        preview_->setReferenceSize(tileOutputSize(original.referenceSize(), draft_));
        settings.tilingX = settings.tilingY = draft_.value("PreviewTiling").toDouble(1);
        settings.offsetX = draft_.value("PreviewOffsetX").toDouble();
        settings.offsetY = draft_.value("PreviewOffsetY").toDouble();
    } else if (view_ != View::Texture && !fullMaterialDefaults_) {
        settings.tilingX = settings.tilingY = 1;
        settings.offsetX = settings.offsetY = 0;
    }
    preview_->setSettings(settings);
    const float smoothness = fullMaterialDefaults_ ? preview_geometry::flatHeight : 0;
    if (view_ != View::Texture) {
        preview_->showTexture({});
        if (activeTool_ == Tool::Normal) {
            const float reveal = toolReveal();
            const auto &applied = original[Map::Normal];
            const bool split = reveal > 0 && reveal < 1 && material[Map::Normal].cacheKey() != applied.cacheKey();
            preview_->setMaterial(reveal >= 1 ? original : material, smoothness, {},
                split ? std::optional{NormalComparison{applied, reveal, original.hasPreviewMipmaps(Map::Normal)}} : std::nullopt);
        } else if (activeTool_ == Tool::Seamless && liveOverlap_) {
            preview_->setMaterial(original, smoothness, liveOverlap_);
        } else if (activeTool_ == Tool::Seamless && draftPreview_) {
            // Tile Maps displays render targets. Set Maps creates textures with mipmaps for the other views.
            auto tiledPreview = material;
            tiledPreview.useBaseLevelForPreview();
            preview_->setMaterial(tiledPreview, smoothness);
        } else {
            preview_->setMaterial(material, smoothness);
        }
        return;
    }

    preview_->setMaterial(original, smoothness);
    if (!activeTool_ || bypassed) {
        const Map map = displayedCardMap(material, selectedMap_);
        preview_->showTexture(material[map], {}, 1, material.hasPreviewMipmaps(map));
        return;
    }
    const Tool tool = *activeTool_;
    if (tool == Tool::Align) {
        const auto map = alignmentMap(original, draft_.value("PreviewMap").toString());
        if (map == Map::Count)
            return;
        const auto transform = alignmentTransform(draft_);
        if (!usesLegacyAlignment(draft_)) {
            // The original reuses its render targets between preview maps and when the editor reopens.
            if (alignmentTargetSize_.isEmpty())
                alignmentTargetSize_ = original[map].size();
            preview_->showAlignment(original[map], {}, transform, toolReveal(), alignmentTargetSize_,
                original.hasPreviewMipmaps(map));
            return;
        }
        const bool hasAligned = draftPreview_ && !draftPreview_->alignment.corrected.isNull() &&
            map == alignmentMap(draftPreview_->material,
                draftPreview_->material.settings[index(tool)].value("PreviewMap").toString());
        const auto &corrected = hasAligned ? draftPreview_->alignment.corrected : original[map];
        const auto &lens = hasAligned ? draftPreview_->alignment.lens : original[map];
        preview_->showAlignment(corrected, lens, transform, toolReveal());
        return;
    }
    if (isColorEditor(tool)) {
        if (draftPreview_ && draftPreview_->previewField) {
            preview_->showField(draftPreview_->previewField, draft_, toolReveal());
        } else {
            const bool preferSource = tool == Tool::Diffuse || !draft_.value("useAdjustedDiffuse").toBool();
            const Map source = original.diffuseMap(preferSource);
            preview_->showTexture(original[source], {}, 1, original.hasPreviewMipmaps(source));
        }
        return;
    }
    if (tool == Tool::Normal) {
        const auto &saved = original[Map::Normal];
        const Map before = saved.isNull() ? Map::Height : Map::Normal;
        const auto &normal = material[Map::Normal];
        if (!draftPreview_ || normal.cacheKey() == saved.cacheKey() || toolReveal() >= 1) {
            preview_->showTexture(original[before], {}, 1, original.hasPreviewMipmaps(before));
        } else {
            const float reveal = toolReveal();
            preview_->showTexture(normal, reveal > 0 ? original[before] : QImage(), reveal, true);
        }
        return;
    }
    if (tool == Tool::Edge || tool == Tool::Occlusion) {
        if (tool == Tool::Occlusion && partialPreview_)
            preview_->showField(partialPreview_, draft_);
        else if (draftPreview_ && draftPreview_->previewField)
            preview_->showField(draftPreview_->previewField, draft_);
        else
            preview_->showTexture(material[toolInfo(tool).output]);
        return;
    }
    if (isHeightTool(tool)) {
        const Map source = tool == Tool::NormalHeight ? Map::Normal :
            original.diffuseMap(draft_.value("useOriginalDiffuse").toBool());
        if (tool == Tool::NormalHeight && partialPreview_)
            preview_->showField(partialPreview_, draft_, toolReveal(), original[source]);
        else if (draftPreview_ && draftPreview_->previewField)
            preview_->showField(draftPreview_->previewField, draft_, toolReveal(), original[source]);
        else
            preview_->showTexture(original[source], {}, 1, original.hasPreviewMipmaps(source));
        return;
    }
    const Map output = toolInfo(tool).output;
    if (output != Map::Count) {
        const auto &input = original.diffuse();
        const auto &target = draftPreview_ && !draftPreview_->displayPreview.isNull() ?
            draftPreview_->displayPreview : material[output];
        preview_->showTexture(target.isNull() ? input : target, target.isNull() ? QImage() : input, toolReveal());
    } else {
        preview_->showTexture(material.diffuse(), QImage(), 1.0f);
    }
}

void Window::setParameterContent(QWidget *content)
{
    for (auto *slider : content->findChildren<QSlider *>()) {
        const bool tileBake = slider->property("tileBakeSlider").toBool();
        connect(slider, &QSlider::sliderPressed, this, [this, tileBake] {
            if (activeTool_ == Tool::Normal)
                return;
            if (tileBake)
                tileSliderDown_ = true;
            preview_->setSliderDown(true);
        });
        connect(slider, &QSlider::sliderReleased, this, [this, slider, tileBake] {
            const bool needsFullTile = tileBake && std::exchange(tileSliderDown_, false) &&
                activeTool_ == Tool::Seamless &&
                (liveOverlap_ ? liveOverlap_->interactive : runningTilePreview_ || previewRequested_);
            // Keep the last interactive frame visible while the full-size map finishes.
            preview_->setSliderDown(false, !needsFullTile);
            if (needsFullTile && !(liveOverlap_ && previewPending() && !runningTilePreview_))
                queuePreview();
            if (slider->isVisible())
                cancelObsoleteColorPreview();
        });
    }
    parameterArea_->setWidget(content);
}

void Window::showMapEditorActions(const QString &applyLabel)
{
    apply_->parentWidget()->hide();
    panel_->layout()->setContentsMargins(fixedPanelMargins);
    editorApply_ = mapApply_;
    mapApply_->setText(applyLabel);
    previewSettings_->setVisible(editingFullMaterial());
    mapFooter_->show();
}

SliderInput Window::placeParameter(QWidget *content, int y, const QString &label, const char *key, double minimum,
                                   double maximum, double step, double displayScale, bool showLabel)
{
    const double value = draft_.value(key).toDouble() * displayScale;
    return placePanelSlider(content, y, label, std::min(minimum, value), std::max(maximum, value), value,
        [this, name = QString::fromLatin1(key), displayScale](double input) {
            setParameter(name, input / displayScale);
        }, step, showLabel);
}

QWidget *Window::parameterRow(const QString &label, const char *key, double minimum, double maximum,
                              int height, double step)
{
    auto *row = new QWidget;
    row->setFixedHeight(height);
    placeParameter(row, 0, label, key, minimum, maximum, step);
    return row;
}

MaterialSlider *Window::placeRevealControl(QWidget *content, int y, const QString &label, bool updatesPreview)
{
    auto *caption = new QLabel(label, content);
    caption->setAttribute(Qt::WA_TransparentForMouseEvents);
    caption->setGeometry(0, y, parameterWidth, 20);
    auto *reveal = new MaterialSlider(Qt::Horizontal, content);
    reveal->setAccessibleName(label);
    reveal->setEnabled(activeTool_ == Tool::Normal || !editingFullMaterial());
    if (!reveal->isEnabled())
        reveal->setToolTip("Use the map preview to compare the raw textures.");
    reveal->setGeometry(0, y + 15, parameterWidth, 20);
    configureFractionalSlider(reveal, 0, 1, std::clamp(toolReveal(), 0.0f, 1.0f));
    connect(reveal, &QSlider::valueChanged, this, [this, updatesPreview](int position) {
        toolReveal() = float(position) / fractionalSliderScale;
        if (updatesPreview)
            refreshPreview();
    });
    return reveal;
}

void Window::rebuildDiffuseParameters()
{
    panelTitle_->setText("Edit Diffuse");
    showMapEditorActions("Set as Diffuse");

    auto *content = new QWidget;
    content->setObjectName("parameters");
    content->setFixedSize(parameterWidth, 600 - panelContentTop);
    placeRevealControl(content, 30 - panelContentTop, "Diffuse Reveal Slider");
    placeParameter(content, 80 - panelContentTop, "Average Color Blur Size", "AvgColorBlurSize", 5, 100, 1);
    placeParameter(content, 130 - panelContentTop, "Overlay Blur Size", "BlurSize", 5, 100, 1);
    placeParameter(content, 160 - panelContentTop, "Overlay Blur Contrast", "BlurContrast", -1, 1);
    placeParameter(content, 210 - panelContentTop, "Light Mask Power", "LightMaskPow", 0, 1);
    placeParameter(content, 240 - panelContentTop, "Remove Light", "LightPow", 0, 1);
    placeParameter(content, 290 - panelContentTop, "Shadow Mask Power", "DarkMaskPow", 0, 1);
    placeParameter(content, 320 - panelContentTop, "Remove Shadow", "DarkPow", 0, 1);
    placeParameter(content, 370 - panelContentTop, "Hot Spot Removal", "HotSpot", 0, 1);
    placeParameter(content, 400 - panelContentTop, "Dark Spot Removal", "DarkSpot", 0, 1);
    placeParameter(content, 450 - panelContentTop, "Final Contrast", "FinalContrast", -2, 2);
    placeParameter(content, 480 - panelContentTop, "Final Bias", "FinalBias", -0.5, 0.5);
    placeParameter(content, 530 - panelContentTop, "Keep Original Color", "ColorLerp", 0, 1);
    placeParameter(content, 560 - panelContentTop, "Saturation", "Saturation", 0, 1);

    setParameterContent(content);
    panelHeight_ = 650;
    layoutScene();
    refresh();
}

void Window::rebuildPropertyParameters()
{
    const bool metallic = *activeTool_ == Tool::Metallic;
    panelTitle_->setText(metallic ? "Metallic From Diffuse" : "Smoothness From Diffuse");
    showMapEditorActions(metallic ? "Set as Metallic" : "Set as Smoothness");

    auto *content = new QWidget;
    content->setObjectName("parameters");
    auto *layout = new QVBoxLayout(content);
    layout->setContentsMargins(0, 30 - panelContentTop, 0, 0);
    layout->setSpacing(0);
    const auto &maps = revision_.material;
    const bool edited = maps.diffuseMap(!draft_.value("useAdjustedDiffuse").toBool()) == Map::Diffuse;
    draft_.insert("useAdjustedDiffuse", edited);
    auto *sourceRow = new QWidget(content);
    sourceRow->setFixedHeight(30);
    auto *sourceGroup = new QButtonGroup(sourceRow);
    auto *editedSource = new MaterialCheckBox("Use Edited Diffuse", sourceRow);
    auto *originalSource = new MaterialCheckBox("Use Original Diffuse", sourceRow);
    editedSource->setGeometry(0, 0, 140, 20);
    originalSource->setGeometry(150, 0, 130, 20);
    editedSource->setEnabled(!maps[Map::Diffuse].isNull());
    originalSource->setEnabled(!maps[Map::Source].isNull());
    editedSource->setChecked(edited);
    originalSource->setChecked(!edited);
    sourceGroup->addButton(editedSource);
    sourceGroup->addButton(originalSource);
    connect(sourceGroup, &QButtonGroup::buttonClicked, this, [this, editedSource](QAbstractButton *source) {
        const bool edited = source == editedSource;
        if (draft_.value("useAdjustedDiffuse").toBool() == edited)
            return;
        preview_->cancelPick();
        draftPreview_.reset();
        if (!editingFullMaterial())
            preview_->setView(View::Texture);
        setParameter("useAdjustedDiffuse", edited);
        refreshPreview();
    });
    layout->addWidget(sourceRow);

    auto *revealRow = new QWidget(content);
    revealRow->setFixedHeight(40);
    placeRevealControl(revealRow, 0, metallic ? "Metalic Reveal Slider" : "Smoothness Reveal Slider");
    layout->addWidget(revealRow);

    const auto maskControls = [&](int sample) {
        const QString suffix = sample == 0 ? QString() : QString::number(sample);
        const QString colorKey = metallic ? QString("MetalColor") : "SampleColor" + suffix;
        auto *fields = new QWidget;
        fields->setFixedHeight(metallic ? 150 : 110);
        auto *pick = placeButton(fields, "Pick Color", metallic ? QRect(0, 10, 80, 30) : QRect(0, 5, 80, 20));
        auto *swatch = new QLabel(fields);
        swatch->setGeometry(metallic ? QRect(0, 50, 80, 80) : QRect(10, 35, 60, 60));
        swatch->setAccessibleName(metallic ? "Metal color" : "Sample " + suffix + " color");
        const auto showColor = [swatch](QVector4D color) { showSampleColor(swatch, color); };
        showColor(sampleColor(draft_.value(colorKey)));
        connect(pick, &QPushButton::clicked, this, [this, colorKey, suffix, showColor] {
            const auto map = draft_.value("useAdjustedDiffuse").toBool() ? Map::Diffuse : Map::Source;
            pickSampleColor(map, colorKey, "SampleUV" + suffix, showColor);
        });

        constexpr std::array<const char *, 6> labels{"Hue", "Sat", "Lum", "Low", "High", "Smooth"};
        const std::array<QString, 6> keys{"HueWeight" + suffix, "SatWeight" + suffix, "LumWeight" + suffix,
            "MaskLow" + suffix, "MaskHigh" + suffix, "Sample" + suffix + "Smoothness"};
        constexpr std::array metalX{95, 135, 175, 225, 255};
        constexpr std::array sampleX{95, 125, 155, 185, 215, 255};
        const int count = metallic ? int(metalX.size()) : int(sampleX.size());
        for (int i = 0; i < count; ++i) {
            const int x = metallic ? metalX[i] : sampleX[i];
            auto *slider = placeColorSlider(fields, labels[i], x, metallic ? 100 : 70, i == 5);
            slider->setAccessibleName(metallic ? QString(labels[i]) : "Sample " + suffix + " " + labels[i]);
            configureFractionalSlider(slider, 0, 1, draft_.value(keys[i]).toDouble());
            connect(slider, &QSlider::valueChanged, this, [this, key = keys[i]](int position) {
                setParameter(key, double(position) / fractionalSliderScale);
            });
        }
        layout->addWidget(fields);
        return fields;
    };

    if (metallic) {
        maskControls(0);
    } else {
        layout->addWidget(parameterRow("Metal Smoothness", "MetalSmoothness", 0, 1));
        std::array<QCheckBox *, 2> enabled, isolated;
        std::array<QWidget *, 2> controls;
        for (int i = 0; i < 2; ++i) {
            const QString suffix = QString::number(i + 1);
            auto *row = new QWidget;
            row->setFixedHeight(30);
            enabled[i] = new MaterialCheckBox("Use Color Sample " + suffix, row);
            isolated[i] = new MaterialCheckBox("Isolate Mask", row);
            enabled[i]->setGeometry(0, 0, 150, 20);
            isolated[i]->setGeometry(180, 0, 100, 20);
            enabled[i]->setObjectName("UseSample" + suffix);
            isolated[i]->setObjectName("IsolateSample" + suffix);
            enabled[i]->setChecked(draft_.value(enabled[i]->objectName()).toBool());
            const bool isolate = enabled[i]->isChecked() && draft_.value(isolated[i]->objectName()).toBool() &&
                (i == 0 || !isolated[0]->isChecked());
            isolated[i]->setChecked(isolate);
            draft_.insert(isolated[i]->objectName(), isolate);
            layout->addWidget(row);
            controls[i] = maskControls(i + 1);
        }
        const auto updateLayout = [this, content, enabled, isolated, controls] {
            panelHeight_ = 490;
            for (int i = 0; i < 2; ++i) {
                const bool visible = enabled[i]->isChecked();
                isolated[i]->setVisible(visible);
                controls[i]->setVisible(visible);
                if (visible)
                    panelHeight_ += 110;
            }
            content->setFixedSize(parameterWidth, panelHeight_ - 40 - panelContentTop);
            layoutScene();
        };
        updateLayout();
        for (int i = 0; i < 2; ++i) {
            connect(enabled[i], &QCheckBox::toggled, this, [this, enabled, isolated, updateLayout, i](bool checked) {
                if (!checked)
                    isolated[i]->setChecked(false);
                setParameter(enabled[i]->objectName(), checked);
                updateLayout();
            });
            connect(isolated[i], &QCheckBox::toggled, this, [this, isolated, i](bool checked) {
                if (checked)
                    isolated[1 - i]->setChecked(false);
                setParameter(isolated[i]->objectName(), checked);
            });
        }
        layout->addWidget(parameterRow("Base Smoothness", "BaseSmoothness", 0, 1));
    }
    layout->addWidget(parameterRow(metallic ? "Blur Size" : "Sample Blur Size", "BlurSize", 0, 100, 40, 1));
    layout->addWidget(parameterRow(metallic ? "Overlay Blur Size" : "High Pass Blur Size",
        "OverlayBlurSize", 10, 100, 40, 1));
    layout->addWidget(parameterRow("High Pass Overlay", "BlurOverlay", -10, 10));
    layout->addWidget(parameterRow("Final Contrast", "FinalContrast", -2, 2));
    layout->addWidget(parameterRow("Final Bias", "FinalBias", -0.5, 0.5, 50));

    setParameterContent(content);
    if (metallic) {
        panelHeight_ = 500;
        content->setFixedSize(parameterWidth, panelHeight_ - 40 - panelContentTop);
    }
    layoutScene();
    refresh();
}

void Window::rebuildHeightParameters()
{
    const bool fromNormal = *activeTool_ == Tool::NormalHeight;
    const bool showInvert = draft_.value("Invert").toBool();
    const Map source = fromNormal ? Map::Normal :
        draft_.value("useOriginalDiffuse").toBool() ? Map::Source : Map::Diffuse;
    panelTitle_->setText("Height From Diffuse");
    showMapEditorActions("Set as Height Map");

    auto *content = new QWidget;
    content->setObjectName("parameters");
    auto *layout = new QVBoxLayout(content);
    layout->setContentsMargins(0, 30 - panelContentTop, 0, 0);
    layout->setSpacing(0);

    auto *sourceRow = new QWidget(content);
    sourceRow->setFixedHeight(30);
    auto *sourceGroup = new QButtonGroup(sourceRow);
    const auto addSource = [&](const char *label, Map map, int x, int width) {
        auto *choice = new MaterialCheckBox(QString::fromLatin1(label), sourceRow);
        choice->setGeometry(x, 0, width, 20);
        choice->setEnabled(!revision_.material[map].isNull());
        choice->setChecked(source == map);
        sourceGroup->addButton(choice);
        connect(choice, &QCheckBox::clicked, this, [this, map](bool checked) {
            if (checked)
                selectHeightSource(map);
        });
    };
    addSource("Diffuse", Map::Diffuse, 0, 80);
    addSource("Original Diffuse", Map::Source, 80, 120);
    addSource("Normal", Map::Normal, 210, 70);
    layout->addWidget(sourceRow);

    auto *revealRow = new QWidget(content);
    revealRow->setFixedHeight(40);
    placeRevealControl(revealRow, 0, "Height Reveal Slider");
    layout->addWidget(revealRow);

    if (fromNormal) {
        layout->addWidget(parameterRow("Sample Spread", "Spread", 10, 200));
        layout->addWidget(parameterRow("Sample Spread Boost", "SpreadBoost", 1, 5));
    } else {
        constexpr std::array<FrequencyPreset, 3> weightPresets = {{{"Default", {0.15, 0.19, 0.3, 0.5, 0.7, 0.9, 1}},
            {"Details", {0.7, 0.4, 0.3, 0.5, 0.8, 0.9, 0.7}}, {"Displace", {0.02, 0.03, 0.1, 0.35, 0.7, 0.9, 1}}}};
        constexpr std::array<FrequencyPreset, 3> contrastPresets = {{{"Default", {1, 1, 1, 1, 1, 1, 1}},
            {"Cracks", {1, 1, 1, 1, -0.2, -2, -4}}, {"Funky", {-3, -1.2, 0.3, 1.3, 2, 2.5, 2}}}};
        const auto changed = [this](const QString &key, double value) { setParameter(key, value); };
        const auto selectPreset = [this](const QJsonObject &values, int) { applyFrequencyPreset(values); };
        layout->addWidget(frequencyEqualizer("Frequency Weight Equalizer", "Weight", weightPresets, 0, 1, 80,
            draft_, changed, selectPreset));
        layout->addWidget(frequencyEqualizer("Frequency Contrast Equalizer", "Contrast", contrastPresets, -5, 5, 80,
            draft_, changed, selectPreset));

        std::array<QCheckBox *, 2> enabled, isolated;
        std::array<QWidget *, 2> controls;
        for (int i = 0; i < 2; ++i) {
            const QString sample = QString::number(i + 1);
            const QString useKey = "UseSample" + sample;
            const QString isolateKey = "IsolateSample" + sample;
            auto *header = new QWidget;
            header->setFixedHeight(30);
            enabled[i] = new MaterialCheckBox("Use Color Sample " + sample, header);
            enabled[i]->setGeometry(0, 0, 150, 20);
            enabled[i]->setObjectName(useKey);
            enabled[i]->setChecked(draft_.value(useKey).toBool());
            isolated[i] = new MaterialCheckBox("Isolate Mask", header);
            isolated[i]->setGeometry(180, 0, 100, 20);
            isolated[i]->setObjectName(isolateKey);
            const bool isolate = enabled[i]->isChecked() && draft_.value(isolateKey).toBool() &&
                (i == 0 || !isolated[0]->isChecked());
            isolated[i]->setChecked(isolate);
            draft_.insert(isolateKey, isolate);
            layout->addWidget(header);

            auto *sampleControls = new QWidget;
            sampleControls->setFixedHeight(110);
            controls[i] = sampleControls;
            auto *pick = placeButton(sampleControls, "Pick Color", {0, 5, 80, 20});
            auto *swatch = placeButton(sampleControls, {}, {10, 35, 60, 60});
            swatch->setAccessibleName("Sample " + sample + " color");
            const QString colorKey = "SampleColor" + sample;
            const auto showColor = [swatch](QVector4D color) { showSampleColor(swatch, color); };
            showColor(sampleColor(draft_.value(colorKey)));
            const auto setColor = [this, colorKey, showColor](QVector4D color) {
                const auto setting = sampleColorSetting(color);
                if (draft_.value(colorKey) == setting)
                    return;
                showColor(color);
                setParameter(colorKey, setting);
            };
            connect(swatch, &QPushButton::clicked, this, [this, colorKey, setColor] {
                const auto color = QColorDialog::getColor(swatchColor(sampleColor(draft_.value(colorKey))), this);
                if (color.isValid())
                    setColor({color.redF(), color.greenF(), color.blueF(), color.alphaF()});
            });
            connect(pick, &QPushButton::clicked, this, [this, sample, colorKey, showColor] {
                const Map map = draft_.value("useOriginalDiffuse").toBool() ? Map::Source : Map::Diffuse;
                pickSampleColor(map, colorKey, "SampleUV" + sample, showColor);
            });
            const std::array<QString, 6> keys{"HueWeight" + sample, "SatWeight" + sample, "LumWeight" + sample,
                "MaskLow" + sample, "MaskHigh" + sample, "Sample" + sample + "Height"};
            constexpr std::array<const char *, 6> labels{"Hue", "Sat", "Lum", "Low", "High", "Height"};
            constexpr std::array positions{95, 125, 155, 185, 215, 255};
            for (int field = 0; field < int(keys.size()); ++field) {
                auto *slider = placeColorSlider(sampleControls, labels[field], positions[field], 70, field == 5);
                slider->setAccessibleName("Sample " + sample + " " + labels[field]);
                const auto &key = keys[field];
                configureFractionalSlider(slider, 0, 1, std::max(0.0, draft_.value(key).toDouble()));
                connect(slider, &QSlider::valueChanged, this, [this, key](int position) {
                    setParameter(key, double(position) / fractionalSliderScale);
                });
            }
            layout->addWidget(sampleControls);
        }
        auto *blend = parameterRow("Sample Blend", "SampleBlend", 0, 1);
        layout->addWidget(blend);
        const auto updateSamples = [this, content, enabled, isolated, controls, blend, showInvert] {
            const int count = int(enabled[0]->isChecked()) + int(enabled[1]->isChecked());
            for (int i = 0; i < 2; ++i) {
                isolated[i]->setVisible(enabled[i]->isChecked());
                controls[i]->setVisible(enabled[i]->isChecked());
            }
            blend->setVisible(count > 0);
            panelHeight_ = 590 + count * 110 + (count > 0 ? 40 : 0) + (showInvert ? 30 : 0);
            content->setFixedSize(parameterWidth, panelHeight_ - 40 - panelContentTop);
            layoutScene();
        };
        for (int i = 0; i < 2; ++i) {
            connect(enabled[i], &QCheckBox::toggled, this, [this, i, enabled, isolated, updateSamples](bool use) {
                if (!use) {
                    preview_->cancelPick();
                    const QSignalBlocker blocker(isolated[i]);
                    isolated[i]->setChecked(false);
                    draft_.insert(isolated[i]->objectName(), false);
                }
                setParameter(enabled[i]->objectName(), use);
                updateSamples();
            });
            connect(isolated[i], &QCheckBox::toggled, this, [this, i, isolated](bool isolate) {
                if (isolate) {
                    const QSignalBlocker blocker(isolated[1 - i]);
                    isolated[1 - i]->setChecked(false);
                    draft_.insert(isolated[1 - i]->objectName(), false);
                }
                setParameter(isolated[i]->objectName(), isolate);
            });
        }
        updateSamples();
    }

    if (showInvert) {
        auto *invert = new MaterialCheckBox("Invert height");
        invert->setFixedHeight(30);
        invert->setChecked(true);
        connect(invert, &QCheckBox::toggled, this, [this](bool checked) { setParameter("Invert", checked); });
        layout->addWidget(invert);
    }
    layout->addWidget(parameterRow("Final Gain", "FinalGain", -0.5, 0.5));
    layout->addWidget(parameterRow("Final Contrast", "FinalContrast", -10, 10));
    layout->addWidget(parameterRow("Final Bias", "FinalBias", -1, 1, 50));
    layout->addStretch();
    setParameterContent(content);
    if (fromNormal) {
        panelHeight_ = 590;
        content->setFixedSize(parameterWidth, panelHeight_ - 40 - panelContentTop);
    }
    layoutScene();
    refresh();
}

void Window::rebuildNormalParameters()
{
    panelTitle_->setText("Normal From Height");
    showMapEditorActions("Set as Normal Map");

    auto *content = new QWidget;
    content->setObjectName("parameters");
    constexpr int normalControlsTop = 65;
    content->setFixedSize(parameterWidth, 580 - normalControlsTop);

    const auto caption = [content](const QString &text, int y) {
        auto *label = new QLabel(text, content);
        label->setAttribute(Qt::WA_TransparentForMouseEvents);
        label->setGeometry(0, y - normalControlsTop, parameterWidth, 20);
    };

    placeParameter(content, 70 - normalControlsTop, "Pre Contrast", "Blur0Contrast", 0, 50);
    constexpr std::array<FrequencyPreset, 4> presets = {{{"Default", {0.3, 0.35, 0.5, 0.8, 1, 0.95, 0.8}},
        {"Smooth", {0.1, 0.15, 0.25, 0.6, 0.9, 1, 1}}, {"Crisp", {1, 0.9, 0.6, 0.4, 0.25, 0.15, 0.1}},
        {"Mids", {0.15, 0.5, 0.85, 1, 0.85, 0.5, 0.15}}}};
    auto *equalizer = frequencyEqualizer("Frequency Equalizer", "Weight", presets, 0, 1, 100, draft_,
        [this](const QString &key, double value) { setParameter(key, value); },
        [this](const QJsonObject &values, int) { applyFrequencyPreset(values); });
    equalizer->setParent(content);
    equalizer->setGeometry(0, 120 - normalControlsTop, parameterWidth, equalizer->height());
    caption("Angular Intensity", 270);
    placeParameter(content, 295 - normalControlsTop, "Angular Intensity", "AngularIntensity", 0, 1, 0.01, 1, false);
    caption("Angularity Amount", 320);
    placeParameter(content, 345 - normalControlsTop, "Angularity Amount", "Angularity", 0, 1, 0.01, 1, false);

    auto *useDiffuse = new MaterialCheckBox("Shape from Diffuse (unchecked uses Height)", content);
    useDiffuse->setGeometry(0, 375 - normalControlsTop, parameterWidth, 22);
    useDiffuse->setEnabled(!revision_.material[Map::Source].isNull());
    useDiffuse->setChecked(draft_.value("UseDiffuse").toBool());
    connect(useDiffuse, &QCheckBox::toggled, this, [this](bool checked) { setParameter("UseDiffuse", checked); });

    caption("Shape Recognition, Rotation, Spread, Bias", 405);
    placeParameter(content, 435 - normalControlsTop, "Shape Recognition", "ShapeRecognition", 0, 1, 0.01, 1, false);
    placeParameter(content, 460 - normalControlsTop, "Rotation", "LightRotation", -3.14, 3.14, 0.01,
        std::numbers::pi / 180, false);
    placeParameter(content, 485 - normalControlsTop, "Spread", "SlopeBlur", 5, 100, 1, 1, false);
    placeParameter(content, 510 - normalControlsTop, "Bias", "ShapeBias", 0, 1, 0.01, 1, false);
    placeParameter(content, 540 - normalControlsTop, "Final Contrast", "FinalContrast", 0, 10);

    setParameterContent(content);
    auto *panelLayout = static_cast<QVBoxLayout *>(panel_->layout());
    normalRevealRow_ = new QWidget(panel_);
    normalRevealRow_->setFixedSize(parameterWidth, 36);
    normalReveal_ = placeRevealControl(normalRevealRow_, 0, "Normal Reveal Slider", false);
    normalReveal_->setToolTip(editingFullMaterial() ?
        "Left shows the draft normal. Right shows the applied normal in the full material." :
        "Left shows the draft. Right shows the applied map or the source height.");
    connect(normalReveal_, &QSlider::valueChanged, this, [this] {
        if (toolReveal() < 1 && !draftPreview_ && !previewPending())
            queuePreview(false);
        refreshPreview();
    });
    panelLayout->insertWidget(panelLayout->indexOf(parameterArea_), normalRevealRow_, 0, Qt::AlignLeft);

    panelHeight_ = 636;
    layoutScene();
    refresh();
}

void Window::rebuildEdgeParameters()
{
    panelTitle_->setText("Edge from Normal");
    showMapEditorActions("Set as Edge Map");

    auto *content = new QWidget;
    content->setObjectName("parameters");
    content->setFixedSize(parameterWidth, 470 - panelContentTop);

    struct Level {
        int y;
        const char *label;
        const char *key;
        double minimum, maximum;
    };
    static constexpr std::array levels = {
        Level{30, "Pre Contrast", "Blur0Contrast", 0, 5},
        Level{230, "Edge Amount", "EdgeAmount", 0, 1},
        Level{270, "Crevice Amount", "CreviceAmount", 0, 1},
        Level{310, "Pinch", "Pinch", 0.1, 10},
        Level{350, "Pillow", "Pillow", 0.1, 5},
        Level{390, "Final Contrast", "FinalContrast", 0.1, 30},
        Level{430, "Final Bias", "FinalBias", -1, 1}
    };
    std::array<SliderInput, levels.size()> inputs;
    for (std::size_t i = 0; i < levels.size(); ++i) {
        const auto &[y, label, key, minimum, maximum] = levels[i];
        inputs[i] = placeParameter(content, y - panelContentTop, label, key, minimum, maximum);
    }
    constexpr std::array<FrequencyPreset, 4> presets = {{{"Default", {1, 0.5, 0.3, 0.5, 0.7, 0.7, 0.3}},
        {"Displace", {0.1, 0.15, 0.25, 0.45, 0.75, 0.95, 1}},
        {"Soft", {0.15, 0.4, 0.7, 0.9, 1, 0.9, 0.7}}, {"Tight", {1, 0.45, 0.25, 0.18, 0.15, 0.13, 0.1}}}};
    auto *equalizer = frequencyEqualizer("Frequency Equalizer", "Weight", presets, 0, 1, 100, draft_,
        [this](const QString &key, double value) { setParameter(key, value); }, [this, inputs](QJsonObject values, int preset) {
            constexpr std::array<std::array<double, levels.size()>, 4> shape = {{
                {1, 1, 1, 1, 1, 2, 0}, {3, 1, 1, 1, 1, 5, -0.2},
                {1, 1, 1, 1, 1, 4, 0}, {1, 1, 1, 1.5, 1, 2, 0}
            }};
            for (std::size_t i = 0; i < levels.size(); ++i) {
                const auto &[slider, number] = inputs[i];
                const auto &level = levels[i];
                const double value = shape[preset][i];
                const QSignalBlocker blockSlider(slider), blockNumber(number);
                slider->setRange(qRound(level.minimum * fractionalSliderScale),
                    qRound(level.maximum * fractionalSliderScale));
                number->setRange(level.minimum, level.maximum);
                slider->setValue(qRound(value * fractionalSliderScale));
                number->setValue(value);
                values.insert(level.key, value);
            }
            applyFrequencyPreset(values);
        });
    equalizer->setParent(content);
    equalizer->setGeometry(0, 80 - panelContentTop, parameterWidth, equalizer->height());
    QWidget *previous = inputs.front().number;
    for (auto *control : equalizer->findChildren<QWidget *>(Qt::FindDirectChildrenOnly)) {
        if (control->focusPolicy() != Qt::NoFocus) {
            QWidget::setTabOrder(previous, control);
            previous = control;
        }
    }
    setParameterContent(content);
    panelHeight_ = 520;
    layoutScene();
    refresh();
}

void Window::rebuildOcclusionParameters()
{
    panelTitle_->setText("Normal + Depth to AO");
    showMapEditorActions("Set as AO Map");

    auto *content = new QWidget;
    content->setObjectName("parameters");
    content->setFixedSize(parameterWidth, 230 - panelContentTop);
    placeParameter(content, 30 - panelContentTop, "AO pixel Spread", "Spread", 10, 100);
    placeParameter(content, 70 - panelContentTop, "Pixel Depth", "Depth", 0, 256);
    placeParameter(content, 110 - panelContentTop, "Blend Normal AO and Depth AO", "Blend", 0, 1);
    placeParameter(content, 150 - panelContentTop, "AO Power", "FinalContrast", 0.1, 10);
    placeParameter(content, 190 - panelContentTop, "AO Bias", "FinalBias", -1, 1);

    setParameterContent(content);
    panelHeight_ = 280;
    layoutScene();
    refresh();
}

void Window::rebuildTilingParameters()
{
    panelTitle_->setText("Tiling Texture Maker");
    apply_->parentWidget()->hide();
    panel_->layout()->setContentsMargins(fixedPanelMargins);

    const bool splat = draft_.value("Technique") == "Splat";
    panelHeight_ = splat ? 610 : 490;
    auto *content = new QWidget;
    content->setObjectName("parameters");
    content->setFixedSize(parameterWidth, panelHeight_ - 10 - panelContentTop);

    auto *techniqueGroup = new QButtonGroup(content);
    auto *overlapChoice = new MaterialCheckBox("Technique Overlap", content);
    auto *splatChoice = new MaterialCheckBox("Technique Splat", content);
    overlapChoice->setGeometry(0, 30 - panelContentTop, 130, 20);
    splatChoice->setGeometry(150, 30 - panelContentTop, 130, 20);
    techniqueGroup->addButton(overlapChoice);
    techniqueGroup->addButton(splatChoice);
    (splat ? splatChoice : overlapChoice)->setChecked(true);
    connect(techniqueGroup, &QButtonGroup::buttonClicked, this, [this, splatChoice, splat](QAbstractButton *choice) {
        if ((choice == splatChoice) != splat)
            setParameter("Technique", choice == splatChoice ? "Splat" : "Overlap");
    });
    constexpr std::array<const char *, 4> sizes{"512", "1024", "2048", "4096"};
    for (int axis = 0; axis < 2; ++axis) {
        const int x = 150 * axis;
        const QString key = axis == 0 ? "SizeX" : "SizeY";
        const QString label = axis == 0 ? "New Texture Size X" : "New Texture Size Y";
        (new QLabel(label, content))->setGeometry(x, 70 - panelContentTop, 130, 20);
        auto *group = new QButtonGroup(content);
        for (int i = 0; i < int(sizes.size()); ++i) {
            auto *size = placeButton(content, sizes[i], {x + 60 * (i % 2), 100 + 25 * (i / 2) - panelContentTop, 60, 25});
            size->setProperty("textureSize", true);
            size->setAccessibleName(label + ' ' + size->text());
            size->setCheckable(true);
            group->addButton(size);
            size->setChecked(draft_.value(key) == size->text());
        }
        connect(group, &QButtonGroup::buttonClicked, this, [this, key](QAbstractButton *size) {
            if (draft_.value(key) != size->text())
                setParameter(key, size->text());
        });
    }
    const auto bakeSlider = [&](int y, const QString &label, const char *key, double min, double max) {
        auto *slider = placeParameter(content, y - panelContentTop, label, key, min, max).slider;
        slider->setProperty("tileBakeSlider", true);
    };
    bakeSlider(170, "Edge Falloff", "Falloff", 0.01, 1);
    if (splat) {
        bakeSlider(210, "Splat Rotation", "SplatRotation", 0, 1);
        bakeSlider(250, "Splat Random Rotation", "SplatRotationRandom", 0, 1);
        bakeSlider(290, "Splat Scale", "SplatScale", 0.5, 2);
        bakeSlider(330, "Splat Wooble Amount", "SplatWobble", 0, 1);
        bakeSlider(370, "Splat Randomize", "SplatRandomize", 0, 1);
    } else {
        bakeSlider(210, "Overlap X", "OverlapX", 0, 1);
        bakeSlider(250, "Overlap Y", "OverlapY", 0, 1);
    }

    const int previewY = (splat ? 420 : 300) - panelContentTop;
    (new QLabel("Tiling Test Variables", content))->setGeometry(0, previewY, 150, 20);
    placeParameter(content, previewY + 30, "Texture Tiling", "PreviewTiling", 0.1, 5);
    placeParameter(content, previewY + 70, "Texture Offset X", "PreviewOffsetX", -1, 1);
    placeParameter(content, previewY + 110, "Texture Offset Y", "PreviewOffsetY", -1, 1);

    editorApply_ = placeButton(content, "Set Maps", {150, previewY + 150, 130, 30});
    connect(editorApply_, &QPushButton::clicked, this, &Window::applyTool);
    setParameterContent(content);
    layoutScene();
    refresh();
}

void Window::rebuildAlignmentParameters()
{
    panelTitle_->setText("Texture Alignment Adjuster");
    apply_->parentWidget()->hide();
    panel_->layout()->setContentsMargins(fixedPanelMargins);

    auto *content = new QWidget;
    content->setObjectName("parameters");
    content->setFixedSize(parameterWidth, 420 - panelContentTop);
    auto *reveal = placeRevealControl(content, 30 - panelContentTop, "Alignment Reveal Slider");
    (new QLabel("Preview Map", content))->setGeometry(0, 70 - panelContentTop, 250, 20);
    struct Choice {
        Map map;
        const char *label;
        int x, y;
    };
    constexpr std::array choices{
        Choice{Map::Source, "Original Diffuse Map", 0, 0}, Choice{Map::Diffuse, "Diffuse Map", 150, 0},
        Choice{Map::Height, "Height Map", 0, 40},
        Choice{Map::Metallic, "Metallic Map", 0, 80}, Choice{Map::Smoothness, "Smoothness Map", 150, 80},
        Choice{Map::Edge, "Edge Map", 0, 120}, Choice{Map::Occlusion, "AO Map", 150, 120}};
    for (const auto &choice : choices) {
        auto *select = placeButton(content, choice.label, {choice.x, 100 + choice.y - panelContentTop, 130, 30});
        select->setEnabled(!revision_.material[choice.map].isNull());
        connect(select, &QPushButton::clicked, this, [this, map = choice.map] {
            setParameter("PreviewMap", QString::fromLatin1(mapInfo(map).id));
        });
    }
    const std::array sliders{reveal,
        placeParameter(content, 260 - panelContentTop, "Lens Distort Correction", "Lens", -1, 1).slider,
        placeParameter(content, 300 - panelContentTop, "Perspective Correction X", "PerspectiveX", -5, 5).slider,
        placeParameter(content, 340 - panelContentTop, "Perspective Correction Y", "PerspectiveY", -5, 5).slider};
    for (auto *slider : sliders) {
        slider->setFineAdjustmentEnabled(true);
        slider->setToolTip("Hold Shift while dragging for finer adjustment.");
    }

    static constexpr std::array<const char *, 4> points{"TopLeft", "TopRight", "BottomLeft", "BottomRight"};
    auto *reset = placeButton(content, "Reset Points", {0, 390 - panelContentTop, 85, 30});
    reset->setToolTip("Return the four alignment handles to the image corners.");
    connect(reset, &QPushButton::clicked, this, [this] {
        const auto defaults = parameters(Tool::Align);
        if (alignmentCorners(draft_) == alignmentCorners(defaults)) {
            notify("Corner points are already at their defaults.", 3000);
            return;
        }
        for (const auto *point : points) {
            const auto key = QString::fromLatin1(point);
            draft_.insert(key + 'X', defaults.value(key + 'X'));
            draft_.insert(key + 'Y', defaults.value(key + 'Y'));
        }
        rememberToolSettings();
        queuePreview();
        notify("Corner points reset.", 3000);
    });
    auto *resetAll = placeButton(content, "Reset All", {95, 390 - panelContentTop, 80, 30});
    resetAll->setToolTip("Restore all alignment controls to their defaults.");
    connect(resetAll, &QPushButton::clicked, this, [this] {
        if (activeTool_ != Tool::Align || busy_)
            return;
        invalidatePreview();
        draftPreview_.reset();
        draft_ = parameters(Tool::Align);
        toolReveal() = defaultReveal;
        alignmentTargetSize_ = {};
        rememberToolSettings();
        preview_->setView(View::Texture);
        rebuildAlignmentParameters();
        notify("Alignment controls reset.", 3000);
    }, Qt::QueuedConnection);
    editorApply_ = placeButton(content, "Set All Maps", {185, 390 - panelContentTop, 95, 30});
    connect(editorApply_, &QPushButton::clicked, this, &Window::applyTool);

    preview_->setAlignmentEditor([this](int corner, QVector2D movement) {
        if (busy_ || activeTool_ != Tool::Align)
            return;
        const auto key = QString::fromLatin1(points[corner]);
        const auto point = alignmentCorners(draft_)[corner] + movement;
        draft_.insert(key + 'X', std::clamp(point.x(), -1.0f, 2.0f));
        draft_.insert(key + 'Y', std::clamp(point.y(), -1.0f, 2.0f));
        rememberToolSettings();
        queuePreview();
    });
    setParameterContent(content);
    panelHeight_ = 430;
    layoutScene();
    refresh();
}

void Window::rebuildParameters()
{
    preview_->cancelPick();
    editorApply_ = nullptr;
    if (*activeTool_ == Tool::Diffuse) {
        rebuildDiffuseParameters();
        return;
    }
    if (*activeTool_ == Tool::Metallic || *activeTool_ == Tool::Smoothness) {
        rebuildPropertyParameters();
        return;
    }
    if (isHeightTool(*activeTool_)) {
        rebuildHeightParameters();
        return;
    }
    if (*activeTool_ == Tool::Normal) {
        rebuildNormalParameters();
        return;
    }
    if (*activeTool_ == Tool::Edge) {
        rebuildEdgeParameters();
        return;
    }
    if (*activeTool_ == Tool::Occlusion) {
        rebuildOcclusionParameters();
        return;
    }
    if (*activeTool_ == Tool::Seamless) {
        rebuildTilingParameters();
        return;
    }
    if (*activeTool_ == Tool::Align) {
        rebuildAlignmentParameters();
        return;
    }
    auto *content = new QWidget;
    content->setObjectName("parameters");
    auto *form = new QFormLayout(content);
    form->setContentsMargins(2, 4, 5, 7);
    form->setHorizontalSpacing(8);
    form->setVerticalSpacing(7);
    form->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    const Tool tool = *activeTool_;
    const auto &info = toolInfo(tool);
    const auto titles = std::array<const char *, index(Tool::Count)>{
        "Edit Diffuse", "Height From Diffuse", "Height From Diffuse", "Normal From Height",
        "Metallic From Diffuse", "Smoothness From Diffuse", "Roughness From Smoothness",
        "Edge from Normal", "Normal + Depth to AO", "Tiling Texture Maker", "Adjust Alignment", "Property Map"};
    const auto buttons = std::array<const char *, index(Tool::Count)>{
        "Set as Diffuse", "Set as Height Map", "Set as Height Map", "Set as Normal Map",
        "Set as Metallic", "Set as Smoothness", "Set as Roughness", "Set as Edge Map",
        "Set as AO Map", "Set Maps", "Set Maps", "Set as Property Map"};
    panelTitle_->setText(titles[index(tool)]);
    apply_->setText(buttons[index(tool)]);
    apply_->parentWidget()->show();
    if (info.output != Map::Count) {
        form->addRow(sliderControl("Reveal", 0, 1, 0.01, toolReveal(), [this](double value) {
            toolReveal() = value;
            refreshPreview();
        }));
    }
    for (const auto &p : info.parameters) {
        const auto value = draft_.value(p.key);
        if (p.initial.isBool()) {
            auto *check = new MaterialCheckBox(p.label);
            check->setChecked(value.toBool());
            connect(check, &QCheckBox::toggled, this, [this, key = p.key](bool checked) {
                setParameter(key, checked);
            });
            form->addRow(check);
        } else if (!p.choices.isEmpty()) {
            auto *choices = new QComboBox;
            choices->addItems(p.choices);
            choices->setCurrentText(value.toString());
            connect(choices, &QComboBox::currentTextChanged, this, [this, key = p.key](const QString &choice) {
                setParameter(key, choice);
            });
            form->addRow(p.label, choices);
        } else {
            form->addRow(sliderControl(p.label, p.minimum, p.maximum, p.step, value.toDouble(),
                [this, key = p.key](double number) { setParameter(key, number); }));
        }
    }
    setParameterContent(content);
    panelHeight_ = std::min(650, content->sizeHint().height() + 70);
    layoutScene();
    refresh();
}

void Window::pickSampleColor(Map map, const QString &colorKey, const QString &uvKey,
                             const std::function<void(QVector4D)> &showColor)
{
    preview_->pickColor(revision_.material[map], [this, colorKey, uvKey, showColor](QVector4D color, QVector2D uv) {
        if (!activeTool_ || busy_)
            return;
        const QJsonObject position{{"x", uv.x()}, {"y", uv.y()}};
        const auto sampledColor = sampleColorSetting(color);
        const bool moved = draft_.value(uvKey) != position;
        const bool enableMetallicMask = activeTool_ == Tool::Metallic && !draft_.value("UseColor").toBool();
        if (enableMetallicMask)
            draft_.insert("UseColor", true);
        if (moved)
            draft_.insert(uvKey, position);
        if (draft_.value(colorKey) != sampledColor || enableMetallicMask) {
            showColor(color);
            setParameter(colorKey, sampledColor);
        } else if (moved) {
            rememberToolSettings();
        }
    });
}

void Window::setParameter(const QString &key, const QJsonValue &value)
{
    if (!activeTool_ || busy_)
        return;
    if (activeTool_ == Tool::Align && key == "PreviewMap") {
        if (draft_.value(key) != value) {
            draft_.insert(key, value);
            preview_->setView(View::Texture);
            queuePreview();
        }
        return;
    }
    draft_.insert(key, value);
    rememberToolSettings();
    if (activeTool_ == Tool::Normal) {
        updateNormalDraft();
        return;
    }
    if (editingFullMaterial()) {
        queuePreview(false);
        return;
    }
    if (isColorEditor(*activeTool_)) {
        const bool diffuse = activeTool_ == Tool::Diffuse;
        if (!diffuse && key == "useAdjustedDiffuse")
            queuePreview();
        else if (key == "BlurSize" || key == (diffuse ? "AvgColorBlurSize" : "OverlayBlurSize"))
            queuePreview(false);
        else
            refreshPreview();
        return;
    }
    if (activeTool_ == Tool::Seamless) {
        if (key.startsWith("Preview")) {
            if (draftPreview_)
                draftPreview_->material.settings[index(Tool::Seamless)].insert(key, value);
            refreshPreview();
            return;
        }
        if (key == "Technique" || key == "SizeX" || key == "SizeY") {
            tileSliderDown_ = false;
            liveOverlap_.reset();
            if (key == "Technique")
                QTimer::singleShot(0, this, [this] { if (activeTool_ == Tool::Seamless) rebuildParameters(); });
            else
                refreshPreview();
        }
        const bool supersedesFullBake = previewWorker_.isRunning() && !runningTilePreview_ &&
            runningPreview_ == requestedPreview_;
        queuePreview(!tileSliderDown_ || supersedesFullBake);
        return;
    }
    if ((activeTool_ == Tool::NormalHeight && key != "Spread" && key != "SpreadBoost") ||
        (activeTool_ == Tool::Height && (key.startsWith("Final") || key == "Invert" ||
            (key.startsWith("Blur") && key != "BlurSize")))) {
        refreshPreview();
        return;
    }
    if (activeTool_ == Tool::Edge) {
        if (key == "Blur0Contrast")
            queuePreview();
        else
            refreshPreview();
        return;
    }
    if (activeTool_ == Tool::Occlusion && key != "Spread" && key != "Depth") {
        refreshPreview();
        return;
    }
    queuePreview();
}

void Window::updateNormalDraft()
{
    if (!draftPreview_ && toolReveal() >= 1) {
        const QSignalBlocker blocker(normalReveal_);
        normalReveal_->setValue(0);
        toolReveal() = 0;
    }
    queuePreview(false);
}

void Window::applyFrequencyPreset(const QJsonObject &values)
{
    if (!activeTool_ || busy_)
        return;
    const bool changesBands = activeTool_ == Tool::Edge &&
        draft_.value("Blur0Contrast") != values.value("Blur0Contrast");
    for (auto value = values.begin(); value != values.end(); ++value)
        draft_.insert(value.key(), value.value());
    rememberToolSettings();
    if (activeTool_ == Tool::Normal) {
        updateNormalDraft();
        return;
    }
    if (editingFullMaterial())
        queuePreview(false);
    else if (changesBands)
        queuePreview();
    refreshPreview();
}

void Window::rememberToolSettings()
{
    const Tool tool = *activeTool_;
    bool changed = false;
    const auto store = [&](Tool type, QJsonObject values) {
        auto &settings = revision_.material.settings[index(type)];
        values = parameters(type, values);
        if (values != parameters(type, settings)) {
            settings = std::move(values);
            changed = true;
        }
    };
    store(tool, draft_);
    if (isHeightTool(tool)) {
        auto other = alternateHeightDraft_;
        for (const auto *key : {"FinalGain", "FinalContrast", "FinalBias", "Invert"})
            other.insert(key, draft_.value(key));
        if (tool == Tool::NormalHeight)
            other.insert("useNormal", true);
        store(otherHeightTool(tool), std::move(other));
    }
    if (changed) {
        revision_.id = nextRevision_++;
        updateTitle();
    }
}

void Window::invalidatePreview(bool cancelRunning)
{
    if (cancelRunning) {
        if (previewCancel_)
            previewCancel_->store(true, std::memory_order_relaxed);
        previewNormalFlipped_.reset();
        partialPreview_.reset();
    }
    ++requestedPreview_;
    previewRequested_ = false;
    previewTimer_.stop();
}

void Window::queuePreview(bool cancelRunning)
{
    if (editingFullMaterial() && activeTool_ != Tool::Normal && editorApply_)
        editorApply_->setEnabled(false);
    if (activeTool_ == Tool::Seamless && draft_.value("Technique") == "Overlap" && preview_->canPreviewTiles()) {
        invalidatePreview(cancelRunning);
        if (!liveOverlap_) {
            // Discard an earlier worker draft while leaving the last painted frame visible.
            // Keep the worker's compiled programs for Set Maps if it already ran a preview.
            if (tileComputeCache_ && (draftPreview_ || previewWorker_.future().isValid()))
                (void)QtConcurrent::run(&backgroundJobPool(), [cache = tileComputeCache_] { cache->releaseImages(); });
            draftPreview_.reset();
        }
        liveOverlap_ = TilePreview{draft_, tileSliderDown_};
        if (!tileSliderDown_)
            preview_->finishSliderPreview();
        refreshPreview();
        return;
    }
    const bool align = activeTool_ == Tool::Align;
    if (align && !usesLegacyAlignment(draft_)) {
        refreshPreview();
        return;
    }
    if (align || !cancelRunning) {
        // Let the current frame finish while retaining only the latest slider settings.
        ++requestedPreview_;
        previewRequested_ = canRunPreview() && activeTool_ && isAvailable(revision_.material, *activeTool_);
        schedulePreview();
        if (align)
            refreshPreview();
        return;
    }
    invalidatePreview();
    previewRequested_ = canRunPreview() && activeTool_ && isAvailable(revision_.material, *activeTool_);
    if (previewRequested_) {
        if (waitsForPreview(*activeTool_) && editorApply_)
            editorApply_->setEnabled(false);
        schedulePreview();
    } else {
        refreshPreview();
    }
}

void Window::schedulePreview()
{
    if (activeTool_ == Tool::Normal && editorApply_)
        editorApply_->setEnabled(canApplyNormalDraft());
    // Wait for the renderer selection before scheduling the first Overlap preview.
    if (activeTool_ == Tool::Seamless && !preview_->tileBackendKnown() && draft_.value("Technique") == "Overlap")
        return;
    // Keep the future until the completion handler has consumed its result.
    if (previewRequested_ && canRunPreview() && activeTool_ && !previewWorker_.future().isValid() &&
        !previewTimer_.isActive() && !waitsForTileSubmission())
        previewTimer_.start(editingFullMaterial() ? 16 : previewDelay(*activeTool_));
}

bool Window::waitsForTileSubmission() const
{
    // Keep one reduced bake waiting at most. Submitting it wakes the next bake.
    return activeTool_ == Tool::Seamless && tileSliderDown_ && draftPreview_ && draftPreviewRequest_ == 0 &&
        preview_->hasUnsubmittedMaterial();
}

bool Window::previewPending() const
{
    return previewRequested_ || (previewWorker_.isRunning() && runningPreview_ == requestedPreview_);
}

void Window::cancelObsoleteColorPreview()
{
    if (activeTool_ && isColorEditor(*activeTool_) && previewRequested_ &&
        runningPreview_ != requestedPreview_ && previewCancel_)
        previewCancel_->store(true, std::memory_order_relaxed);
}

Material Window::materialForTool() const
{
    auto material = revision_.material;
    if (isHeightTool(*activeTool_))
        material.settings[index(otherHeightTool(*activeTool_))] = alternateHeightDraft_;
    return material;
}

Window::WorkResult Window::runTool(Material material, Tool tool, const QJsonObject &settings,
                                  const std::atomic_bool *cancel)
{
    QImage displayPreview;
    std::shared_ptr<const PreviewField> previewField;
    material = process(std::move(material), tool, settings, tool == Tool::Normal ? nullptr : &displayPreview,
        cancel, &previewField);
    return {std::move(material), {}, std::move(displayPreview), std::move(previewField)};
}

void Window::startPreview()
{
    if (!previewRequested_ || !canRunPreview() || !activeTool_ || previewWorker_.future().isValid() ||
        !isAvailable(revision_.material, *activeTool_) || waitsForTileSubmission())
        return;
    const Tool tool = *activeTool_;
    previewRequested_ = false;
    runningPreview_ = requestedPreview_;
    runningTilePreview_ = tool == Tool::Seamless && tileSliderDown_;
    previewCancel_ = (tool == Tool::Align || tool == Tool::Diffuse || isHeightTool(tool) || tool == Tool::Normal ||
        tool == Tool::Metallic || tool == Tool::Smoothness || tool == Tool::Edge || tool == Tool::Occlusion ||
        tool == Tool::Seamless) ?
        std::make_shared<std::atomic_bool>(false) : nullptr;
    const bool previewFull = editingFullMaterial();
    previewNormalFlipped_ = !previewFull && hasProgressivePreview(tool) && !revision_.material[Map::Normal].isNull() ?
        std::make_shared<std::atomic_bool>(false) : nullptr;
    PreviewFieldUpdate update;
    if (hasProgressivePreview(tool) && !previewFull) {
        // Keep the latest intermediate field while a UI update is already queued.
        auto pending = std::make_shared<std::atomic<std::shared_ptr<const PreviewField>>>();
        update = [this, tool, cancel = previewCancel_, pending](std::shared_ptr<const PreviewField> field) {
            if (!pending->exchange(std::move(field))) {
                QMetaObject::invokeMethod(this, [this, tool, cancel, pending] {
                    auto latest = pending->exchange(nullptr);
                    if (canRunPreview() && activeTool_ == tool && previewCancel_ == cancel &&
                        !cancel->load(std::memory_order_relaxed)) {
                        partialPreview_ = std::move(latest);
                        refreshPreview();
                    }
                }, Qt::QueuedConnection);
            }
            // Give the viewport time to render the intermediate field, as the Windows coroutine does.
            QThread::msleep(10);
        };
    }
    previewWorker_.setFuture(QtConcurrent::run(&backgroundJobPool(),
        [material = materialForTool(), tool, settings = draft_, heightSize = heightTargetSize_,
         cancel = previewCancel_, sourceFlipped = previewNormalFlipped_, update = std::move(update),
         tileCache = tileComputeCache_, tilePreview = runningTilePreview_, previewFull,
         normalCache = normalPreviewCache_]() mutable {
        try {
            if (tool == Tool::Normal) {
                WorkResult result{previewNormalMap(std::move(material), settings, *normalCache, cancel.get()), {}};
                result.fullMaterialDraft = true;
                return result;
            }
            if (previewFull) {
                WorkResult result;
                if (isHeightTool(tool)) {
                    auto field = previewHeight(material, tool, settings, cancel.get(), {}, nullptr, heightSize);
                    material = applyPreparedMap(std::move(material), settings, *field, cancel.get());
                    result = WorkResult{std::move(material), {}, {}, std::move(field)};
                } else {
                    result = runTool(std::move(material), tool, settings, cancel.get());
                }
                result.fullMaterialDraft = true;
                return result;
            }
            if (tool == Tool::Align) {
                auto preview = previewAlignment(material, settings, cancel.get());
                material.settings[index(tool)] = settings;
                return WorkResult{std::move(material), {}, {}, {}, std::move(preview)};
            }
            if (isHeightTool(tool)) {
                auto field = previewHeight(material, tool, settings, cancel.get(), update, sourceFlipped.get(), heightSize);
                return WorkResult{std::move(material), {}, {}, std::move(field)};
            }
            if (tool == Tool::Edge) {
                auto field = previewEdge(material, settings, cancel.get());
                return WorkResult{std::move(material), {}, {}, std::move(field)};
            }
            if (tool == Tool::Occlusion) {
                auto field = previewOcclusion(material, settings, cancel.get(), update, sourceFlipped.get());
                return WorkResult{std::move(material), {}, {}, std::move(field)};
            }
            if (isColorEditor(tool)) {
                auto field = previewColorLayers(material, tool, settings, cancel.get());
                return WorkResult{std::move(material), {}, {}, std::move(field)};
            }
            if (tool == Tool::Seamless)
                return WorkResult{previewTileMaps(std::move(material), settings, cancel.get(), tileCache.get(),
                    tilePreview), {}};
            return runTool(std::move(material), tool, settings, cancel.get());
        } catch (const std::exception &error) {
            return WorkResult{{}, QString::fromUtf8(error.what())};
        }
    }));
}

void Window::recordRevision(Material material)
{
    if (undo_.size() >= historySize)
        undo_.erase(undo_.begin());
    undo_.push_back(std::move(revision_));
    redo_.clear();
    revision_ = {std::move(material), nextRevision_++};
}

void Window::commit(Material material, std::optional<WorkResult> preview)
{
    recordRevision(std::move(material));
    preview_->cancelPick();
    invalidatePreview();
    liveOverlap_.reset();
    draftPreview_ = std::move(preview);
    draftPreviewRequest_ = requestedPreview_;
    refresh();
}

void Window::stepHistory(bool undo)
{
    auto &from = undo ? undo_ : redo_;
    auto &to = undo ? redo_ : undo_;
    if (busy_ || browser_->isOpen() || from.empty())
        return;
    to.push_back(std::move(revision_));
    revision_ = std::move(from.back());
    from.pop_back();
    closePanel();
    refresh();
}

void Window::toggleConvention(bool directX)
{
    sessionDirectX_ = directX;
    if (revision_.material.directX == directX)
        return;
    if (projectPath_.isEmpty() && revision_.id == saved_) {
        revision_.material.directX = directX;
        refresh();
        return;
    }
    auto material = revision_.material;
    material.directX = directX;
    const bool remakesField = activeTool_ == Tool::NormalHeight || activeTool_ == Tool::Edge ||
        activeTool_ == Tool::Occlusion || activeTool_ == Tool::Normal;
    if (!remakesField && activeTool_ != Tool::Seamless) {
        // Keep prepared fields and pending work when the editor's preview is independent of normal encoding.
        recordRevision(std::move(material));
        if (draftPreview_)
            draftPreview_->material.directX = directX;
        refresh();
        return;
    }
    std::optional<WorkResult> tiledPreview;
    bool resumeTiling = false;
    if (activeTool_ == Tool::Seamless) {
        resumeTiling = !draftPreview_ || draftPreviewRequest_ != requestedPreview_ ||
            draftPreview_->material.settings[index(Tool::Seamless)] != parameters(Tool::Seamless, draft_);
        // Changing the shader's normal convention leaves the tile render targets intact.
        tiledPreview = std::exchange(draftPreview_, std::nullopt);
        if (tiledPreview)
            tiledPreview->material.directX = directX;
    }
    commit(std::move(material), std::move(tiledPreview));
    if (resumeTiling || remakesField)
        queuePreview();
}

void Window::showPreferences()
{
    if (busy_)
        return;
    if (preferencesOpen_) {
        savePreferences(false);
        return;
    }

    // With the startup style already applied to the session, show the loaded project's convention.
    const bool directX = preferences_.directX == sessionDirectX_ ? revision_.material.directX : preferences_.directX;
    (directX ? maxStyle_ : mayaStyle_)->setChecked(true);
    defaultPostEnabled_->setChecked(preferences_.postProcessEnabled);
    preferencesOpen_ = true;
    layoutScene();
    preferencesPanel_->raise();
}

void Window::savePreferences(bool applyNormalMode)
{
    if (busy_)
        return;
    preferences_.directX = maxStyle_->isChecked();
    preferences_.postProcessEnabled = defaultPostEnabled_->isChecked();
    QSettings stored;
    stored.setValue("normalMapMaxStyle", preferences_.directX);
    stored.setValue("postProcessEnabled", preferences_.postProcessEnabled);
    stored.setValue("fileFormat", preferences_.format);
    for (const auto *key : channelKeys)
        stored.setValue(key, preferences_.channels.value(key).toString());
    if (applyNormalMode)
        toggleConvention(preferences_.directX);
    preferencesOpen_ = false;
    layoutScene();
}

bool Window::hasUnsavedChanges() const
{
    return revision_.id != saved_ || (savedPropertyChannels_ &&
        parameters(Tool::Pack, channelSettings_) != *savedPropertyChannels_);
}

bool Window::discardChanges()
{
    commitNumberEntry(focusWidget());
    return !hasUnsavedChanges() || QMessageBox::question(this, "Unsaved Project",
        "Discard the unsaved changes to this project?", QMessageBox::Discard | QMessageBox::Cancel,
        QMessageBox::Cancel) == QMessageBox::Discard;
}

void Window::clearProject()
{
    if (busy_ || browser_->isOpen() || !discardChanges())
        return;
    revision_ = {Material(), nextRevision_++};
    revision_.material.directX = sessionDirectX_;
    saved_ = revision_.id;
    savedPropertyChannels_.reset();
    projectPath_.clear();
    undo_.clear();
    redo_.clear();
    fullMaterialDefaults_ = false;
    appliedPreview_ = {.parallax = 0};
    closePanel();
    setView(View::Plane);
    refresh();
}

void Window::restart()
{
    if (busy_ || browser_->isOpen())
        return;
    commitNumberEntry(focusWidget());
    if (activeTool_)
        rememberToolSettings();

    // Keep the real save destination and dirty flag separate from the temporary
    // project. Restarting must never overwrite an MTZ or its adjacent textures.
    QByteArray state;
    QDataStream out(&state, QIODevice::WriteOnly);
    const auto motion = preview_->navigation();
    const auto &post = postSettings_;
    out << quint32(1) << projectPath_ << hasUnsavedChanges() << saveGeometry()
        << int(view_) << int(materialView_) << int(selectedMap_) << materialDisplacementOffset_
        << (activeTool_ ? int(*activeTool_) : -1) << editingFullMaterial() << fullMaterialDefaults_
        << motion.cameraOffset << motion.model << motion.light << preview_->environmentIndex()
        << post.enabled << post.autofocus << post.threshold << post.bloom << post.lensFlare
        << post.lensDirt << post.vignette << post.maxBlur << post.focalDepth << post.maxDistance
        << postProcessPanel_ << extension_ << exportCone_ << sessionDirectX_ << channelSettings_
        << savedPropertyChannels_.has_value();
    for (const auto &path : quickSavePaths_)
        out << path;
    for (int i = 0; i < int(Map::Count); ++i)
        out << revision_.material.hasPreviewMipmaps(Map(i));

    setEnabled(false);
    connect(&worker_, &QFutureWatcher<WorkResult>::finished, this, [this] { setEnabled(true); },
        Qt::SingleShotConnection);
    startWorker("Restarting…", [program = executablePath_, material = revision_.material, state] {
        QTemporaryDir session;
        if (!session.isValid())
            throw Error(session.errorString());
        writeProject(material, session.filePath("project.matproj"));
        QFile file(session.filePath("session"));
        if (!file.open(QIODevice::WriteOnly) || file.write(state) != state.size() || !file.flush())
            throw Error(file.errorString());
        file.close();

        QProcess child;
        child.setProgram(program);
        auto environment = QProcessEnvironment::systemEnvironment();
        environment.insert("MATERIALIZE_RESTART_DIR", session.path());
        child.setProcessEnvironment(environment);
        if (!child.startDetached())
            throw Error("Could not restart Materialize. " + child.errorString());

        // The old window owns the snapshot until the new window acknowledges it.
        QElapsedTimer elapsed;
        elapsed.start();
        while (!QFileInfo::exists(session.filePath("ready"))) {
            if (QFileInfo::exists(session.filePath("failed")) || elapsed.elapsed() > 60000)
                throw Error("The new window could not restore the project. Your current session is still open.");
            QThread::msleep(40);
        }
        return WorkResult{};
    }, [](WorkResult) {
        // quit() sends close events and would ask to discard the restored edits.
        QCoreApplication::exit(0);
    }, JobPreview::Continue);
}

void Window::restoreSession(const QDir &session)
{
    QFile file(session.filePath("session"));
    if (!file.open(QIODevice::ReadOnly))
        throw Error(file.errorString());
    QDataStream in(&file);
    quint32 version = 0;
    in >> version;
    if (version != 1)
        throw Error("Unsupported restart session.");
    QByteArray geometry;
    int view, shape, map, tool, environment;
    bool dirty, fullEditor, full, showPost, trackChannels;
    PreviewMotion motion;
    auto &post = postSettings_;
    in >> projectPath_ >> dirty >> geometry >> view >> shape >> map >> materialDisplacementOffset_
       >> tool >> fullEditor >> full >> motion.cameraOffset >> motion.model >> motion.light >> environment
       >> post.enabled >> post.autofocus >> post.threshold >> post.bloom >> post.lensFlare
       >> post.lensDirt >> post.vignette >> post.maxBlur >> post.focalDepth >> post.maxDistance
       >> showPost >> extension_ >> exportCone_ >> sessionDirectX_ >> channelSettings_ >> trackChannels;
    for (auto &path : quickSavePaths_)
        in >> path;
    revision_ = {readProject(session.filePath("project.matproj")), nextRevision_++};
    for (int i = 0; i < int(Map::Count); ++i) {
        bool mipmaps = true;
        in >> mipmaps;
        if (!mipmaps)
            revision_.material.useBaseLevelForPreview(Map(i));
    }
    if (in.status() != QDataStream::Ok || view < 0 || view > int(View::Texture) ||
        shape < 0 || shape >= int(View::Texture) || map < 0 || map >= int(Map::Count) ||
        tool < -1 || tool >= int(Tool::Count) || environment < 0 || environment >= 7)
        throw Error("Invalid restart session.");

    restoreGeometry(geometry);
    saved_ = dirty ? -1 : revision_.id;
    if (trackChannels)
        savedPropertyChannels_ = parameters(Tool::Pack, channelSettings_);
    updateChannelButtons();
    if (auto *option = findChild<QRadioButton *>("fileFormat_" + extension_))
        option->setChecked(true);
    lastClipboardCommand_ = QApplication::clipboard()->text();
    materialView_ = View(shape);
    selectedMap_ = Map(map);
    preview_->setPostProcess(post);
    if (tool >= 0)
        openTool(Tool(tool), fullEditor);
    else if (View(view) == View::Texture)
        showMap(selectedMap_);
    else if (full)
        showFullMaterial();
    else
        setView(View(view));
    if (showPost)
        showPostProcess();
    preview_->restoreNavigation(motion, environment);
    refresh();
}

void Window::openProject()
{
    if (busy_ || browser_->isOpen())
        return;
    browser_->open({"Load Project", {"mtz", "matproj"}, {}, {}, {}, {}},
        [this](const QString &path) {
            if (!path.isEmpty())
                openPath(path);
        });
}

void Window::openPath(const QString &path)
{
    if (busy_ || browser_->isOpen())
        return;
    const QString extension = QFileInfo(path).suffix().toLower();
    auto format = ProjectFormat::Unknown;
    if (extension == "mtz")
        format = ProjectFormat::LegacyMtz;
    else if (extension == "matproj")
        format = ProjectFormat::NativeMatproj;
    else if (!textureFileExtensions().contains(extension))
        format = detectProjectFormat(path);
    if (format != ProjectFormat::Unknown) {
        if (!discardChanges())
            return;
        startMapJob("Opening project…", [path, convention = sessionDirectX_] {
            WorkResult result;
            result.material = readProject(path, convention, &result.unreadableMaps);
            return result;
        }, [this, path, legacy = format == ProjectFormat::LegacyMtz](WorkResult result) {
            if (legacy) {
                // The Windows project format leaves these two editors at their current session settings.
                for (const auto tool : {Tool::Seamless, Tool::Align}) {
                    auto &settings = result.material.settings[index(tool)];
                    if (settings.isEmpty())
                        settings = revision_.material.settings[index(tool)];
                }
            }
            revision_ = {std::move(result.material), nextRevision_++};
            saved_ = revision_.id;
            projectPath_ = path;
            undo_.clear();
            redo_.clear();
            const auto &channels = revision_.material.settings[index(Tool::Pack)];
            if (!channels.isEmpty()) {
                channelSettings_ = parameters(Tool::Pack, channels);
                updateChannelButtons();
            }
            savedPropertyChannels_ = !legacy || !channels.isEmpty()
                ? std::optional{parameters(Tool::Pack, channelSettings_)} : std::nullopt;
            if (!result.unreadableMaps.isEmpty())
                notify(QStringLiteral("Could not load project maps (%1)").arg(result.unreadableMaps.join(", ")), 8000);
            if (!legacy) {
                showFullMaterial();
                return;
            }
            // An open Full Material panel applies the loaded settings before the first map closes it.
            if (!activeTool_ && panel_->isVisible())
                appliedPreview_ = revision_.material.preview;
            const auto &material = revision_.material;
            for (const auto map : {Map::Occlusion, Map::Edge, Map::Smoothness, Map::Metallic,
                                   Map::Normal, Map::Diffuse, Map::Source, Map::Height}) {
                if (!material[map].isNull()) {
                    showMap(map, material.referenceSize());
                    return;
                }
            }
            fullMaterialDefaults_ = false;
            closePanel();
            setView(View::Plane);
        }, JobPreview::Continue);
    } else {
        loadMap(Map::Diffuse, path);
    }
}

void Window::importMap(Map map)
{
    if (busy_ || browser_->isOpen())
        return;
    browser_->open({QStringLiteral("Open %1").arg(browserMapName(map)), textureFileExtensions(), {}, {}, {}, {}},
        [this, map](const QString &path) {
            if (!path.isEmpty())
                loadMap(map, path);
        });
}

void Window::loadMap(Map cardMap, const QString &path)
{
    const Map map = cardMap == Map::Diffuse ? Map::Source : cardMap;
    startMapJob("Opening map…", [material = revision_.material, map, path]() mutable {
        material.setMap(map, readImage(path));
        return WorkResult{std::move(material), {}};
    }, [this, map](WorkResult result) {
        commit(std::move(result.material));
        showMap(map, revision_.material.referenceSize());
    }, JobPreview::Continue);
}

void Window::pasteMap(Map map)
{
    if (busy_ || browser_->isOpen())
        return;
    pasteClipboardMap(map == Map::Diffuse ? Map::Source : map, clipboardRevision_, 0);
}

void Window::pasteClipboardMap(Map map, quint64 clipboardRevision, std::size_t firstEncoding)
{
    constexpr std::pair<const char *, const char *> encodings[] = {
        {"image/png", "png"}, {"image/tiff", "tiff"}, {"image/x-tiff", "tiff"},
        {"image/bmp", "bmp"}, {"image/x-bmp", "bmp"}, {"image/x-ms-bmp", "bmp"},
        {"image/x-tga", "tga"}, {"image/x-targa", "tga"}, {"image/jpeg", "jpg"}
    };
    if (clipboardRevision != clipboardRevision_) {
        notify("Clipboard changed before the map could be pasted", 3500);
        return;
    }
    auto *clipboard = QApplication::clipboard();
    const auto *data = clipboard->mimeData();
    QImage image;
    if (firstEncoding == 0 && (clipboard->ownsClipboard() || dynamic_cast<const MapClipboardData *>(data)))
        image = clipboard->image();

    QByteArray bytes;
    QString format;
    auto nextEncoding = firstEncoding;
    if (image.isNull()) {
        // Fetch one clipboard representation on the GUI thread. Decode it before requesting a fallback.
        while (nextEncoding < std::size(encodings) && clipboardRevision == clipboardRevision_) {
            const auto &[mime, encoding] = encodings[nextEncoding++];
            data = clipboard->mimeData();
            if (!data || !data->hasFormat(QLatin1String(mime)))
                continue;
            bytes = data->data(QLatin1String(mime));
            if (!bytes.isEmpty()) {
                format = QLatin1String(encoding);
                break;
            }
        }
        if (bytes.isEmpty() && clipboardRevision == clipboardRevision_)
            image = clipboard->image();
    }
    if (clipboardRevision != clipboardRevision_) {
        notify("Clipboard changed before the map could be pasted", 3500);
        return;
    }
    if (bytes.isEmpty() && image.isNull()) {
        notify("Clipboard has no image", 3500);
        return;
    }
    startMapJob("Pasting map…", [material = revision_.material, map, image = std::move(image),
                                 bytes = std::move(bytes), format = std::move(format)]() mutable {
        if (image.isNull()) {
            try {
                image = readImageBytes(std::move(bytes), format);
            } catch (const Error &) {
                return WorkResult{.material = std::move(material), .error = {}, .retryClipboard = true};
            }
        }
        material.setMap(map, std::move(image));
        return WorkResult{std::move(material), {}};
    }, [this, map, clipboardRevision, nextEncoding](WorkResult result) {
        if (result.retryClipboard) {
            pasteClipboardMap(map, clipboardRevision, nextEncoding);
            return;
        }
        commit(std::move(result.material));
        showMap(map, revision_.material.referenceSize());
    }, JobPreview::Continue);
}

void Window::clearMap(Map map)
{
    if (busy_)
        return;
    auto material = revision_.material;
    material.setMap(map, {});
    if (map == Map::Diffuse)
        material[Map::Source] = {};
    fullMaterialDefaults_ = false;
    closePanel();
    setView(View::Plane);
    commit(std::move(material));
}

void Window::flipNormal()
{
    if (busy_ || revision_.material[Map::Normal].isNull())
        return;
    // A source flip updates the Normal map and leaves the prepared render targets intact.
    const bool keepPreview = !editingFullMaterial() && (!activeTool_ || isColorEditor(*activeTool_) ||
        isHeightTool(*activeTool_) || activeTool_ == Tool::Normal || activeTool_ == Tool::Seamless ||
        activeTool_ == Tool::Edge || activeTool_ == Tool::Occlusion);
    startMapJob("Flipping normal map Y…", [material = revision_.material]() mutable {
        flipNormalY(material);
        return WorkResult{std::move(material), {}};
    }, [this, keepPreview](WorkResult result) {
        if (keepPreview) {
            if (previewNormalFlipped_) {
                const bool reversed = previewNormalFlipped_->load(std::memory_order_relaxed);
                previewNormalFlipped_->store(!reversed, std::memory_order_relaxed);
            }
            recordRevision(std::move(result.material));
            return;
        }
        commit(std::move(result.material));
        if (activeTool_)
            queuePreview();
    }, keepPreview ? JobPreview::Continue : JobPreview::KeepVisible);
}

void Window::saveProject(bool saveAs)
{
    if (busy_ || browser_->isOpen())
        return;
    commitNumberEntry(focusWidget());
    const QString projectExtension = QFileInfo(projectPath_).suffix().toLower();
    if (!saveAs && (projectExtension == "mtz" || projectExtension == "matproj")) {
        saveProjectAt(projectPath_, extension_, projectSaveRevision(projectPath_));
        return;
    }

    const auto prepare = [this](const QString &path) {
        const QString extension = extension_;
        auto snapshot = projectSaveRevision(path);
        auto paths = projectPaths(snapshot.material, path, extension);
        const bool legacy = path.endsWith(".mtz", Qt::CaseInsensitive);
        const QString destination = legacy ? paths.first() : path;
        return FileBrowser::SavePlan{std::move(paths),
            [this, path, extension, destination, snapshot = std::move(snapshot)]() mutable {
                saveProjectAt(path, extension, std::move(snapshot), destination);
            }, legacy};
    };
    browser_->open({"Save Project", {"mtz", "matproj"}, {}, "mtz", {}, prepare});
}

Window::Revision Window::projectSaveRevision(const QString &path) const
{
    auto snapshot = revision_;
    const bool legacy = path.endsWith(".mtz", Qt::CaseInsensitive);
    if (legacy)
        initializeOcclusionBlend(snapshot.material);
    auto &savedChannels = snapshot.material.settings[index(Tool::Pack)];
    if (!legacy || !savedChannels.isEmpty())
        savedChannels = channelSettings_;
    return snapshot;
}

void Window::saveProjectAt(const QString &path, const QString &extension, Revision snapshot, const QString &destination)
{
    const bool legacy = path.endsWith(".mtz", Qt::CaseInsensitive);
    if (snapshot.id == revision_.id && legacy)
        initializeOcclusionBlend(revision_.material);
    const auto target = destination.isEmpty() ? path : destination;
    const auto format = legacy ? ProjectFormat::LegacyMtz : ProjectFormat::NativeMatproj;
    const auto &channels = snapshot.material.settings[index(Tool::Pack)];
    auto savedChannels = !legacy || !channels.isEmpty()
        ? std::optional{parameters(Tool::Pack, channels)} : std::nullopt;
    startJob("Saving project…", [material = std::move(snapshot.material), target, extension, format] {
        writeProject(material, target, extension, format);
        return Material{};
    }, [this, path, target, revision = snapshot.id, savedChannels = std::move(savedChannels)](Material) mutable {
        // Keep a retargeted link from redirecting later saves after an overwrite was confirmed.
        const bool linkChanged = path != target && QFileInfo(path).canonicalFilePath() != QFileInfo(target).canonicalFilePath();
        projectPath_ = linkChanged ? target : path;
        saved_ = revision;
        savedPropertyChannels_ = std::move(savedChannels);
    }, JobPreview::Continue);
}

void Window::exportMap(Map map, bool quick)
{
    if (busy_ || browser_->isOpen())
        return;
    auto save = [this, map, material = revision_.material, channels = channelSettings_](const QString &path) mutable {
        if (!path.isEmpty())
            saveMapAt(map, path, std::move(material), std::move(channels));
    };
    if (quick) {
        const auto &destination = quickSavePaths_[index(map)];
        if (!destination.isEmpty()) {
            try {
                save(resolveSavePath(textureExportPath(destination, extension_)));
            } catch (const Error &error) {
                notify(QString::fromUtf8(error.what()), 4500);
            }
        }
        return;
    }

    browser_->open({QStringLiteral("Save %1").arg(browserMapName(map)), textureFileExtensions(),
        {}, extension_, true, {}}, std::move(save));
}

void Window::saveMapAt(Map map, const QString &path, Material material, QJsonObject channels)
{
    startJob(QStringLiteral("Saving %1…").arg(browserMapName(map)),
        [material = std::move(material), map, channels = std::move(channels), path]() mutable {
        if (map == Map::Property)
            material = process(std::move(material), Tool::Pack, channels);
        writeImage(imageFor(material, map), path);
        return Material{};
    }, [](Material) {}, JobPreview::Continue);
}

void Window::exportAll()
{
    if (busy_ || browser_->isOpen())
        return;
    if (!revision_.material.size().isValid()) {
        notify("There are no maps to export", 3500);
        return;
    }
    const QString suggested = projectPath_.isEmpty() ? "material" :
        QFileInfo(projectPath_).absoluteDir().filePath(QFileInfo(projectPath_).completeBaseName());
    const auto prepare = [this](const QString &path) {
        const QFileInfo info(path);
        const auto stem = info.absoluteDir().filePath(info.completeBaseName());
        const auto extension = info.suffix();
        const auto mode = revision_.material.preview.relief;
        const bool includeCone = exportCone_ && needsCone(mode) && !revision_.material[Map::Height].isNull();
        auto paths = exportPaths(revision_.material, stem, extension, includeCone);
        const auto count = paths.size() - int(includeCone);
        return FileBrowser::SavePlan{std::move(paths),
            [this, material = revision_.material, stem, extension, count, includeCone] {
                startJob("Exporting texture maps…", [material, stem, extension, includeCone] {
                    exportMaps(material, stem, extension, includeCone);
                    return Material{};
                }, [this, count](Material) {
                    notify(QStringLiteral("Exported %1 maps").arg(count), 4500);
                }, JobPreview::Continue);
            }};
    };
    browser_->open({"Export All Maps", textureFileExtensions(), suggested, extension_, {}, prepare});
}

void Window::commands(bool clipboard)
{
    if (busy_ || browser_->isOpen())
        return;
    if (clipboard) {
        const auto xml = QApplication::clipboard()->text();
        if (xml.isEmpty()) {
            notify("Clipboard has no XML text", 3500);
            return;
        }
        if (QMessageBox::question(this, "Run Clipboard Commands",
                "Run the command list from the clipboard? It can open and replace image files.",
                QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel) != QMessageBox::Yes)
            return;
        runCommandList({}, xml);
    } else {
        browser_->open({"Run XML Commands", {"xml"}, {}, {}, {}, {}}, [this](const QString &path) {
            if (!path.isEmpty())
                runCommandList(path);
        });
    }
}

void Window::runCommandList(const QString &path, const QString &clipboardText, CommandSource source)
{
    if (busy_ || browser_->isOpen())
        return;
    auto material = revision_.material;
    material.settings[index(Tool::Pack)] = channelSettings_;
    CommandState state;
    state.format = extension_;
    state.quickSavePaths = quickSavePaths_;
    const auto commandRunning = std::make_shared<bool>(true);
    const CommandMapOpened mapOpened = [this, commandRunning](const Material &snapshot, Map map,
                                                               const CommandState &progress) {
        const auto presented = std::make_shared<QSemaphore>();
        QMetaObject::invokeMethod(this, [this, commandRunning, presented, snapshot, map,
                                       postEnabled = progress.postProcessEnabled] {
            if (!*commandRunning) {
                presented->release();
                return;
            }
            if (postEnabled) {
                auto settings = postSettings_;
                settings.enabled = *postEnabled;
                preview_->setPostProcess(settings);
            }
            commandPreview_ = snapshot;
            showMap(map, snapshot.referenceSize());
            refresh();
            if (!preview_->isVisible() || isMinimized())
                presented->release();
            else
                preview_->afterFramePresented([presented] { presented->release(); });
        }, Qt::QueuedConnection);
        // Leave the new map visible for a tenth of a second, as the Windows command coroutine does.
        // A missing frame must never stall the command worker indefinitely.
        if (presented->tryAcquire(1, 5000))
            QThread::msleep(100);
    };
    startWorker("Running XML commands…",
        [material = std::move(material), state = std::move(state), path, clipboardText, mapOpened, source]() mutable {
            WorkResult result;
            result.commandSource = source;
            result.material = std::move(material);
            try {
                if (path.isEmpty()) {
                    runClipboardCommands(result.material, clipboardText, QDir::currentPath(), state, mapOpened);
                } else {
                    QFile file(path);
                    if (!file.open(QIODevice::ReadOnly))
                        throw Error(file.errorString());
                    runCommands(result.material, file.readAll(), QFileInfo(path).absolutePath(), &state, mapOpened);
                }
            } catch (const std::exception &error) {
                result.error = QString::fromUtf8(error.what());
            }
            result.commandState = std::move(state);
            return result;
        }, [this, clipboardText, source, commandRunning](WorkResult result) {
            *commandRunning = false;
            commandPreview_.reset();
            auto &state = *result.commandState;
            extension_ = std::move(state.format);
            quickSavePaths_ = std::move(state.quickSavePaths);
            channelSettings_ = parameters(Tool::Pack, result.material.settings[index(Tool::Pack)]);
            if (state.setsPropertyChannels)
                preferences_.channels = channelSettings_;
            if (!state.defaultFormat.isEmpty())
                preferences_.format = std::move(state.defaultFormat);
            if (state.normalMapDirectX) {
                sessionDirectX_ = preferences_.directX = *state.normalMapDirectX;
                (preferences_.directX ? maxStyle_ : mayaStyle_)->setChecked(true);
            }
            if (auto *radio = findChild<QRadioButton *>(QStringLiteral("fileFormat_") + extension_))
                radio->setChecked(true);
            updateChannelButtons();
            if (state.postProcessEnabled) {
                postSettings_.enabled = preferences_.postProcessEnabled = *state.postProcessEnabled;
                defaultPostEnabled_->setChecked(preferences_.postProcessEnabled);
                if (postEnabled_) {
                    const QSignalBlocker block(postEnabled_);
                    postEnabled_->setChecked(postSettings_.enabled);
                }
                preview_->setPostProcess(postSettings_);
            }
            if (state.editedMaps)
                commit(std::move(result.material));
            else if (state.normalMapDirectX)
                toggleConvention(*state.normalMapDirectX);
            if (result.error.isEmpty() || state.editedMaps)
                showFullMaterial();
            if (result.error.isEmpty() && source != CommandSource::Manual && lastClipboardCommand_ == clipboardText &&
                QApplication::clipboard()->text() == clipboardText)
                QApplication::clipboard()->clear();
        }, JobPreview::Continue);
}

void Window::checkClipboardCommands()
{
    if (welcomeBlocksInput() || (!startupClipboardCheckPending_ && !isActiveWindow()))
        return;
    const bool startup = std::exchange(startupClipboardCheckPending_, false);
    const auto text = QApplication::clipboard()->text();
    const auto header = QStringLiteral("<CommandList xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" "
        "xmlns:xsd=\"http://www.w3.org/2001/XMLSchema\">");
    clipboardCommandsPending_ = false;
    if (text == lastClipboardCommand_ || !text.contains(header))
        return;
    if (busy_ || browser_->isOpen()) {
        clipboardCommandsPending_ = true;
        startupClipboardCheckPending_ = startup;
        return;
    }
    lastClipboardCommand_ = text;
    runCommandList({}, text, startup ? CommandSource::StartupClipboard : CommandSource::Clipboard);
}

void Window::changeEvent(QEvent *event)
{
    QMainWindow::changeEvent(event);
    if (event->type() == QEvent::ActivationChange && !isActiveWindow()) {
        draggedPanel_.clear();
    } else if (event->type() == QEvent::WindowStateChange && fullScreen_) {
        fullScreen_->setText(isFullScreen() ? "Windowed" : "Full Screen");
    }
}

void Window::applyTool()
{
    if (busy_ || browser_->isOpen() || !activeTool_ || !isAvailable(revision_.material, *activeTool_))
        return;
    commitNumberEntry(focusWidget());
    const Tool tool = *activeTool_;
    if (tool == Tool::Normal ? !canApplyNormalDraft() :
        editingFullMaterial() && (bypass_->isChecked() || !hasCurrentMaterialDraft()))
        return;
    if (tool == Tool::Seamless && std::exchange(tileSliderDown_, false))
        queuePreview();
    if (waitsForPreview(tool) && previewPending())
        return;
    const auto finish = [this, tool](WorkResult result) {
        if (tool == Tool::Align && !usesLegacyAlignment(draft_)) {
            // Set All Maps leaves the preview targets at the size of the last map it processed.
            constexpr std::array lastFirst{Map::Occlusion, Map::Edge, Map::Smoothness, Map::Metallic,
                Map::Normal, Map::Source, Map::Diffuse, Map::Height};
            for (Map map : lastFirst) {
                if (!result.material[map].isNull()) {
                    alignmentTargetSize_ = result.material[map].size();
                    break;
                }
            }
        }
        commit(std::move(result.material));
        if (activeTool_ != tool)
            return;
        if (tool == Tool::Align) {
            queuePreview();
            return;
        }
        if (tool == Tool::Seamless)
            tileComputeCache_ = std::make_shared<TileComputeCache>();
        draftPreview_ = WorkResult{revision_.material, {}, std::move(result.displayPreview), std::move(result.previewField)};
        draftPreview_->fullMaterialDraft = editingFullMaterial() || tool == Tool::Normal;
        draftPreviewRequest_ = requestedPreview_;
        refreshPreview();
    };
    const QString message = QStringLiteral("Applying %1…").arg(toolInfo(tool).label);
    if (tool == Tool::Normal && !hasCurrentMaterialDraft()) {
        auto bake = previewWorker_.future();
        if (bake.isValid() && runningPreview_ == requestedPreview_) {
            // Set owns this exact bake even if the editor closes before it finishes.
            previewCancel_.reset();
            startMapJob(message, [bake] { return bake.result(); }, finish, JobPreview::KeepVisible);
        } else {
            if (previewCancel_)
                previewCancel_->store(true, std::memory_order_relaxed);
            startMapJob(message, [bake, material = materialForTool(), settings = draft_,
                                  cache = normalPreviewCache_]() mutable {
                // The superseded preview may still hold the editor's GPU resources.
                if (bake.isValid())
                    bake.waitForFinished();
                return WorkResult{previewNormalMap(std::move(material), settings, *cache, nullptr), {}};
            }, finish, JobPreview::KeepVisible);
        }
        return;
    }
    if (editingFullMaterial() || tool == Tool::Normal) {
        startMapJob(message, [result = *draftPreview_]() mutable { return std::move(result); },
            finish, JobPreview::KeepVisible);
        return;
    }
    if (tool != Tool::Align && tool != Tool::Edge && tool != Tool::Occlusion && !isHeightTool(tool) &&
        !isColorEditor(tool) && draftPreview_ &&
        (tool != Tool::Seamless || draftPreviewRequest_ == requestedPreview_) &&
        draftPreview_->material.settings[index(tool)] == parameters(tool, draft_)) {
        startMapJob(message, [result = *draftPreview_]() mutable { return std::move(result); },
            finish, JobPreview::KeepVisible);
        return;
    }
    const auto prepared = draftPreview_ && draftPreviewRequest_ == requestedPreview_ ? draftPreview_->previewField : nullptr;
    if (isHeightTool(tool) || ((tool == Tool::Edge || tool == Tool::Occlusion) && prepared)) {
        startMapJob(message, [material = materialForTool(), tool, settings = draft_, field = prepared,
                               heightSize = heightTargetSize_]() mutable {
            if (!field)
                field = previewHeight(material, tool, settings, nullptr, {}, nullptr, heightSize);
            material = applyPreparedMap(std::move(material), settings, *field);
            return WorkResult{std::move(material), {}, {}, std::move(field)};
        }, finish, JobPreview::KeepVisible);
        return;
    }
    if (tool == Tool::Seamless) {
        if (liveOverlap_ && !previewPending()) {
            auto previewSettings = liveOverlap_->settings;
            for (const auto *key : {"PreviewTiling", "PreviewOffsetX", "PreviewOffsetY"})
                previewSettings.insert(key, draft_.value(key));
            auto material = materialForTool();
            auto readback = previewSettings == draft_ ? preview_->readTilePreview(*liveOverlap_, material.detailHeight()) :
                QFuture<TileBakeResult>{};
            startMapJob(message, [material = std::move(material), settings = draft_, cache = tileComputeCache_,
                                  readback = std::move(readback)]() mutable {
                TileBakeResult prepared;
                if (readback.isValid()) {
                    readback.waitForFinished();
                    if (readback.resultCount() > 0)
                        prepared = readback.takeResult();
                }
                return WorkResult{previewTileMaps(std::move(material), settings, nullptr, cache.get(), false,
                    std::move(prepared)), {}};
            }, finish, JobPreview::KeepVisible);
            return;
        }
        if (previewRequested_ && !previewWorker_.isRunning()) {
            previewTimer_.stop();
            startPreview();
        }
        if (runningPreview_ == requestedPreview_ && !runningTilePreview_) {
            const auto bake = previewWorker_.future();
            if (bake.isRunning() || (bake.isFinished() && bake.resultCount() > 0 && bake.result().error.isEmpty())) {
                const auto settings = parameters(tool, draft_);
                // Set Maps owns this bake now. Closing the editor only cancels preview work.
                previewCancel_.reset();
                startMapJob(message, [bake, settings] {
                    auto result = bake.result();
                    if (result.error.isEmpty())
                        result.material.settings[index(Tool::Seamless)] = settings;
                    return result;
                }, finish, JobPreview::KeepVisible);
                return;
            }
        }
    }
    const bool keepPreview = isColorEditor(tool) || isHeightTool(tool) || tool == Tool::Normal ||
        tool == Tool::Edge || tool == Tool::Occlusion || tool == Tool::Seamless;
    cancelObsoleteColorPreview();
    startMapJob(message,
        [material = materialForTool(), tool, settings = draft_]() mutable {
            return runTool(std::move(material), tool, settings);
        }, finish, keepPreview ? JobPreview::KeepVisible : JobPreview::Cancel);
}

void Window::generate()
{
    if (busy_)
        return;
    startMapJob("Generating missing texture maps…", [material = revision_.material]() mutable {
        return WorkResult{generateMissing(std::move(material)), {}};
    }, [this](WorkResult result) {
        commit(std::move(result.material));
        showFullMaterial();
    });
}

void Window::startJob(const QString &message, std::function<Material()> work,
                      std::function<void(Material)> finished, JobPreview preview)
{
    startWorker(message, [work = std::move(work)] { return WorkResult{work(), {}}; },
        [finished = std::move(finished)](WorkResult result) { finished(std::move(result.material)); }, preview);
}

void Window::startMapJob(const QString &message, std::function<WorkResult()> work,
                         std::function<void(WorkResult)> finished, JobPreview preview)
{
    struct CardState {
        Map map;
        QSize size;
        qint64 cacheKey;
        bool mipmapped;
    };
    std::vector<CardState> cardStates;
    cardStates.reserve(cards_.size());
    for (const auto &card : cards_)
        cardStates.push_back({card.map, card.thumbnail->size(), card.cacheKey, card.mipmapped});

    startWorker(message, [work = std::move(work), cardStates = std::move(cardStates)] {
        auto result = work();
        if (!result.error.isEmpty())
            return result;
        for (const auto &[card, size, cacheKey, mipmapped] : cardStates) {
            const auto map = displayedCardMap(result.material, card);
            const auto &image = result.material[map];
            const bool useMipmaps = result.material.hasPreviewMipmaps(map);
            if (image.cacheKey() != cacheKey || useMipmaps != mipmapped)
                result.cardThumbnails.push_back({card, mapThumbnail(image, size, useMipmaps)});
        }
        return result;
    }, [this, finished = std::move(finished)](WorkResult result) {
        installCardThumbnails(result.material, result.cardThumbnails);
        finished(std::move(result));
    }, preview);
}

void Window::startWorker(const QString &message, std::function<WorkResult()> work,
                         std::function<void(WorkResult)> finished, JobPreview preview)
{
    if (busy_ || browser_->isOpen())
        return;
    busy_ = true;
    jobPreview_ = preview;
    preview_->cancelPick();
    if (preview != JobPreview::Continue)
        invalidatePreview(preview == JobPreview::Cancel);
    if (preview == JobPreview::Cancel) {
        draftPreview_.reset();
        liveOverlap_.reset();
    }
    finished_ = std::move(finished);
    notify(message);
    refresh();
    worker_.setFuture(QtConcurrent::run(&backgroundJobPool(), [work = std::move(work)] {
        try {
            return work();
        } catch (const std::exception &error) {
            return WorkResult{{}, QString::fromUtf8(error.what())};
        }
    }));
}

void Window::closeEvent(QCloseEvent *event)
{
    if (browser_->isOpen()) {
        browser_->dismiss();
        event->ignore();
    } else if (busy_) {
        notify("Wait for the current operation to finish", 3500);
        event->ignore();
    } else if (discardChanges()) {
        event->accept();
    } else {
        event->ignore();
    }
}

void Window::dragEnterEvent(QDragEnterEvent *event)
{
    if (!busy_ && !browser_->isOpen() && event->mimeData()->urls().count() == 1 &&
        event->mimeData()->urls().first().isLocalFile())
        event->acceptProposedAction();
}

void Window::dropEvent(QDropEvent *event)
{
    if (!busy_ && !browser_->isOpen() && !event->mimeData()->urls().isEmpty()) {
        const auto file = event->mimeData()->urls().first().toLocalFile();
        if (!file.isEmpty()) {
            openPath(file);
            event->acceptProposedAction();
        }
    }
}

} // namespace materialize
