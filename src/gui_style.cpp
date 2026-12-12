// SPDX-License-Identifier: GPL-3.0-only
#include "gui_style.h"

#include <QApplication>
#include <QFont>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QProxyStyle>
#include <QPushButton>
#include <QStyleFactory>
#include <QStyleOption>

#include <algorithm>

namespace materialize {
namespace {

QColor gray(int brightness, int opacity)
{
    return {brightness, brightness, brightness, opacity};
}

constexpr int sliderThumbSize = 12;
constexpr int sliderTrackSize = 7;
constexpr int sliderThumbInputSize = 14;
constexpr int sliderInputThickness = 10;

QRect sliderInputRect(QRect bounds, Qt::Orientation orientation, const QWidget *widget)
{
    if (widget->property("fullWidthHitArea").toBool())
        return bounds;
    if (orientation == Qt::Horizontal && bounds.height() > sliderInputThickness) {
        bounds.translate(0, (bounds.height() - sliderInputThickness) / 2);
        bounds.setHeight(sliderInputThickness);
    } else if (orientation == Qt::Vertical && bounds.width() > sliderInputThickness) {
        bounds.translate((bounds.width() - sliderInputThickness) / 2, 0);
        bounds.setWidth(sliderInputThickness);
    }
    return bounds;
}

QRect sliderThumbHitRect(QRect handle, Qt::Orientation orientation)
{
    constexpr int outset = (sliderThumbInputSize - sliderThumbSize) / 2;
    return orientation == Qt::Horizontal ? handle.adjusted(-outset, 0, outset, 0) :
        handle.adjusted(0, -outset, 0, outset);
}

void drawSliderTrack(QRect bounds, bool horizontal, QPainter *painter)
{
    const auto rect = QRectF(bounds).adjusted(0.5, 0.5, -0.5, -0.5);
    QLinearGradient face(rect.topLeft(), horizontal ? rect.bottomLeft() : rect.topRight());
    face.setColorAt(0, gray(0, 153));
    face.setColorAt(0.4, gray(0, 119));
    face.setColorAt(0.65, gray(0, 85));
    face.setColorAt(1, gray(0, 85));
    painter->setPen(gray(0, 204));
    painter->setBrush(face);
    painter->drawRoundedRect(rect, 3, 3);
}

void drawSliderThumb(QRect bounds, const QStyleOptionSlider &option, bool pressed, QPainter *painter)
{
    const bool active = option.activeSubControls.testFlag(QStyle::SC_SliderHandle);
    const bool hovered = active && option.state.testFlag(QStyle::State_MouseOver);
    const auto rect = QRectF(bounds).adjusted(0.5, 0.5, -0.5, -0.5);
    QLinearGradient face(rect.topLeft(), rect.bottomLeft());
    face.setColorAt(0, gray(hovered || pressed ? 204 : 187, 204));
    face.setColorAt(0.27, gray(pressed ? 187 : 153, 204));
    face.setColorAt(0.49, gray(pressed ? 170 : 136, 204));
    face.setColorAt(0.58, gray(pressed ? 136 : 102, 204));
    face.setColorAt(0.80, gray(pressed ? 153 : 119, 204));
    face.setColorAt(1, gray(pressed ? 153 : 119, 204));
    painter->setPen(gray(pressed ? 153 : hovered ? 119 : 0, 204));
    painter->setBrush(face);
    painter->drawRoundedRect(rect, 3.5, 3.5);
}

void drawButtonFace(const QStyleOption *option, QPainter *painter, const QWidget *widget)
{
    const bool hovered = option->state.testFlag(QStyle::State_MouseOver);
    const bool pressed = option->state.testFlag(QStyle::State_Sunken);
    const bool selected = option->state.testFlag(QStyle::State_On) && widget->property("textureSize").toBool();
    const QRectF rect = QRectF(option->rect).adjusted(0.5, 0.5, -0.5, -0.5);
    QLinearGradient face(rect.topLeft(), rect.bottomLeft());
    const double height = rect.height();

    if (pressed) {
        face.setColorAt(0.0, gray(0, 143));
        face.setColorAt(0.42, gray(26, 143));
        face.setColorAt(0.60, gray(53, 143));
        face.setColorAt(1.0, gray(53, 143));
    } else {
        // The top bevel stays the same height as the button's center stretches.
        face.setColorAt(1.0 / height, gray(selected ? 187 : hovered ? 136 : 119, 170));
        face.setColorAt(2.0 / height, gray(selected ? 170 : hovered ? 136 : 102, 153));
        face.setColorAt(3.0 / height, gray(selected ? 153 : hovered ? 102 : 85, 153));
        face.setColorAt(4.0 / height, gray(selected ? 119 : 68, 153));
        const QColor shade = gray(selected ? 68 : 17, 136);
        const QColor base = gray(selected ? 85 : 51, 136);
        const double centerHeight = height - 11.0;
        face.setColorAt(5.0 / height, shade);
        face.setColorAt((5.0 + 0.30 * centerHeight) / height, shade);
        face.setColorAt((8.0 + 0.70 * centerHeight) / height, base);
        face.setColorAt(1.0, base);
    }

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing);
    if (!option->state.testFlag(QStyle::State_Enabled))
        painter->setOpacity(painter->opacity() * 0.6);
    painter->setBrush(Qt::NoBrush);
    painter->setPen(gray(pressed ? 146 : hovered ? 119 : 0, 204));
    painter->drawRoundedRect(rect, 4.5, 4.5);
    painter->setPen(Qt::NoPen);
    painter->setBrush(face);
    painter->drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 4.0, 4.0);
    painter->restore();
}

class MaterializeStyle final : public QProxyStyle {
public:
    using QProxyStyle::QProxyStyle;

    int pixelMetric(PixelMetric metric, const QStyleOption *option, const QWidget *widget) const override
    {
        if (dynamic_cast<const MaterialSlider *>(widget)
            && (metric == PM_SliderLength || metric == PM_SliderThickness || metric == PM_SliderControlThickness))
            return sliderThumbSize;
        switch (metric) {
        case PM_IndicatorWidth:
        case PM_IndicatorHeight:
        case PM_ExclusiveIndicatorWidth:
        case PM_ExclusiveIndicatorHeight:
            return 14;
        case PM_CheckBoxLabelSpacing:
        case PM_RadioButtonLabelSpacing:
            return 1;
        default:
            return QProxyStyle::pixelMetric(metric, option, widget);
        }
    }

    QRect subControlRect(ComplexControl control, const QStyleOptionComplex *option, SubControl part,
                         const QWidget *widget) const override
    {
        if (control != CC_Slider || !dynamic_cast<const MaterialSlider *>(widget))
            return QProxyStyle::subControlRect(control, option, part, widget);

        const auto &slider = *static_cast<const QStyleOptionSlider *>(option);
        const auto bounds = slider.rect;
        const bool horizontal = slider.orientation == Qt::Horizontal;
        const bool fullWidth = !horizontal && widget->property("fullWidthHitArea").toBool();
        if (part == SC_SliderGroove) {
            if (fullWidth)
                return bounds;
            return horizontal ? QRect(bounds.left(), bounds.center().y() - sliderTrackSize / 2, bounds.width(), sliderTrackSize) :
                QRect(bounds.center().x() - sliderTrackSize / 2, bounds.top(), sliderTrackSize, bounds.height());
        }
        if (part == SC_SliderHandle) {
            const int span = std::max(0, (horizontal ? bounds.width() : bounds.height()) - sliderThumbSize);
            const int travel = sliderPositionFromValue(slider.minimum, slider.maximum, slider.sliderPosition, span, slider.upsideDown);
            if (fullWidth)
                return QRect(bounds.left(), bounds.top() + travel, bounds.width(), sliderThumbSize);
            return horizontal ? QRect(bounds.left() + travel, bounds.top() + (bounds.height() - sliderThumbSize) / 2,
                                    sliderThumbSize, sliderThumbSize) :
                QRect(bounds.left() + (bounds.width() - sliderThumbSize) / 2, bounds.top() + travel,
                    sliderThumbSize, sliderThumbSize);
        }
        return {};
    }

    SubControl hitTestComplexControl(ComplexControl control, const QStyleOptionComplex *option,
                                     const QPoint &position, const QWidget *widget) const override
    {
        if (control != CC_Slider || !dynamic_cast<const MaterialSlider *>(widget))
            return QProxyStyle::hitTestComplexControl(control, option, position, widget);
        const auto &slider = *static_cast<const QStyleOptionSlider *>(option);
        if (!sliderInputRect(slider.rect, slider.orientation, widget).contains(position))
            return SC_None;
        const auto handle = subControlRect(control, option, SC_SliderHandle, widget);
        if (sliderThumbHitRect(handle, slider.orientation).contains(position))
            return SC_SliderHandle;
        return SC_SliderGroove;
    }

    void drawComplexControl(ComplexControl control, const QStyleOptionComplex *option, QPainter *painter,
                            const QWidget *widget) const override
    {
        const auto *materialSlider = dynamic_cast<const MaterialSlider *>(widget);
        if (control != CC_Slider || !materialSlider) {
            QProxyStyle::drawComplexControl(control, option, painter, widget);
            return;
        }
        const auto &slider = *static_cast<const QStyleOptionSlider *>(option);
        painter->save();
        painter->setRenderHint(QPainter::Antialiasing);
        if (!slider.state.testFlag(State_Enabled))
            painter->setOpacity(painter->opacity() * 0.6);
        auto groove = subControlRect(control, option, SC_SliderGroove, widget);
        auto handle = subControlRect(control, option, SC_SliderHandle, widget);
        if (slider.orientation == Qt::Vertical && widget->property("fullWidthHitArea").toBool()) {
            // The light sliders receive clicks across their cell and paint the track at its left edge.
            groove.translate((sliderThumbSize - sliderTrackSize) / 2, 0);
            groove.setWidth(sliderTrackSize);
            handle.setWidth(sliderThumbSize);
        }
        if (slider.subControls.testFlag(SC_SliderGroove))
            drawSliderTrack(groove, slider.orientation == Qt::Horizontal, painter);
        if (slider.subControls.testFlag(SC_SliderHandle))
            drawSliderThumb(handle, slider, materialSlider->isSliderDown(), painter);
        painter->restore();
    }

    void drawPrimitive(PrimitiveElement element, const QStyleOption *option, QPainter *painter,
                       const QWidget *widget) const override
    {
        if (element == PE_PanelButtonCommand && qobject_cast<const QPushButton *>(widget)
            && option->rect.height() >= 12) {
            drawButtonFace(option, painter, widget);
            return;
        }
        if (element != PE_IndicatorCheckBox && element != PE_IndicatorRadioButton) {
            QProxyStyle::drawPrimitive(element, option, painter, widget);
            return;
        }

        // Materialize's GUI.Toggle shows a beveled button with a lit center.
        const bool hovered = option->state.testFlag(State_MouseOver);
        const bool pressed = option->state.testFlag(State_Sunken);
        const bool selected = option->state.testFlag(State_On);
        const QRectF frame = QRectF(option->rect).adjusted(0.5, 0.5, -1.5, -1.5);
        QLinearGradient face(frame.topLeft(), frame.bottomLeft());
        face.setColorAt(0.08, gray(pressed ? 0 : hovered ? 136 : 119, 170));
        face.setColorAt(0.33, gray(pressed ? 17 : 68, 153));
        face.setColorAt(0.4, gray(17, 136));
        face.setColorAt(0.48, gray(17, 136));
        face.setColorAt(0.67, gray(51, 136));
        face.setColorAt(1.0, gray(51, 136));

        painter->save();
        painter->setRenderHint(QPainter::Antialiasing);
        if (!option->state.testFlag(State_Enabled))
            painter->setOpacity(painter->opacity() * 0.55);
        painter->setPen(gray(pressed ? 153 : hovered ? 119 : 0, 204));
        painter->setBrush(face);
        painter->drawRoundedRect(frame, 3.7, 3.7);
        painter->setPen(Qt::NoPen);
        if (selected) {
            const QRectF lamp = frame.adjusted(3.0, 2.6, -3.0, -3.2);
            painter->setBrush(gray(0, 187));
            painter->drawEllipse(lamp.translated(0, 1.0));
            painter->setBrush(gray(228, 204));
            painter->drawEllipse(lamp);
        } else if (option->state.testFlag(State_NoChange)) {
            painter->setBrush(gray(228, 204));
            painter->drawRoundedRect(frame.adjusted(3.0, 5.0, -3.0, -5.0), 1.0, 1.0);
        }
        painter->restore();
    }
};

} // namespace

void MaterialPanel::paintEvent(QPaintEvent *)
{
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    const QRectF outer(rect());
    QPainterPath face;
    face.addRoundedRect(outer.adjusted(2, 2, -2, -2), 5, 5);
    QPainterPath border;
    border.addRoundedRect(outer, 7, 7);
    border.addPath(face);
    painter.fillPath(border, gray(0, 204));

    // The stock window skin changes opacity below its 17-pixel title band.
    QLinearGradient color(0, 16.5, 0, 17.5);
    color.setColorAt(0, gray(68, 187));
    color.setColorAt(1, gray(68, 119));
    painter.fillPath(face, color);
}

bool MaterialSlider::event(QEvent *event)
{
    const auto type = event->type();
    if (isSliderDown() && (type == QEvent::UngrabMouse || type == QEvent::Hide ||
                           (type == QEvent::EnabledChange && !isEnabled()))) {
        setSliderDown(false);
        update();
    }
    return QSlider::event(event);
}

void MaterialSlider::mousePressEvent(QMouseEvent *event)
{
    if (event->button() != Qt::LeftButton || minimum() == maximum()) {
        QSlider::mousePressEvent(event);
        return;
    }

    QStyleOptionSlider option;
    initStyleOption(&option);
    const auto point = event->position().toPoint();
    if (!sliderInputRect(option.rect, orientation(), this).contains(point)) {
        event->ignore();
        return;
    }
    const QRect handle = style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderHandle, this);
    const bool horizontal = orientation() == Qt::Horizontal;
    const bool relative = sliderThumbHitRect(handle, orientation()).contains(point) ||
        (fineAdjustmentEnabled_ && event->modifiers().testFlag(Qt::ShiftModifier));
    const int extent = horizontal ? width() : height();
    const qreal start = option.upsideDown ? maximum() : minimum();
    const qreal end = option.upsideDown ? minimum() : maximum();
    // The original track has two pixels of negative padding along its axis.
    valuePerPixel_ = (end - start) / std::max(1, extent + 2 - sliderThumbInputSize);
    dragStartPosition_ = horizontal ? event->position().x() : event->position().y();
    dragStartValue_ = relative ? sliderPosition() :
        start + (dragStartPosition_ - sliderThumbInputSize * 0.5) * valuePerPixel_;
    event->accept();
    setSliderDown(true);
    if (!relative)
        setDragPosition(dragStartPosition_, event->modifiers());
    update();
}

void MaterialSlider::mouseMoveEvent(QMouseEvent *event)
{
    if (!isSliderDown()) {
        QSlider::mouseMoveEvent(event);
        return;
    }
    event->accept();
    setDragPosition(orientation() == Qt::Horizontal ? event->position().x() : event->position().y(), event->modifiers());
}

void MaterialSlider::mouseReleaseEvent(QMouseEvent *event)
{
    if (!isSliderDown() || event->button() != Qt::LeftButton) {
        QSlider::mouseReleaseEvent(event);
        return;
    }
    event->accept();
    setSliderDown(false);
    update();
}

void MaterialSlider::setDragPosition(qreal position, Qt::KeyboardModifiers modifiers)
{
    const qreal scale = fineAdjustmentEnabled_ && modifiers.testFlag(Qt::ShiftModifier) ? fineAdjustmentScale : 1.0;
    const qreal value = dragStartValue_ + (position - dragStartPosition_) * valuePerPixel_ * scale;
    const qreal bounded = std::clamp(value, qreal(minimum()), qreal(maximum()));
    if (fineAdjustmentEnabled_) {
        // Track each delta so pressing or releasing Shift during a drag does not move the thumb by itself.
        dragStartPosition_ = position;
        dragStartValue_ = bounded;
    }
    setSliderPosition(truncateMouseValues_ ? int(bounded) : qRound(bounded));
}

void installGuiStyle()
{
    QApplication::setStyle(new MaterializeStyle(QStyleFactory::create("Fusion")));
    QFont font = QApplication::font();
    font.setFamilies({QStringLiteral("Arial"), QStringLiteral("Liberation Sans")});
    font.setPixelSize(13);
    font.setStyleStrategy(QFont::StyleStrategy(font.styleStrategy() | QFont::NoSubpixelAntialias));
    QApplication::setFont(font);
}

} // namespace materialize
