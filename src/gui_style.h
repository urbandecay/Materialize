// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QSlider>

namespace materialize {

void installGuiStyle();
inline constexpr float fineAdjustmentScale = 0.1f;

class MaterialPanel final : public QWidget {
public:
    using QWidget::QWidget;

protected:
    void paintEvent(QPaintEvent *event) override;
};

class MaterialSlider final : public QSlider {
public:
    using QSlider::QSlider;
    void setTruncateMouseValues(bool enabled) { truncateMouseValues_ = enabled; }
    void setFineAdjustmentEnabled(bool enabled) { fineAdjustmentEnabled_ = enabled; }

protected:
    bool event(QEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;

private:
    void setDragPosition(qreal position, Qt::KeyboardModifiers modifiers);

    qreal dragStartPosition_ = 0;
    qreal dragStartValue_ = 0;
    qreal valuePerPixel_ = 0;
    bool truncateMouseValues_ = false;
    bool fineAdjustmentEnabled_ = false;
};

} // namespace materialize
