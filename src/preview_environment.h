// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QString>
#include <QVector3D>

#include <memory>
#include <span>

namespace materialize {

struct PreviewCubePixels {
    int side = 0;
    std::span<const QVector3D> texels;
};

class PreviewEnvironment {
public:
    void load(const QString &name);

    QVector3D background(QVector3D direction) const;
    QVector3D reflection(QVector3D direction, float perceptualRoughness) const;
    QVector3D ambientEmission(QVector3D normal) const;
    PreviewCubePixels probePixels(int level) const;

    bool operator==(const PreviewEnvironment &) const = default;

private:
    struct Data;
    std::shared_ptr<const Data> data_;
};

} // namespace materialize
