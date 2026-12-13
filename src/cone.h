// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "material.h"
#include <atomic>

namespace materialize {

struct ConeMap {
    QImage image;
    QString key;
    QString error;
    qint64 milliseconds = 0;
    bool cached = false;
};

ConeMap generateCone(const QImage &height, Relief mode, const std::atomic_bool *cancel = nullptr);
QStringList conePaths(const QString &stem, Relief mode);
QByteArray coneMetadata(const ConeMap &cone, Relief mode);

}
