// SPDX-License-Identifier: GPL-3.0-only
#pragma once

class QFileDevice;
class QImage;
class QIODevice;

namespace materialize {

QImage readTiff(QFileDevice &file);
QImage readTiff(QIODevice &input);
void writeTiff(const QImage &image, QFileDevice &file);

} // namespace materialize
