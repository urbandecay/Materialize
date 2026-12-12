// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QSize>
#include <QVector3D>
#include <QtEndian>

#include <array>

namespace materialize {

inline int bc1Bytes(QSize size)
{
    return ((size.width() + 3) / 4) * ((size.height() + 3) / 4) * 8;
}

inline QVector3D unpackRgb565(quint16 color)
{
    const int r = (color >> 11) & 31, g = (color >> 5) & 63, b = color & 31;
    return {float((r << 3) | (r >> 2)), float((g << 2) | (g >> 4)), float((b << 3) | (b >> 2))};
}

template<typename WritePixel>
void decodeBc1(QSize size, const uchar *source, WritePixel write)
{
    using Color = QVector3D;
    for (int y = 0; y < size.height(); y += 4) {
        for (int x = 0; x < size.width(); x += 4, source += 8) {
            const auto c0 = qFromLittleEndian<quint16>(source);
            const auto c1 = qFromLittleEndian<quint16>(source + 2);
            const Color a = unpackRgb565(c0), b = unpackRgb565(c1);
            const std::array<Color, 4> palette = c0 > c1 ?
                std::array<Color, 4>{a, b, (a * 2 + b) / 3, (a + b * 2) / 3} :
                std::array<Color, 4>{a, b, (a + b) / 2, Color()};
            const auto indices = qFromLittleEndian<quint32>(source + 4);
            for (int row = 0; row < 4 && y + row < size.height(); ++row) {
                for (int column = 0; column < 4 && x + column < size.width(); ++column) {
                    const auto color = (indices >> (2 * (row * 4 + column))) & 3;
                    write(x + column, y + row, palette[color] / 255.0f);
                }
            }
        }
    }
}

} // namespace materialize
