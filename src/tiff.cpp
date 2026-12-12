// SPDX-License-Identifier: GPL-3.0-only
#include "tiff.h"
#include "material.h"

#include <QFile>
#include <QImageReader>
#include <QIODevice>
#include <QTransform>
#include <QtEndian>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>

#if __has_include(<tiffio.h>)
#include <tiffio.h>
#else
// Stable LibTIFF C ABI for Linux installations with the shared library and no SDK.
struct tiff;
using TIFF = tiff;
using thandle_t = void *;
using tmsize_t = intptr_t;
using toff_t = uint64_t;
extern "C" {
TIFF *TIFFFdOpen(int descriptor, const char *name, const char *mode);
TIFF *TIFFClientOpen(const char *name, const char *mode, thandle_t handle,
    tmsize_t (*read)(thandle_t, void *, tmsize_t), tmsize_t (*write)(thandle_t, void *, tmsize_t),
    toff_t (*seek)(thandle_t, toff_t, int), int (*close)(thandle_t), toff_t (*size)(thandle_t),
    int (*map)(thandle_t, void **, toff_t *), void (*unmap)(thandle_t, void *, toff_t));
void TIFFCleanup(TIFF *handle);
int TIFFGetField(TIFF *handle, uint32_t tag, ...);
int TIFFGetFieldDefaulted(TIFF *handle, uint32_t tag, ...);
int TIFFSetField(TIFF *handle, uint32_t tag, ...);
uint64_t TIFFScanlineSize64(TIFF *handle);
uint64_t TIFFTileSize64(TIFF *handle);
uint64_t TIFFTileRowSize64(TIFF *handle);
int TIFFIsTiled(TIFF *handle);
intptr_t TIFFReadTile(TIFF *handle, void *buffer, uint32_t x, uint32_t y, uint32_t z, uint16_t sample);
int TIFFReadScanline(TIFF *handle, void *buffer, uint32_t row, uint16_t sample);
int TIFFReadRGBAImageOriented(TIFF *handle, uint32_t width, uint32_t height, uint32_t *raster,
    int orientation, int stopOnError);
int TIFFWriteScanline(TIFF *handle, void *buffer, uint32_t row, uint16_t sample);
uint32_t TIFFDefaultStripSize(TIFF *handle, uint32_t request);
int TIFFWriteDirectory(TIFF *handle);
}

constexpr uint32_t TIFFTAG_IMAGEWIDTH = 256, TIFFTAG_IMAGELENGTH = 257, TIFFTAG_BITSPERSAMPLE = 258;
constexpr uint32_t TIFFTAG_COMPRESSION = 259, TIFFTAG_PHOTOMETRIC = 262, TIFFTAG_ORIENTATION = 274;
constexpr uint32_t TIFFTAG_SAMPLESPERPIXEL = 277, TIFFTAG_ROWSPERSTRIP = 278, TIFFTAG_PLANARCONFIG = 284;
constexpr uint32_t TIFFTAG_TILEWIDTH = 322, TIFFTAG_TILELENGTH = 323, TIFFTAG_EXTRASAMPLES = 338;
constexpr uint32_t TIFFTAG_SAMPLEFORMAT = 339;
constexpr int ORIENTATION_TOPLEFT = 1, ORIENTATION_TOPRIGHT = 2, ORIENTATION_BOTRIGHT = 3, ORIENTATION_BOTLEFT = 4;
constexpr int ORIENTATION_LEFTTOP = 5, ORIENTATION_RIGHTTOP = 6, ORIENTATION_RIGHTBOT = 7, ORIENTATION_LEFTBOT = 8;
constexpr int SAMPLEFORMAT_UINT = 1, SAMPLEFORMAT_VOID = 4, PLANARCONFIG_CONTIG = 1, COMPRESSION_NONE = 1;
constexpr int PLANARCONFIG_SEPARATE = 2;
constexpr int PHOTOMETRIC_MINISWHITE = 0, PHOTOMETRIC_MINISBLACK = 1, PHOTOMETRIC_RGB = 2;
constexpr int EXTRASAMPLE_ASSOCALPHA = 1, EXTRASAMPLE_UNASSALPHA = 2;
#endif

namespace materialize {
namespace {

using Tiff = std::unique_ptr<TIFF, decltype(&TIFFCleanup)>;

Tiff openTiff(QFileDevice &file, const char *mode)
{
    Tiff handle(TIFFFdOpen(file.handle(), QFile::encodeName(file.fileName()).constData(), mode), TIFFCleanup);
    if (!handle)
        throw Error("Could not open the TIFF image.");
    return handle;
}

struct TiffLayout {
    QImage::Format format = QImage::Format_Invalid;
    int channels = 0;
    int sampleBytes = 0;
    uint16_t planes = 1;

    int pixelBytes() const { return channels * sampleBytes / planes; }
};

TiffLayout directLayout(TIFF *handle, uint16_t photometric)
{
    uint16_t samples = 0, bits = 0, planar = 0, sampleFormat = 0;
    TIFFGetFieldDefaulted(handle, TIFFTAG_SAMPLESPERPIXEL, &samples);
    TIFFGetFieldDefaulted(handle, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(handle, TIFFTAG_PLANARCONFIG, &planar);
    TIFFGetFieldDefaulted(handle, TIFFTAG_SAMPLEFORMAT, &sampleFormat);
    if (sampleFormat != SAMPLEFORMAT_UINT && sampleFormat != SAMPLEFORMAT_VOID)
        return {};
    if (samples == 1 && (photometric == PHOTOMETRIC_MINISBLACK || photometric == PHOTOMETRIC_MINISWHITE)) {
        if (bits == 8)
            return {QImage::Format_Grayscale8, 1, 1};
        if (bits == 16)
            return {QImage::Format_Grayscale16, 1, 2};
    }
    if ((bits != 8 && bits != 16) || photometric != PHOTOMETRIC_RGB ||
        (planar != PLANARCONFIG_CONTIG && planar != PLANARCONFIG_SEPARATE))
        return {};
    const bool wide = bits == 16;
    const uint16_t planes = planar == PLANARCONFIG_SEPARATE ? samples : 1;
    if (samples == 3)
        return {wide ? QImage::Format_RGBX64 : QImage::Format_RGB888, 3, bits / 8, planes};
    uint16_t extraCount = 0;
    uint16_t *extra = nullptr;
    if (samples == 4 && TIFFGetField(handle, TIFFTAG_EXTRASAMPLES, &extraCount, &extra) && extraCount == 1) {
        if (extra[0] == EXTRASAMPLE_UNASSALPHA)
            return {wide ? QImage::Format_RGBA64 : QImage::Format_RGBA8888, 4, bits / 8, planes};
        if (extra[0] == EXTRASAMPLE_ASSOCALPHA)
            return {wide ? QImage::Format_RGBA64_Premultiplied : QImage::Format_RGBA8888_Premultiplied,
                4, bits / 8, planes};
    }
    return {};
}

void copyPixels(uchar *target, const char *source, qsizetype count, int targetPixelBytes,
    const TiffLayout &layout, uint16_t plane)
{
    const int sourcePixelBytes = layout.pixelBytes();
    if (targetPixelBytes == sourcePixelBytes) {
        std::memcpy(target, source, count * targetPixelBytes);
        return;
    }
    target += plane * layout.sampleBytes;
    for (qsizetype x = 0; x < count; ++x) {
        std::memcpy(target, source, sourcePixelBytes);
        source += sourcePixelBytes;
        target += targetPixelBytes;
    }
}

void readTiles(TIFF *handle, QImage &image, const TiffLayout &layout, uint16_t plane, uint64_t limit)
{
    uint32_t tileWidth = 0, tileHeight = 0;
    TIFFGetField(handle, TIFFTAG_TILEWIDTH, &tileWidth);
    TIFFGetField(handle, TIFFTAG_TILELENGTH, &tileHeight);
    const uint64_t tileSize = TIFFTileSize64(handle);
    const uint64_t stride = TIFFTileRowSize64(handle);
    const auto pixelBytes = image.depth() / 8;
    if (!tileWidth || !tileHeight || tileSize > limit || stride != uint64_t(tileWidth) * layout.pixelBytes() ||
        tileSize / stride < tileHeight)
        throw Error("Invalid TIFF tile dimensions.");

    QByteArray tile(qsizetype(tileSize), Qt::Uninitialized);
    const auto width = uint32_t(image.width()), height = uint32_t(image.height());
    for (uint32_t y = 0; y < height; y += tileHeight) {
        const auto rows = std::min(tileHeight, height - y);
        for (uint32_t x = 0; x < width; x += tileWidth) {
            if (TIFFReadTile(handle, tile.data(), x, y, 0, plane) != tile.size())
                throw Error("Could not decode a TIFF tile.");
            const auto columns = std::min(tileWidth, width - x);
            for (uint32_t row = 0; row < rows; ++row)
                copyPixels(image.scanLine(y + row) + qsizetype(x) * pixelBytes,
                    tile.constData() + row * stride, columns, pixelBytes, layout, plane);
        }
    }
}

void readScanlines(TIFF *handle, QImage &image, const TiffLayout &layout, uint16_t plane)
{
    const int pixelBytes = image.depth() / 8;
    const qsizetype rowBytes = qsizetype(image.width()) * layout.pixelBytes();
    if (TIFFScanlineSize64(handle) != uint64_t(rowBytes))
        throw Error("Invalid TIFF scanline size.");
    const bool direct = pixelBytes == layout.pixelBytes();
    QByteArray scanline(direct ? 0 : rowBytes, Qt::Uninitialized);
    for (int y = 0; y < image.height(); ++y) {
        auto *row = image.scanLine(y);
        if (TIFFReadScanline(handle, direct ? row : reinterpret_cast<uchar *>(scanline.data()), uint32_t(y), plane) < 0)
            throw Error("Could not decode a TIFF scanline.");
        if (!direct)
            copyPixels(row, scanline.constData(), image.width(), pixelBytes, layout, plane);
    }
}

QImage orient(QImage image, uint16_t orientation)
{
    switch (orientation) {
    case ORIENTATION_TOPRIGHT: return image.mirrored(true, false);
    case ORIENTATION_BOTRIGHT: return image.mirrored(true, true);
    case ORIENTATION_BOTLEFT: return image.mirrored(false, true);
    case ORIENTATION_LEFTTOP: return image.transformed(QTransform().rotate(90)).mirrored(true, false);
    case ORIENTATION_RIGHTTOP: return image.transformed(QTransform().rotate(90));
    case ORIENTATION_RIGHTBOT: return image.transformed(QTransform().rotate(90)).mirrored(false, true);
    case ORIENTATION_LEFTBOT: return image.transformed(QTransform().rotate(-90));
    default: return image;
    }
}

QImage decodeTiff(TIFF *tiff)
{
    uint32_t width = 0, height = 0;
    uint16_t photometric = 0, orientation = ORIENTATION_TOPLEFT;
    TIFFGetField(tiff, TIFFTAG_IMAGEWIDTH, &width);
    TIFFGetField(tiff, TIFFTAG_IMAGELENGTH, &height);
    const bool hasPhotometric = TIFFGetField(tiff, TIFFTAG_PHOTOMETRIC, &photometric);
    TIFFGetFieldDefaulted(tiff, TIFFTAG_ORIENTATION, &orientation);
    const int allocation = QImageReader::allocationLimit();
    const uint64_t limit = allocation > 0 ? uint64_t(allocation) * 1024 * 1024 :
        uint64_t(std::numeric_limits<qsizetype>::max());
    const auto layout = hasPhotometric ? directLayout(tiff, photometric) : TiffLayout{};
    const bool direct = layout.format != QImage::Format_Invalid;
    const auto format = direct ? layout.format : QImage::Format_RGBA8888_Premultiplied;
    const int pixelBytes = QImage::toPixelFormat(format).bitsPerPixel() / 8;
    if (!width || !height || width > INT_MAX || height > INT_MAX ||
        uint64_t(width) * height > limit / std::max(4, pixelBytes))
        throw Error("The TIFF dimensions exceed the image allocation limit.");

    QImage image(width, height, format);
    if (image.isNull())
        throw Error("Could not allocate the TIFF image.");

    if (!direct) {
        // Read in file order. Apply all eight orientations consistently, including axis exchange.
        if (!TIFFSetField(tiff, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT) ||
            !TIFFReadRGBAImageOriented(tiff, width, height, reinterpret_cast<uint32_t *>(image.bits()), ORIENTATION_TOPLEFT, 1))
            throw Error("Could not decode the TIFF image.");
        if constexpr (std::endian::native == std::endian::big) {
            auto *pixels = reinterpret_cast<uint32_t *>(image.bits());
            qToLittleEndian<uint32_t>(pixels, qsizetype(width) * height, pixels);
        }
    } else {
        if (format == QImage::Format_RGBX64)
            image.fill(Qt::black); // Initialize the opaque fourth component before unpacking RGB.
        const bool tiled = TIFFIsTiled(tiff);
        for (uint16_t plane = 0; plane < layout.planes; ++plane) {
            if (tiled)
                readTiles(tiff, image, layout, plane, limit);
            else
                readScanlines(tiff, image, layout, plane);
        }
    }
    if (direct && photometric == PHOTOMETRIC_MINISWHITE) {
        const auto rowBytes = qsizetype(width) * pixelBytes;
        for (uint32_t y = 0; y < height; ++y) {
            auto *row = image.scanLine(y);
            for (qsizetype i = 0; i < rowBytes; ++i)
                row[i] = ~row[i];
        }
    }
    if (format == QImage::Format_RGBA64_Premultiplied)
        image = std::move(image).convertToFormat(QImage::Format_RGBA64);
    else if (!direct)
        image = std::move(image).convertToFormat(QImage::Format_RGBA8888);
    image = orient(std::move(image), orientation);
    if (image.isNull())
        throw Error("Could not store the decoded TIFF image.");
    return image;
}

} // namespace

QImage readTiff(QFileDevice &file)
{
    const auto handle = openTiff(file, "r");
    return decodeTiff(handle.get());
}

QImage readTiff(QIODevice &input)
{
    const auto read = [](thandle_t handle, void *data, tmsize_t size) -> tmsize_t {
        return static_cast<QIODevice *>(handle)->read(static_cast<char *>(data), size);
    };
    const auto seek = [](thandle_t handle, toff_t offset, int origin) -> toff_t {
        auto &input = *static_cast<QIODevice *>(handle);
        if (origin != SEEK_SET && origin != SEEK_CUR && origin != SEEK_END)
            return toff_t(-1);
        const qint64 base = origin == SEEK_SET ? 0 : origin == SEEK_CUR ? input.pos() : input.size();
        const qint64 relative = std::bit_cast<qint64>(offset);
        if (relative < -base || relative > input.size() - base || !input.seek(base + relative))
            return toff_t(-1);
        return input.pos();
    };
    const auto size = [](thandle_t handle) -> toff_t { return static_cast<QIODevice *>(handle)->size(); };
    const auto write = [](thandle_t, void *, tmsize_t) -> tmsize_t { return -1; };
    const auto close = [](thandle_t) { return 0; };
    const Tiff handle(TIFFClientOpen("TIFF input", "rm", &input, read, write, seek, close, size, nullptr, nullptr), TIFFCleanup);
    if (!handle)
        throw Error("Could not open the TIFF image.");
    return decodeTiff(handle.get());
}

void writeTiff(const QImage &image, QFileDevice &file)
{
    const auto handle = openTiff(file, "w");
    auto *tiff = handle.get();
    const bool gray = image.format() == QImage::Format_Grayscale8 || image.format() == QImage::Format_Grayscale16;
    const bool alpha = image.hasAlphaChannel();
    const bool wide = image.format() == QImage::Format_RGBX64 || image.format() == QImage::Format_RGBA64 ||
        image.format() == QImage::Format_RGBA64_Premultiplied;
    const auto color = wide ? (alpha ? QImage::Format_RGBA64 : QImage::Format_RGBX64) :
        (alpha ? QImage::Format_RGBA8888 : QImage::Format_RGB888);
    auto source = gray ? image : image.convertToFormat(color);
    if (source.isNull() ||
        !TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, uint32_t(image.width())) ||
        !TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, uint32_t(image.height())) ||
        !TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, gray ? 1 : alpha ? 4 : 3) ||
        !TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, gray ? source.depth() : wide ? 16 : 8) ||
        !TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC, gray ? PHOTOMETRIC_MINISBLACK : PHOTOMETRIC_RGB) ||
        !TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) ||
        !TIFFSetField(tiff, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT) ||
        !TIFFSetField(tiff, TIFFTAG_COMPRESSION, COMPRESSION_NONE) ||
        !TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, TIFFDefaultStripSize(tiff, 0)))
        throw Error("Could not set the TIFF image format.");
    uint16_t alphaMode = EXTRASAMPLE_UNASSALPHA;
    if (alpha && !TIFFSetField(tiff, TIFFTAG_EXTRASAMPLES, 1, &alphaMode))
        throw Error("Could not set the TIFF alpha channel.");

    const bool packRgb = wide && !alpha;
    QByteArray packed(packRgb ? qsizetype(source.width()) * 6 : 0, Qt::Uninitialized);
    for (int y = 0; y < source.height(); ++y) {
        auto *row = source.scanLine(y);
        if (packRgb) {
            auto *target = packed.data();
            for (int x = 0; x < source.width(); ++x)
                std::memcpy(target + qsizetype(x) * 6, row + qsizetype(x) * 8, 6);
            row = reinterpret_cast<uchar *>(target);
        }
        if (TIFFWriteScanline(tiff, row, uint32_t(y), 0) < 0)
            throw Error("Could not write a TIFF scanline.");
    }
    if (!TIFFWriteDirectory(tiff))
        throw Error("Could not finish the TIFF image.");
}

} // namespace materialize
