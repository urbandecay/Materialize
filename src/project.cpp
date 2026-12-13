// SPDX-License-Identifier: GPL-3.0-only
#include "project.h"
#include "cone.h"
#include "parallel_rows.h"
#include "tiff.h"

#include <QBuffer>
#include <QColor>
#include <QColorSpace>
#include <QDataStream>
#include <QDir>
#include <QDomDocument>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QImageWriter>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLockFile>
#include <QSaveFile>
#include <QSet>
#include <QTemporaryDir>
#include <QXmlStreamReader>
#include <QXmlStreamWriter>
#include <QtEndian>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <vector>

namespace materialize {
namespace {

constexpr quint32 signature = 0x4d544c5a; // MTLZ
constexpr quint32 version = 1;
constexpr quint32 maxMetadata = 1024 * 1024;
constexpr quint32 maxPng = 256 * 1024 * 1024;
constexpr std::size_t heightSamplesPerChunk = 32768;

QString fileMessage(const QString &path, const QString &message)
{
    return QStringLiteral("%1 — %2").arg(QDir::toNativeSeparators(path), message);
}

bool validPngChunk(QByteArrayView type, QByteArrayView data)
{
    quint32 crc = 0xffffffff;
    for (const auto bytes : {type, data.first(data.size() - 4)}) {
        for (const auto byte : bytes) {
            crc ^= uchar(byte);
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
        }
    }
    return ~crc == qFromBigEndian<quint32>(data.end() - 4);
}

struct PngGamma {
    double value = 0;
    bool grayscale4 = false;
};

PngGamma pngFileGamma(QIODevice &file)
{
    if (file.read(8) != QByteArrayView("\x89PNG\r\n\x1a\n", 8))
        return {};
    const auto imageHeader = file.read(25);
    if (imageHeader.size() != 25 || qFromBigEndian<quint32>(imageHeader.constData()) != 13 ||
        QByteArrayView(imageHeader).sliced(4, 4) != "IHDR")
        return {};

    PngGamma gamma{0, imageHeader[16] == 4 && imageHeader[17] == 0};
    while (file.bytesAvailable() >= 8) {
        const auto header = file.read(8);
        if (header.size() != 8)
            break;
        const qint64 length = qFromBigEndian<quint32>(header.constData());
        const auto type = QByteArrayView(header).last(4);
        if (type == "IDAT" || type == "IEND" || length + 4 > file.bytesAvailable())
            break;
        if ((type == "gAMA" && length == 4) || (type == "sRGB" && length == 1)) {
            const auto data = file.read(length + 4);
            if (data.size() != length + 4 || !validPngChunk(type, data))
                continue;
            if (type == "sRGB" && uchar(data[0]) <= 3)
                return {};
            if (type == "gAMA")
                gamma.value = qFromBigEndian<quint32>(data.constData()) / 100000.0;
        } else if (!file.seek(file.pos() + length + 4)) {
            break;
        }
    }
    return gamma;
}

template<typename Pixel, typename Correct>
void correctPngRows(QImage &image, Correct correct)
{
    auto *pixels = image.bits();
    const auto stride = image.bytesPerLine();
    rows(image.size(), [&](int y) {
        auto *line = reinterpret_cast<Pixel *>(pixels + y * stride);
        for (int x = 0; x < image.width(); ++x)
            line[x] = correct(line[x]);
    });
}

template<typename Channel>
std::vector<Channel> gammaTable(double exponent)
{
    constexpr int maximum = std::numeric_limits<Channel>::max();
    std::vector<Channel> table(maximum + 1);
    for (int i = 0; i <= maximum; ++i)
        table[i] = std::lround(maximum * std::pow(double(i) / maximum, exponent));
    return table;
}

void applyPngGamma(QImage &image, PngGamma gamma)
{
    // The Windows importer decodes tagged PNGs for a display gamma of 2.2.
    const double product = gamma.value * 2.2;
    if (gamma.value <= 0 || std::abs(product - 1) <= 0.05)
        return;
    const double exponent = std::round(100000 / product) / 100000;
    if (std::abs(exponent - 1) <= 0.05)
        return;

    const auto format = image.format();
    if (format == QImage::Format_Grayscale16 || format == QImage::Format_RGBX64 || format == QImage::Format_RGBA64) {
        const auto table = gammaTable<quint16>(exponent);
        if (format == QImage::Format_Grayscale16) {
            correctPngRows<quint16>(image, [&](quint16 gray) { return table[gray]; });
        } else {
            correctPngRows<QRgba64>(image, [&](QRgba64 color) {
                return qRgba64(table[color.red()], table[color.green()], table[color.blue()], color.alpha());
            });
        }
    } else {
        auto table = gammaTable<uchar>(exponent);
        if (gamma.grayscale4 && !image.hasAlphaChannel()) {
            // FreeImage retains four bits through gamma correction for opaque grayscale PNGs.
            for (auto &value : table)
                value = (value >> 4) * 17;
        }
        const auto correct = [&](QRgb color) {
            return qRgba(table[qRed(color)], table[qGreen(color)], table[qBlue(color)], qAlpha(color));
        };
        if (image.colorCount() > 0) {
            auto palette = image.colorTable();
            std::transform(palette.begin(), palette.end(), palette.begin(), correct);
            image.setColorTable(palette);
        } else if (format == QImage::Format_Grayscale8) {
            correctPngRows<uchar>(image, [&](uchar gray) { return table[gray]; });
        } else {
            image = std::move(image).convertToFormat(image.hasAlphaChannel() ? QImage::Format_ARGB32 : QImage::Format_RGB32);
            if (image.isNull())
                throw Error("Could not prepare the PNG colors.");
            correctPngRows<QRgb>(image, correct);
        }
    }
    // These samples are already display-encoded when they are written back to disk.
    image.setColorSpace(QColorSpace{});
}

constexpr int bmpInfoSize = 40;
constexpr int bmpHeaderSize = 14 + bmpInfoSize;

QImage readBmpAlpha(QIODevice &file)
{
    const auto header = file.peek(bmpHeaderSize);
    const auto *data = header.constData();
    if (header.size() != bmpHeaderSize || !header.startsWith("BM") ||
        qFromLittleEndian<quint32>(data + 14) != bmpInfoSize || qFromLittleEndian<quint16>(data + 26) != 1 ||
        qFromLittleEndian<quint16>(data + 28) != 32 || qFromLittleEndian<quint32>(data + 30) != 0)
        return {};

    // Materialize's FreeImage BMPs store straight alpha in the fourth byte of uncompressed 32-bit rows.
    const qint32 width = qFromLittleEndian<qint32>(data + 18);
    const qint32 storedHeight = qFromLittleEndian<qint32>(data + 22);
    const qint64 height = std::abs(qint64(storedHeight));
    const qint64 offset = qFromLittleEndian<quint32>(data + 10);
    const int limit = QImageReader::allocationLimit();
    if (width <= 0 || height == 0 || height > std::numeric_limits<int>::max() ||
        (limit > 0 && quint64(width) * height * 4 > quint64(limit) * 1024 * 1024))
        throw Error("The BMP dimensions exceed the image allocation limit.");
    const qint64 rowBytes = qint64(width) * 4;
    if (offset < bmpHeaderSize || offset > file.size() || (file.size() - offset) / rowBytes < height || !file.seek(offset))
        throw Error("Incomplete BMP pixels.");

    QImage image(width, int(height), QImage::Format_ARGB32);
    if (image.isNull())
        throw Error("Could not allocate the BMP image.");
    image.setDotsPerMeterX(qFromLittleEndian<qint32>(data + 38));
    image.setDotsPerMeterY(qFromLittleEndian<qint32>(data + 42));
    for (int y = 0; y < image.height(); ++y) {
        auto *line = image.scanLine(storedHeight < 0 ? y : image.height() - 1 - y);
        if (file.read(reinterpret_cast<char *>(line), rowBytes) != rowBytes)
            throw Error("Incomplete BMP pixels.");
        if constexpr (std::endian::native == std::endian::big)
            qFromLittleEndian<quint32>(line, width, line);
    }
    return image;
}

void writeBmpAlpha(const QImage &image, QIODevice &device)
{
    const quint64 pixelBytes = quint64(image.width()) * image.height() * 4;
    if (pixelBytes > std::numeric_limits<quint32>::max() - bmpHeaderSize)
        throw Error("The image is too large for BMP.");
    const auto source = image.convertToFormat(QImage::Format_ARGB32);
    if (source.isNull())
        throw Error("Could not prepare the BMP pixels.");

    QByteArray header(bmpHeaderSize, 0);
    header[0] = 'B';
    header[1] = 'M';
    qToLittleEndian<quint32>(bmpHeaderSize + pixelBytes, header.data() + 2);
    qToLittleEndian<quint32>(bmpHeaderSize, header.data() + 10);
    qToLittleEndian<quint32>(bmpInfoSize, header.data() + 14);
    qToLittleEndian<qint32>(source.width(), header.data() + 18);
    qToLittleEndian<qint32>(source.height(), header.data() + 22);
    qToLittleEndian<quint16>(1, header.data() + 26);
    qToLittleEndian<quint16>(32, header.data() + 28);
    qToLittleEndian<qint32>(source.dotsPerMeterX(), header.data() + 38);
    qToLittleEndian<qint32>(source.dotsPerMeterY(), header.data() + 42);
    if (device.write(header) != header.size())
        throw Error(device.errorString());

    std::vector<quint32> littleEndian;
    if constexpr (std::endian::native == std::endian::big)
        littleEndian.resize(source.width());
    const qint64 rowBytes = qint64(source.width()) * 4;
    for (int y = source.height() - 1; y >= 0; --y) {
        const auto *line = source.constScanLine(y);
        if constexpr (std::endian::native == std::endian::big) {
            qToLittleEndian<quint32>(line, source.width(), littleEndian.data());
            line = reinterpret_cast<const uchar *>(littleEndian.data());
        }
        if (device.write(reinterpret_cast<const char *>(line), rowBytes) != rowBytes)
            throw Error(device.errorString());
    }
}

QImage readTga(QIODevice &device)
{
    const auto header = device.read(18);
    if (header.size() != 18)
        throw Error("Incomplete TGA header.");
    const auto *data = reinterpret_cast<const uchar *>(header.constData());
    const int mapKind = data[1], type = data[2], depth = data[16], flags = data[17];
    const int width = qFromLittleEndian<quint16>(data + 12);
    const int height = qFromLittleEndian<quint16>(data + 14);
    const bool rle = type >= 9 && type <= 11;
    const int kind = rle ? type - 8 : type;
    const bool indexed = kind == 1, grayscale = kind == 3;
    const int firstEntry = qFromLittleEndian<quint16>(data + 3);
    const int entries = qFromLittleEndian<quint16>(data + 5);
    const int paletteDepth = data[7];
    const int pixelBytes = (depth + 7) / 8;
    if (!width || !height || qint64(width) * height > maxPng / 4 || kind < 1 || kind > 3 ||
        ((flags >> 6) != 0) ||
        (indexed && (mapKind != 1 || entries == 0 || (depth != 8 && depth != 16))) ||
        (grayscale && depth != 8 && depth != 16) ||
        (kind == 2 && depth != 15 && depth != 16 && depth != 24 && depth != 32))
        throw Error("Unsupported TGA image.");
    if (device.skip(data[0]) != data[0])
        throw Error("Incomplete TGA image ID.");

    const auto decodeColor = [flags](const uchar *p, int bits) {
        if (bits == 15 || bits == 16) {
            const auto packed = qFromLittleEndian<quint16>(p);
            const auto channel = [packed](int shift) { return ((packed >> shift) & 31) * 255 / 31; };
            const int alpha = bits == 16 && (flags & 15) == 1 && (packed & 0x8000) == 0 ? 0 : 255;
            return qRgba(channel(10), channel(5), channel(0), alpha);
        }
        return qRgba(p[2], p[1], p[0], bits == 32 ? p[3] : 255);
    };

    std::vector<QRgb> palette;
    if (mapKind == 1) {
        if (paletteDepth != 15 && paletteDepth != 16 && paletteDepth != 24 && paletteDepth != 32)
            throw Error("Unsupported TGA palette.");
        palette.resize(entries);
        const int entryBytes = (paletteDepth + 7) / 8;
        const auto bytes = device.read(entries * entryBytes);
        if (bytes.size() != entries * entryBytes)
            throw Error("Incomplete TGA palette.");
        for (int i = 0; i < entries; ++i)
            palette[i] = decodeColor(reinterpret_cast<const uchar *>(bytes.constData()) + i * entryBytes,
                                     paletteDepth);
    }

    const bool hasAlpha = (grayscale && depth == 16) || (!indexed && depth == 32) ||
        (!indexed && depth == 16 && (flags & 15) == 1) ||
        (indexed && (paletteDepth == 32 || (paletteDepth == 16 && (flags & 15) == 1)));
    const bool gray8 = grayscale && depth == 8;
    QImage image(width, height, gray8 ? QImage::Format_Grayscale8 :
                  hasAlpha ? QImage::Format_ARGB32 : QImage::Format_RGB32);
    if (image.isNull())
        throw Error("Could not allocate the TGA image.");

    // Keep only a small input buffer alongside the decoded image. A pixel can straddle two reads.
    std::array<uchar, 64 * 1024> buffer;
    qsizetype position = 0, available = 0;
    const auto takeBytes = [&](qsizetype length, const char *error) {
        if (available - position < length) {
            available -= position;
            std::memmove(buffer.data(), buffer.data() + position, available);
            position = 0;
            while (available < length) {
                const auto received = device.read(reinterpret_cast<char *>(buffer.data()) + available,
                    qsizetype(buffer.size()) - available);
                if (received <= 0)
                    throw Error(error);
                available += received;
            }
        }
        const auto *bytes = buffer.data() + position;
        position += length;
        return bytes;
    };
    const auto nextPixel = [&]() -> QRgb {
        const auto *pixel = takeBytes(pixelBytes, "Incomplete TGA pixels.");
        if (grayscale)
            return qRgba(pixel[0], pixel[0], pixel[0], depth == 16 ? pixel[1] : 255);
        if (indexed) {
            const int entry = (depth == 8 ? pixel[0] : qFromLittleEndian<quint16>(pixel)) - firstEntry;
            if (entry < 0 || entry >= entries)
                throw Error("Invalid TGA palette index.");
            return palette[entry];
        }
        return decodeColor(pixel, depth);
    };

    const int count = width * height;
    const bool topToBottom = flags & 32;
    const bool rightToLeft = flags & 16;
    int packetRemaining = rle ? 0 : count;
    bool repeat = false;
    QRgb repeated = 0;
    for (int row = 0; row < height; ++row) {
        auto *line = image.scanLine(topToBottom ? row : height - 1 - row);
        for (int column = 0; column < width; ++column, --packetRemaining) {
            if (packetRemaining == 0) {
                const auto control = *takeBytes(1, "Incomplete TGA packet.");
                packetRemaining = (control & 127) + 1;
                if (packetRemaining > count - row * width - column)
                    throw Error("Invalid TGA packet length.");
                repeat = control & 128;
                if (repeat)
                    repeated = nextPixel();
            }
            const int x = rightToLeft ? width - 1 - column : column;
            const QRgb value = repeat ? repeated : nextPixel();
            if (gray8)
                line[x] = qRed(value);
            else
                reinterpret_cast<QRgb *>(line)[x] = value;
        }
    }
    return image;
}

void writeTga(const QImage &image, QIODevice &device)
{
    const bool gray = image.format() == QImage::Format_Grayscale8 || image.format() == QImage::Format_Grayscale16;
    const bool alpha = image.hasAlphaChannel();
    const int bytes = gray ? 1 : alpha ? 4 : 3;
    if (image.width() > 65535 || image.height() > 65535)
        throw Error("The image is too large for TGA.");
    QByteArray header(18, 0);
    header[2] = gray ? 3 : 2;
    qToLittleEndian<quint16>(image.width(), header.data() + 12);
    qToLittleEndian<quint16>(image.height(), header.data() + 14);
    header[16] = 8 * bytes;
    header[17] = alpha ? 8 : 0;
    if (device.write(header) != header.size())
        throw Error(device.errorString());

    const QImage source = image.convertToFormat(gray ? QImage::Format_Grayscale8 : QImage::Format_ARGB32);
    QByteArray row(source.width() * bytes, Qt::Uninitialized);
    for (int y = source.height() - 1; y >= 0; --y) {
        if (gray) {
            std::copy_n(source.constScanLine(y), source.width(), row.data());
        } else {
            const auto *line = reinterpret_cast<const QRgb *>(source.constScanLine(y));
            for (int x = 0; x < source.width(); ++x) {
                row[x * bytes] = qBlue(line[x]);
                row[x * bytes + 1] = qGreen(line[x]);
                row[x * bytes + 2] = qRed(line[x]);
                if (alpha)
                    row[x * bytes + 3] = qAlpha(line[x]);
            }
        }
        if (device.write(row) != row.size())
            throw Error(device.errorString());
    }
    constexpr char footer[] = "\0\0\0\0\0\0\0\0TRUEVISION-XFILE.";
    if (device.write(footer, sizeof(footer)) != sizeof(footer))
        throw Error(device.errorString());
}

QSize thumbnailSize(QSize dimensions, int maximumSize)
{
    const double scale = double(maximumSize) / std::max(dimensions.width(), dimensions.height());
    return {std::max(1, qRound(dimensions.width() * scale)), std::max(1, qRound(dimensions.height() * scale))};
}

ImagePreview readRasterImage(QIODevice &device, const QString &format, int jpegPreviewSize = 0)
{
    if (format == "bmp") {
        auto image = readBmpAlpha(device);
        if (!image.isNull()) {
            const QSize dimensions = image.size();
            return {std::move(image), dimensions};
        }
    }
    const auto gamma = format == "png" ? pngFileGamma(device) : PngGamma{};
    if (format == "png" && !device.seek(0))
        throw Error(device.errorString());
    QImageReader reader(&device);
    const bool jpeg = reader.format() == "jpeg";
    reader.setAutoTransform(!jpeg);
    // Materialize uses FreeImage's fast JPEG decode at the stored raster orientation.
    QSize originalSize;
    if (jpeg) {
        reader.setQuality(0);
        const int allocationLimit = QImageReader::allocationLimit();
        if (jpegPreviewSize > 0 && allocationLimit > 0) {
            originalSize = reader.size();
            const auto maxPixels = qint64(allocationLimit) * 256 * 1024;
            if (originalSize.isValid() && qint64(originalSize.width()) * originalSize.height() > maxPixels)
                reader.setScaledSize(thumbnailSize(originalSize, jpegPreviewSize));
        }
    }
    QImage image = reader.read();
    if (image.isNull())
        throw Error(reader.errorString());
    applyPngGamma(image, gamma);
    if (!originalSize.isValid())
        originalSize = image.size();
    return {std::move(image), originalSize};
}

template<typename Text>
QDomDocument xmlDocument(const Text &xml, const QString &rootTag)
{
    QDomDocument doc;
    QString reason;
    int line = 0, column = 0;
    if (!doc.setContent(xml, &reason, &line, &column))
        throw Error(QStringLiteral("XML error at line %1, column %2 — %3").arg(line).arg(column).arg(reason));
    if (doc.documentElement().tagName() != rootTag)
        throw Error(QStringLiteral("Expected an XML %1 document.").arg(rootTag));
    return doc;
}

QString element(const QDomElement &parent, const QString &key)
{
    return parent.firstChildElement(key).text().trimmed();
}

struct PreviewField {
    const char *name;
    float PreviewSettings::*member;
    float minimum;
    float maximum;
};

Relief readRelief(const QString &id)
{
    for (size_t i = 0; i < reliefIds.size(); ++i)
        if (id == reliefIds[i])
            return static_cast<Relief>(i);
    return Relief::Off;
}

constexpr std::array previewFields = {
    PreviewField{"TexTilingX", &PreviewSettings::tilingX, 0.1f, 8},
    PreviewField{"TexTilingY", &PreviewSettings::tilingY, 0.1f, 8},
    PreviewField{"TexOffsetX", &PreviewSettings::offsetX, -1, 1},
    PreviewField{"TexOffsetY", &PreviewSettings::offsetY, -1, 1},
    PreviewField{"Metallic", &PreviewSettings::metallic, 0, 2},
    PreviewField{"Smoothness", &PreviewSettings::smoothness, 0, 2},
    PreviewField{"Parallax", &PreviewSettings::parallax, 0, 2},
    PreviewField{"ReliefStrength", &PreviewSettings::strength, 0, 1},
    PreviewField{"ReliefSamples", &PreviewSettings::samples, 8, 128},
    PreviewField{"ReliefRefinement", &PreviewSettings::refinement, 1, 16},
    PreviewField{"ReliefAdaptive", &PreviewSettings::adaptive, 0, 1},
    PreviewField{"EdgePower", &PreviewSettings::edge, 0, 2},
    PreviewField{"AOPower", &PreviewSettings::occlusion, 0, 2},
    PreviewField{"LightR", &PreviewSettings::lightR, 0, 1},
    PreviewField{"LightG", &PreviewSettings::lightG, 0, 1},
    PreviewField{"LightB", &PreviewSettings::lightB, 0, 1},
    PreviewField{"LightIntensity", &PreviewSettings::intensity, 0, 10}
};

constexpr std::array<std::pair<Tool, const char *>, 11> legacyGroups = {{
    {Tool::Diffuse, "EDS"}, {Tool::Height, "HFDS"}, {Tool::NormalHeight, "HFDS"},
    {Tool::Normal, "NFHS"}, {Tool::Metallic, "MS"}, {Tool::Smoothness, "SS"},
    {Tool::Edge, "ES"}, {Tool::Occlusion, "AOS"}, {Tool::Seamless, "TileSettings"},
    {Tool::Align, "AlignmentSettings"}, {Tool::Pack, "PropertySettings"}
}};

std::optional<bool> xmlBoolean(const QString &text)
{
    if (text == "1" || text.compare("true", Qt::CaseInsensitive) == 0)
        return true;
    if (text == "0" || text.compare("false", Qt::CaseInsensitive) == 0)
        return false;
    return {};
}

QJsonObject legacyParameters(Tool tool, const QDomElement &node)
{
    QJsonObject result;
    if (node.isNull())
        return result;
    for (const auto &p : toolInfo(tool).parameters) {
        const auto child = node.firstChildElement(p.key);
        if (child.isNull())
            continue;
        if (!p.choices.isEmpty()) {
            result.insert(p.key, child.text().trimmed());
        } else if (p.initial.isBool()) {
            if (const auto value = xmlBoolean(child.text().trimmed()))
                result.insert(p.key, *value);
        } else if (p.initial.isDouble()) {
            bool valid;
            double value = child.text().trimmed().toDouble(&valid);
            if (tool == Tool::Normal && p.key == "LightRotation")
                value *= 180 / std::numbers::pi;
            if (valid)
                result.insert(p.key, value);
        } else if (p.initial.isArray()) {
            bool hasAlpha = false;
            const float alpha = element(child, "a").toFloat(&hasAlpha);
            result.insert(p.key, sampleColorSetting({element(child, "r").toFloat(), element(child, "g").toFloat(),
                element(child, "b").toFloat(), hasAlpha ? alpha : 1.0f}));
        } else if (p.initial.isObject()) {
            const float x = element(child, "x").toFloat();
            const float y = element(child, "y").toFloat();
            result.insert(p.key, QJsonObject{{"x", std::isfinite(x) ? x : 0}, {"y", std::isfinite(y) ? y : 0}});
        }
    }
    if (tool == Tool::Metallic && !result.contains("UseColor"))
        result.insert("UseColor", true);
    return parameters(tool, result);
}

QString portablePath(QString path)
{
    return path.replace(u'\\', u'/');
}

constexpr auto windowsEntries = QDir::AllEntries | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot;
const QStringList legacySaveFormats{"bmp", "jpg", "png", "tga", "tiff"};

QString windowsFilename(const QStringList &entries, const QString &name, bool *ambiguous = nullptr)
{
    if (entries.contains(name))
        return name;

    QString result;
    for (const auto &entry : entries) {
        if (entry.compare(name, Qt::CaseInsensitive) != 0)
            continue;
        if (!result.isEmpty()) {
            if (ambiguous)
                *ambiguous = true;
            return {};
        }
        result = entry;
    }
    return result;
}

QString saveFilename(const QDir &directory, const QStringList &entries, const QString &name)
{
    bool ambiguous = false;
    const auto match = windowsFilename(entries, name, &ambiguous);
    if (ambiguous)
        throw Error(fileMessage(directory.filePath(name), "Multiple entries match this name. Select the exact entry."));
    return match.isEmpty() ? name : match;
}

QString resolveLegacyPath(const QString &absolutePath)
{
    QFileInfo parent(absolutePath);
    QStringList missing;
    while (!parent.exists()) {
        const auto component = parent.fileName();
        if (component.isEmpty())
            return absolutePath;
        missing.append(component);
        parent.setFile(parent.absolutePath());
    }
    QString resolved = parent.absoluteFilePath();
    for (auto component = missing.crbegin(); component != missing.crend(); ++component) {
        const QDir directory(resolved);
        const QString exact = directory.absoluteFilePath(*component);
        if (QFileInfo::exists(exact)) {
            resolved = exact;
            continue;
        }
        const auto match = windowsFilename(directory.entryList(windowsEntries), *component);
        if (match.isEmpty())
            return absolutePath;
        resolved = directory.absoluteFilePath(match);
    }
    return resolved;
}

QFileInfo fileTarget(const QFileInfo &requested)
{
    if (requested.exists()) {
        if (const auto canonical = requested.canonicalFilePath(); !canonical.isEmpty())
            return QFileInfo(canonical);
    }

    // A save can create the target of a dangling symbolic link.
    QFileInfo target(requested.absoluteFilePath());
    QSet<QString> visited;
    while (target.isSymLink()) {
        const auto path = target.absoluteFilePath();
        const auto next = target.symLinkTarget();
        if (visited.contains(path) || next.isEmpty())
            throw Error(fileMessage(requested.filePath(), "Could not resolve the symbolic link."));
        visited.insert(path);
        target.setFile(next);
    }
    const auto parent = QFileInfo(target.absolutePath()).canonicalFilePath();
    return parent.isEmpty() ? target : QFileInfo(QDir(parent), target.fileName());
}

QString outputLockPath(const QDir &directory, const QString &filename)
{
    return directory.filePath(u'.' + filename.toCaseFolded() + ".lock");
}

bool lockOutput(QLockFile &lock)
{
    // Large texture sets can keep a live project operation running past the default stale age.
    lock.setStaleLockTime(0);
    return lock.tryLock(30000);
}

std::error_code replaceFile(const QString &from, const QString &to)
{
    std::error_code error;
    std::filesystem::rename(QFile::encodeName(from).constData(), QFile::encodeName(to).constData(), error);
    return error;
}

QString legacyTexturePath(const QDomElement &root, const QDir &directory, Map map)
{
    const auto *name = mapInfo(map).legacyElement;
    const QString path = name ? root.firstChildElement(name).text() : QString();
    const QString trimmed = path.trimmed();
    if (trimmed.isEmpty() || trimmed == "null")
        return {};

    const auto literal = directory.absoluteFilePath(path);
    if (QFileInfo(literal).isFile())
        return literal;
    const auto resolve = [&](const QString &entry) {
        return resolveLegacyPath(QDir::cleanPath(directory.absoluteFilePath(portablePath(entry))));
    };
    const auto resolved = resolve(path);
    // A manifest may indent the path in its text node. Prefer spaces in the filename when it exists.
    return path == trimmed || QFileInfo(resolved).isFile() ? resolved : resolve(trimmed);
}

bool sharesLegacyTextureStem(const QFileInfo &project, const QFileInfo &shortened, const QStringList &entries)
{
    const auto directory = shortened.absoluteDir();
    const auto stem = shortened.fileName();
    const auto matchesStem = [&](const QString &name) { return name.compare(stem, Qt::CaseInsensitive) == 0; };
    QStringList subdirectories;
    for (const auto &name : entries) {
        const QFileInfo entry(directory, name);
        if (entry.isFile() && entry.suffix().compare("mtz", Qt::CaseInsensitive) == 0 && entry != project) {
            const auto otherStem = entry.completeBaseName();
            const auto dot = otherStem.lastIndexOf(u'.');
            if (matchesStem(otherStem) || (dot > 0 && matchesStem(otherStem.left(dot))))
                return true;
        } else if (const auto dot = name.lastIndexOf(u'.'); dot > 0 && matchesStem(name.left(dot)) && entry.isDir()) {
            subdirectories.append(entry.absoluteFilePath());
        }
    }

    // A project anywhere below a matching version folder can produce the same prefix, up to the next dot.
    while (!subdirectories.isEmpty()) {
        const QFileInfo folder(subdirectories.takeLast());
        if (!folder.isReadable() || folder.isSymLink())
            return true;
        for (const auto &entry : QDir(folder.absoluteFilePath()).entryInfoList(windowsEntries, QDir::Unsorted)) {
            if (entry.isDir() && !entry.fileName().contains(u'.')) {
                subdirectories.append(entry.absoluteFilePath());
            } else if (entry.isFile() && entry.suffix().compare("mtz", Qt::CaseInsensitive) == 0 &&
                       !entry.completeBaseName().contains(u'.') && entry != project) {
                return true;
            }
        }
    }
    return false;
}

std::array<QString, index(Map::Count)> legacyTexturePaths(const QDomElement &root, const QFileInfo &project)
{
    const auto directory = project.absoluteDir();
    std::array<QString, index(Map::Count)> paths;
    for (std::size_t i = 0; i < paths.size(); ++i)
        paths[i] = legacyTexturePath(root, directory, static_cast<Map>(i));

    // Windows 1.78 truncates the output path at its last dot again, even if the dot is in a directory name.
    const QString stem = project.completeBaseName();
    const QString absoluteStem = directory.absoluteFilePath(stem);
    const auto dot = absoluteStem.lastIndexOf(u'.');
    if (dot <= absoluteStem.lastIndexOf(u'/', dot) + 1 || project.suffix().compare("mtz", Qt::CaseInsensitive) != 0 ||
        !root.firstChildElement("Settings").isNull() ||
        std::ranges::any_of(paths, [](const QString &path) { return QFileInfo::exists(path); }))
        return paths;

    const QFileInfo shortened(absoluteStem.left(dot));
    const auto textureDirectory = shortened.absoluteDir();
    const auto siblings = directory.entryList(windowsEntries);
    const auto textureEntries = textureDirectory == directory ? siblings : textureDirectory.entryList(windowsEntries);

    auto recovered = paths;
    QString format;
    for (std::size_t i = 0; i < paths.size(); ++i) {
        if (paths[i].isEmpty())
            continue;
        const auto map = static_cast<Map>(i);
        const auto &info = mapInfo(map);
        const auto name = root.firstChildElement(info.legacyElement).text();
        const QString extension = QFileInfo(name).suffix().toLower();
        const auto ending = u'_' + QString::fromLatin1(info.id) + u'.' + extension;
        bool ambiguous = false;
        if (map == Map::Roughness || map == Map::Property ||
            !legacySaveFormats.contains(extension) ||
            (!format.isEmpty() && format != extension) ||
            name.compare(stem + ending, Qt::CaseInsensitive) != 0 ||
            !windowsFilename(siblings, name, &ambiguous).isEmpty() || ambiguous)
            return paths;
        format = extension;
        const auto match = windowsFilename(textureEntries, shortened.fileName() + ending);
        if (const auto candidate = QFileInfo(textureDirectory, match); !match.isEmpty() && candidate.isFile())
            recovered[i] = candidate.absoluteFilePath();
    }
    if (recovered != paths && sharesLegacyTextureStem(project, shortened, textureEntries))
        return paths;
    return recovered;
}

auto legacyTexturePaths(const QDomElement &root, const QFileInfo &project, const QFileInfo &requested)
{
    const auto paths = legacyTexturePaths(root, project);
    const auto available = [](const QString &path) {
        const QFileInfo file(path);
        return file.exists() || file.isSymLink();
    };
    if (!requested.isSymLink() || requested.absoluteDir() == project.absoluteDir() ||
        root.firstChildElement("Settings").isNull() || std::ranges::any_of(paths, available))
        return paths;

    // Older Linux saves could leave every companion beside the link with the link's basename.
    const auto stem = requested.completeBaseName();
    for (std::size_t i = 0; i < paths.size(); ++i) {
        if (paths[i].isEmpty())
            continue;
        const auto &info = mapInfo(static_cast<Map>(i));
        const auto name = root.firstChildElement(info.legacyElement).text();
        const auto format = QFileInfo(name).suffix().toLower();
        const auto expected = stem + u'_' + QString::fromLatin1(info.id) + u'.' + format;
        if (!legacySaveFormats.contains(format) || name.compare(expected, Qt::CaseInsensitive) != 0)
            return paths;
    }
    const auto adjacent = legacyTexturePaths(root, requested);
    return std::ranges::any_of(adjacent, available) ? adjacent : paths;
}

Material legacyProject(const QByteArray &xml, const QFileInfo &project, const QFileInfo &requested,
    bool legacyDirectX, QStringList *unreadableMaps)
{
    const auto doc = xmlDocument(xml, "ProjectObject");
    const auto root = doc.documentElement();
    const auto paths = legacyTexturePaths(root, project, requested);
    Material material;
    for (std::size_t i = 0; i < material.maps.size(); ++i) {
        const auto map = static_cast<Map>(i);
        const auto &path = paths[i];
        if (path.isEmpty())
            continue;
        try {
            material.maps[i] = readImage(path);
        } catch (const Error &) {
            if (!unreadableMaps)
                throw;
            unreadableMaps->append(QString::fromLatin1(mapInfo(map).label));
        }
    }

    for (const auto &[tool, tag] : legacyGroups)
        material.settings[index(tool)] = legacyParameters(tool, root.firstChildElement(tag));
    const auto mat = root.firstChildElement("MatS");
    material.preview.relief = readRelief(element(mat, "ReliefMode"));
    for (const auto &field : previewFields) {
        bool valid;
        const float value = element(mat, field.name).toFloat(&valid);
        if (valid && std::isfinite(value))
            material.preview.*(field.member) = std::clamp(value, field.minimum, field.maximum);
    }
    // The Unity project's normal convention was an application preference.
    const auto preference = root.firstChildElement("Settings");
    material.directX = xmlBoolean(element(preference, "normalMapMaxStyle")).value_or(legacyDirectX);
    return material;
}

QString suffix(QString extension)
{
    extension = extension.trimmed().toLower();
    if (extension.startsWith('.'))
        extension.remove(0, 1);
    return extension;
}

QStringList legacySliderTextFields(Tool tool)
{
    switch (tool) {
    case Tool::Diffuse:
        return {"AvgColorBlurSize", "BlurSize", "BlurContrast", "LightMaskPow", "LightPow", "DarkMaskPow",
            "DarkPow", "HotSpot", "DarkSpot", "FinalContrast", "FinalBias", "ColorLerp", "Saturation"};
    case Tool::Height:
        return {"FinalContrast", "FinalBias", "FinalGain", "SampleBlend", "Spread", "SpreadBoost"};
    case Tool::Normal:
        return {"Blur0Contrast", "FinalContrast", "Angularity", "AngularIntensity", "ShapeRecognition",
            "LightRotation", "SlopeBlur", "ShapeBias"};
    case Tool::Metallic:
        return {"BlurSize", "OverlayBlurSize", "BlurOverlay", "FinalContrast", "FinalBias"};
    case Tool::Smoothness:
        return {"MetalSmoothness", "BaseSmoothness", "BlurSize", "OverlayBlurSize", "BlurOverlay", "FinalContrast", "FinalBias"};
    case Tool::Edge:
        return {"Blur0Contrast", "FinalContrast", "FinalBias", "EdgeAmount", "CreviceAmount", "Pinch", "Pillow"};
    case Tool::Occlusion:
        return {"Spread", "FinalBias", "FinalContrast", "Depth", "Blend"};
    default:
        return {};
    }
}

void writeLegacySettings(QXmlStreamWriter &xml, Tool tool, const QJsonObject &settings)
{
    const auto textFields = legacySliderTextFields(tool);
    for (auto param = settings.begin(); param != settings.end(); ++param) {
        const auto value = param.value();
        if (value.isBool()) {
            xml.writeTextElement(param.key(), value.toBool() ? "true" : "false");
        } else if (value.isDouble()) {
            const auto key = param.key();
            const bool integer = key == "AvgColorBlurSize" || key == "BlurSize" ||
                key == "OverlayBlurSize" || key == "SlopeBlur";
            const double number = key == "LightRotation" ? value.toDouble() * std::numbers::pi / 180 :
                value.toDouble();
            const auto text = integer ? QString::number(qRound(number)) : QString::number(number, 'g', 9);
            const bool native = tool == Tool::Seamless || tool == Tool::Align;
            xml.writeTextElement(key, native ? QString::number(number, 'g', 17) : text);
            // Unity's controls can reparse the separately serialized text on a key press.
            if (textFields.contains(key))
                xml.writeTextElement(key + "Text", text);
        } else if (value.isArray()) {
            const auto color = sampleColor(value);
            xml.writeStartElement(param.key());
            xml.writeTextElement("r", QString::number(color.x(), 'g', 9));
            xml.writeTextElement("g", QString::number(color.y(), 'g', 9));
            xml.writeTextElement("b", QString::number(color.z(), 'g', 9));
            xml.writeTextElement("a", QString::number(color.w(), 'g', 9));
            xml.writeEndElement();
        } else if (value.isObject()) {
            xml.writeStartElement(param.key());
            const auto uv = value.toObject();
            for (const auto *component : {"x", "y"})
                xml.writeTextElement(component, QString::number(uv.value(component).toDouble(), 'g', 9));
            xml.writeEndElement();
        } else if (value.isString()) {
            xml.writeTextElement(param.key(), value.toString());
        }
    }
}

std::array<QString, index(Map::Count)> projectTextureNames(const Material &material, const QFileInfo &project,
    const QString &format)
{
    std::array<QString, index(Map::Count)> filenames;
    const QDir directory = project.absoluteDir();
    const auto entries = directory.entryList(windowsEntries);
    const bool caseVariantProject = std::ranges::any_of(entries, [&](const QString &entry) {
        return entry != project.fileName() && entry.compare(project.fileName(), Qt::CaseInsensitive) == 0;
    });
    for (std::size_t i = 0; i < filenames.size(); ++i) {
        if (material.maps[i].isNull())
            continue;
        const auto name = project.completeBaseName() + u'_' + mapInfo(static_cast<Map>(i)).id + u'.' + format;
        filenames[i] = saveFilename(directory, entries, name);
        if (caseVariantProject && filenames[i] != name)
            throw Error(fileMessage(project.absoluteFilePath(), "Another project with the same name may own this map. Choose a distinct project name."));
    }
    return filenames;
}

void writeLegacyProject(const Material &material, const QString &requestedPath, const QString &extension)
{
    const QFileInfo requested(resolveSavePath(requestedPath));
    const bool linked = requested.isSymLink();
    const auto target = fileTarget(requested);
    const QDir output = target.absoluteDir();
    QLockFile lock(outputLockPath(output, target.fileName()));
    if (!lockOutput(lock))
        throw Error(fileMessage(requestedPath, "Could not lock the project for saving."));
    // A case-insensitive save may have published the file while this job waited for the lock.
    const QString path = linked ? target.absoluteFilePath() : resolveSavePath(target.absoluteFilePath());
    const QFileInfo project(path);
    QTemporaryDir staged(output.filePath(".materialize-stage-XXXXXX"));
    QTemporaryDir backup(output.filePath(".materialize-backup-XXXXXX"));
    if (!staged.isValid() || !backup.isValid())
        throw Error(fileMessage(path, "Could not stage the project in this directory."));

    const QString format = suffix(extension);
    if (!legacySaveFormats.contains(format))
        throw Error(fileMessage(path, "Unsupported project texture format."));

    const auto filenames = projectTextureNames(material, project, format);
    for (std::size_t i = 0; i < filenames.size(); ++i) {
        if (!filenames[i].isEmpty())
            writeImage(material.maps[i], staged.filePath(filenames[i]));
    }

    QSaveFile manifest(path);
    if (!manifest.open(QIODevice::WriteOnly))
        throw Error(fileMessage(path, manifest.errorString()));
    QXmlStreamWriter xml(&manifest);
    xml.setAutoFormatting(true);
    xml.writeStartDocument();
    xml.writeStartElement("ProjectObject");

    for (std::size_t i = 0; i < filenames.size(); ++i) {
        const auto *element = mapInfo(static_cast<Map>(i)).legacyElement;
        if (element)
            xml.writeTextElement(element, filenames[i].isEmpty() ? "null" : filenames[i]);
    }

    for (const auto &[tool, tag] : legacyGroups) {
        // There is one original height settings element shared by the two sources.
        if (tool == Tool::NormalHeight)
            continue;
        const auto &stored = material.settings[index(tool)];
        if (stored.isEmpty() && (tool == Tool::Seamless || tool == Tool::Align || tool == Tool::Pack))
            continue;
        auto settings = parameters(tool, stored);
        if (tool == Tool::Occlusion && !stored.contains("Blend") && material[Map::Height].isNull())
            settings.insert("Blend", 0.0);
        if (tool == Tool::Metallic || tool == Tool::Smoothness)
            settings.insert("useOriginalDiffuse", !settings.value("useAdjustedDiffuse").toBool());
        if (tool == Tool::Height) {
            auto normal = parameters(Tool::NormalHeight, material.settings[index(Tool::NormalHeight)]);
            settings.insert("Spread", normal.value("Spread"));
            settings.insert("SpreadBoost", normal.value("SpreadBoost"));
            const bool normalInput = !material[Map::Normal].isNull() &&
                (material.diffuse().isNull() || settings.value("useNormal").toBool());
            settings.insert("useNormal", normalInput);
            settings.insert("useOriginalDiffuse", !normalInput && !material[Map::Source].isNull() &&
                (settings.value("useOriginalDiffuse").toBool() || material[Map::Diffuse].isNull()));
            settings.insert("useAdjustedDiffuse", !normalInput && !settings.value("useOriginalDiffuse").toBool());
        }
        xml.writeStartElement(tag);
        writeLegacySettings(xml, tool, settings);
        xml.writeEndElement();
    }

    xml.writeStartElement("MatS");
    xml.writeTextElement("ReliefMode", reliefIds.at(index(material.preview.relief)));
    for (const auto &field : previewFields) {
        const auto text = QString::number(material.preview.*(field.member), 'g', 9);
        xml.writeTextElement(field.name, text);
        if (field.member != &PreviewSettings::lightR && field.member != &PreviewSettings::lightG &&
            field.member != &PreviewSettings::lightB)
            xml.writeTextElement(QString::fromLatin1(field.name) + "Text", text);
    }
    xml.writeEndElement();
    // Desktop settings are optional XML extensions. Older Windows builds ignore the element.
    xml.writeStartElement("Settings");
    xml.writeTextElement("normalMapMaxStyle", material.directX ? "true" : "false");
    xml.writeEndElement();
    xml.writeEndElement();
    xml.writeEndDocument();
    if (xml.hasError())
        throw Error(fileMessage(path, manifest.errorString()));

    QStringList published;
    try {
        for (const auto &filename : filenames) {
            if (filename.isEmpty())
                continue;
            const QString destination = output.filePath(filename);
            const QFileInfo existing(destination);
            const QString previous = backup.filePath(filename);
            if (existing.isDir())
                throw Error(fileMessage(destination, "A folder already uses this output name."));
            if (existing.isSymLink()) {
                // Preserve the link target text, including relative paths and missing targets.
                std::error_code error;
                std::filesystem::copy_symlink(QFile::encodeName(destination).constData(),
                    QFile::encodeName(previous).constData(), error);
                if (error)
                    throw Error(fileMessage(destination, QString::fromStdString(error.message())));
            } else if (existing.exists() && !QFile::copy(destination, previous)) {
                throw Error(fileMessage(destination, "Could not back up the existing map."));
            }
            const auto error = replaceFile(staged.filePath(filename), destination);
            if (error)
                throw Error(fileMessage(destination, QString::fromStdString(error.message())));
            published.push_back(filename);
        }
        if (!manifest.commit())
            throw Error(fileMessage(path, manifest.errorString()));
    } catch (...) {
        for (const auto &filename : published) {
            const QFileInfo previous(backup.filePath(filename));
            if (previous.isSymLink() || previous.exists()) {
                if (replaceFile(previous.filePath(), output.filePath(filename)))
                    backup.setAutoRemove(false);
            } else {
                QFile::remove(output.filePath(filename));
            }
        }
        throw;
    }
}

Map commandMap(const QString &value)
{
    if (value.isEmpty())
        return Map::Height;
    if (value.compare("blank", Qt::CaseInsensitive) == 0)
        return Map::Count;
    for (std::size_t i = 0; i < index(Map::Count); ++i) {
        const auto map = static_cast<Map>(i);
        if (value.compare(mapInfo(map).id, Qt::CaseInsensitive) == 0)
            return map;
    }
    throw Error(QStringLiteral("Unrecognized command map '%1'.").arg(value));
}

} // namespace

QString resolveExistingPath(const QString &path)
{
    return path.isEmpty() ? path : resolveLegacyPath(QFileInfo(path).absoluteFilePath());
}

QString resolveSavePath(const QString &path)
{
    if (path.isEmpty())
        return {};
    const QFileInfo requested(path);
    const QDir directory(resolveLegacyPath(requested.absolutePath()));
    const QFileInfo exact(directory.filePath(requested.fileName()));
    if (exact.exists() || exact.isSymLink())
        return exact.absoluteFilePath();
    return directory.filePath(saveFilename(directory, directory.entryList(windowsEntries), requested.fileName()));
}

QStringList textureFileExtensions()
{
    return {"png", "jpg", "jpeg", "bmp", "tga", "tif", "tiff"};
}

namespace {

void checkPreviewCancellation(const std::function<bool()> &canceled)
{
    if (canceled && canceled())
        throw Error("Image preview canceled.");
}

class PreviewInputFile final : public QFile {
public:
    PreviewInputFile(const QString &path, const std::function<bool()> &canceled)
        : QFile(path), canceled_(canceled) {}

protected:
    qint64 readData(char *data, qint64 maximum) override
    {
        if (canceled_ && canceled_())
            return -1;
        return QFile::readData(data, maximum);
    }

private:
    const std::function<bool()> &canceled_;
};

ImagePreview readImageFile(const QString &path, int jpegPreviewSize = 0, const std::function<bool()> &canceled = {})
{
    const auto format = QFileInfo(path).suffix().toLower();
    PreviewInputFile file(path, canceled);
    if (!file.open(QIODevice::ReadOnly))
        throw Error(fileMessage(path, file.errorString()));
    try {
        QImage image;
        if (format == "tga")
            image = readTga(file);
        else if (format == "tif" || format == "tiff")
            // The descriptor-based decoder would bypass the preview file's cancellation check.
            image = canceled ? readTiff(static_cast<QIODevice &>(file)) : readTiff(file);
        else
            return readRasterImage(file, format, jpegPreviewSize);
        const QSize dimensions = image.size();
        return {std::move(image), dimensions};
    } catch (const Error &error) {
        throw Error(fileMessage(path, QString::fromUtf8(error.what())));
    }
}

} // namespace

QImage readImage(const QString &path)
{
    return readImageFile(path).image;
}

QImage readImageBytes(QByteArray bytes, const QString &format)
{
    QBuffer input(&bytes);
    input.open(QIODevice::ReadOnly);
    if (format == "tga")
        return readTga(input);
    if (format == "tif" || format == "tiff")
        return readTiff(input);
    return readRasterImage(input, format).image;
}

namespace {

quint32 readProjectBlockLength(QFile &file, QDataStream &input, quint32 limit)
{
    quint32 length = 0;
    input >> length;
    if (input.status() != QDataStream::Ok || length > limit || length > file.bytesAvailable())
        throw Error("Invalid or truncated Materialize project.");
    return length;
}

QByteArray readProjectBlock(QFile &file, QDataStream &input, quint32 limit)
{
    const auto length = readProjectBlockLength(file, input, limit);
    const auto data = file.read(length);
    if (data.size() != length)
        throw Error("Truncated Materialize project.");
    return data;
}

// Keep the PNG decoder within the current texture's length-prefixed block.
class ProjectTextureDevice final : public QIODevice {
public:
    ProjectTextureDevice(QFile &file, qint64 end)
        : file_(file), end_(end)
    {
        open(QIODevice::ReadOnly);
    }

    bool isSequential() const override { return true; }

    qint64 bytesAvailable() const override
    {
        return end_ - file_.pos() + QIODevice::bytesAvailable();
    }

protected:
    qint64 readData(char *data, qint64 maximum) override
    {
        return file_.read(data, std::min(maximum, end_ - file_.pos()));
    }

    qint64 writeData(const char *, qint64) override { return -1; }

private:
    QFile &file_;
    qint64 end_;
};

QImage readProjectTexture(QFile &file, QDataStream &input)
{
    const auto length = readProjectBlockLength(file, input, maxPng);
    if (length == 0)
        return {};
    const auto end = file.pos() + length;
    ProjectTextureDevice block(file, end);
    QImageReader reader(&block, "PNG");
    auto image = reader.read();
    if (image.isNull())
        throw Error(QStringLiteral("Could not decode a project texture. %1").arg(reader.errorString()));
    if (!file.seek(end))
        throw Error("Truncated Materialize project.");
    return image;
}

struct ThumbnailWeights {
    int start;
    std::vector<double> values;
};

std::vector<ThumbnailWeights> thumbnailWeights(int source, int target)
{
    const double scale = double(target) / source;
    const double radius = 1 / scale;
    const double offset = (0.5 / scale) - 0.5;
    std::vector<ThumbnailWeights> table;
    table.reserve(target);
    for (int i = 0; i < target; ++i) {
        const double center = i / scale + offset;
        const int start = int(std::max(0.0, std::floor(center - radius)));
        const int end = int(std::min(double(source - 1), std::ceil(center + radius)));
        auto &weights = table.emplace_back(ThumbnailWeights{start, {}}).values;
        weights.reserve(end - start + 1);
        double total = 0;
        for (int tap = start; tap <= end; ++tap) {
            const double weight = scale * std::max(0.0, 1 - std::abs((center - tap) * scale));
            weights.push_back(weight);
            total += weight;
        }
        for (double &weight : weights)
            weight /= total;
    }
    return table;
}

template<typename Channel, std::size_t Channels>
QImage filterThumbnail(const QImage &source, QSize size, bool horizontal, const std::function<bool()> &canceled)
{
    checkPreviewCancellation(canceled);
    if (source.size() == size)
        return source;

    QImage target(size, source.format());
    if (target.isNull())
        throw Error("Could not allocate the thumbnail.");
    target.setColorSpace(source.colorSpace());

    const auto weights = horizontal ? thumbnailWeights(source.width(), size.width()) :
        thumbnailWeights(source.height(), size.height());
    const auto sourceStride = source.bytesPerLine() / qsizetype(sizeof(Channel));
    const auto targetStride = target.bytesPerLine() / qsizetype(sizeof(Channel));
    const auto *input = reinterpret_cast<const Channel *>(source.constBits());
    auto *output = reinterpret_cast<Channel *>(target.bits());
    const auto step = horizontal ? qsizetype(Channels) : -sourceStride;
    rows(size, [&](int y) {
        if (canceled && canceled())
            return;
        auto *line = output + y * targetStride;
        for (int x = 0; x < size.width(); ++x) {
            // The vertical pass follows the bottom-up scanlines used by the original thumbnail reader.
            const auto &filter = weights[horizontal ? x : size.height() - 1 - y];
            const auto offset = horizontal ? y * sourceStride + filter.start * qsizetype(Channels) :
                (source.height() - 1 - filter.start) * sourceStride + x * qsizetype(Channels);
            const auto *first = input + offset;
            std::array<double, Channels> value{};
            for (qsizetype tap = 0; tap < qsizetype(filter.values.size()); ++tap) {
                const auto *sample = first + tap * step;
                for (std::size_t c = 0; c < Channels; ++c)
                    value[c] += filter.values[tap] * sample[c];
            }
            for (const double channel : value)
                *line++ = Channel(std::clamp(int(channel + 0.5), 0, int(std::numeric_limits<Channel>::max())));
        }
    });
    checkPreviewCancellation(canceled);
    return target;
}

template<std::size_t Channels>
QImage thumbnailTo8Bit(const QImage &source, QImage::Format format)
{
    QImage target(source.size(), format);
    if (target.isNull())
        throw Error("Could not allocate the thumbnail.");
    target.setColorSpace(source.colorSpace());
    for (int y = 0; y < target.height(); ++y) {
        auto *output = target.scanLine(y);
        const auto *input = reinterpret_cast<const quint16 *>(source.constScanLine(y));
        for (qsizetype x = 0; x < target.width() * qsizetype(Channels); ++x)
            output[x] = uchar(input[x] >> 8);
    }
    return target;
}

QImage makeThumbnail(QImage image, int maximumSize, const std::function<bool()> &canceled)
{
    const QSize dimensions = image.size();
    const int longest = std::max(dimensions.width(), dimensions.height());
    if (image.isNull() || maximumSize <= 0)
        return {};
    if (longest <= maximumSize)
        return image;

    // Materialize's browser makes a bilinear thumbnail before drawing it in the preview pane.
    const QSize size = thumbnailSize(dimensions, maximumSize);
    const auto format = image.format();
    const auto resample = [&]<typename Channel, std::size_t Channels>() {
        const auto across = filterThumbnail<Channel, Channels>(image, {size.width(), dimensions.height()}, true, canceled);
        return filterThumbnail<Channel, Channels>(across, size, false, canceled);
    };
    if (format == QImage::Format_Grayscale16)
        return thumbnailTo8Bit<1>(resample.template operator()<quint16, 1>(), QImage::Format_Grayscale8);
    if (format == QImage::Format_RGBX64 || format == QImage::Format_RGBA64) {
        const auto output = format == QImage::Format_RGBA64 ? QImage::Format_RGBA8888 : QImage::Format_RGBX8888;
        return thumbnailTo8Bit<4>(resample.template operator()<quint16, 4>(), output);
    }
    if (format == QImage::Format_Grayscale8)
        return resample.template operator()<uchar, 1>();

    image = std::move(image).convertToFormat(image.hasAlphaChannel() ? QImage::Format_ARGB32 : QImage::Format_RGB32);
    if (image.isNull())
        throw Error("Could not prepare the thumbnail colors.");
    return resample.template operator()<uchar, 4>();
}

ImagePreview texturePreview(const QString &path, int maximumSize, const std::function<bool()> &canceled)
{
    checkPreviewCancellation(canceled);
    auto decoded = readImageFile(path, maximumSize, canceled);
    checkPreviewCancellation(canceled);
    decoded.image = makeThumbnail(std::move(decoded.image), maximumSize, canceled);
    return decoded;
}

} // namespace

ImagePreview readImagePreview(const QString &path, int maximumSize, const std::function<bool()> &canceled)
try
{
    checkPreviewCancellation(canceled);
    const QFileInfo requested(path);
    const auto extension = requested.suffix().toLower();
    if (extension == "mtz") {
        const auto info = fileTarget(requested);
        const auto previewTexture = [maximumSize, &canceled](const QString &candidate) {
            try {
                return texturePreview(candidate, maximumSize, canceled);
            } catch (const Error &) {
                checkPreviewCancellation(canceled);
                return ImagePreview{};
            }
        };
        // Use the same companion paths as project open so older exports cannot shadow the saved maps.
        PreviewInputFile file(info.absoluteFilePath(), canceled);
        if (!file.open(QIODevice::ReadOnly))
            throw Error(file.errorString());
        if (file.size() > maxMetadata)
            throw Error("The project header is too large.");
        const auto doc = xmlDocument(file.readAll(), "ProjectObject");
        for (const auto &candidate : legacyTexturePaths(doc.documentElement(), info, requested)) {
            if (candidate.isEmpty() || !QFileInfo(candidate).isFile())
                continue;
            auto preview = previewTexture(candidate);
            if (!preview.image.isNull())
                return preview;
        }
        return {};
    }

    if (extension == "matproj") {
        PreviewInputFile file(path, canceled);
        if (!file.open(QIODevice::ReadOnly))
            throw Error(file.errorString());
        QDataStream input(&file);
        quint32 magic = 0, storedVersion = 0;
        input >> magic >> storedVersion;
        if (magic != signature || storedVersion != version)
            throw Error("Unrecognized Materialize project.");
        readProjectBlock(file, input, maxMetadata);
        for (std::size_t i = 0; i < index(Map::Count); ++i) {
            checkPreviewCancellation(canceled);
            auto image = readProjectTexture(file, input);
            if (!image.isNull()) {
                checkPreviewCancellation(canceled);
                const QSize dimensions = image.size();
                return {makeThumbnail(std::move(image), maximumSize, canceled), dimensions};
            }
        }
        return {};
    }

    return texturePreview(path, maximumSize, canceled);
} catch (const Error &) {
    if (canceled && canceled())
        return {};
    throw;
}

QString textureExportPath(const QString &path, const QString &extension)
{
    const QFileInfo target(path);
    const QString stem = textureFileExtensions().contains(target.suffix(), Qt::CaseInsensitive) ?
        target.completeBaseName() : target.fileName();
    return target.dir().filePath(stem + u'.' + extension);
}

QImage imageWithoutColorProfile(QImage image)
{
    // Materialize exports the texture samples through Unity's encoders without a color profile.
    if (!image.colorSpace().isValid())
        return image;
    if (image.isDetached()) {
        image.setColorSpace(QColorSpace{});
        return image;
    }

    // Changing shared QImage metadata copies the pixels. Keep a read-only view with its own metadata.
    auto pixels = std::make_unique<QImage>(image);
    QImage view(image.constBits(), image.width(), image.height(), image.bytesPerLine(), image.format(),
        [](void *owner) { delete static_cast<QImage *>(owner); }, pixels.get());
    if (view.isNull()) {
        image.setColorSpace(QColorSpace{});
        return image;
    }
    pixels.release();

    if (image.colorCount() > 0)
        view.setColorTable(image.colorTable());
    view.setDotsPerMeterX(image.dotsPerMeterX());
    view.setDotsPerMeterY(image.dotsPerMeterY());
    view.setDevicePixelRatio(image.devicePixelRatio());
    view.setOffset(image.offset());
    for (const auto &key : image.textKeys())
        view.setText(key, image.text(key));
    return view;
}

namespace {

void writeImageContent(const QImage &image, QFileDevice &file, const QString &path)
{
    const auto format = QFileInfo(path).suffix().toLower().toLatin1();
    const bool alphaBmp = format == "bmp" && image.hasAlphaChannel();
    if (alphaBmp || format == "tga" || format == "tif" || format == "tiff") {
        try {
            if (alphaBmp)
                writeBmpAlpha(image, file);
            else if (format == "tga")
                writeTga(image, file);
            else
                writeTiff(image, file);
        } catch (const Error &error) {
            throw Error(fileMessage(path, QString::fromUtf8(error.what())));
        }
    } else {
        QImageWriter writer(&file, format);
        if (format == "jpg" || format == "jpeg")
            writer.setQuality(75);
        if (!writer.write(imageWithoutColorProfile(image)))
            throw Error(fileMessage(path, writer.errorString()));
    }
}

} // namespace

void writeImage(const QImage &image, const QString &path)
{
    if (image.isNull())
        throw Error(fileMessage(path, "There is no image to save."));
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly))
        throw Error(fileMessage(path, file.errorString()));
    writeImageContent(image, file, path);
    if (!file.commit())
        throw Error(fileMessage(path, file.errorString()));
}

ProjectFormat detectProjectFormat(const QString &path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return ProjectFormat::Unknown;
    const auto header = file.read(8192 + 32);
    if (header.size() >= 4 && qFromBigEndian<quint32>(header.constData()) == signature)
        return ProjectFormat::NativeMatproj;
    if (header.contains("<heightMapPath") || header.contains("<diffuseMapOriginalPath")) {
        QXmlStreamReader xml(header);
        if (xml.readNextStartElement() && xml.qualifiedName() == u"ProjectObject")
            return ProjectFormat::LegacyMtz;
    }
    return ProjectFormat::Unknown;
}

Material readProject(const QString &path, bool legacyDirectX, QStringList *unreadableMaps)
{
    if (unreadableMaps)
        unreadableMaps->clear();
    try {
        const QFileInfo requested(path);
        const auto project = fileTarget(requested);
        std::optional<QLockFile> lock;
        const auto extension = project.suffix().toLower();
        if (requested.suffix().compare("mtz", Qt::CaseInsensitive) == 0 || extension == "mtz" ||
            (extension != "matproj" && detectProjectFormat(project.absoluteFilePath()) == ProjectFormat::LegacyMtz)) {
            // Open the manifest after taking the same lock used to publish its sidecars.
            lock.emplace(outputLockPath(project.absoluteDir(), project.fileName()));
            if (!lockOutput(*lock) && lock->error() != QLockFile::PermissionError)
                throw Error("Could not lock the project for opening.");
        }
        QFile file(project.absoluteFilePath());
        if (!file.open(QIODevice::ReadOnly))
            throw Error(file.errorString());
        QDataStream input(&file);
        quint32 magic = 0;
        input >> magic;
        if (magic != signature) {
            file.seek(0);
            if (file.size() > maxMetadata)
                throw Error("Unrecognized Materialize project.");
            return legacyProject(file.readAll(), project, requested, legacyDirectX, unreadableMaps);
        }
        quint32 storedVersion = 0;
        input >> storedVersion;
        if (storedVersion != version)
            throw Error("Unsupported Materialize project version.");
        Material material;
        QJsonParseError parse;
        const auto metadata = QJsonDocument::fromJson(readProjectBlock(file, input, maxMetadata), &parse);
        if (parse.error != QJsonParseError::NoError || !metadata.isObject())
            throw Error("Invalid Materialize project settings.");
        const auto root = metadata.object();
        material.directX = root.value("directX").toBool();
        const auto view = root.value("materialPreview").toObject();
        material.preview.relief = readRelief(view.value("ReliefMode").toString());
        const int previousTiling = std::clamp(root.value("tiling").toInt(1), 1, 8);
        material.preview.tilingX = previousTiling;
        material.preview.tilingY = previousTiling;
        for (const auto &field : previewFields) {
            const auto value = view.value(field.name);
            if (value.isDouble())
                material.preview.*(field.member) = std::clamp(float(value.toDouble()), field.minimum, field.maximum);
        }
        const auto settings = root.value("tools").toObject();
        for (std::size_t i = 0; i < material.settings.size(); ++i) {
            const auto tool = static_cast<Tool>(i);
            material.settings[i] = settings.value(toolInfo(tool).id).toObject();
        }
        for (auto &map : material.maps)
            map = readProjectTexture(file, input);
        if (root.value("detailHeight").toBool()) {
            const QSize size = material[Map::Height].size();
            const auto length = readProjectBlockLength(file, input, maxPng);
            const auto count = qint64(size.width()) * size.height();
            if (size.isEmpty() || length != count * qint64(sizeof(quint16)))
                throw Error("Invalid detailed height in Materialize project.");
            auto detail = std::make_shared<HeightField>(HeightField{size, std::vector<qfloat16>(std::size_t(count))});
            std::array<char, heightSamplesPerChunk * sizeof(quint16)> data;
            for (std::size_t offset = 0; offset < detail->samples.size();) {
                const auto samples = std::min(heightSamplesPerChunk, detail->samples.size() - offset);
                const auto bytes = qint64(samples * sizeof(quint16));
                if (file.read(data.data(), bytes) != bytes)
                    throw Error("Truncated Materialize project.");
                const auto *source = data.data();
                for (std::size_t i = 0; i < samples; ++i) {
                    const auto sample = std::bit_cast<qfloat16>(qFromBigEndian<quint16>(source));
                    if (!std::isfinite(float(sample)))
                        throw Error("Invalid detailed height samples in Materialize project.");
                    detail->samples[offset + i] = sample;
                    source += sizeof(quint16);
                }
                offset += samples;
            }
            material.setDetailHeight(std::move(detail));
        }
        return material;
    } catch (const Error &error) {
        throw Error(fileMessage(path, QString::fromUtf8(error.what())));
    }
}

void writeProject(const Material &material, const QString &path, const QString &legacyFormat, ProjectFormat format)
{
    if (format == ProjectFormat::LegacyMtz ||
        (format == ProjectFormat::Unknown && path.endsWith(".mtz", Qt::CaseInsensitive))) {
        writeLegacyProject(material, path, legacyFormat);
        return;
    }
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly))
        throw Error(fileMessage(path, file.errorString()));
    QDataStream output(&file);
    output << signature << version;
    const auto writeLength = [&](quint32 length) {
        output << length;
        if (output.status() != QDataStream::Ok)
            throw Error(fileMessage(path, file.errorString()));
    };
    const auto writeBytes = [&](const char *data, qsizetype length) {
        if (file.write(data, length) != length)
            throw Error(fileMessage(path, file.errorString()));
    };

    QJsonObject settings;
    for (std::size_t i = 0; i < material.settings.size(); ++i)
        settings.insert(toolInfo(static_cast<Tool>(i)).id, material.settings[i]);
    QJsonObject view{{"ReliefMode", reliefIds.at(index(material.preview.relief))}};
    for (const auto &field : previewFields)
        view.insert(field.name, material.preview.*(field.member));
    QJsonObject metadata{{"directX", material.directX}, {"materialPreview", view}, {"tools", settings}};
    const auto detail = material.detailHeight();
    if (detail)
        metadata.insert("detailHeight", true);
    const auto metadataBytes = QJsonDocument(metadata).toJson(QJsonDocument::Compact);
    writeLength(quint32(metadataBytes.size()));
    writeBytes(metadataBytes.constData(), metadataBytes.size());

    for (const auto &map : material.maps) {
        const auto lengthPosition = file.pos();
        writeLength(0);
        if (map.isNull())
            continue;

        // Fill in the block length after writing the PNG to the temporary project file.
        const auto dataPosition = file.pos();
        if (!map.save(&file, "PNG"))
            throw Error(fileMessage(path, "Could not encode a project texture."));
        const auto end = file.pos();
        const auto length = end - dataPosition;
        if (length > maxPng)
            throw Error(fileMessage(path, "The encoded project texture is too large."));
        if (!file.seek(lengthPosition))
            throw Error(fileMessage(path, file.errorString()));
        writeLength(quint32(length));
        if (!file.seek(end))
            throw Error(fileMessage(path, file.errorString()));
    }
    if (detail) {
        // Older native readers stop after the public PNGs. The extra block holds exact half-float bits.
        const auto &samples = detail->samples;
        if (samples.size() > maxPng / sizeof(quint16))
            throw Error(fileMessage(path, "The detailed height is too large to save."));
        writeLength(quint32(samples.size() * sizeof(quint16)));
        std::array<char, heightSamplesPerChunk * sizeof(quint16)> data;
        for (std::size_t offset = 0; offset < samples.size();) {
            const auto count = std::min(heightSamplesPerChunk, samples.size() - offset);
            auto *target = data.data();
            for (std::size_t i = 0; i < count; ++i) {
                qToBigEndian(std::bit_cast<quint16>(samples[offset + i]), target);
                target += sizeof(quint16);
            }
            writeBytes(data.data(), target - data.data());
            offset += count;
        }
    }
    if (!file.commit())
        throw Error(fileMessage(path, file.errorString()));
}

QStringList projectPaths(const Material &material, const QString &path, const QString &legacyFormat)
{
    const QFileInfo requested(resolveSavePath(path));
    if (requested.suffix().compare("mtz", Qt::CaseInsensitive) != 0)
        return {requested.absoluteFilePath()};
    const auto project = fileTarget(requested);
    QStringList paths{project.absoluteFilePath()};
    for (const auto &name : projectTextureNames(material, project, suffix(legacyFormat))) {
        if (!name.isEmpty())
            paths.append(project.absoluteDir().filePath(name));
    }
    return paths;
}

QStringList exportPaths(const Material &material, const QString &stem, const QString &extension, bool includeCone)
{
    QStringList paths;
    for (std::size_t i = 0; i < material.maps.size(); ++i) {
        if (!material.maps[i].isNull())
            paths.push_back(stem + u'_' + mapInfo(static_cast<Map>(i)).id + u'.' + suffix(extension));
    }
    if (!material[Map::Source].isNull() && material[Map::Diffuse].isNull())
        paths.push_back(stem + "_diffuse." + suffix(extension));
    if (includeCone)
        paths.append(conePaths(stem, material.preview.relief));
    return paths;
}

void exportMaps(const Material &material, const QString &stem, const QString &extension, bool includeCone)
{
    const auto paths = exportPaths(material, stem, extension, includeCone);
    if (paths.isEmpty())
        throw Error("Import or generate a map before exporting.");

    const QFileInfo prefix(stem);
    QLockFile lock(outputLockPath(QFileInfo(paths.first()).absoluteDir(), prefix.fileName() + ".export"));
    if (!lockOutput(lock))
        throw Error(fileMessage(stem, "Could not lock the export destination."));

    struct PendingExport {
        QString path;
        std::unique_ptr<QSaveFile> file;
        std::unique_ptr<QTemporaryDir> backup;
    };
    std::vector<PendingExport> pending;
    pending.reserve(paths.size());
    for (const auto &path : paths) {
        const auto target = fileTarget(QFileInfo(path));
        auto file = std::make_unique<QSaveFile>(target.absoluteFilePath());
        if (!file->open(QIODevice::WriteOnly))
            throw Error(fileMessage(path, file->errorString()));
        auto &output = pending.emplace_back(PendingExport{path, std::move(file), {}});
        if (!target.exists())
            continue;

        output.backup = std::make_unique<QTemporaryDir>(target.absoluteDir().filePath(".materialize-export-XXXXXX"));
        if (!output.backup->isValid())
            throw Error(fileMessage(path, "Could not create a backup for the existing map."));
        const auto previous = output.backup->filePath("original");
        // The encoder writes a new file. Keep the old inode for rollback without copying its pixels.
        std::error_code error;
        std::filesystem::create_hard_link(QFile::encodeName(target.absoluteFilePath()).constData(),
            QFile::encodeName(previous).constData(), error);
        if (error && !QFile::copy(target.absoluteFilePath(), previous))
            throw Error(fileMessage(path, "Could not back up the existing map."));
    }

    auto output = pending.begin();
    for (const auto &image : material.maps) {
        if (!image.isNull()) {
            writeImageContent(image, *output->file, output->path);
            ++output;
        }
    }
    if (!material[Map::Source].isNull() && material[Map::Diffuse].isNull()) {
        writeImageContent(material[Map::Source], *output->file, output->path);
        ++output;
    }
    if (includeCone) {
        const auto mode = material.preview.relief;
        const auto cone = generateCone(material[Map::Height], mode);
        if (cone.image.isNull())
            throw Error(cone.error);
        writeImageContent(cone.image, *output->file, output->path);
        ++output;
        const auto data = coneMetadata(cone, mode);
        if (output->file->write(data) != data.size())
            throw Error(fileMessage(output->path, output->file->errorString()));
    }

    for (auto entry = pending.begin(); entry != pending.end(); ++entry) {
        if (entry->file->commit())
            continue;
        QString message = fileMessage(entry->path, entry->file->errorString());
        for (auto previous = std::make_reverse_iterator(entry); previous != pending.rend(); ++previous) {
            const auto destination = previous->file->fileName();
            if (const auto &backup = previous->backup) {
                if (replaceFile(backup->filePath("original"), destination)) {
                    backup->setAutoRemove(false);
                    message += QStringLiteral("\nCould not restore %1. Its backup is in %2.")
                        .arg(destination, backup->path());
                }
            } else if (QFileInfo::exists(destination) && !QFile::remove(destination)) {
                message += QStringLiteral("\nCould not remove the new export %1.").arg(destination);
            }
        }
        throw Error(message);
    }
}

namespace {

QString commandFormat(const QString &input)
{
    const QString format = suffix(input);
    if (!textureFileExtensions().contains(format))
        throw Error(QStringLiteral("Unsupported file format '%1'.").arg(input));
    if (format == "jpeg")
        return "jpg";
    if (format == "tif")
        return "tiff";
    return format;
}

void executeCommands(Material &material, const QDomDocument &doc, const QString &directory, CommandState &state,
    const CommandMapOpened &mapOpened)
{
    state.editedMaps = false;
    const auto commands = doc.documentElement().firstChildElement("commands");
    const auto absolute = [&](const QString &path) {
        if (path.isEmpty())
            throw Error("A command is missing its file path.");
        return QDir(directory).absoluteFilePath(portablePath(path));
    };
    const std::array<std::pair<QString, Tool>, 6> generators = {{
        {"HeightFromDiffuse", Tool::Height}, {"NormalFromHeight", Tool::Normal},
        {"Metallic", Tool::Metallic}, {"Smoothness", Tool::Smoothness},
        {"AOFromNormal", Tool::Occlusion}, {"EdgeFromNormal", Tool::Edge}
    }};
    std::shared_ptr<const materialize::PreviewField> propertyLayers;
    int position = 0;
    for (auto item = commands.firstChildElement("Command"); !item.isNull(); item = item.nextSiblingElement("Command")) {
        ++position;
        const QString type = element(item, "commandType");
        try {
            if (type == "Settings") {
                const auto settings = item.firstChildElement("projectSettings");
                if (settings.isNull())
                    throw Error("A Settings command requires projectSettings.");
                const auto flag = [&](const char *name) {
                    const auto field = settings.firstChildElement(name);
                    if (field.isNull())
                        return false;
                    if (const auto value = xmlBoolean(field.text().trimmed()))
                        return *value;
                    throw Error(QStringLiteral("Invalid boolean value for '%1'.").arg(QString::fromLatin1(name)));
                };
                const auto fileFormat = settings.firstChildElement("fileFormat");
                // The Windows command replaces its Settings object, with false and BMP as the XML defaults.
                const QString format = fileFormat.isNull() ? QStringLiteral("bmp") : commandFormat(fileFormat.text());
                flag("normalMapMaxStyle");
                const bool directX = !flag("normalMapMayaStyle");
                const bool postProcess = flag("postProcessEnabled");
                const auto channels = legacyParameters(Tool::Pack, settings);
                material.directX = directX;
                state.normalMapDirectX = directX;
                state.postProcessEnabled = postProcess;
                state.format = format;
                state.defaultFormat = format;
                material.settings[index(Tool::Pack)] = channels;
                state.setsPropertyChannels = true;
            } else if (type == "FlipNormalMapY") {
                if (!material[Map::Normal].isNull()) {
                    flipNormalY(material);
                    state.editedMaps = true;
                }
            } else if (type == "FileFormat") {
                state.format = commandFormat(element(item, "extension"));
            } else if (type == "Open") {
                const Map map = commandMap(element(item, "mapType"));
                if (map != Map::Count) {
                    material.setMap(map, readImage(resolveLegacyPath(absolute(element(item, "filePath")))));
                    state.editedMaps = true;
                    if (mapOpened)
                        mapOpened(material, map, state);
                }
            } else if (type == "Save" || type == "QuickSave") {
                const Map map = commandMap(element(item, "mapType"));
                if (map == Map::Count)
                    continue;
                const auto filePath = item.firstChildElement("filePath");
                const QString filename = filePath.text().trimmed();
                const Map quickMap = map == Map::Source ? Map::Diffuse : map;
                if (type == "QuickSave" && !filePath.isNull()) {
                    state.quickSavePaths[index(quickMap)] = filename.isEmpty() ? QString() : absolute(filename);
                    continue;
                }
                QString path = filename.isEmpty() ? state.quickSavePaths[index(quickMap)] : absolute(filename);
                if (path.isEmpty())
                    throw Error("There is no file path for this save command.");
                QString extension = suffix(element(item, "extension"));
                if (type == "QuickSave") {
                    path = textureExportPath(path, extension.isEmpty() ? state.format : extension);
                } else if (extension.isEmpty() && QFileInfo(path).suffix().isEmpty()) {
                    extension = state.format;
                }
                if (type == "Save" && !extension.isEmpty() && !path.endsWith(u'.' + extension, Qt::CaseInsensitive))
                    path += u'.' + extension;
                const auto destination = resolveSavePath(path);
                if (map == Map::Property) {
                    auto packed = process(material, Tool::Pack, material.settings[index(Tool::Pack)]);
                    writeImage(packed[Map::Property], destination);
                    material = std::move(packed);
                } else {
                    const Map savedMap = map == Map::Diffuse && !material[Map::Source].isNull() ? Map::Source : map;
                    writeImage(material[savedMap], destination);
                }
            } else if (type == "Wait") {
                // All image operations are synchronous within a command list.
                continue;
            } else {
                const auto generator = std::find_if(generators.begin(), generators.end(),
                    [&](const auto &entry) { return entry.first == type; });
                if (generator == generators.end())
                    throw Error(QStringLiteral("Unknown command '%1'.").arg(type));
                auto tool = generator->second;
                auto p = material.settings[index(tool)];
                const auto inlineSettings = item.firstChildElement("settings").firstChildElement();
                if (!inlineSettings.isNull())
                    p = legacyParameters(tool, inlineSettings);
                if (tool == Tool::Height && !material[Map::Normal].isNull() &&
                    (p.value("useNormal").toBool() || material.diffuse().isNull())) {
                    tool = Tool::NormalHeight;
                    p = inlineSettings.isNull() ? material.settings[index(tool)] : legacyParameters(tool, inlineSettings);
                }
                if (tool == Tool::Metallic || tool == Tool::Smoothness) {
                    // Keep the blur layers available to the next property command in this list.
                    std::shared_ptr<const materialize::PreviewField> nextLayers;
                    material = process(material, tool, p, nullptr, nullptr, &nextLayers);
                    propertyLayers = std::move(nextLayers);
                } else {
                    propertyLayers.reset();
                    material = process(material, tool, p);
                }
                state.editedMaps = true;
            }
        } catch (const Error &error) {
            throw Error(QStringLiteral("Command %1 (%2) — %3").arg(position).arg(type, QString::fromUtf8(error.what())));
        }
    }
    if (position == 0)
        throw Error("The command list is empty.");
}

} // namespace

void runCommands(Material &material, const QByteArray &xml, const QString &directory, CommandState *state,
    const CommandMapOpened &mapOpened)
{
    CommandState local;
    executeCommands(material, xmlDocument(xml, "CommandList"), directory, state ? *state : local, mapOpened);
}

void runClipboardCommands(Material &material, const QString &xml, const QString &directory, CommandState &state,
    const CommandMapOpened &mapOpened)
{
    executeCommands(material, xmlDocument(xml, "CommandList"), directory, state, mapOpened);
}

} // namespace materialize
