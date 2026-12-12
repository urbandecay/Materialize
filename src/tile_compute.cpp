// SPDX-License-Identifier: GPL-3.0-only
#include "tile_compute.h"
#include "gl_runtime.h"

#include <QColor>
#include <QLoggingCategory>
#include <QScopeGuard>
#include <QtEndian>

#include <algorithm>
#include <bit>
#include <cstring>
#include <mutex>
#include <utility>

#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace materialize {
namespace {

Q_LOGGING_CATEGORY(tileLog, "materialize.tiling")
constexpr int maxStamps = 8;
constexpr std::size_t maxDragSourceBytes = 4096 * 4096 * 8;
enum class TilePass { Overlap, Splat, Preview };

bool canceled(const std::atomic_bool *cancel)
{
    return cancel && cancel->load(std::memory_order_relaxed);
}

std::size_t sourceTextureBytes(QSize size, bool singleChannel)
{
    return std::size_t(size.width()) * size.height() * (singleChannel ? 2 : 8);
}

void bindSource(GLenum unit, GLuint texture, bool setFilters = false)
{
    glActiveTexture(unit);
    glBindTexture(GL_TEXTURE_2D, texture);
    if (!setFilters)
        return;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
}

struct TileProgram {
    GLuint id = 0;
    std::array<GLint, 3> groupSize{};
    GLint tileSize, useHeight, heightMap, normalMap, singleChannel, highPrecision, halfOutput;
    GLint normalRotation, overlap, falloff, sourceScale, stampCount, stampPositions, stampTransforms, firstRow, lastRow;

    TileProgram() = default;

    explicit TileProgram(GLuint handle) : id(handle),
        tileSize(glGetUniformLocation(id, "tileSize")), useHeight(glGetUniformLocation(id, "useHeight")),
        heightMap(glGetUniformLocation(id, "heightMap")), normalMap(glGetUniformLocation(id, "normalMap")),
        singleChannel(glGetUniformLocation(id, "singleChannel")), highPrecision(glGetUniformLocation(id, "highPrecision")),
        halfOutput(glGetUniformLocation(id, "halfOutput")), normalRotation(glGetUniformLocation(id, "normalRotation")),
        overlap(glGetUniformLocation(id, "overlap")), falloff(glGetUniformLocation(id, "falloff")),
        sourceScale(glGetUniformLocation(id, "sourceScale")), stampCount(glGetUniformLocation(id, "stampCount")),
        stampPositions(glGetUniformLocation(id, "stampPositions[0]")),
        stampTransforms(glGetUniformLocation(id, "stampTransforms[0]")),
        firstRow(glGetUniformLocation(id, "firstRow")), lastRow(glGetUniformLocation(id, "lastRow"))
    {
        glGetProgramiv(id, GL_COMPUTE_WORK_GROUP_SIZE, groupSize.data());
    }
};

QImage tileUploadRows(const QImage &image, int first, int count, bool singleChannel)
{
    if (has16BitChannels(image.format())) {
        QImage rgba(image.width(), count, QImage::Format_RGBA16FPx4);
        if (rgba.isNull())
            return {};
        for (int y = 0; y < count; ++y) {
            auto *output = reinterpret_cast<qfloat16 *>(rgba.scanLine(y));
            for (int x = 0; x < image.width(); ++x) {
                const auto color = image.pixelColor(x, first + y);
                *output++ = qfloat16(color.redF());
                *output++ = qfloat16(color.greenF());
                *output++ = qfloat16(color.blueF());
                *output++ = qfloat16(1.0f);
            }
        }
        return rgba;
    }

    QImage rows(image.constScanLine(first), image.width(), count, image.bytesPerLine(), image.format());
    if (image.colorCount() > 0)
        rows.setColorTable(image.colorTable());
    const auto source = singleChannel ? rows : rows.convertToFormat(QImage::Format_RGB32);
    return source.convertToFormat(QImage::Format_RGBA16FPx4);
}

template<class Pixel, class Convert>
void copyTileRedRows(const QImage &image, int first, int count, qfloat16 *red, Convert convert)
{
    for (int row = first; row < first + count; ++row) {
        const auto *pixels = reinterpret_cast<const Pixel *>(image.constScanLine(row));
        red = std::transform(pixels, pixels + image.width(), red, convert);
    }
}

const std::array<qfloat16, 256> &tileByteToHalf()
{
    static const auto byteToHalf = [] {
        std::array<qfloat16, 256> values;
        for (int i = 0; i < int(values.size()); ++i)
            values[i] = qfloat16(i / 255.0f);
        return values;
    }();
    return byteToHalf;
}

using TileHalfColor = std::array<qfloat16, 4>;

#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
__attribute__((target("sse4.1,avx,f16c")))
int copyTileRgb32Vector(const QRgb *source, int width, TileHalfColor *output)
{
    static_assert(sizeof(TileHalfColor) == 8);
    // RGB32 has B, G, R, X byte order on x86. Convert four pixels with opaque alpha.
    const auto swizzle = _mm_setr_epi8(2, 1, 0, -1, 6, 5, 4, -1, 10, 9, 8, -1, 14, 13, 12, -1);
    const auto alpha = _mm_set1_epi32(0xff000000);
    const auto scale = _mm256_set1_ps(1.0f / 255.0f);
    const int vectorWidth = width & ~3;
    for (int x = 0; x < vectorWidth; x += 4) {
        __m128i packed;
        std::memcpy(&packed, source + x, sizeof packed);
        packed = _mm_or_si128(_mm_shuffle_epi8(packed, swizzle), alpha);
        const auto first = _mm_cvtepu8_epi32(packed);
        const auto second = _mm_cvtepu8_epi32(_mm_srli_si128(packed, 4));
        const auto third = _mm_cvtepu8_epi32(_mm_srli_si128(packed, 8));
        const auto fourth = _mm_cvtepu8_epi32(_mm_srli_si128(packed, 12));
        const auto front = _mm256_cvtepi32_ps(_mm256_set_m128i(second, first));
        const auto back = _mm256_cvtepi32_ps(_mm256_set_m128i(fourth, third));
        const auto low = _mm256_cvtps_ph(_mm256_mul_ps(front, scale), _MM_FROUND_TO_NEAREST_INT);
        const auto high = _mm256_cvtps_ph(_mm256_mul_ps(back, scale), _MM_FROUND_TO_NEAREST_INT);
        std::memcpy(static_cast<void *>(output + x), &low, sizeof low);
        std::memcpy(static_cast<void *>(output + x + 2), &high, sizeof high);
    }
    return vectorWidth;
}
#endif

void tileUploadRgb32Rows(const QImage &image, int first, int count, TileHalfColor *color)
{
    // Prepack each channel in native RGBA half-float order for a single pixel store.
    static const auto channelBits = [] {
        std::array<std::array<quint64, 256>, 3> bits;
        const auto &half = tileByteToHalf();
        for (std::size_t channel = 0; channel < bits.size(); ++channel) {
            TileHalfColor pixel{};
            for (std::size_t value = 0; value < half.size(); ++value) {
                pixel[channel] = half[value];
                bits[channel][value] = std::bit_cast<quint64>(pixel);
            }
        }
        return bits;
    }();
    static const quint64 opaque = std::bit_cast<quint64>(TileHalfColor{0.0f, 0.0f, 0.0f, 1.0f});
#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
    static const bool vectorConversion = [] {
        unsigned eax, ebx, ecx, edx;
        constexpr unsigned features = bit_SSE4_1 | bit_F16C;
        // The compiler's AVX check also tests the operating system's vector state support.
        return __builtin_cpu_supports("avx") && __get_cpuid(1, &eax, &ebx, &ecx, &edx) && (ecx & features) == features;
    }();
#endif
    const int width = image.width();
    for (int row = first; row < first + count; ++row) {
        const auto *pixels = reinterpret_cast<const QRgb *>(image.constScanLine(row));
        int x = 0;
#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
        if (vectorConversion)
            x = copyTileRgb32Vector(pixels, width, color);
#endif
        for (; x < width; ++x) {
            const QRgb pixel = pixels[x];
            color[x] = std::bit_cast<TileHalfColor>(opaque | channelBits[0][qRed(pixel)] |
                channelBits[1][qGreen(pixel)] | channelBits[2][qBlue(pixel)]);
        }
        color += width;
    }
}

bool tileUploadRedRows(const QImage &image, int first, int count, qfloat16 *red)
{
    const auto &byteToHalf = tileByteToHalf();
    switch (image.format()) {
    case QImage::Format_Grayscale8:
        copyTileRedRows<uchar>(image, first, count, red, [&byteToHalf](uchar value) { return byteToHalf[value]; });
        break;
    case QImage::Format_Grayscale16:
        copyTileRedRows<quint16>(image, first, count, red, [](quint16 value) { return qfloat16(value / 65535.0f); });
        break;
    case QImage::Format_RGB32:
        copyTileRedRows<QRgb>(image, first, count, red, [&byteToHalf](QRgb value) { return byteToHalf[qRed(value)]; });
        break;
    default: {
        const auto rgba = tileUploadRows(image, first, count, true);
        if (rgba.isNull())
            return false;
        for (int row = 0; row < count; ++row) {
            const auto *pixels = reinterpret_cast<const qfloat16 *>(rgba.constScanLine(row));
            for (int x = 0; x < rgba.width(); ++x)
                *red++ = pixels[x * 4];
        }
        break;
    }
    }
    return true;
}

struct TileTarget {
    GLuint texture = 0;
    QSize size;
    GLenum format = 0;

    bool bind(QSize dimensions, GLenum storage)
    {
        glActiveTexture(GL_TEXTURE2);
        if (!texture)
            glGenTextures(1, &texture);
        glBindTexture(GL_TEXTURE_2D, texture);
        if (size != dimensions || format != storage) {
            const bool packed = storage == GL_R32UI;
            const GLint filter = packed ? GL_NEAREST : GL_LINEAR;
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
            if (!packed) {
                const bool gray = storage == GL_R8 || storage == GL_R16;
                const std::array<GLint, 4> channels{GL_RED, gray ? GL_RED : GL_GREEN,
                    gray ? GL_RED : GL_BLUE, GL_ONE};
                glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, channels.data());
            }
            glTexImage2D(GL_TEXTURE_2D, 0, storage, dimensions.width(), dimensions.height(), 0,
                packed ? GL_RED_INTEGER : GL_RGBA, packed ? GL_UNSIGNED_INT : GL_UNSIGNED_BYTE, nullptr);
            if (glGetError() != GL_NO_ERROR) {
                release();
                return false;
            }
            size = dimensions;
            format = storage;
        }
        return true;
    }

    void release()
    {
        glDeleteTextures(1, &texture);
        *this = {};
    }
};

struct TilePreviewOutput {
    qint64 sourceKey;
    qint64 weightKey;
    QSize size;
    QVector2D overlap;
    float falloff;

    bool operator==(const TilePreviewOutput &) const = default;
};

} // namespace

void readTileHeightRow(const QImage &height, int row, float *output)
{
    const int width = height.width();
    const auto quantize = [](float value) {
        return int(std::clamp(value, 0.0f, 1.0f) * 255 + 0.5f) / 255.0f;
    };
    if (height.format() == QImage::Format_Grayscale8) {
        const auto *pixels = height.constScanLine(row);
        for (int x = 0; x < width; ++x)
            output[x] = pixels[x] / 255.0f;
    } else if (height.format() == QImage::Format_Grayscale16) {
        const auto *pixels = reinterpret_cast<const quint16 *>(height.constScanLine(row));
        // A normalized 16-bit channel maps to the nearest byte in steps of 257.
        for (int x = 0; x < width; ++x)
            output[x] = ((pixels[x] + 128) / 257) / 255.0f;
    } else if (height.format() == QImage::Format_RGB32) {
        const auto *pixels = reinterpret_cast<const QRgb *>(height.constScanLine(row));
        for (int x = 0; x < width; ++x)
            output[x] = qRed(pixels[x]) / 255.0f;
    } else {
        for (int x = 0; x < width; ++x)
            output[x] = quantize(height.pixelColor(x, row).redF());
    }
}

struct TileCompute::State {
    struct ScratchSource {
        qint64 key;
        GLenum format;
        int uploadedRows;
    };

    static std::mutex idleMutex;
    static std::unique_ptr<State> idle;

    EglContext context;
    GLuint mapTexture = 0, heightTexture = 0;
    std::array<TileProgram, 3> programs{};
    const TileProgram *program = nullptr;
    TileTarget packedOutput;
    std::array<TileTarget, index(Map::Count)> previewOutputs{};
    std::array<std::optional<TilePreviewOutput>, index(Map::Count)> previewOutputKeys;
    bool retainHeight = false;
    bool retainDragSources = false;
    bool dragSourceCacheFailed = false;
    bool overlapUsesHeightWeights = false;
    qint64 heightKey = -1;
    std::optional<ScratchSource> scratchSource;
    std::array<bool, index(Map::Count)> retainSource{};
    std::array<qint64, index(Map::Count)> sourceKeys{};
    std::array<GLuint, index(Map::Count)> sourceTextures{};
    std::array<GLenum, index(Map::Count)> sourceFormats{};
    GLint maximumSize = 0;

    bool supports(QSize size) const
    {
        return size.width() <= maximumSize && size.height() <= maximumSize;
    }

    bool usesSource(Map map) const
    {
        return map != Map::Height || !overlapUsesHeightWeights;
    }

    bool initialize(bool allowSoftware)
    {
        if (!context.open(allowSoftware))
            return false;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximumSize);
        return true;
    }

    void clearCachedSources()
    {
        glDeleteTextures(GLsizei(sourceTextures.size()), sourceTextures.data());
        sourceTextures.fill(0);
        sourceFormats.fill(0);
        retainDragSources = false;
    }

    void configureSourceCache(const Material &material, const QImage &height, TilePass pass, bool cache, bool drag = false)
    {
        if (!cache)
            return;
        std::size_t remaining = 48 * 1024 * 1024;
        const std::size_t weightBytes = std::max(std::size_t(1), std::size_t(height.width()) * height.height()) * sizeof(float);
        retainHeight = weightBytes <= remaining;
        if (retainHeight)
            remaining -= weightBytes;

        // Keep as many sources as fit after the weights, which every map samples.
        std::array<GLenum, index(Map::Count)> formats;
        std::size_t streamedBytes = 0;
        int streamedSources = 0;
        for (std::size_t i = 0; i < material.maps.size(); ++i) {
            const auto &image = material.maps[i];
            const auto map = static_cast<Map>(i);
            const bool singleChannel = tileMapFormat(image, map, pass == TilePass::Splat) != QImage::Format_RGB32;
            formats[i] = singleChannel ? GL_R16F : GL_RGBA16F;
            const auto bytes = usesSource(map) ? sourceTextureBytes(image.size(), singleChannel) : 0;
            retainSource[i] = bytes > 0 && bytes <= remaining;
            if (retainSource[i]) {
                remaining -= bytes;
            } else if (bytes) {
                streamedBytes += bytes;
                ++streamedSources;
            }
        }

        // Keep the streamed inputs only when their total fits in the existing drag budget.
        retainDragSources = drag && streamedSources > 1 && streamedBytes <= maxDragSourceBytes;
        if (retainDragSources && mapTexture)
            releaseScratch();
        for (std::size_t i = 0; i < material.maps.size(); ++i) {
            const auto &image = material.maps[i];
            if (retainDragSources && !image.isNull() && usesSource(static_cast<Map>(i)))
                retainSource[i] = true;
            const auto key = image.cacheKey();
            if (sourceTextures[i] && (!retainSource[i] || sourceKeys[i] != key || sourceFormats[i] != formats[i])) {
                glDeleteTextures(1, &sourceTextures[i]);
                sourceTextures[i] = 0;
                sourceFormats[i] = 0;
            }
            sourceKeys[i] = key;
        }
    }

    bool begin(const Material &material, const QImage &height, TilePass pass, bool cache, const std::atomic_bool *cancel,
        bool drag = false)
    {
        if (!supports(height.size()) || canceled(cancel))
            return false;

        // Keep the stamp loop out of the program used for live overlap edits.
        constexpr std::array<const char *, 3> preambles{nullptr, "#define SPLAT_TILE", "#define TILE_PREVIEW"};
        auto &selected = programs[index(pass)];
        if (!selected.id)
            selected = TileProgram(compileProgram({{GL_COMPUTE_SHADER, "tile_maps.comp", true, nullptr,
                preambles[index(pass)]}}));
        program = &selected;
        overlapUsesHeightWeights = pass != TilePass::Splat && !height.isNull();
        configureSourceCache(material, height, pass, cache, drag);
        glUseProgram(program->id);
        if (!heightTexture)
            glGenTextures(1, &heightTexture);
        bindSource(GL_TEXTURE1, heightTexture, heightKey == -1);
        if (program->useHeight >= 0)
            glUniform1i(program->useHeight, !height.isNull());
        if (heightKey == height.cacheKey())
            return glGetError() == GL_NO_ERROR;

        heightKey = -1;
        constexpr float neutralHeight = 0.5f;
        const int width = height.isNull() ? 1 : height.width();
        const int rows = height.isNull() ? 1 : height.height();
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, width, rows,
            0, GL_RED, GL_FLOAT, height.isNull() ? &neutralHeight : nullptr);
        if (glGetError() != GL_NO_ERROR)
            return false;
        if (!height.isNull()) {
            // Keep the same floating-point filter inputs with a bounded upload buffer.
            constexpr int uploadBytes = 4 * 1024 * 1024;
            const int blockRows = std::clamp(uploadBytes / (width * int(sizeof(float))), 1, rows);
            std::vector<float> weights(std::size_t(width) * blockRows);
            for (int first = 0; first < rows; first += blockRows) {
                if (canceled(cancel))
                    return false;
                const int count = std::min(rows - first, blockRows);
                for (int offset = 0; offset < count; ++offset)
                    readTileHeightRow(height, first + offset, weights.data() + std::size_t(offset) * width);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, first, width, count, GL_RED, GL_FLOAT, weights.data());
            }
        }
        if (glGetError() != GL_NO_ERROR)
            return false;
        heightKey = height.cacheKey();
        return true;
    }

    void releaseScratch(bool keepSmallOutput = false)
    {
        glDeleteTextures(1, &mapTexture);
        mapTexture = 0;
        scratchSource.reset();
        // Interactive bakes can reuse up to 1 MiB of R32UI output storage.
        if (!keepSmallOutput || packedOutput.size.width() > 512 || packedOutput.size.height() > 512)
            packedOutput.release();
    }

    void releaseHeight()
    {
        glDeleteTextures(1, &heightTexture);
        heightTexture = 0;
        heightKey = -1;
    }

    void releaseImages()
    {
        releaseScratch();
        clearCachedSources();
        releaseHeight();
    }

    bool uploadMap(const QImage &image, Map map, bool singleChannel, const std::atomic_bool *cancel,
        bool reuseScratch = false)
    {
        if (image.isNull() || canceled(cancel))
            return false;
        const auto slot = index(map);
        const bool retain = retainSource[slot];
        auto &texture = retain ? sourceTextures[slot] : mapTexture;
        if (!texture)
            glGenTextures(1, &texture);
        const GLenum format = singleChannel ? GL_R16F : GL_RGBA16F;
        auto &cachedFormat = sourceFormats[slot];
        bindSource(GL_TEXTURE0, texture, retain ? cachedFormat == 0 : !scratchSource);
        if (retain && cachedFormat == format)
            return true;

        const bool cacheScratch = !retain && reuseScratch;
        const qint64 key = cacheScratch ? image.cacheKey() : 0;
        const int width = image.width(), rows = image.height();
        const bool continuingScratch = cacheScratch && scratchSource &&
            scratchSource->key == key && scratchSource->format == format;
        const int firstRow = continuingScratch ? scratchSource->uploadedRows : 0;
        if (firstRow == rows)
            return true;
        if (retain)
            cachedFormat = 0;
        else
            scratchSource.reset();
        if (firstRow == 0) {
            glTexImage2D(GL_TEXTURE_2D, 0, format, width, rows, 0, singleChannel ? GL_RED : GL_RGBA, GL_HALF_FLOAT, nullptr);
            if (glGetError() != GL_NO_ERROR)
                return false;
        }

        // Match the player's half-float source pass with bounded CPU upload storage.
        constexpr int uploadBytes = 4 * 1024 * 1024;
        const int rowsPerUpload = std::max(1, uploadBytes / (width * 8));
        const std::size_t blockPixels = std::size_t(width) * std::min(rowsPerUpload, rows - firstRow);
        const bool rgb32 = !singleChannel && image.format() == QImage::Format_RGB32;
        std::vector<qfloat16> red(singleChannel ? blockPixels : 0);
        std::vector<TileHalfColor> color(rgb32 ? blockPixels : 0);
        for (int first = firstRow; first < rows; first += rowsPerUpload) {
            if (canceled(cancel)) {
                // A later viewport bake can finish these rows before sampling the source.
                if (cacheScratch && first > 0 && sourceTextureBytes(image.size(), singleChannel) <= maxDragSourceBytes &&
                    glGetError() == GL_NO_ERROR)
                    scratchSource = ScratchSource{key, format, first};
                return false;
            }
            const int count = std::min(rowsPerUpload, rows - first);
            if (singleChannel) {
                if (!tileUploadRedRows(image, first, count, red.data()))
                    return false;
                glPixelStorei(GL_UNPACK_ALIGNMENT, 2);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, first, width, count, GL_RED, GL_HALF_FLOAT, red.data());
                glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            } else if (rgb32) {
                tileUploadRgb32Rows(image, first, count, color.data());
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, first, width, count, GL_RGBA, GL_HALF_FLOAT, color.data());
            } else {
                const auto rgba = tileUploadRows(image, first, count, false);
                if (rgba.isNull())
                    return false;
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, first, width, count, GL_RGBA, GL_HALF_FLOAT, rgba.constBits());
            }
        }
        if (glGetError() != GL_NO_ERROR)
            return false;
        if (retain)
            cachedFormat = format;
        else if (cacheScratch)
            scratchSource = ScratchSource{key, format, rows};
        return true;
    }

    void setBlend(QVector2D overlap, float falloff) const
    {
        glUniform2f(program->overlap, overlap.x(), overlap.y());
        glUniform1f(program->falloff, falloff);
    }

    bool dispatch(Map map, bool singleChannel, bool highPrecision, bool halfOutput, QSize size,
        QVector2D sourceScale, std::span<const TileStamp> stamps, bool directX,
        const std::atomic_bool *cancel, TileTarget &target, GLenum format)
    {
        if (!target.bind(size, format))
            return false;
        const bool sampled = format != GL_R32UI;
        const GLuint imageUnit = format == GL_R8 ? 1 : format == GL_R16 ? 2 : 0;
        glBindImageTexture(imageUnit, target.texture, 0, GL_FALSE, 0, GL_WRITE_ONLY, format);
        if (glGetError() != GL_NO_ERROR)
            return false;

        if (sampled)
            glUniform2i(program->tileSize, size.width(), size.height());
        glUniform1i(program->heightMap, map == Map::Height);
        glUniform1i(program->singleChannel, singleChannel);
        glUniform1i(program->highPrecision, highPrecision);
        glUniform1i(program->halfOutput, halfOutput);

        if (program->stampCount >= 0) {
            glUniform1i(program->normalMap, map == Map::Normal && !singleChannel);
            glUniform1f(program->normalRotation, directX ? 1.f : -1.f);
            glUniform2f(program->sourceScale, sourceScale.x(), sourceScale.y());
            glUniform1i(program->stampCount, GLsizei(stamps.size()));
        }

        std::array<float, 4 * maxStamps> positions{}, transforms{};
        for (std::size_t i = 0; i < stamps.size(); ++i) {
            const auto &stamp = stamps[i];
            auto *position = positions.data() + 4 * i;
            position[0] = stamp.center.x();
            position[1] = stamp.center.y();
            position[2] = stamp.sampleOffset.x();
            position[3] = stamp.sampleOffset.y();
            auto *transform = transforms.data() + 4 * i;
            transform[0] = stamp.scale.x();
            transform[1] = stamp.scale.y();
            transform[2] = stamp.cosine;
            transform[3] = stamp.sine;
        }
        if (!stamps.empty()) {
            glUniform4fv(program->stampPositions, GLsizei(stamps.size()), positions.data());
            glUniform4fv(program->stampTransforms, GLsizei(stamps.size()), transforms.data());
        }

        const int texelsPerRow = std::max(8, int(stamps.size()) * 9) * size.width();
        // A small Overlap bake fits in one band within the same work limit.
        const bool smallOverlap = stamps.empty() && size.width() <= 512 && size.height() <= 512;
        const int maxBandHeight = smallOverlap ? size.height() : 256;
        const int bandHeight = std::clamp(8 * 1024 * 1024 / texelsPerRow, 1, maxBandHeight);
        const int groupWidth = program->groupSize[0], groupHeight = program->groupSize[1];
        const int columnGroups = (size.width() + groupWidth - 1) / groupWidth;
        for (int row = 0; row < size.height(); row += bandHeight) {
            if (canceled(cancel))
                return false;
            const int count = std::min(bandHeight, size.height() - row);
            glUniform1i(program->firstRow, row);
            glUniform1i(program->lastRow, row + count);
            glDispatchCompute(columnGroups, (count + groupHeight - 1) / groupHeight, 1);
            // Limit work in flight between cancellation checks. The final band is synchronized by readback.
            if (row + count < size.height())
                glFinish();
        }
        // The viewport synchronizes its independent outputs together before drawing them.
        if (!sampled || halfOutput)
            glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        return !canceled(cancel) && glGetError() == GL_NO_ERROR;
    }

    QImage bake(const QImage &image, Map map, QSize size, QImage::Format format, QVector2D overlap, float falloff,
        QVector2D sourceScale, std::span<const TileStamp> stamps, bool directX, const std::atomic_bool *cancel)
    {
        const bool highPrecision = format == QImage::Format_Grayscale16;
        const bool singleChannel = highPrecision || format == QImage::Format_Grayscale8;
        // Overlap writes Height from the quantized weights already bound for blending.
        if (usesSource(map)) {
            if (!uploadMap(image, map, singleChannel, cancel))
                return {};
        } else {
            bindSource(GL_TEXTURE0, heightTexture);
        }
        setBlend(overlap, falloff);
        if (!dispatch(map, singleChannel, highPrecision, false, size, sourceScale, stamps, directX,
                cancel, packedOutput, GL_R32UI))
            return {};

        QImage result(size, format);
        if (result.isNull())
            return {};
        const GLenum component = highPrecision ? GL_UNSIGNED_SHORT : singleChannel ? GL_UNSIGNED_BYTE : GL_UNSIGNED_INT;
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, component, result.bits());
        return glGetError() == GL_NO_ERROR ? result : QImage();
    }

    std::shared_ptr<HeightField> bakeDetailHeight(const HeightField &height, QSize size, QVector2D overlap,
        float falloff, QVector2D sourceScale, std::span<const TileStamp> stamps, const std::atomic_bool *cancel,
        GLenum storage = GL_R32UI)
    {
        if (usesSource(Map::Height)) {
            if (!mapTexture)
                glGenTextures(1, &mapTexture);
            bindSource(GL_TEXTURE0, mapTexture, !scratchSource);
            scratchSource.reset();
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_R16F, height.size.width(), height.size.height(), 0,
                GL_RED, GL_HALF_FLOAT, height.samples.data());
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            if (glGetError() != GL_NO_ERROR)
                return {};
        } else {
            bindSource(GL_TEXTURE0, heightTexture);
        }
        setBlend(overlap, falloff);
        if (!dispatch(Map::Height, true, true, true, size, sourceScale, stamps, false,
                cancel, packedOutput, storage))
            return {};
        auto result = std::make_shared<HeightField>(HeightField{size,
            std::vector<qfloat16>(std::size_t(size.width()) * size.height())});
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        if (storage == GL_RGBA8) {
            auto *samples = result->samples.data();
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RG, GL_UNSIGNED_BYTE, samples);
            qFromLittleEndian<quint16>(samples, result->samples.size(), samples);
        } else {
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_SHORT, result->samples.data());
        }
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        return glGetError() == GL_NO_ERROR ? result : nullptr;
    }
};

std::mutex TileCompute::State::idleMutex;
std::unique_ptr<TileCompute::State> TileCompute::State::idle;

TileComputeCache::TileComputeCache() = default;
TileComputeCache::~TileComputeCache() = default;

void TileComputeCache::releaseImages()
{
    const std::scoped_lock lock(mutex_);
    if (!state_) {
        releaseImagesOnReturn_ = true;
        return;
    }
    if (!state_->context.activate()) {
        state_.reset();
        return;
    }
    state_->releaseImages();
    state_->context.release();
}

TileCompute::TileCompute(const Material &source, const QImage &height, bool splat, const std::atomic_bool *cancel,
    TileComputeCache *cache) : cache_(cache)
{
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    if (renderer == "software" || canceled(cancel))
        return;
    try {
        const bool allowSoftware = renderer == "opengl";
        std::unique_ptr<State> candidate;
        if (cache_) {
            const std::scoped_lock lock(cache_->mutex_);
            if (cache_->state_ && (allowSoftware || !cache_->state_->context.isSoftware()))
                candidate = std::move(cache_->state_);
        }
        if (!candidate) {
            const std::scoped_lock lock(State::idleMutex);
            if (State::idle && (allowSoftware || !State::idle->context.isSoftware()))
                candidate = std::move(State::idle);
        }
        if (candidate && !candidate->context.activate())
            candidate.reset();
        if (!candidate) {
            candidate = std::make_unique<State>();
            if (!candidate->initialize(allowSoftware))
                return;
            if (renderer == "opengl")
                qCInfo(tileLog).noquote() << "Tile Maps compute using" << candidate->context.renderer();
        }
        if (candidate->begin(source, height, splat ? TilePass::Splat : TilePass::Overlap, cache_ != nullptr, cancel))
            state_ = std::move(candidate);
    } catch (const Error &error) {
        qCWarning(tileLog).noquote() << error.what();
    }
}

TileCompute::~TileCompute()
{
    if (!state_)
        return;
    if (cache_) {
        const std::scoped_lock lock(cache_->mutex_);
        if (std::exchange(cache_->releaseImagesOnReturn_, false)) {
            state_->releaseImages();
        } else {
            state_->releaseScratch(true);
            if (!state_->retainHeight)
                state_->releaseHeight();
        }
        state_->context.release();
        cache_->state_ = std::move(state_);
        return;
    }
    state_->releaseImages();
    state_->context.release();
    // A later bake may run on another worker. Cache one idle context with no texture storage.
    const std::scoped_lock lock(State::idleMutex);
    if (!State::idle || (State::idle->context.isSoftware() && !state_->context.isSoftware()))
        State::idle = std::move(state_);
}

void TileCompute::disable()
{
    qCWarning(tileLog) << "OpenGL Tile Maps pixels did not match the source. Using the CPU for this bake.";
    state_.reset();
}

QImage TileCompute::bake(const QImage &image, Map map, QSize target, QImage::Format format, QVector2D overlap, float falloff,
                        QVector2D sourceScale, std::span<const TileStamp> stamps, bool directX,
                        const std::atomic_bool *cancel)
{
    if (!state_ || !state_->supports(image.size()) || !state_->supports(target) || stamps.size() > maxStamps || canceled(cancel))
        return {};
    auto result = state_->bake(image, map, target, format, overlap, falloff, sourceScale, stamps, directX, cancel);
    if (result.isNull() && !canceled(cancel)) {
        qCWarning(tileLog) << "Tile Maps compute failed. Using the CPU for the remaining maps.";
        state_.reset();
    }
    return result;
}

std::shared_ptr<HeightField> TileCompute::bakeDetailHeight(const HeightField &height, QSize target, QVector2D overlap,
    float falloff, QVector2D sourceScale, std::span<const TileStamp> stamps, const std::atomic_bool *cancel)
{
    if (!state_ || !state_->supports(height.size) || !state_->supports(target) ||
        stamps.size() > maxStamps || canceled(cancel))
        return {};
    auto result = state_->bakeDetailHeight(height, target, overlap, falloff, sourceScale, stamps, cancel);
    if (!result && !canceled(cancel))
        state_.reset();
    return result;
}

TilePreviewTextures::TilePreviewTextures() = default;
TilePreviewTextures::~TilePreviewTextures() = default;

bool TilePreviewTextures::render(const Material &source, const TilePreview &preview, const std::atomic_bool *cancel,
    bool retainScratchOnRelease)
{
    if (!state_) {
        state_ = std::make_unique<TileCompute::State>();
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &state_->maximumSize);
    }
    if (renderMaps(source, preview, cancel, retainScratchOnRelease))
        return true;
    if (canceled(cancel) || !state_->retainDragSources)
        return false;
    // Retry with the regular cache if the driver cannot handle the additional textures.
    state_->dragSourceCacheFailed = true;
    return renderMaps(source, preview, cancel, retainScratchOnRelease);
}

bool TilePreviewTextures::renderMaps(const Material &source, const TilePreview &preview, const std::atomic_bool *cancel,
    bool retainScratchOnRelease)
{
    auto &state = *state_;
    const std::array visible{source.diffuseMap(), Map::Normal, Map::Metallic, Map::Smoothness,
        Map::Occlusion, Map::Edge, Map::Height};
    Material inputs;
    for (const auto map : visible)
        inputs[map] = source[map];
    const auto &settings = preview.settings;
    const auto height = settings.value("UseHeight").toBool() ? inputs[Map::Height] : QImage();
    const bool reuseDragSources = !state.dragSourceCacheFailed && (preview.interactive || state.retainDragSources);
    if (!state.begin(inputs, height, TilePass::Preview, true, cancel, reuseDragSources))
        return false;
    const QVector2D overlap(float(settings.value("OverlapX").toDouble()), float(settings.value("OverlapY").toDouble()));
    const float falloff = 0.01f + float(settings.value("Falloff").toDouble()) * 0.5f;
    const qint64 weightKey = height.cacheKey();
    // Reuse or finish the source in scratch before another streamed map overwrites it.
    std::size_t first = 0;
    std::size_t scratchBytes = 0;
    if (state.scratchSource) {
        for (const auto map : visible) {
            if (state.retainSource[index(map)] || !state.usesSource(map) || inputs[map].cacheKey() != state.scratchSource->key)
                continue;
            const GLenum format = tileMapFormat(inputs[map], map, false) == QImage::Format_RGB32 ? GL_RGBA16F : GL_R16F;
            if (format == state.scratchSource->format) {
                first = index(map);
                scratchBytes = sourceTextureBytes(inputs[map].size(), format == GL_R16F);
                break;
            }
        }
    }
    bool pendingWrites = false;
    const auto finishWrites = [&] {
        if (!std::exchange(pendingWrites, false))
            return true;
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        if (glGetError() == GL_NO_ERROR)
            return true;
        for (auto &output : state.previewOutputs)
            output.release();
        state.previewOutputKeys.fill(std::nullopt);
        return false;
    };
    // A canceled revision can still have queued image stores to order before the next bake.
    const auto finishOnExit = qScopeGuard([&] { finishWrites(); });
    for (std::size_t offset = 0; offset < state.previewOutputs.size(); ++offset) {
        const std::size_t i = (first + offset) % state.previewOutputs.size();
        const auto map = static_cast<Map>(i);
        auto &target = state.previewOutputs[i];
        auto &completed = state.previewOutputKeys[i];
        const auto &image = inputs[map];
        if (image.isNull()) {
            if (target.texture)
                target.release();
            completed.reset();
            continue;
        }
        const QSize fullSize = tileOutputSize(image.size(), settings);
        const QSize size = preview.interactive ? reducedTileSize(fullSize, 384, true) : fullSize;
        if (canceled(cancel) || !state.supports(image.size()) || !state.supports(size))
            return false;
        // Height blending joins the Height samples using Overlap X and Y alone.
        const float mapFalloff = map == Map::Height && !height.isNull() ? 0.0f : falloff;
        const TilePreviewOutput key{image.cacheKey(), weightKey, size, overlap, mapFalloff};
        if (completed == key)
            continue;
        completed.reset();
        const auto format = tileMapFormat(image, map, false);
        const bool highPrecision = format == QImage::Format_Grayscale16;
        const bool gray = format != QImage::Format_RGB32;
        if (state.usesSource(map)) {
            if (!state.retainSource[i])
                scratchBytes = sourceTextureBytes(image.size(), gray);
            if (!state.uploadMap(image, map, gray, cancel, true))
                return false;
        } else {
            bindSource(GL_TEXTURE0, state.heightTexture);
        }
        const GLenum storage = highPrecision ? GL_R16 : gray ? GL_R8 : GL_RGBA8;
        if (!pendingWrites)
            state.setBlend(overlap, falloff);
        pendingWrites = true;
        if (!state.dispatch(map, gray, highPrecision, false, size, {}, {}, source.directX,
                cancel, target, storage))
            return false;
        completed = key;
    }
    if (!finishWrites())
        return false;
    // The viewport may also reuse this one source when the user begins another drag after release.
    if ((!preview.interactive && !retainScratchOnRelease) || scratchBytes == 0 || scratchBytes > maxDragSourceBytes)
        state.releaseScratch();
    if (!preview.interactive && state.retainDragSources)
        state.configureSourceCache(inputs, height, TilePass::Preview, true);
    // The drag already needs these weights. Reuse up to a 4K texture until the exact frame.
    constexpr std::size_t maxDragWeightTexels = 4096 * 4096;
    const bool reuseDragWeights = preview.interactive &&
        std::size_t(height.width()) * height.height() <= maxDragWeightTexels;
    if (!state.retainHeight && !reuseDragWeights)
        state.releaseHeight();
    return true;
}

bool TilePreviewTextures::hasScratchSource() const
{
    return state_ && state_->mapTexture;
}

void TilePreviewTextures::releaseScratchSource()
{
    if (hasScratchSource())
        state_->releaseScratch();
}

unsigned int TilePreviewTextures::texture(Map map) const
{
    return state_ ? state_->previewOutputs[index(map)].texture : 0;
}

std::shared_ptr<HeightField> TilePreviewTextures::bakeDetailHeight(const HeightField &height, const QJsonObject &settings)
{
    const QSize size = tileOutputSize(height.size, settings);
    if (!state_ || !state_->heightTexture || !state_->supports(height.size) || !state_->supports(size))
        return {};

    // Material draws may have replaced the tile inputs on these texture units.
    glUseProgram(state_->program->id);
    bindSource(GL_TEXTURE1, state_->heightTexture);
    const QVector2D overlap(float(settings.value("OverlapX").toDouble()), float(settings.value("OverlapY").toDouble()));
    const float falloff = 0.01f + float(settings.value("Falloff").toDouble()) * 0.5f;
    return state_->bakeDetailHeight(height, size, overlap, falloff, {}, {}, nullptr, GL_RGBA8);
}

MapImages TilePreviewTextures::readImages()
{
    MapImages maps;
    if (!state_)
        return maps;

    // Keep the finished textures available for display during Set Maps.
    state_->releaseImages();
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glActiveTexture(GL_TEXTURE2);
    for (std::size_t i = 0; i < maps.size(); ++i) {
        const auto &target = state_->previewOutputs[i];
        if (!target.texture)
            continue;
        const bool gray = target.format != GL_RGBA8;
        const bool highPrecision = target.format == GL_R16;
        const auto format = highPrecision ? QImage::Format_Grayscale16 : gray ? QImage::Format_Grayscale8 : QImage::Format_RGB32;
        QImage image(target.size, format);
        if (image.isNull())
            continue;
        glBindTexture(GL_TEXTURE_2D, target.texture);
        const GLenum component = highPrecision ? GL_UNSIGNED_SHORT : gray ? GL_UNSIGNED_BYTE : GL_UNSIGNED_INT_8_8_8_8_REV;
        glGetTexImage(GL_TEXTURE_2D, 0, gray ? GL_RED : GL_BGRA, component, image.bits());
        if (glGetError() == GL_NO_ERROR)
            maps[i] = std::move(image);
    }
    return maps;
}

void TilePreviewTextures::release()
{
    if (!state_)
        return;
    for (auto &output : state_->previewOutputs)
        output.release();
    state_->previewOutputKeys.fill(std::nullopt);
    state_->releaseImages();
    state_->dragSourceCacheFailed = false;
}

} // namespace materialize
