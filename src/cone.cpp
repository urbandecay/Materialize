// SPDX-License-Identifier: GPL-3.0-only
#include "cone.h"
#include "gl_runtime.h"
#include "preview_texture.h"
#include <QCache>
#include <QCryptographicHash>
#include <QElapsedTimer>
#include <QJsonDocument>
#include <QMutex>

namespace materialize {
namespace {

constexpr auto version = "repeat-red-high-white-uv-v1";

QImage compute(const QImage &height, Relief mode, const std::atomic_bool *cancel)
{
    // A short-lived, private worker context owns all transient resources.
    EglContext context;
    if (!context.open(true))
        throw Error("OpenGL 4.3 compute unavailable");
    const GLuint program = compileProgram({{GL_COMPUTE_SHADER,"cone.comp"}});
    glUseProgram(program);
    const int w = height.width(), h = height.height();
    GLuint textures[5];
    glGenTextures(5, textures);
    for (int i = 0; i < 5; ++i) {
        glBindTexture(GL_TEXTURE_2D, textures[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, i == 0 ? GL_R16 : i < 3 ? GL_RGBA16 : GL_R32F, w, h);
    }
    if (glGetError() != GL_NO_ERROR)
        throw Error("Cone workspace allocation failed");
    glBindTexture(GL_TEXTURE_2D, textures[0]);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, height.bytesPerLine()/2);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_UNSIGNED_SHORT, height.constBits());
    glActiveTexture(GL_TEXTURE1);
    glBindImageTexture(1, textures[3], 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
    glBindImageTexture(2, textures[4], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glUniform1i(glGetUniformLocation(program,"relaxed"), mode == Relief::Relaxed);
    const auto spanLocation = glGetUniformLocation(program,"span");
    int input = 1, output = 2;
    for (int span = 0;;) {
        if (cancel && *cancel)
            return {};
        glBindTexture(GL_TEXTURE_2D, textures[input]);
        glBindImageTexture(0, textures[output], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16);
        glUniform1i(spanLocation, span);
        glDispatchCompute((w+7)/8, (h+7)/8, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
        if (span < 0)
            break;
        std::swap(input,output);
        span = 2*span>std::max(w,h)/2 ? -1 : std::max(1,span*2);
    }
    QImage result(height.size(), QImage::Format_Grayscale16);
    if (result.isNull())
        throw Error("Cone image allocation failed");
    glBindTexture(GL_TEXTURE_2D, textures[4]);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_SHORT, result.bits());
    if (glGetError() != GL_NO_ERROR)
        throw Error("Cone compute or readback failed");
    return result;
}

}

ConeMap generateCone(const QImage &height, Relief mode, const std::atomic_bool *cancel)
{
    static QMutex mutex;
    static QCache<QString,QImage> cache(128*1024*1024);
    ConeMap result;
    QElapsedTimer timer;
    timer.start();
    try {
        if (!needsCone(mode) || height.isNull())
            throw Error("Cone mode and height required");
        // Match UploadedMap::bind's red channel and ignore image padding.
        const auto pixels = previewSurfacePixels(height, true);
        if (pixels.isNull()) throw Error("Height conversion failed");
        QImage red = pixels;
        if (pixels.format() != QImage::Format_Grayscale16) {
            red = QImage(height.size(), QImage::Format_Grayscale16);
            if (red.isNull()) throw Error("Height allocation failed");
            for (int y = 0; y < height.height(); ++y) {
                if (cancel && *cancel) return {};
                auto row = reinterpret_cast<quint16 *>(red.scanLine(y));
                const auto line = pixels.constScanLine(y);
                for (int x = 0; x < height.width(); ++x) {
                    if (pixels.format() == QImage::Format_Grayscale8)
                        row[x] = line[x] * 257;
                    else if (pixels.depth() == 64)
                        row[x] = reinterpret_cast<const QRgba64 *>(line)[x].red();
                    else
                        row[x] = qRed(reinterpret_cast<const QRgb *>(line)[x]) * 257;
                }
            }
        }
        QCryptographicHash hash(QCryptographicHash::Sha256);
        hash.addData(QString("%1/%2/%3x%4/").arg(version, reliefIds.at(index(mode))).arg(red.width()).arg(red.height()).toUtf8());
        for (int y = 0; y < red.height(); ++y)
            hash.addData(QByteArrayView(reinterpret_cast<const char *>(red.constScanLine(y)),2*red.width()));
        result.key = QString::fromLatin1(hash.result().toHex());
        {
            QMutexLocker lock(&mutex);
            if (auto hit = cache.object(result.key)) {
                result.image = *hit;
                result.cached = true;
            }
        }
        if (!result.cached) {
            result.image = compute(red, mode, cancel);
            if (result.image.isNull() || (cancel && *cancel)) return {};
            QMutexLocker lock(&mutex);
            cache.insert(result.key, new QImage(result.image), result.image.sizeInBytes());
        }
        result.milliseconds = timer.elapsed();
    } catch (const std::exception &e) {
        result.error = QString::fromUtf8(e.what());
    }
    return result;
}

QStringList conePaths(const QString &stem, Relief mode)
{
    const auto path = stem+"_cone_"+reliefIds.at(index(mode));
    return {path+".png", path+".json"};
}

QByteArray coneMetadata(const ConeMap &cone, Relief mode)
{
    const QJsonObject metadata{{"algorithm", reliefIds.at(index(mode))}, {"version", version}, {"key", cone.key},
        {"width", cone.image.width()}, {"height", cone.image.height()}, {"wrap","repeat XY"},
        {"heightConvention","linear red 0 valley, 1 peak; depth = 1 - red"},
        {"encoding","linear R16 UNORM, UV radius per unit normalized height, capped at 1"},
        {"sampling","bilinear level zero only; scale ray UV by relief depth at runtime"},
        {"trace", mode == Relief::Robust ? "3x3 minimum applied; use robust grid step and secant" :
                                        "relaxed outward descent candidates; binary refinement"}};
    return QJsonDocument(metadata).toJson();
}

}
