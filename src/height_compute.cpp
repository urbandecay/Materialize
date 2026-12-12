// SPDX-License-Identifier: GPL-3.0-only
#include "height_compute.h"
#include "gl_runtime.h"
#include "material.h"

#include <QLoggingCategory>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace materialize {
namespace {

Q_LOGGING_CATEGORY(heightLog, "materialize.diffuseheight")
constexpr int groupSize = 8;
constexpr int averageSide = 256;

bool canceled(const std::atomic_bool *cancel)
{
    return cancel && cancel->load(std::memory_order_relaxed);
}

void allocate(GLuint texture, QSize size, const float *data = nullptr)
{
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, size.width(), size.height(), 0, GL_RED, GL_FLOAT, data);
}

} // namespace

bool filterDiffuseHeightGl(QSize size, float extraSpread, DiffuseHeightLayers &layers, const std::atomic_bool *cancel)
try {
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    if (renderer == "software" || canceled(cancel))
        return false;
    EglContext context;
    if (!context.open(renderer == "opengl"))
        return false;

    GLint maximumSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximumSize);
    if (size.width() > maximumSize || size.height() > maximumSize)
        return false;

    struct Resources {
        std::array<GLuint, 4> textures{};
        GLuint program = 0;
        ~Resources()
        {
            glDeleteTextures(textures.size(), textures.data());
            if (program)
                glDeleteProgram(program);
        }
    } resources;
    resources.program = compileProgram({{GL_COMPUTE_SHADER, "height_blur.comp", true}});
    glGenTextures(resources.textures.size(), resources.textures.data());

    const auto [current, intermediate, temporaryAverage, averageTexture] = resources.textures;
    const QSize averageSize(averageSide, averageSide);
    glActiveTexture(GL_TEXTURE0);
    allocate(current, size, layers.bands.front().data());
    allocate(intermediate, size);
    allocate(temporaryAverage, averageSize);
    allocate(averageTexture, averageSize);
    if (glGetError() != GL_NO_ERROR)
        return false;

    const GLuint program = resources.program;
    glUseProgram(program);
    const GLint firstRow = glGetUniformLocation(program, "firstRow");
    const GLint lastRow = glGetUniformLocation(program, "lastRow");
    const GLint texelDirection = glGetUniformLocation(program, "texelDirection");
    const GLint blurSpread = glGetUniformLocation(program, "blurSpread");
    const auto setKernel = [&](int radius) {
        std::array<float, 63> weights;
        float total = 0;
        for (int i = 1 - radius; i < radius; ++i) {
            const float weight = 0.5f + 0.5f * std::cos(std::numbers::pi_v<float> * i / radius);
            weights[i + radius - 1] = weight;
            total += weight;
        }
        glUniform1i(glGetUniformLocation(program, "radius"), radius);
        glUniform1fv(glGetUniformLocation(program, "weights"), 2 * radius - 1, weights.data());
        glUniform1f(glGetUniformLocation(program, "inverseWeightSum"), 1 / total);
    };
    const auto pass = [&](GLuint source, GLuint destination, QSize output, float dx, float dy) {
        glBindTexture(GL_TEXTURE_2D, source);
        glBindImageTexture(0, destination, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glUniform2f(texelDirection, dx, dy);
        const int block = cancel ? 256 : output.height();
        for (int y = 0; y < output.height(); y += block) {
            if (canceled(cancel))
                return false;
            const int count = std::min(block, output.height() - y);
            glUniform1i(firstRow, y);
            glUniform1i(lastRow, y + count);
            glDispatchCompute((output.width() + groupSize - 1) / groupSize, (count + groupSize - 1) / groupSize, 1);
            if (cancel)
                glFinish();
        }
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
        return !canceled(cancel);
    };
    const auto read = [](GLuint texture, QSize size, std::vector<float> &output) {
        output.resize(std::size_t(size.width()) * size.height());
        glBindTexture(GL_TEXTURE_2D, texture);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, output.data());
        return glGetError() == GL_NO_ERROR;
    };

    std::array<std::vector<float>, 6> bands;
    const float dx = 1.0f / size.width();
    const float dy = -1.0f / size.height();
    setKernel(4);
    for (std::size_t i = 0; i < bands.size(); ++i) {
        const float spread = 1 + ((1 << i) - 1) * extraSpread;
        glUniform1f(blurSpread, spread);
        // The horizontal pass is the last reader of the old band in current.
        if (!pass(current, intermediate, size, dx, 0) ||
            !pass(intermediate, current, size, 0, dy) ||
            !read(current, size, bands[i]))
            return false;
    }
    std::vector<float> average;
    setKernel(32);
    glUniform1f(blurSpread, 64 * extraSpread);
    if (!pass(current, temporaryAverage, averageSize, dx, 0) ||
        !pass(temporaryAverage, averageTexture, averageSize, 0, dy) ||
        !read(averageTexture, averageSize, average) || canceled(cancel))
        return false;

    std::move(bands.begin(), bands.end(), layers.bands.begin() + 1);
    layers.average = std::move(average);
    layers.averageSize = averageSize;
    if (renderer == "opengl")
        qCInfo(heightLog).noquote() << "Diffuse-to-height blur bands using" << context.renderer();
    return true;
} catch (const Error &error) {
    qCWarning(heightLog).noquote() << error.what();
    return false;
}

} // namespace materialize
