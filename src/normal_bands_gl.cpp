// SPDX-License-Identifier: GPL-3.0-only
#include "normal_bands_gl.h"
#include "gl_runtime.h"
#include "preview_texture.h"

#include <QLoggingCategory>

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <type_traits>

namespace materialize {
namespace {

Q_LOGGING_CATEGORY(normalBandsLog, "materialize.normalbands")
Q_LOGGING_CATEGORY(edgeBandsLog, "materialize.edgebands")
constexpr int groupWidth = 16;
constexpr int groupHeight = 8;
constexpr int radius = 4;
constexpr int tapCount = radius * 2 - 1;

bool canceled(const std::atomic_bool *cancel)
{
    return cancel && cancel->load(std::memory_order_relaxed);
}

class BandBlur {
public:
    BandBlur()
        : program_(compileProgram({{GL_COMPUTE_SHADER, "normal_bands.comp"}}))
    {
        glUseProgram(program_);
        std::array<float, tapCount> weights;
        float total = 0;
        for (int i = 0; i < tapCount; ++i) {
            weights[i] = 0.5f + 0.5f * std::cos(std::numbers::pi_v<float> * (i + 1 - radius) / radius);
            total += weights[i];
        }
        glUniform1fv(glGetUniformLocation(program_, "weights"), weights.size(), weights.data());
        glUniform1f(glGetUniformLocation(program_, "normalization"), 1 / total);
        offsets_ = glGetUniformLocation(program_, "offsets");
        fractions_ = glGetUniformLocation(program_, "fractions");
        horizontal_ = glGetUniformLocation(program_, "horizontal");
        firstRow_ = glGetUniformLocation(program_, "firstRow");
        lastRow_ = glGetUniformLocation(program_, "lastRow");
    }

    ~BandBlur()
    {
        glDeleteProgram(program_);
    }

    void bind() const
    {
        glUseProgram(program_);
        glActiveTexture(GL_TEXTURE0);
    }

    bool pass(QSize size, GLuint source, GLuint destination, GLenum storage, float spread,
        bool horizontal, const std::atomic_bool *cancel, bool syncStrips) const
    {
        const int dimension = horizontal ? size.width() : size.height();
        std::array<GLint, tapCount> offsets;
        std::array<float, tapCount> fractions;
        for (int i = 0; i < tapCount; ++i) {
            const float texel = snapLinearTexel((i + 1 - radius) * spread);
            const float lower = std::floor(texel);
            offsets[i] = (int(lower) % dimension + dimension) % dimension;
            fractions[i] = texel - lower;
        }
        glUniform1iv(offsets_, offsets.size(), offsets.data());
        glUniform1fv(fractions_, fractions.size(), fractions.data());
        glUniform1i(horizontal_, horizontal);
        glBindTexture(GL_TEXTURE_2D, source);
        glBindImageTexture(0, destination, 0, GL_FALSE, 0, GL_WRITE_ONLY, storage);
        const int block = syncStrips ? 256 : size.height();
        for (int y = 0; y < size.height(); y += block) {
            if (canceled(cancel))
                return false;
            const int rows = std::min(block, size.height() - y);
            glUniform1i(firstRow_, y);
            glUniform1i(lastRow_, y + rows);
            glDispatchCompute((size.width() + groupWidth - 1) / groupWidth,
                (rows + groupHeight - 1) / groupHeight, 1);
            if (syncStrips)
                glFinish();
        }
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
        return !canceled(cancel);
    }

private:
    GLuint program_;
    GLint offsets_, fractions_, horizontal_, firstRow_, lastRow_;
};

void setNormalApplyLevels(GLuint program, const NormalLevels &levels, bool directX)
{
    glUniform1fv(glGetUniformLocation(program, "bandWeights"), levels.weights.size(), levels.weights.data());
    glUniform1i(glGetUniformLocation(program, "normalMap"), true);
    glUniform1i(glGetUniformLocation(program, "directX"), directX);
    glUniform1i(glGetUniformLocation(program, "hasWeights"), levels.hasFrequencyWeights);
    glUniform1f(glGetUniformLocation(program, "inverseNormalWeightSum"), levels.inverseWeightSum);
    glUniform3f(glGetUniformLocation(program, "normalLevels"), levels.angularity, levels.angularIntensity, levels.contrast);
}

void nearestTexture(GLenum target)
{
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
}

QImage readNormalMap(QSize size)
{
    constexpr bool littleEndian = std::endian::native == std::endian::little;
    QImage result(size, littleEndian ? QImage::Format_RGB32 : QImage::Format_RGBX8888);
    if (result.isNull())
        return {};
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ROW_LENGTH, result.bytesPerLine() / 4);
    glGetTexImage(GL_TEXTURE_2D, 0, littleEndian ? GL_BGRA_INTEGER : GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, result.bits());
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    return littleEndian ? result : result.convertToFormat(QImage::Format_RGB32);
}

template<typename Pixel>
bool filterBandsGl(QSize size, std::array<std::vector<Pixel>, 7> &bands, const QLoggingCategory &log,
    const std::atomic_bool *cancel)
try {
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    if (renderer == "software" || canceled(cancel))
        return false;
    constexpr bool edge = std::is_same_v<Pixel, qfloat16>;
    const int width = size.width(), height = size.height();
    const auto texels = std::size_t(width) * height;
    // Context creation and readback cost more than filtering small Edge maps on the CPU.
    if (edge && renderer != "opengl" && texels < 1024 * 1024)
        return false;
    EglContext context;
    if (!context.open(renderer == "opengl"))
        return false;

    constexpr GLenum storage = edge ? GL_R16F : GL_RGBA16F;
    constexpr GLenum channels = edge ? GL_RED : GL_RGB;
    static_assert(sizeof(Pixel) == (edge ? 2 : 6));
    GLint maximumSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximumSize);
    if (width > maximumSize || height > maximumSize)
        return false;

    struct Resources {
        std::array<GLuint, 2> textures{};
        ~Resources() { glDeleteTextures(textures.size(), textures.data()); }
    } resources;
    const BandBlur blur;
    glGenTextures(resources.textures.size(), resources.textures.data());
    const auto [current, temporary] = resources.textures;
    glActiveTexture(GL_TEXTURE0);
    for (const auto texture : resources.textures) {
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexStorage2D(GL_TEXTURE_2D, 1, storage, width, height);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    glPixelStorei(GL_UNPACK_ALIGNMENT, 2);
    glPixelStorei(GL_PACK_ALIGNMENT, 2);
    glBindTexture(GL_TEXTURE_2D, current);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, channels, GL_HALF_FLOAT, bands.front().data());
    if (glGetError() != GL_NO_ERROR)
        return false;

    blur.bind();
    const float extraSpread = (width + height) / 2048.0f;
    for (std::size_t i = 1; i < bands.size(); ++i) {
        const int scale = 1 << (i - 1);
        const float spread = edge ? float(scale) : 1 + (scale - 1) * extraSpread;
        if (!blur.pass(size, current, temporary, storage, spread, true, cancel, cancel) ||
            !blur.pass(size, temporary, current, storage, -spread, false, cancel, cancel))
            return false;
        bands[i].resize(texels);
        glBindTexture(GL_TEXTURE_2D, current);
        glGetTexImage(GL_TEXTURE_2D, 0, channels, GL_HALF_FLOAT, bands[i].data());
        if (glGetError() != GL_NO_ERROR || canceled(cancel))
            return false;
    }
    if (renderer == "opengl")
        qCInfo(log).noquote() << (edge ? "Edge blur bands using" : "Normal blur bands using") << context.renderer();
    return true;
} catch (const Error &error) {
    qCWarning(log).noquote() << error.what();
    return false;
}

template<typename Pixel, typename Levels>
QImage applyBandsGl(QSize size, const std::array<std::vector<Pixel>, 7> &bands, const Levels &levels,
    bool directX, const std::atomic_bool *cancel)
try {
    const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
    constexpr bool normal = std::is_same_v<Pixel, NormalBandPixel>;
    const int width = size.width(), height = size.height();
    if (size.isEmpty() || renderer == "software" || canceled(cancel) ||
        (renderer != "opengl" && std::size_t(width) * height < 1024 * 1024))
        return {};
    const std::size_t pixels = std::size_t(width) * height;
    if (std::ranges::any_of(bands, [&](const auto &band) { return band.size() != pixels; }))
        return {};

    EglContext context;
    if (!context.open(renderer == "opengl"))
        return {};
    GLint maximumSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maximumSize);
    if (width > maximumSize || height > maximumSize)
        return {};

    struct Resources {
        std::array<GLuint, 2> textures{};
        GLuint program = 0;
        ~Resources()
        {
            glDeleteTextures(textures.size(), textures.data());
            if (program)
                glDeleteProgram(program);
        }
    } resources;
    resources.program = compileProgram({{GL_COMPUTE_SHADER, "band_apply.comp", true, "map_tools.glsl"}});
    glGenTextures(resources.textures.size(), resources.textures.data());
    const auto [bandArray, output] = resources.textures;
    // Upload a strip from each band while retaining the full output on the GPU.
    const int rowsPerDispatch = std::min(height, 256);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_ARRAY, bandArray);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, normal ? GL_RGBA16F : GL_R16F, width, rowsPerDispatch, bands.size());
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, output);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8UI, width, height);
    glBindImageTexture(0, output, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8UI);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 2);
    if (glGetError() != GL_NO_ERROR)
        return {};

    const auto program = resources.program;
    glUseProgram(program);
    if constexpr (normal) {
        setNormalApplyLevels(program, levels, directX);
    } else {
        glUniform1fv(glGetUniformLocation(program, "bandWeights"), levels.weights.size(), levels.weights.data());
        glUniform1i(glGetUniformLocation(program, "normalMap"), false);
        glUniform1i(glGetUniformLocation(program, "hasWeights"), levels.inverseWeightSum > 0);
        glUniform1f(glGetUniformLocation(program, "inverseEdgeWeightSum"), levels.inverseWeightSum);
        glUniform4f(glGetUniformLocation(program, "edgeShape"), levels.edge, levels.crevice, levels.pinch, levels.pillow);
        glUniform2f(glGetUniformLocation(program, "edgeLevels"), levels.contrast, levels.bias);
    }
    const auto firstRow = glGetUniformLocation(program, "firstRow");
    const auto lastRow = glGetUniformLocation(program, "lastRow");
    for (int y = 0; y < height; y += rowsPerDispatch) {
        if (canceled(cancel))
            return {};
        const int rows = std::min(rowsPerDispatch, height - y);
        for (std::size_t i = 0; i < bands.size(); ++i) {
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, i, width, rows, 1, normal ? GL_RGB : GL_RED,
                GL_HALF_FLOAT, bands[i].data() + std::size_t(y) * width);
        }
        glUniform1i(firstRow, y);
        glUniform1i(lastRow, y + rows);
        glDispatchCompute((width + groupWidth - 1) / groupWidth, (rows + groupHeight - 1) / groupHeight, 1);
        if (cancel)
            glFinish();
    }
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    constexpr bool littleEndian = std::endian::native == std::endian::little;
    constexpr auto rgbFormat = littleEndian ? QImage::Format_RGB32 : QImage::Format_RGBX8888;
    QImage result(size, normal ? rgbFormat : QImage::Format_Grayscale8);
    if (result.isNull() || canceled(cancel))
        return {};
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ROW_LENGTH, result.bytesPerLine() / (normal ? 4 : 1));
    glGetTexImage(GL_TEXTURE_2D, 0, normal ? (littleEndian ? GL_BGRA_INTEGER : GL_RGBA_INTEGER) : GL_RED_INTEGER,
        GL_UNSIGNED_BYTE, result.bits());
    if (glGetError() != GL_NO_ERROR || canceled(cancel))
        return {};
    if (renderer == "opengl")
        qCInfo(normal ? normalBandsLog() : edgeBandsLog()).noquote() << "Band output using" << context.renderer();
    return !normal || littleEndian ? result : result.convertToFormat(QImage::Format_RGB32);
} catch (const Error &error) {
    qCWarning(normalBandsLog).noquote() << error.what();
    return {};
}

} // namespace

struct NormalPreviewGl::State {
    EglContext context;
    std::unique_ptr<BandBlur> blur;
    GLuint apply = 0;
    GLuint array = 0, scratch = 0, output = 0;
    std::array<GLuint, 7> bands{};
    QSize size;
    GLint textureLimit = 0;
    bool attempted = false, ready = false;

    ~State()
    {
        if (context.activate()) {
            clearTextures();
            if (apply)
                glDeleteProgram(apply);
            blur.reset();
        }
    }

    void clearTextures()
    {
        glDeleteTextures(bands.size(), bands.data());
        const GLuint targets[] = {array, scratch, output};
        glDeleteTextures(3, targets);
        array = scratch = output = 0;
        bands.fill(0);
        ready = false;
        size = {};
    }

    bool allocate(QSize dimensions)
    {
        if (dimensions == size)
            return true;
        clearTextures();
        const int width = dimensions.width(), height = dimensions.height();
        glGenTextures(1, &array);
        glGenTextures(1, &scratch);
        glGenTextures(1, &output);
        glGenTextures(bands.size(), bands.data());
        glBindTexture(GL_TEXTURE_2D_ARRAY, array);
        glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA16F, width, height, bands.size());
        nearestTexture(GL_TEXTURE_2D_ARRAY);
        // The blur shader views one layer at a time. The apply shader reads the same storage as an array.
        for (std::size_t i = 0; i < bands.size(); ++i) {
            glTextureView(bands[i], GL_TEXTURE_2D, array, GL_RGBA16F, 0, 1, i, 1);
            glBindTexture(GL_TEXTURE_2D, bands[i]);
            nearestTexture(GL_TEXTURE_2D);
        }
        glBindTexture(GL_TEXTURE_2D, scratch);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F, width, height);
        nearestTexture(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, output);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8UI, width, height);
        nearestTexture(GL_TEXTURE_2D);
        if (glGetError() != GL_NO_ERROR) {
            clearTextures();
            return false;
        }
        size = dimensions;
        return true;
    }
};

NormalPreviewGl::NormalPreviewGl() : state_(std::make_unique<State>()) {}
NormalPreviewGl::~NormalPreviewGl() = default;

bool NormalPreviewGl::available(QSize size)
{
    constexpr std::size_t bytesPerTexel = (7 + 1) * 8 + 4;
    constexpr std::size_t budget = 128 * 1024 * 1024;
    if (size.isEmpty() || std::size_t(size.width()) * size.height() > budget / bytesPerTexel)
        return false;
    if (!state_->attempted) {
        state_->attempted = true;
        const auto renderer = qgetenv("MATERIALIZE_RENDERER").toLower();
        if (renderer != "software" && state_->context.open(renderer == "opengl")) {
            glGetIntegerv(GL_MAX_TEXTURE_SIZE, &state_->textureLimit);
            state_->context.release();
        }
    }
    return std::max(size.width(), size.height()) <= state_->textureLimit;
}

QImage NormalPreviewGl::render(QSize size, const std::vector<NormalBandPixel> *base, const NormalLevels &levels,
    bool directX, const std::atomic_bool *cancel)
try {
    auto &state = *state_;
    if (canceled(cancel) || !state.context.activate())
        return {};
    struct Release {
        const EglContext &context;
        ~Release() { context.release(); }
    } release{state.context};
    glActiveTexture(GL_TEXTURE0);
    if (!state.allocate(size))
        return {};
    if (base) {
        state.ready = false;
        if (!state.blur)
            state.blur = std::make_unique<BandBlur>();
        state.blur->bind();
        glPixelStorei(GL_UNPACK_ALIGNMENT, 2);
        glBindTexture(GL_TEXTURE_2D, state.bands[0]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, size.width(), size.height(), GL_RGB, GL_HALF_FLOAT, base->data());
        const float extraSpread = (size.width() + size.height()) / 2048.0f;
        for (std::size_t i = 1; i < state.bands.size(); ++i) {
            const float spread = 1 + ((1 << (i - 1)) - 1) * extraSpread;
            if (!state.blur->pass(size, state.bands[i - 1], state.scratch, GL_RGBA16F, spread, true, cancel, false) ||
                !state.blur->pass(size, state.scratch, state.bands[i], GL_RGBA16F, -spread, false, cancel, false))
                return {};
        }
        state.ready = glGetError() == GL_NO_ERROR;
    }
    if (!state.ready || canceled(cancel))
        return {};
    if (!state.apply)
        state.apply = compileProgram({{GL_COMPUTE_SHADER, "band_apply.comp", true, "map_tools.glsl"}});
    glUseProgram(state.apply);
    setNormalApplyLevels(state.apply, levels, directX);
    glUniform1i(glGetUniformLocation(state.apply, "firstRow"), 0);
    glUniform1i(glGetUniformLocation(state.apply, "lastRow"), size.height());
    glBindTexture(GL_TEXTURE_2D_ARRAY, state.array);
    glBindImageTexture(0, state.output, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8UI);
    glDispatchCompute((size.width() + groupWidth - 1) / groupWidth, (size.height() + groupHeight - 1) / groupHeight, 1);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glBindTexture(GL_TEXTURE_2D, state.output);
    auto result = readNormalMap(size);
    return glGetError() == GL_NO_ERROR && !canceled(cancel) ? result : QImage{};
} catch (const Error &error) {
    qCWarning(normalBandsLog).noquote() << error.what();
    state_->textureLimit = 0;
    return {};
}

bool filterNormalBandsGl(QSize size, NormalBands &bands, const std::atomic_bool *cancel)
{
    return filterBandsGl(size, bands, normalBandsLog(), cancel);
}

bool filterEdgeBandsGl(QSize size, EdgeBands &bands, const std::atomic_bool *cancel)
{
    return filterBandsGl(size, bands, edgeBandsLog(), cancel);
}

QImage applyNormalBandsGl(QSize size, const NormalBands &bands, const NormalLevels &levels, bool directX,
    const std::atomic_bool *cancel)
{
    return applyBandsGl(size, bands, levels, directX, cancel);
}

QImage applyEdgeBandsGl(QSize size, const EdgeBands &bands, const EdgeLevels &levels, const std::atomic_bool *cancel)
{
    return applyBandsGl(size, bands, levels, false, cancel);
}

} // namespace materialize
