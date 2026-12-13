// SPDX-License-Identifier: GPL-3.0-only
#include "preview_gl.h"
#include "color_apply_gl.h"
#include "alignment_gl.h"
#include "gl_runtime.h"
#include "parallel_rows.h"
#include "preview_light.h"
#include "preview_post_gl.h"
#include "preview_texture.h"
#include "tile_compute.h"

#include <QLoggingCategory>
#include <QTimer>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace materialize {
namespace {

using Vec = QVector3D;
using Matrix = std::array<float, 9>;
using namespace preview_geometry;
Q_LOGGING_CATEGORY(viewportLog, "materialize.viewport")

constexpr GLsizei softwareTessellationPatches = 16;

struct ReleaseContext {
    EglContext &context;
    bool owned = true;
    ~ReleaseContext()
    {
        if (owned)
            context.release();
    }
};

class Uniforms {
public:
    explicit Uniforms(GLuint program) : program_(program) { glUseProgram(program_); }

    void set(const char *name, int v) const { glUniform1i(location(name), v); }
    void set(const char *name, float v) const { glUniform1f(location(name), v); }
    void set(const char *name, QVector2D v) const { glUniform2f(location(name), v.x(), v.y()); }
    void set(const char *name, Vec v) const { glUniform3f(location(name), v.x(), v.y(), v.z()); }
    void set(const char *name, float x, float y, float z, float w) const { glUniform4f(location(name), x, y, z, w); }
    void set(const char *name, const std::array<float, 7> &v) const { glUniform1fv(location(name), v.size(), v.data()); }
    void set(const char *name, const Matrix &v) const { glUniformMatrix3fv(location(name), 1, GL_FALSE, v.data()); }

private:
    GLint location(const char *name) const { return glGetUniformLocation(program_, name); }
    GLuint program_;
};

Matrix columns(Vec x, Vec y, Vec z)
{
    return {x.x(), x.y(), x.z(), y.x(), y.y(), y.z(), z.x(), z.y(), z.z()};
}

constexpr Vec axisX{1,0,0}, axisY{0,1,0}, axisZ{0,0,1};

Matrix modelMatrix(const Pose &pose)
{
    return columns(pose.position(axisX), pose.position(axisY), pose.position(axisZ));
}

Matrix normalMatrix(const Pose &pose)
{
    return columns(pose.direction(axisX) / pose.scale.x(), pose.direction(axisY) / pose.scale.y(),
                   pose.direction(axisZ) / pose.scale.z());
}

Matrix inverseRotation(const Rotation &rotation)
{
    return columns(rotation.inverse(axisX), rotation.inverse(axisY), rotation.inverse(axisZ));
}

struct UploadedMesh {
    GLuint array = 0;
    GLsizei indices = 0;
    std::array<GLuint, 2> buffers{};
    Vec boundsCenter, boundsHalfSize, edgeBounds;

    void load(const Mesh &mesh)
    {
        static_assert(sizeof(MeshVertex) == sizeof(float) * 12);
        static_assert(offsetof(MeshVertex, handedness) == offsetof(MeshVertex, tangent) + sizeof(float) * 3);
        Vec low = mesh.vertices.front().position, high = low;
        for (const auto &vertex : mesh.vertices) {
            for (int axis = 0; axis < 3; ++axis) {
                low[axis] = std::min(low[axis], vertex.position[axis]);
                high[axis] = std::max(high[axis], vertex.position[axis]);
            }
        }
        boundsCenter = (low + high) * 0.5f;
        boundsHalfSize = (high - low) * 0.5f;
        for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            const auto a = mesh.vertices[mesh.indices[i]].position;
            const auto b = mesh.vertices[mesh.indices[i + 1]].position;
            const auto c = mesh.vertices[mesh.indices[i + 2]].position;
            for (int axis = 0; axis < 3; ++axis)
                edgeBounds[axis] = std::max({edgeBounds[axis], std::abs(a[axis] - b[axis]),
                    std::abs(a[axis] - c[axis]), std::abs(b[axis] - c[axis])});
        }

        glGenVertexArrays(1, &array);
        glBindVertexArray(array);
        glGenBuffers(buffers.size(), buffers.data());
        glBindBuffer(GL_ARRAY_BUFFER, buffers[0]);
        glBufferData(GL_ARRAY_BUFFER, mesh.vertices.size() * sizeof(MeshVertex), mesh.vertices.data(), GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffers[1]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, mesh.indices.size() * sizeof(quint16), mesh.indices.data(), GL_STATIC_DRAW);
        indices = GLsizei(mesh.indices.size());
        const auto attr = [](GLuint slot, int count, std::size_t offset) {
            glEnableVertexAttribArray(slot);
            glVertexAttribPointer(slot, count, GL_FLOAT, GL_FALSE, sizeof(MeshVertex), reinterpret_cast<const void *>(offset));
        };
        attr(0, 3, offsetof(MeshVertex, position));
        attr(1, 3, offsetof(MeshVertex, normal));
        attr(2, 4, offsetof(MeshVertex, tangent));
        attr(3, 2, offsetof(MeshVertex, uv));
    }

    GLsizei softwareBatchIndices(const Matrix &model, Vec camera, float tessellationScale) const
    {
        Vec center, halfSize, longestEdge;
        for (int axis = 0; axis < 3; ++axis) {
            const auto i = axis * 3;
            const Vec column(model[i], model[i + 1], model[i + 2]);
            const Vec absolute(std::abs(column.x()), std::abs(column.y()), std::abs(column.z()));
            center += column * boundsCenter[axis];
            halfSize += absolute * boundsHalfSize[axis];
            longestEdge += absolute * edgeBounds[axis];
        }

        // The distance to the world-space bounds is no greater than the distance to any edge midpoint.
        Vec outside;
        for (int axis = 0; axis < 3; ++axis)
            outside[axis] = std::max(0.0f, std::abs(camera[axis] - center[axis]) - halfSize[axis]);
        const float padding = 0.0001f * (1 + camera.length() + center.length() + halfSize.length());
        const float distance = outside.length() - padding;
        if (distance <= 0)
            return 3 * softwareTessellationPatches;

        const float factor = (longestEdge.length() + padding) * tessellationScale / distance;
        constexpr int maxSegments = 63;
        if (!std::isfinite(factor) || factor >= maxSegments)
            return 3 * softwareTessellationPatches;

        // Fractional odd triangles have up to 3n outer vertices, then rings with n-2, n-4, ... segments.
        const int rings = std::max(1, int(std::ceil((factor + 1) * 0.5f)));
        constexpr int maxRings = (maxSegments + 1) / 2;
        constexpr int vertexBudget = softwareTessellationPatches * 3 * maxRings * maxRings;
        // Keep checking for cancellation across large meshes even at low tessellation levels.
        return 3 * std::min(64, vertexBudget / (3 * rings * rings));
    }
};

enum TextureUnit { Albedo, Normal, Metal, Gloss, Occlusion, Edge, Height, PreviewMap, ComparisonMap,
                   DiffuseDetail, DiffuseAverage, Probe, NormalBandsXY, NormalBandsZ, FilteredBackground, AppliedNormal };
constexpr std::array previewBandUnits{Albedo, Normal, Metal, Gloss, Occlusion, Edge, Height};

float supportedAnisotropy()
{
    GLint major = 0, minor = 0, count = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    bool supported = major > 4 || (major == 4 && minor >= 6);
    for (GLint i = 0; i < count && !supported; ++i) {
        const std::string_view name(reinterpret_cast<const char *>(glGetStringi(GL_EXTENSIONS, i)));
        supported = name == "GL_EXT_texture_filter_anisotropic" || name == "GL_ARB_texture_filter_anisotropic";
    }
    GLfloat limit = 1;
    if (supported)
        glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY, &limit);
    return std::clamp(limit, 1.0f, float(textureAnisotropy));
}

struct UploadedMap {
    GLuint id = 0;
    qint64 key = -1;
    std::weak_ptr<const PreviewField> previewField;
    float anisotropy = 1;
    bool mipmapped = false;
    int allocatedLevels = 0;
    QSize singleLevelSize;
    GLint singleLevelStorage = 0;
    Vec defaultColor;

    void activate(int unit)
    {
        glActiveTexture(GL_TEXTURE0 + unit);
        if (id == 0)
            glGenTextures(1, &id);
        glBindTexture(GL_TEXTURE_2D, id);
    }

    void discardStaleImage(qint64 currentKey)
    {
        if (key == -1 || key == 0 || key == currentKey)
            return;
        release();
    }

    void release()
    {
        if (!id)
            return;
        glDeleteTextures(1, &id);
        id = 0;
        key = -1;
        previewField.reset();
        mipmapped = false;
        allocatedLevels = 0;
        singleLevelStorage = 0;
    }

    void setSampling(int levels, bool grayscale)
    {
        // Changing GL_TEXTURE_MAX_LEVEL alone leaves the old mip images allocated.
        if (levels < allocatedLevels) {
            glDeleteTextures(1, &id);
            glGenTextures(1, &id);
            glBindTexture(GL_TEXTURE_2D, id);
        }
        allocatedLevels = levels;
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, levels - 1);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        if (anisotropy > 1)
            glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY, levels > 1 ? anisotropy : 1.0f);
        const std::array<GLint, 4> channels{GL_RED, grayscale ? GL_RED : GL_GREEN,
            grayscale ? GL_RED : GL_BLUE, GL_ONE};
        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, channels.data());
    }

    void bindField(TextureUnit unit, const std::shared_ptr<const PreviewField> &field, QSize size,
                   const void *pixels, GLenum storage = GL_R32F, GLenum channels = GL_RED, GLenum type = GL_FLOAT)
    {
        activate(unit);
        if (previewField.lock() == field)
            return;
        key = -1;
        mipmapped = false;
        singleLevelStorage = 0;
        previewField = field;
        setSampling(1, false);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 2);
        glTexImage2D(GL_TEXTURE_2D, 0, storage, size.width(), size.height(), 0, channels, type, pixels);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    }

    void bind(TextureUnit unit, const QImage &source, Vec fallback, bool useMipmaps = false)
    {
        activate(unit);
        useMipmaps = useMipmaps && !source.isNull();
        const auto revision = source.isNull() ? 0 : source.cacheKey();
        if (revision == key && useMipmaps == mipmapped && (!source.isNull() || defaultColor == fallback))
            return;
        previewField.reset();
        key = revision;
        mipmapped = useMipmaps;
        const int levels = mipmapped ? std::bit_width(unsigned(std::max(source.width(), source.height()))) : 1;
        if (source.isNull()) {
            singleLevelStorage = 0;
            setSampling(1, false);
            defaultColor = fallback;
            const auto byte = [](float value) { return uchar(std::lround(std::clamp(value, 0.0f, 1.0f) * 255)); };
            const std::array<uchar, 4> texel{byte(fallback.x()), byte(fallback.y()), byte(fallback.z()), 255};
            const Vec normalized(texel[0] / 255.0f, texel[1] / 255.0f, texel[2] / 255.0f);
            // Sample the original neutral textures in the same format as an imported map.
            if (normalized == fallback) {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel.data());
            } else {
                const std::array<float, 4> floatTexel{fallback.x(), fallback.y(), fallback.z(), 1};
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 1, 1, 0, GL_RGBA, GL_FLOAT, floatTexel.data());
            }
            return;
        }
        // Editor blur layers use float storage. Individual map views use the usual image conversion.
        const bool half = source.format() == QImage::Format_RGBX16FPx4 && unit != PreviewMap && unit != ComparisonMap;
        const auto image = half ? source : previewSurfacePixels(source, true);
        if (image.isNull())
            throw Error("Could not prepare a texture for the OpenGL preview.");

        const auto format = image.format();
        const bool grayscale = format == QImage::Format_Grayscale16 || format == QImage::Format_Grayscale8;
        GLint storage = GL_RGBA8;
        GLenum channels = GL_BGRA;
        GLenum type = GL_UNSIGNED_INT_8_8_8_8_REV;
        if (grayscale) {
            const bool sixteen = format == QImage::Format_Grayscale16;
            storage = sixteen ? GL_R16 : GL_R8;
            channels = GL_RED;
            type = sixteen ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE;
        } else if (half) {
            storage = GL_RGBA16F;
            channels = GL_RGBA;
            type = GL_HALF_FLOAT;
        } else if (format == QImage::Format_RGBX64 || format == QImage::Format_RGBA64) {
            storage = GL_RGBA16;
            channels = GL_RGBA;
            type = GL_UNSIGNED_SHORT;
        }

        const bool updateLevel = levels == 1 && singleLevelStorage == storage && singleLevelSize == image.size();
        if (!updateLevel)
            setSampling(levels, grayscale);
        const int bytesPerPixel = image.depth() / 8;
        const auto upload = [&](const QImage &image, int level) {
            glPixelStorei(GL_UNPACK_ROW_LENGTH, image.bytesPerLine() / bytesPerPixel);
            if (updateLevel)
                glTexSubImage2D(GL_TEXTURE_2D, level, 0, 0, image.width(), image.height(), channels, type, image.constBits());
            else
                glTexImage2D(GL_TEXTURE_2D, level, storage, image.width(), image.height(), 0,
                    channels, type, image.constBits());
        };
        upload(image, 0);
        if (levels > 1) {
            const auto mips = half ? std::vector<QImage>{} : previewMips(image);
            if (int(mips.size()) != levels - 1) {
                glGenerateMipmap(GL_TEXTURE_2D);
            } else {
                for (int level = 1; level < levels; ++level)
                    upload(mips[level - 1], level);
            }
        }
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        singleLevelSize = image.size();
        singleLevelStorage = levels == 1 ? storage : 0;
    }
};

struct UploadedNormalBands {
    std::array<GLuint, 2> planes{};
    QSize size;
    std::weak_ptr<const PreviewField> uploadedField;

    void release()
    {
        if (planes.front())
            glDeleteTextures(planes.size(), planes.data());
        *this = {};
    }

    void bind(const std::shared_ptr<const PreviewField> &field, const std::atomic_bool *cancel)
    {
        const auto &bands = *field->normal;
        const bool resize = size != field->size;
        if (resize) {
            release();
            size = field->size;
            glGenTextures(planes.size(), planes.data());
        }
        constexpr std::array units{NormalBandsXY, NormalBandsZ};
        constexpr std::array<GLenum, 2> formats{GL_RG16F, GL_R16F};
        for (std::size_t plane = 0; plane < planes.size(); ++plane) {
            glActiveTexture(GL_TEXTURE0 + units[plane]);
            glBindTexture(GL_TEXTURE_2D_ARRAY, planes[plane]);
            if (resize) {
                glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, formats[plane], size.width(), size.height(), bands.size());
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            }
        }
        if (uploadedField.lock() == field)
            return;

        uploadedField.reset();
        // Split the three half-float channels in strips to avoid padding RGB to RGBA on the GPU.
        const int width = size.width();
        const int rowsPerUpload = std::min(size.height(), 128);
        const auto stripPixels = std::size_t(width) * rowsPerUpload;
        std::vector<qfloat16> strip(3 * stripPixels);
        auto *xy = strip.data();
        auto *z = xy + 2 * stripPixels;
        glPixelStorei(GL_UNPACK_ALIGNMENT, 2);
        for (std::size_t i = 0; i < bands.size() && !previewCancelled(cancel); ++i) {
            for (int y = 0; y < size.height() && !previewCancelled(cancel); y += rowsPerUpload) {
                const int count = std::min(rowsPerUpload, size.height() - y);
                const auto *source = bands[i].data() + std::size_t(y) * width;
                for (int pixel = 0; pixel < width * count; ++pixel) {
                    xy[2 * pixel] = source[pixel][0];
                    xy[2 * pixel + 1] = source[pixel][1];
                    z[pixel] = source[pixel][2];
                }
                glActiveTexture(GL_TEXTURE0 + NormalBandsXY);
                glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, y, GLint(i), width, count, 1, GL_RG, GL_HALF_FLOAT, xy);
                glActiveTexture(GL_TEXTURE0 + NormalBandsZ);
                glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, y, GLint(i), width, count, 1, GL_RED, GL_HALF_FLOAT, z);
            }
        }
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        if (glGetError() != GL_NO_ERROR) {
            release();
            throw Error("Could not upload the OpenGL normal preview bands.");
        }
        if (!previewCancelled(cancel))
            uploadedField = field;
    }
};

void cubeParameters(GLenum filtering)
{
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, filtering);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, filtering == GL_NEAREST ? GL_NEAREST : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
}

void cubeLevel(int mip, PreviewCubePixels image)
{
    static_assert(sizeof(Vec) == 3 * sizeof(float));
    const auto faceSize = std::size_t(image.side) * image.side;
    for (int face = 0; face < 6; ++face) {
        glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, mip, GL_RGB16F, image.side, image.side, 0,
            GL_RGB, GL_FLOAT, image.texels.data() + face * faceSize);
    }
}

struct RenderedPixel {
    float red, green, blue, depth;
};

struct MultisampleTarget {
    QSize size;
    GLuint framebuffer = 0, resolved = 0;
    GLuint color = 0, depth = 0, output = 0;

    void release()
    {
        if (!framebuffer)
            return;
        const GLuint framebuffers[] = {framebuffer, resolved};
        const GLuint renderbuffers[] = {color, depth, output};
        glDeleteFramebuffers(2, framebuffers);
        glDeleteRenderbuffers(3, renderbuffers);
        *this = {};
    }

    void resize(QSize dimensions)
    {
        if (size == dimensions)
            return;
        if (framebuffer == 0) {
            glGenFramebuffers(1, &framebuffer);
            glGenFramebuffers(1, &resolved);
            glGenRenderbuffers(1, &color);
            glGenRenderbuffers(1, &depth);
            glGenRenderbuffers(1, &output);
        }

        size = dimensions;
        const int width = size.width(), height = size.height();
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
        glBindRenderbuffer(GL_RENDERBUFFER, color);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, previewSpatialSamples, GL_RGBA8, width, height);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color);
        glBindRenderbuffer(GL_RENDERBUFFER, depth);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, previewSpatialSamples, GL_DEPTH_COMPONENT24, width, height);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            throw Error("The OpenGL multisample framebuffer is incomplete.");

        glBindFramebuffer(GL_FRAMEBUFFER, resolved);
        glBindRenderbuffer(GL_RENDERBUFFER, output);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, width, height);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, output);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            throw Error("The OpenGL resolve framebuffer is incomplete.");
    }

    void resolve() const
    {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolved);
        glDrawBuffer(GL_COLOR_ATTACHMENT0);
        const int width = size.width(), height = size.height();
        glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, resolved);
    }
};

} // namespace

bool PreviewScene::hasLiveAlignment() const
{
    return view == View::Texture && alignment && comparison.isNull() && !texture.isNull();
}

struct PreviewGl::State {
    EglContext context;
    GLuint reliefProgram = 0, shellProgram = 0;
    UploadedMap cone;
    GLuint materialProgram = 0, plainMapProgram = 0, mapEditorProgram = 0;
    std::optional<GLuint> defaultPropertiesProgram;
    GLuint backgroundProgram = 0, lightMarkerProgram = 0, backgroundFilter = 0, backgroundFallback = 0;
    GLuint frameBuffer = 0, colorBuffer = 0, depthBuffer = 0;
    GLuint hdrFramebuffer = 0, hdrSamples = 0, hdrDepth = 0, hdrResolve = 0, resolveArray = 0;
    bool hdrSamplesFailed = false;
    GLuint probe = 0, filteredBackground = 0;
    bool backgroundFilterFailed = false;
    std::array<UploadedMap, DiffuseAverage + 1> maps;
    UploadedMap appliedNormal;
    UploadedNormalBands normalPreview;
    std::array<UploadedMesh, 4> meshes;
    UploadedMesh frame, sceneSphere;
    AlignmentGl alignment;
    TilePreviewTextures tilePreview;
    QTimer tileScratchRelease;
    std::optional<quint64> tilePreviewRevision;
    bool tilePreviewExact = false;
    bool tilePreviewAllocated = false;
    bool tilePreviewFailed = false;
    PreviewPostGl postGl;
    bool postReady = false;
    bool postFailed = false;
    bool directDisplayFailed = false;
    QSize size, hdrSize, maximumViewportSize;
    MultisampleTarget multisampleTarget;
    PreviewEnvironment uploadedEnvironment;
    bool previewBandsUploaded = false;
    std::vector<RenderedPixel> readback;

    State()
    {
        tileScratchRelease.setSingleShot(true);
        tileScratchRelease.setInterval(600);
        tileScratchRelease.setTimerType(Qt::PreciseTimer);
        QObject::connect(&tileScratchRelease, &QTimer::timeout, &tileScratchRelease, [this] {
            if (!tilePreview.hasScratchSource() || !context.activate())
                return;
            const ReleaseContext release{context};
            tilePreview.releaseScratchSource();
        });
    }

    GLuint createSurfaceProgram(const char *fragmentPreamble, const char *fragmentLibrary = nullptr)
    {
        const auto program = compileProgram({{GL_VERTEX_SHADER, "surface.vert"},
            {GL_TESS_CONTROL_SHADER, "surface.tesc"}, {GL_TESS_EVALUATION_SHADER, "surface.tese", true},
            {GL_FRAGMENT_SHADER, "material.frag", true, fragmentLibrary, fragmentPreamble}});
        const Uniforms surface(program);
        constexpr std::array<const char *, NormalBandsZ + 1> names = {
            "albedos", "normals", "metals", "gloss", "occlusion", "edges", "heights",
            "previewMap", "comparisonMap", "diffuseDetailMap", "diffuseAverageMap", "reflectionProbe",
            "normalBandsXY", "normalBandsZ"
        };
        for (int i = 0; i < int(names.size()); ++i)
            surface.set(names[i], i);
        surface.set("coneMap", PreviewMap);
        surface.set("appliedNormals", AppliedNormal);
        const bool nativeAnisotropy = maps[PreviewMap].anisotropy >= textureAnisotropy;
        surface.set("manualAnisotropy", nativeAnisotropy ? 0.0f : float(textureAnisotropy));
        surface.set("vertexLightAttenuation", vertexLightAttenuation);
        return program;
    }

    bool initialize(bool allowSoftware)
    {
        if (!context.open(allowSoftware))
            return false;
        const ReleaseContext release{context};
        std::array<GLint, 2> viewportLimits;
        GLint textureLimit, renderbufferLimit;
        glGetIntegerv(GL_MAX_VIEWPORT_DIMS, viewportLimits.data());
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &textureLimit);
        glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &renderbufferLimit);
        const int attachmentLimit = std::min(textureLimit, renderbufferLimit);
        maximumViewportSize = {std::min(viewportLimits[0], attachmentLimit),
                               std::min(viewportLimits[1], attachmentLimit)};
        const float anisotropy = supportedAnisotropy();
        const bool nativeAnisotropy = anisotropy >= textureAnisotropy;
        for (int unit = Albedo; unit <= PreviewMap; ++unit)
            maps[unit].anisotropy = nativeAnisotropy ? anisotropy : 1.0f;
        appliedNormal.anisotropy = maps[Normal].anisotropy;

        lightMarkerProgram = compileProgram({{GL_VERTEX_SHADER, "light_marker.vert", true},
            {GL_FRAGMENT_SHADER, "light_marker.frag", true}});

        const Uniforms marker(lightMarkerProgram);
        marker.set("reflectionProbe", Probe);
        marker.set("reflectionWeight", lightMarkerReflectionWeight);

        for (int i = 0; i < int(meshes.size()); ++i)
            meshes[i].load(previewMesh(static_cast<View>(i)));
        frame.load(previewMesh(View::Plane, true));
        sceneSphere.load(sceneSphereMesh());

        glGenTextures(1, &probe);
        glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
        glEnable(GL_DEPTH_TEST);
        glFrontFace(GL_CCW);
        glPatchParameteri(GL_PATCH_VERTICES, 3);
        return true;
    }

    void filterBackground()
    {
        if (backgroundFilterFailed)
            return;
        try {
            if (!backgroundFilter) {
                backgroundFilter = compileProgram({{GL_COMPUTE_SHADER, "background_filter.comp", true,
                    "background_blur.glsl"}});
                const Uniforms filter(backgroundFilter);
                filter.set("reflectionProbe", Probe);
                backgroundProgram = compileProgram({{GL_VERTEX_SHADER, "background.vert", true},
                    {GL_FRAGMENT_SHADER, "background.frag", true, nullptr, "#define FILTERED_BACKGROUND"}});
                const Uniforms background(backgroundProgram);
                background.set("filteredBackground", FilteredBackground);
            }

            // Sample the blurred 128-pixel probe mip on a denser grid.
            constexpr int side = 192;
            glActiveTexture(GL_TEXTURE0 + FilteredBackground);
            if (!filteredBackground) {
                glGenTextures(1, &filteredBackground);
                glBindTexture(GL_TEXTURE_CUBE_MAP, filteredBackground);
                cubeParameters(GL_LINEAR);
                glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_RGBA16F, side, side);
                if (glGetError() != GL_NO_ERROR)
                    throw Error("Could not allocate the filtered background.");
            } else {
                // Finish earlier samples of the old environment before overwriting the cube.
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            }
            glUseProgram(backgroundFilter);
            glBindImageTexture(0, filteredBackground, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
            glDispatchCompute(side / 8, side / 8, 6);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
            glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16F);
            if (glGetError() != GL_NO_ERROR)
                throw Error("Could not filter the preview background.");
            return;
        } catch (const Error &error) {
            qCDebug(viewportLog).noquote() << "Using direct background filtering." << error.what();
        }
        glDeleteTextures(1, &filteredBackground);
        filteredBackground = 0;
        backgroundFilterFailed = true;
    }

    void releaseHdrSamples()
    {
        glDeleteFramebuffers(1, &hdrFramebuffer);
        glDeleteTextures(1, &hdrSamples);
        glDeleteRenderbuffers(1, &hdrDepth);
        hdrFramebuffer = hdrSamples = hdrDepth = 0;
    }

    void prepareHdrSamples()
    {
        if (hdrSamplesFailed)
            return;
        try {
            static_assert(previewSpatialSamples == 4);
            if (!hdrResolve) {
                hdrResolve = compileProgram({{GL_VERTEX_SHADER, "fullscreen.vert"},
                    {GL_FRAGMENT_SHADER, "resolve_hdr.frag"}});
                glGenVertexArrays(1, &resolveArray);
            }
            if (!hdrFramebuffer) {
                glGenFramebuffers(1, &hdrFramebuffer);
                glGenTextures(1, &hdrSamples);
                glGenRenderbuffers(1, &hdrDepth);
            }
            glBindFramebuffer(GL_FRAMEBUFFER, hdrFramebuffer);
            glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, hdrSamples);
            glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, previewSpatialSamples,
                GL_RGBA32F, size.width(), size.height(), GL_TRUE);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, hdrSamples, 0);
            glBindRenderbuffer(GL_RENDERBUFFER, hdrDepth);
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, previewSpatialSamples,
                GL_DEPTH_COMPONENT24, size.width(), size.height());
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, hdrDepth);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE || glGetError() != GL_NO_ERROR)
                throw Error("Four-sample HDR framebuffer unavailable.");
        } catch (const Error &error) {
            qCWarning(viewportLog) << "Using single-sample HDR." << error.what();
            releaseHdrSamples();
            hdrSamplesFailed = true;
            // The failed attachments can leave more than one error flag.
            for (int i = 0; i < 8 && glGetError() != GL_NO_ERROR; ++i) {}
        }
    }

    void resolveHdr()
    {
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glUseProgram(hdrResolve);
        glBindVertexArray(resolveArray);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, hdrSamples);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    void resizeHdrTargets()
    {
        if (hdrSize == size)
            return;
        if (!frameBuffer) {
            glGenFramebuffers(1, &frameBuffer);
            glGenTextures(1, &colorBuffer);
        }
        hdrSize = size;
        prepareHdrSamples();
        glBindFramebuffer(GL_FRAMEBUFFER, frameBuffer);
        glBindTexture(GL_TEXTURE_2D, colorBuffer);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, size.width(), size.height(), 0, GL_RGBA, GL_FLOAT, nullptr);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorBuffer, 0);
        // Resolving only writes color. Depth storage is needed here solely
        // when this framebuffer is also the single-sample fallback target.
        if (!hdrFramebuffer) {
            if (!depthBuffer)
                glGenRenderbuffers(1, &depthBuffer);
            glBindRenderbuffer(GL_RENDERBUFFER, depthBuffer);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, size.width(), size.height());
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthBuffer);
        }
        glDrawBuffer(GL_COLOR_ATTACHMENT0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            throw Error("The OpenGL preview framebuffer is incomplete.");
    }

    void releaseHdrTargets()
    {
        if (!frameBuffer)
            return;
        releaseHdrSamples();
        postGl.releaseFrameTargets();
        glDeleteFramebuffers(1, &frameBuffer);
        glDeleteTextures(1, &colorBuffer);
        glDeleteRenderbuffers(1, &depthBuffer);
        frameBuffer = colorBuffer = depthBuffer = 0;
        hdrSize = {};
    }

    void uploadMaps(const PreviewScene &scene, const std::atomic_bool *cancel)
    {
        const bool liveAlignment = scene.hasLiveAlignment();
        if (!liveAlignment)
            alignment.clear();
        if (scene.normalComparison) {
            const auto &comparison = *scene.normalComparison;
            constexpr float gray = 127.0f / 255;
            appliedNormal.bind(AppliedNormal, comparison.applied, Vec(gray, gray, 1), comparison.mipmapped);
        } else {
            appliedNormal.release();
        }
        const auto &material = scene.material;
        const bool mapPreview = scene.view == View::Texture;
        const auto field = mapPreview ? scene.previewField : nullptr;
        const bool colorLayers = field && field->hasColorLayers();
        if (!colorLayers)
            maps[DiffuseDetail].release();
        const auto heightLayers = field ? field->height.get() : nullptr;
        const auto normalBands = field ? field->normal.get() : nullptr;
        const auto edgeBands = field ? field->edge.get() : nullptr;
        if (!normalBands)
            normalPreview.release();
        if (heightLayers || normalBands || edgeBands) {
            previewBandsUploaded = true;
        } else if (previewBandsUploaded) {
            if (mapPreview) {
                for (const auto unit : previewBandUnits)
                    maps[unit].bind(unit, QImage{}, {});
                maps[DiffuseAverage].bind(DiffuseAverage, QImage{}, {});
            }
            previewBandsUploaded = false;
        }
        if (!previewBandsUploaded) {
            const auto update = [&](TextureUnit unit, Map map, Vec fallback) {
                const GLuint tiled = tilePreviewRevision && !mapPreview ? tilePreview.texture(map) : 0;
                if (tiled) {
                    maps[unit].release();
                    glActiveTexture(GL_TEXTURE0 + unit);
                    glBindTexture(GL_TEXTURE_2D, tiled);
                } else if (mapPreview) {
                    maps[unit].discardStaleImage(material[map].cacheKey());
                } else {
                    maps[unit].bind(unit, material[map], fallback, material.hasPreviewMipmaps(map));
                }
            };
            constexpr float normalGray = 127.0f / 255;
            const Vec gray(flatHeight, flatHeight, flatHeight);
            update(Albedo, material.diffuseMap(), gray);
            update(Normal, Map::Normal, Vec(normalGray, normalGray, 1));
            update(Metal, Map::Metallic, {});
            update(Gloss, Map::Smoothness, Vec(scene.fallbackSmoothness, scene.fallbackSmoothness, scene.fallbackSmoothness));
            update(Occlusion, Map::Occlusion, Vec(1, 1, 1));
            update(Edge, Map::Edge, gray);
            update(Height, Map::Height, gray);
        }
        if (field && field->kind == FieldKind::Smoothness)
            maps[Metal].bind(Metal, field->diffuse.metallic, {});
        AlignmentTextures aligned{};
        if (liveAlignment) {
            // Alignment supplies both display textures. Release the old inputs before allocating its targets.
            maps[PreviewMap].release();
            maps[ComparisonMap].release();
            maps[DiffuseAverage].release();
            const float aspect = float(scene.texture.width()) / scene.texture.height();
            aligned = alignment.render(scene.texture, scene.alignment->transform, aspect,
                false, cancel, scene.alignment->targetSize, scene.alignment->mipmapped);
            if (previewCancelled(cancel))
                return;
        }
        if (heightLayers) {
            // A map preview can reuse the units assigned to the PBR textures.
            for (std::size_t i = 0; i < previewBandUnits.size(); ++i) {
                const auto unit = previewBandUnits[i];
                maps[unit].bindField(unit, field, field->size, heightLayers->bands[i].data());
            }
            maps[DiffuseAverage].bindField(DiffuseAverage, field, heightLayers->averageSize, heightLayers->average.data());
            maps[PreviewMap].bind(PreviewMap, QImage{}, {});
        } else if (normalBands) {
            for (const auto unit : previewBandUnits)
                maps[unit].release();
            maps[DiffuseAverage].bind(DiffuseAverage, QImage{}, {});
            maps[PreviewMap].bind(PreviewMap, QImage{}, {});
            normalPreview.bind(field, cancel);
        } else if (edgeBands) {
            for (std::size_t i = 0; i < previewBandUnits.size(); ++i) {
                const auto unit = previewBandUnits[i];
                maps[unit].bindField(unit, field, field->size, (*edgeBands)[i].data(), GL_R16F, GL_RED, GL_HALF_FLOAT);
            }
            maps[DiffuseAverage].bind(DiffuseAverage, QImage{}, {});
            maps[PreviewMap].bind(PreviewMap, QImage{}, {});
        } else if (colorLayers) {
            const auto &layers = field->diffuse;
            maps[PreviewMap].bind(PreviewMap, layers.source, {});
            maps[DiffuseDetail].bind(DiffuseDetail, layers.detail, {});
            maps[DiffuseAverage].bind(DiffuseAverage, layers.filtered, {});
        } else {
            if (field) {
                const bool occlusion = field->kind == FieldKind::Occlusion;
                maps[PreviewMap].bindField(PreviewMap, field, field->size, field->values.data(),
                    occlusion ? GL_RG32F : GL_R32F, occlusion ? GL_RG : GL_RED);
            } else if (aligned.corrected) {
                glActiveTexture(GL_TEXTURE0 + PreviewMap);
                glBindTexture(GL_TEXTURE_2D, aligned.corrected);
            } else {
                const Vec fallback(0.5f, 0.5f, 0.5f);
                const bool canShare = scene.textureMipmaps && scene.texture.format() != QImage::Format_RGBX16FPx4;
                const auto existing = canShare ?
                    std::ranges::find_if(previewBandUnits, [&](TextureUnit unit) {
                        const auto &map = maps[unit];
                        return map.key == scene.texture.cacheKey() && map.mipmapped;
                    }) : previewBandUnits.end();
                if (existing != previewBandUnits.end()) {
                    // Sample the uploaded material map directly and drop any previous preview-only texture.
                    maps[PreviewMap].bind(PreviewMap, QImage{}, fallback);
                    glBindTexture(GL_TEXTURE_2D, maps[*existing].id);
                } else {
                    maps[PreviewMap].bind(PreviewMap, scene.texture, fallback, scene.textureMipmaps);
                }
            }
            if (maps[DiffuseAverage].id)
                maps[DiffuseAverage].bind(DiffuseAverage, QImage{}, {});
        }
        if (aligned.lens) {
            glActiveTexture(GL_TEXTURE0 + ComparisonMap);
            glBindTexture(GL_TEXTURE_2D, aligned.lens);
        } else {
            maps[ComparisonMap].bind(ComparisonMap, scene.comparison, Vec(0.5f, 0.5f, 0.5f));
        }
    }

    void uploadEnvironment(const PreviewEnvironment &environment)
    {
        const auto base = environment.probePixels(0);
        if (base.texels.empty())
            throw Error("The preview environment is unavailable.");
        glActiveTexture(GL_TEXTURE0 + Probe);
        glBindTexture(GL_TEXTURE_CUBE_MAP, probe);
        if (uploadedEnvironment != environment) {
            cubeParameters(GL_LINEAR_MIPMAP_LINEAR);
            int levels = 0;
            for (auto pixels = base; !pixels.texels.empty();
                 pixels = environment.probePixels(++levels))
                cubeLevel(levels, pixels);
            glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAX_LEVEL, levels - 1);
            if (glGetError() != GL_NO_ERROR)
                throw Error("Could not upload the preview environment.");
            filterBackground();
            // Keep the uploaded probe's identity alive across skipped frames.
            uploadedEnvironment = environment;
        }
    }

    void drawMesh(const UploadedMesh &mesh, const Pose &pose, bool isFrame, float displacement,
        const PreviewScene &scene, const Uniforms &uniforms, const std::atomic_bool *cancel)
    {
        if (previewCancelled(cancel))
            return;
        const bool projectedLighting = scene.view != View::Texture && pose.projection.top;
        const bool tessellate = projectedLighting || (displacement != 0 && !scene.material[Map::Height].isNull());
        const auto model = modelMatrix(pose);
        uniforms.set("modelTransform", model);
        uniforms.set("normalTransform", normalMatrix(pose));
        uniforms.set("topProjection", pose.projection.top ? 1 : 0);
        uniforms.set("frame", isFrame ? 1 : 0);
        uniforms.set("displacement", displacement);
        uniforms.set("displacementOffset", pose.projection.displacementOffset);
        const float tessellationScale = tessellate ? scene.viewport.height() / displacementEdgePixels : 0;
        uniforms.set("tessellationScale", tessellationScale);
        const auto &s = scene.settings;
        const float strength = isFrame ? 0 : 0.5f * s.strength / std::max(1.0f, s.tilingX);
        const float shell = s.relief == Relief::Shell && !scene.material[Map::Height].isNull()
            && scene.view != View::Texture ? strength : 0;
        uniforms.set("shellDepth", shell);
        uniforms.set("reliefDepth", strength);
        uniforms.set("displacementBound", (std::abs(displacement) + shell) * std::max({pose.scale.x(), pose.scale.y(), pose.scale.z()}));
        glBindVertexArray(mesh.array);
        if (context.isSoftware() && tessellate) {
            // Mesa's software tessellation path uses 16-bit indices for each draw's output.
            const GLsizei batchIndices = scene.moving ?
                mesh.softwareBatchIndices(model, scene.camera.position, tessellationScale) : 3 * softwareTessellationPatches;
            for (GLsizei start = 0; start < mesh.indices; start += batchIndices) {
                if (previewCancelled(cancel))
                    return;
                const auto offset = std::uintptr_t(start) * sizeof(quint16);
                glDrawElements(GL_PATCHES, std::min(batchIndices, mesh.indices - start), GL_UNSIGNED_SHORT,
                    reinterpret_cast<const void *>(offset));
            }
        } else {
            glDrawElements(GL_PATCHES, mesh.indices, GL_UNSIGNED_SHORT, nullptr);
        }
    }

    void drawScene(const PreviewScene &scene, const Uniforms &uniforms, const std::atomic_bool *cancel)
    {
        const bool flat = scene.view == View::Plane || scene.view == View::Texture;
        if (flat)
            drawMesh(frame, scene.framePose, true, 0, scene, uniforms, cancel);
        const auto &mesh = meshes.at(index(flat ? View::Plane : scene.view));
        const float displacement = displacementScale(scene.view, scene.settings);
        drawMesh(mesh, scene.pose, false, displacement, scene, uniforms, cancel);
    }

    void drawLightMarker(const PreviewScene &scene, const Matrix &inverse, QVector2D clipScale, QVector2D clipOffset)
    {
        if (!lightMarkerInView(scene.viewport, scene.camera, scene.lightPosition))
            return;

        const Uniforms uniforms(lightMarkerProgram);
        const auto &rotation = scene.lightOrientation;
        uniforms.set("center", scene.lightPosition - scene.camera.position);
        uniforms.set("orientation", columns(rotation.rotatedVector(axisX), rotation.rotatedVector(axisY), rotation.rotatedVector(axisZ)));
        uniforms.set("clipScale", clipScale);
        uniforms.set("clipOffset", clipOffset);
        uniforms.set("lightColor", scene.lightColor);
        uniforms.set("inverseEnvironment", inverse);
        uniforms.set("hdrColor", scene.multisample ? 0 : 1);
        glBindVertexArray(sceneSphere.array);
        glDrawElements(GL_TRIANGLES, sceneSphere.indices, GL_UNSIGNED_SHORT, nullptr);
    }

    void drawBackground(const PreviewScene &scene, const Matrix &inverse, QVector2D clipScale, QVector2D clipOffset)
    {
        if (!filteredBackground && !backgroundFallback) {
            backgroundFallback = compileProgram({{GL_VERTEX_SHADER, "background.vert", true},
                {GL_FRAGMENT_SHADER, "background.frag", true, "background_blur.glsl"}});
            const Uniforms fallback(backgroundFallback);
            fallback.set("reflectionProbe", Probe);
        }
        const Uniforms background(filteredBackground ? backgroundProgram : backgroundFallback);
        background.set("center", skyCenter - scene.camera.position);
        background.set("radius", skyRadius);
        background.set("clipScale", clipScale);
        background.set("clipOffset", clipOffset);
        background.set("inverseEnvironment", inverse);
        background.set("hdrColor", scene.multisample ? 0 : 1);
        glCullFace(GL_FRONT);
        glDepthFunc(GL_LEQUAL);
        // Clip against camera-space depth before projection rounds distant vertices.
        glEnable(GL_DEPTH_CLAMP);
        glEnable(GL_CLIP_DISTANCE0);
        glEnable(GL_CLIP_DISTANCE1);
        glBindVertexArray(sceneSphere.array);
        glDrawElements(GL_TRIANGLES, sceneSphere.indices, GL_UNSIGNED_SHORT, nullptr);
        glDisable(GL_CLIP_DISTANCE1);
        glDisable(GL_CLIP_DISTANCE0);
        glDisable(GL_DEPTH_CLAMP);
        glCullFace(GL_BACK);
    }

    void drawFrame(const PreviewScene &scene, bool multisample, const std::atomic_bool *cancel)
    {
        size = scene.viewport;
        // Only one sampling mode is active at a time. Release its old targets before allocating the new ones.
        if (multisample) {
            releaseHdrTargets();
            multisampleTarget.resize(size);
        } else {
            multisampleTarget.release();
            resizeHdrTargets();
        }
        uploadMaps(scene, cancel);
        if (previewCancelled(cancel))
            return;
        uploadEnvironment(scene.environment);
        if (previewCancelled(cancel))
            return;
        const auto &settings = scene.settings;
        const Vec illumination = scene.lightColor * settings.intensity;
        glEnable(GL_DEPTH_TEST);

        const GLuint hdrTarget = hdrFramebuffer ? hdrFramebuffer : frameBuffer;
        glBindFramebuffer(GL_FRAMEBUFFER, multisample ? multisampleTarget.framebuffer : hdrTarget);
        glDrawBuffer(GL_COLOR_ATTACHMENT0);
        glViewport(0, 0, size.width(), size.height());
        glEnable(GL_CULL_FACE);
        glDepthFunc(GL_LESS);
        glClear(GL_DEPTH_BUFFER_BIT);
        const auto clear = multisample ? Camera::clearColor : preview_post::roundHdr(Camera::clearColor);
        const std::array<float, 4> clearPixel{clear.x(), clear.y(), clear.z(), multisample ? 1.0f : 0.0f};
        glClearBufferfv(GL_COLOR, 0, clearPixel.data());

        const auto inverse = inverseRotation(scene.environmentRotation);
        const float focal = Camera::focalLength(size);
        const QVector2D clipScale(2 * focal / size.width(), -2 * focal / size.height());
        const QVector2D clipOffset(2 * scene.camera.jitter.x() / size.width(), 2 * scene.camera.jitter.y() / size.height());
        drawLightMarker(scene, inverse, clipScale, clipOffset);

        // Compile the map editor shader when it is first shown, independently of Full Material and Tile Maps.
        const bool mapView = scene.view == View::Texture;
        const bool mapEditor = mapView && (scene.previewField || scene.alignment || !scene.comparison.isNull());
        if (mapEditor && !mapEditorProgram)
            mapEditorProgram = createSurfaceProgram("#define MAP_EDITOR_VIEW", "map_tools.glsl");
        if (mapView && !mapEditor && !plainMapProgram)
            plainMapProgram = createSurfaceProgram(nullptr);
        const auto mode = settings.relief;
        const bool relief = !mapView && mode != Relief::Off && settings.strength > 0 &&
            !scene.material[Map::Height].isNull() && (!needsCone(mode) || !scene.cone.isNull());
        if (relief && needsCone(mode))
            cone.bind(PreviewMap, scene.cone, {});
        else if (!needsCone(mode))
            cone.release();
        auto &variant = mode == Relief::Shell ? shellProgram : reliefProgram;
        if (relief && !variant)
            variant = createSurfaceProgram(mode == Relief::Shell ?
                "#define MATERIAL_VIEW\n#define RELIEF_VIEW\n#define SHELL_VIEW" :
                "#define MATERIAL_VIEW\n#define RELIEF_VIEW", "relief.glsl");
        const bool defaultProperties = !relief && !mapView && maps[Metal].key == 0 && maps[Gloss].key == 0 &&
            maps[Occlusion].key == 0 && maps[Edge].key == 0;
        if (defaultProperties && !defaultPropertiesProgram) {
            try {
                defaultPropertiesProgram = createSurfaceProgram("#define MATERIAL_VIEW\n#define MATERIAL_DEFAULT_PROPERTIES");
            } catch (const Error &error) {
                qCDebug(viewportLog).noquote() << "Using the general material shader." << error.what();
                defaultPropertiesProgram = 0;
            }
        }
        const GLuint defaults = defaultProperties ? defaultPropertiesProgram.value_or(0) : 0;
        if (!relief && !mapView && !defaults && !materialProgram)
            materialProgram = createSurfaceProgram("#define MATERIAL_VIEW");
        const GLuint material = relief ? variant : defaults ? defaults : materialProgram;
        const GLuint program = mapEditor ? mapEditorProgram : mapView ? plainMapProgram : material;
        const Uniforms uniforms(program);
        if (relief) {
            uniforms.set("reliefMode", int(mode));
            uniforms.set("reliefSamples", qRound(settings.samples));
            uniforms.set("refineSteps", qRound(settings.refinement));
            uniforms.set("adaptive", settings.adaptive >= 0.5f ? 1 : 0);
            uniforms.set("shape", int(scene.view));
        }
        if (defaults)
            uniforms.set("propertyDefaults", maps[Metal].defaultColor.x(), maps[Gloss].defaultColor.x(),
                maps[Occlusion].defaultColor.x(), maps[Edge].defaultColor.x());
        uniforms.set("clipScale", clipScale);
        uniforms.set("clipOffset", clipOffset);
        uniforms.set("cameraPosition", scene.camera.position);
        // Keep full-precision depth metadata in alpha while the scene RGB uses the HDR target precision.
        uniforms.set("hdrColor", multisample ? 0 : 1);
        uniforms.set("inverseEnvironment", inverse);
        uniforms.set("lightPosition", scene.lightPosition);
        uniforms.set("illumination", illumination);
        uniforms.set("tiling", settings.tilingX, settings.tilingY, settings.offsetX, settings.offsetY);
        uniforms.set("metallicMultiplier", settings.metallic);
        uniforms.set("smoothnessMultiplier", settings.smoothness);
        uniforms.set("edgePower", settings.edge);
        uniforms.set("occlusionPower", settings.occlusion);
        uniforms.set("flipNormalGreen", scene.material.directX ? 1 : 0);
        if (mapEditor)
            setMapEditorUniforms(program, uniforms, scene);
        else if (!mapView) {
            uniforms.set("splitView", scene.normalComparison ? 1 : 0);
            if (scene.normalComparison)
                uniforms.set("reveal", scene.normalComparison->reveal);
        }
        drawScene(scene, uniforms, cancel);
        if (!previewCancelled(cancel))
            drawBackground(scene, inverse, clipScale, clipOffset);
        if (!multisample && hdrFramebuffer && !previewCancelled(cancel))
            resolveHdr();
    }

    static void setMapEditorUniforms(GLuint program, const Uniforms &uniforms, const PreviewScene &scene)
    {
        uniforms.set("splitView", !scene.comparison.isNull() ? 1 : 0);
        const bool edgeView = scene.previewField && scene.previewField->edge;
        uniforms.set("edgeView", edgeView ? 1 : 0);
        uniforms.set("occlusionView", scene.previewField && scene.previewField->kind == FieldKind::Occlusion ? 1 : 0);
        uniforms.set("diffuseView", scene.previewField && scene.previewField->kind == FieldKind::Diffuse ? 1 : 0);
        uniforms.set("normalHeightView", scene.previewField && scene.previewField->kind == FieldKind::NormalHeight ? 1 : 0);
        const auto heightLayers = scene.previewField ? scene.previewField->height.get() : nullptr;
        const bool normalView = scene.previewField && scene.previewField->normal;
        uniforms.set("diffuseHeightView", heightLayers ? 1 : 0);
        uniforms.set("isolateHeightMask", heightLayers && heightLayers->isolate ? 1 : 0);
        uniforms.set("normalView", normalView ? 1 : 0);
        const auto &height = scene.heightLevels;
        uniforms.set("heightLevels", height.contrast, height.bias, height.exponent, height.invert ? 1 : 0);
        if (heightLayers) {
            uniforms.set("previewBandWeights", height.bandWeights);
            uniforms.set("heightBandContrasts", height.bandContrasts);
            uniforms.set("inverseHeightWeightSum", height.inverseWeightSum);
            uniforms.set("previewHasFrequencyWeights", height.hasFrequencyWeights ? 1 : 0);
        } else if (normalView) {
            const auto &normal = scene.normalLevels;
            uniforms.set("previewBandWeights", normal.weights);
            uniforms.set("inverseNormalWeightSum", normal.inverseWeightSum);
            uniforms.set("normalLevels", Vec(normal.angularity, normal.angularIntensity, normal.contrast));
            uniforms.set("previewHasFrequencyWeights", normal.hasFrequencyWeights ? 1 : 0);
        } else if (edgeView) {
            uniforms.set("previewBandWeights", scene.edgeLevels.weights);
            uniforms.set("inverseEdgeWeightSum", scene.edgeLevels.inverseWeightSum);
        }
        const auto &edge = scene.edgeLevels;
        uniforms.set("edgeShape", edge.edge, edge.crevice, edge.pinch, edge.pillow);
        uniforms.set("edgeLevels", QVector2D(edge.contrast, edge.bias));
        const auto &occlusion = scene.occlusionLevels;
        uniforms.set("occlusionLevels", Vec(occlusion.blend, occlusion.contrast, occlusion.bias));
        setDiffuseUniforms(program, scene.diffuseLevels);
        const int propertyView = !scene.previewField ? 0 :
            scene.previewField->kind == FieldKind::Metallic ? 1 : scene.previewField->kind == FieldKind::Smoothness ? 2 : 0;
        uniforms.set("propertyView", propertyView);
        setPropertyUniforms(program, scene.propertyLevels);
        uniforms.set("alignmentView", scene.alignment.has_value() ? 1 : 0);
        if (scene.alignment && !scene.texture.isNull()) {
            const float scale = std::sqrt(float(scene.texture.width()) / scene.texture.height());
            uniforms.set("alignmentScale", QVector2D(scale, 1 / scale));
            uniforms.set("alignmentHighlight", scene.alignment->highlighted);
            constexpr std::array<const char *, 4> names{"alignmentCorners[0]", "alignmentCorners[1]",
                                                       "alignmentCorners[2]", "alignmentCorners[3]"};
            for (int i = 0; i < int(names.size()); ++i) {
                const auto corner = scene.alignment->transform.corners[i];
                uniforms.set(names[i], QVector2D(corner.x() * scale, corner.y() / scale));
            }
        }
        uniforms.set("reveal", scene.reveal);
    }

    bool render(const PreviewScene &scene, Raster &raster, std::vector<Vec> &pixels, const std::atomic_bool *cancel)
    {
        const bool ownContext = !context.isCurrent();
        if (ownContext && !context.activate())
            throw Error("Could not activate the OpenGL preview context.");
        const ReleaseContext release{context, ownContext};
        const bool multisample = scene.multisample;
        drawFrame(scene, multisample, cancel);
        if (previewCancelled(cancel))
            return false;
        readback.resize(std::size_t(size.width()) * size.height());
        pixels.resize(readback.size());
        if (multisample)
            multisampleTarget.resolve();
        if (previewCancelled(cancel))
            return false;
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glReadPixels(0, 0, size.width(), size.height(), GL_RGBA, GL_FLOAT, readback.data());
        if (glGetError() != GL_NO_ERROR)
            throw Error("The graphics driver could not render the OpenGL preview.");
        if (previewCancelled(cancel))
            return false;

        raster.size = size;
        if (multisample) {
            raster.fragments.clear();
            std::transform(readback.begin(), readback.end(), pixels.begin(), [](const RenderedPixel &sample) {
                return Vec(sample.red, sample.green, sample.blue);
            });
            return true;
        }
        raster.fragments.resize(readback.size());
        rows(size, [&](int y) {
            if (previewCancelled(cancel))
                return;
            const auto start = std::size_t(y) * size.width();
            for (int x = 0; x < size.width(); ++x) {
                const auto i = start + x;
                const auto &sample = readback[i];
                auto &fragment = raster.fragments[i];
                // The near clip plane keeps reciprocal depth below 4, leaving two ranges for the frame and light.
                fragment.light = sample.depth >= 8;
                fragment.frame = sample.depth >= 4 && !fragment.light;
                fragment.reciprocalDepth = sample.depth - (fragment.light ? 8 : fragment.frame ? 4 : 0);
                pixels[i] = {sample.red, sample.green, sample.blue};
            }
        });
        return !previewCancelled(cancel);
    }

    std::optional<bool> display(const PreviewScene *scene, QImage &image, QSize viewport, PreviewPostProcess &post,
        const PostProcessSettings &settings, float focalDepth, const std::atomic_bool *cancel, qint64 exposureSteps)
    {
        const bool ownContext = !context.isCurrent();
        if (ownContext && !context.activate())
            throw Error("Could not activate the OpenGL preview context.");
        const ReleaseContext release{context, ownContext};
        if (!settings.enabled) {
            drawFrame(*scene, true, cancel);
            if (previewCancelled(cancel))
                return std::nullopt;
            multisampleTarget.resolve();
            if (previewCancelled(cancel))
                return std::nullopt;
            // The resolved frame is already opaque 8-bit color in the Qt image's pixel order.
            glReadBuffer(GL_COLOR_ATTACHMENT0);
            glReadPixels(0, 0, size.width(), size.height(), GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, image.bits());
            if (glGetError() != GL_NO_ERROR)
                throw Error("The graphics driver could not read the resolved OpenGL preview.");
            post.resetExposure();
            return false;
        }
        if (!postReady) {
            // Software OpenGL pays a larger first-dispatch cost for this compute shader.
            postGl.initialize(!context.isSoftware());
            postReady = true;
        }
        if (previewCancelled(cancel))
            return std::nullopt;
        if (scene)
            drawFrame(*scene, false, cancel);
        if (previewCancelled(cancel))
            return std::nullopt;
        const bool adapting = postGl.render(scene ? colorBuffer : 0, image, viewport, post, settings, focalDepth, cancel,
            exposureSteps);
        if (glGetError() != GL_NO_ERROR)
            throw Error("The graphics driver could not compose the OpenGL preview.");
        return adapting;
    }
};

PreviewGl::PreviewGl() = default;
PreviewGl::~PreviewGl() = default;

bool PreviewGl::available()
{
    if (attempted_)
        return bool(state_);
    attempted_ = true;

    const QByteArray preference = qgetenv("MATERIALIZE_RENDERER").toLower();
    if (preference == "software") {
        qCInfo(viewportLog) << "Software preview selected by MATERIALIZE_RENDERER.";
        return false;
    }
    try {
        auto candidate = std::make_unique<State>();
        if (candidate->initialize(preference == "opengl")) {
            qCInfo(viewportLog).noquote() << "OpenGL preview using" << candidate->context.renderer();
            state_ = std::move(candidate);
        }
    } catch (const std::exception &error) {
        qCWarning(viewportLog).noquote() << error.what();
    }
    if (!state_) {
        if (preference == "opengl")
            qCWarning(viewportLog) << "OpenGL preview unavailable. Using the software renderer.";
        else
            qCWarning(viewportLog) << "Hardware OpenGL preview unavailable. Using the software renderer.";
    }
    return bool(state_);
}

bool PreviewGl::isSoftware() const
{
    return state_ && state_->context.isSoftware();
}

QString PreviewGl::renderer() const
{
    return state_ ? state_->context.renderer() : QString();
}

bool PreviewGl::canPreviewTiles() const
{
    return state_ && !state_->tilePreviewFailed;
}

PreviewGl::TileFrameContext::~TileFrameContext()
{
    if (viewport_ && viewport_->state_) {
        auto &state = *viewport_->state_;
        state.context.release();
        if (armScratchRelease_)
            state.tileScratchRelease.start();
    }
}

PreviewGl::TileFrameContext PreviewGl::prepareTileFrame(const Material &material, const TilePreview &preview, quint64 revision,
    const std::atomic_bool *cancel)
{
    if (!available() || !canPreviewTiles() || previewCancelled(cancel))
        return TileFrameContext();
    auto &state = *state_;
    if (!state.context.activate())
        return TileFrameContext();
    if (state.tilePreviewRevision == revision)
        return TileFrameContext(this);
    ReleaseContext release{state.context};
    // A release can supersede a drag before its frame has a revision to present.
    const bool releasingDrag = state.tilePreviewAllocated && !state.tilePreviewExact && !preview.interactive;
    state.tilePreviewAllocated = true;
    state.tilePreviewExact = !preview.interactive;
    state.tilePreviewRevision.reset();
    try {
        if (state.tilePreview.render(material, preview, cancel, releasingDrag)) {
            state.tilePreviewRevision = revision;
            state.tileScratchRelease.stop();
            release.owned = false;
            // Give the next drag a short opportunity to reuse the settled bake's source.
            return TileFrameContext(this, state.tilePreviewExact && state.tilePreview.hasScratchSource());
        }
    } catch (const Error &error) {
        qCWarning(viewportLog).noquote() << error.what();
    }
    // Only completed textures with matching inputs can be reused after cancellation.
    if (previewCancelled(cancel))
        return TileFrameContext();
    qCWarning(viewportLog) << "Tile Maps preview is using the standard bake after an OpenGL error.";
    state.tilePreviewFailed = true;
    state.tileScratchRelease.stop();
    state.tilePreview.release();
    state.tilePreviewAllocated = false;
    return TileFrameContext();
}

TileBakeResult PreviewGl::readTilePreview(quint64 revision, const QJsonObject &settings, const HeightField *detail)
{
    if (!state_ || !state_->tilePreviewExact || state_->tilePreviewRevision != revision || !state_->context.activate())
        return {};
    const ReleaseContext release{state_->context};
    state_->tileScratchRelease.stop();
    auto height = detail ? state_->tilePreview.bakeDetailHeight(*detail, settings) : nullptr;
    return {state_->tilePreview.readImages(), std::move(height)};
}

void PreviewGl::clearTilePreview()
{
    if (!state_ || !state_->tilePreviewAllocated)
        return;
    state_->tilePreviewRevision.reset();
    if (!state_->context.activate())
        return;
    const ReleaseContext release{state_->context};
    state_->tileScratchRelease.stop();
    state_->tilePreview.release();
    state_->tilePreviewAllocated = false;
}

bool PreviewGl::canDisplay(bool postProcess) const
{
    return state_ && !(postProcess ? state_->postFailed : state_->directDisplayFailed);
}

QSize PreviewGl::maximumViewportSize() const
{
    return state_ ? state_->maximumViewportSize : QSize{};
}

bool PreviewGl::render(const PreviewScene &scene, Raster &raster, std::vector<Vec> &hdr, const std::atomic_bool *cancel)
{
    if (previewCancelled(cancel) || !available())
        return false;
    try {
        return state_->render(scene, raster, hdr, cancel);
    } catch (const std::exception &error) {
        qCWarning(viewportLog).noquote() << "Software preview fallback." << error.what();
        state_.reset();
        return false;
    }
}

std::optional<bool> PreviewGl::display(const PreviewScene *scene, QImage &image, QSize viewport, PreviewPostProcess &post,
    const PostProcessSettings &settings, float focalDepth, const std::atomic_bool *cancel, qint64 exposureSteps)
{
    if (previewCancelled(cancel) || !available() || !canDisplay(settings.enabled) || (!settings.enabled && !scene))
        return std::nullopt;
    try {
        return state_->display(scene, image, viewport, post, settings, focalDepth, cancel, exposureSteps);
    } catch (const std::exception &error) {
        qCWarning(viewportLog).noquote() << "Software display fallback." << error.what();
        if (settings.enabled)
            state_->postFailed = true;
        else
            state_->directDisplayFailed = true;
        post.resetExposure();
        return std::nullopt;
    }
}

} // namespace materialize
