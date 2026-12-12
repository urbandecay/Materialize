// SPDX-License-Identifier: GPL-3.0-only
#include "preview_geometry.h"
#include "parallel_rows.h"
#include "preview_cubemap.h"
#include "preview_light.h"
#include "preview_texture.h"

#include <QDataStream>
#include <QFile>
#include <QQuaternion>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numbers>
#include <span>

namespace materialize::preview_geometry {
namespace {

using Vec = QVector3D;
using Uv = QVector2D;

using Vertex = MeshVertex;
constexpr float farReciprocalDepth = 1.0f / Camera::farClip;

enum class SurfaceKind { Model, Frame, Light, Backdrop };

struct ClipVertex {
    Vec cameraRelative;
    Vertex local;
    TangentFrame basis;
    ProjectionTangents top;
    Vec vertexLight;
    // Each tessellated vertex is projected once. Zero depth marks an unprojected vertex.
    Uv screen{};
    float reciprocalDepth = 0;
    unsigned outside = 0;
};

struct ScreenVertex {
    Uv point;
    float reciprocalDepth;
    Vec localPosition;
    Uv uv;
    float localNormalY;
    TangentFrame basis;
    ProjectionTangents top;
    Vec vertexLight;
};

class HeightSampler {
public:
    explicit HeightSampler(const QImage &image)
        : bits_(image.constBits()), stride_(image.bytesPerLine()), size_(image.size()), format_(image.format())
    {
    }

    float operator()(Uv uv) const
    {
        if (!bits_)
            return flatHeight;
        const auto fraction = [](float value) { return value - std::floor(value); };
        const float x = snapLinearTexel(fraction(uv.x()) * size_.width() - 0.5f);
        const float y = snapLinearTexel(fraction(uv.y()) * size_.height() - 0.5f);
        const int ix = std::floor(x), iy = std::floor(y);
        const int x0 = ix < 0 ? size_.width() - 1 : ix;
        const int y0 = iy < 0 ? size_.height() - 1 : iy;
        const int x1 = x0 + 1 == size_.width() ? 0 : x0 + 1;
        const int y1 = y0 + 1 == size_.height() ? 0 : y0 + 1;
        const auto *row0 = bits_ + y0 * stride_, *row1 = bits_ + y1 * stride_;
        const auto bilinear = [&](auto read) {
            const float a = std::lerp(read(row0, x0), read(row0, x1), x - ix);
            const float b = std::lerp(read(row1, x0), read(row1, x1), x - ix);
            return std::lerp(a, b, y - iy);
        };
        if (format_ == QImage::Format_Grayscale16) {
            return bilinear([](const uchar *row, int px) {
                return reinterpret_cast<const quint16 *>(row)[px] / 65535.0f;
            });
        }
        if (format_ == QImage::Format_Grayscale8)
            return bilinear([](const uchar *row, int px) { return row[px] / 255.0f; });
        if (format_ == QImage::Format_RGBX64 || format_ == QImage::Format_RGBA64) {
            return bilinear([](const uchar *row, int px) {
                return reinterpret_cast<const QRgba64 *>(row)[px].red() / 65535.0f;
            });
        }
        return bilinear([](const uchar *row, int px) {
            return qRed(reinterpret_cast<const QRgb *>(row)[px]) / 255.0f;
        });
    }

private:
    const uchar *bits_;
    qsizetype stride_;
    QSize size_;
    QImage::Format format_;
};

Mesh loadMesh(const char *name)
{
    QFile file(QStringLiteral(":/materialize/meshes/%1.mesh").arg(name));
    if (!file.open(QIODevice::ReadOnly) || file.read(4) != "MTG1")
        throw Error(QStringLiteral("Could not read the %1 preview mesh.").arg(name));
    QDataStream stream(&file);
    stream.setByteOrder(QDataStream::LittleEndian);
    stream.setFloatingPointPrecision(QDataStream::SinglePrecision);
    quint32 vertexCount = 0, indexCount = 0;
    stream >> vertexCount >> indexCount;
    if (!vertexCount || vertexCount > 65536 || !indexCount || indexCount % 3 ||
        file.size() != 12 + qint64(vertexCount) * 48 + qint64(indexCount) * 2)
        throw Error(QStringLiteral("Invalid preview mesh counts for %1.").arg(name));

    Mesh mesh;
    mesh.vertices.resize(vertexCount);
    mesh.indices.resize(indexCount);
    for (auto &vertex : mesh.vertices)
        stream >> vertex.position >> vertex.normal >> vertex.tangent >> vertex.handedness >> vertex.uv;
    for (auto &index : mesh.indices) {
        stream >> index;
        if (index >= vertexCount)
            throw Error(QStringLiteral("Invalid index in the %1 preview mesh.").arg(name));
    }
    if (stream.status() != QDataStream::Ok)
        throw Error(QStringLiteral("Truncated %1 preview mesh.").arg(name));
    return mesh;
}

const Mesh &surfaceMesh(View view)
{
    switch (view) {
    case View::Cube: {
        static const auto cube = loadMesh("cube");
        return cube;
    }
    case View::Cylinder: {
        static const auto cylinder = loadMesh("cylinder");
        return cylinder;
    }
    case View::Sphere: {
        static const auto sphere = loadMesh("sphere");
        return sphere;
    }
    case View::Plane:
    case View::Texture: {
        static const auto plane = loadMesh("plane");
        return plane;
    }
    }
    Q_UNREACHABLE();
}

struct Bounds {
    explicit Bounds(Vec point) : low(point), high(point) {}

    void include(Vec point)
    {
        for (int axis = 0; axis < 3; ++axis) {
            low[axis] = std::min(low[axis], point[axis]);
            high[axis] = std::max(high[axis], point[axis]);
        }
    }

    bool intersects(Vec origin, Vec direction, float limit) const
    {
        float nearest = 0;
        for (int axis = 0; axis < 3; ++axis) {
            if (std::abs(direction[axis]) < 0.0000001f) {
                if (origin[axis] < low[axis] || origin[axis] > high[axis])
                    return false;
            } else {
                const float a = (low[axis] - origin[axis]) / direction[axis];
                const float b = (high[axis] - origin[axis]) / direction[axis];
                nearest = std::max(nearest, std::min(a, b));
                limit = std::min(limit, std::max(a, b));
                if (limit < nearest)
                    return false;
            }
        }
        return true;
    }

    Vec low, high;
};

struct FocusCollider {
    explicit FocusCollider(const Mesh &surface) : mesh(surface), bounds(mesh.vertices.front().position)
    {
        for (const auto &vertex : mesh.vertices)
            bounds.include(vertex.position);

        // Neighboring triangles in the mesh can be rejected as a group before ray intersection.
        constexpr std::size_t batchSize = 32 * 3;
        constexpr Vec padding(0.0001f, 0.0001f, 0.0001f);
        const std::span<const quint16> indices(mesh.indices);
        for (std::size_t start = 0; start < indices.size(); start += batchSize) {
            const auto range = indices.subspan(start, std::min(batchSize, indices.size() - start));
            Bounds batch(mesh.vertices[range.front()].position);
            for (const auto index : range)
                batch.include(mesh.vertices[index].position);
            // Keep edge hits even when the triangle and box calculations round differently.
            batch.low -= padding;
            batch.high += padding;
            batches.push_back({batch, range});
        }
    }

    struct Batch {
        Bounds bounds;
        std::span<const quint16> indices;
    };

    const Mesh &mesh;
    Bounds bounds;
    std::vector<Batch> batches;
};

const FocusCollider &focusCollider(View view)
{
    switch (view) {
    case View::Cube: {
        static const FocusCollider cube(surfaceMesh(View::Cube));
        return cube;
    }
    case View::Cylinder: {
        static const FocusCollider cylinder(surfaceMesh(View::Cylinder));
        return cylinder;
    }
    case View::Sphere: {
        static const FocusCollider sphere(surfaceMesh(View::Sphere));
        return sphere;
    }
    case View::Plane:
    case View::Texture: {
        static const FocusCollider plane(surfaceMesh(View::Plane));
        return plane;
    }
    }
    Q_UNREACHABLE();
}

Vertex interpolate(const Vertex &a, const Vertex &b, const Vertex &c, float x, float y, float z)
{
    return {a.position*x + b.position*y + c.position*z, a.normal*x + b.normal*y + c.normal*z,
            a.tangent*x + b.tangent*y + c.tangent*z, a.handedness*x + b.handedness*y + c.handedness*z,
            a.uv*x + b.uv*y + c.uv*z};
}

TangentFrame interpolate(const TangentFrame &a, const TangentFrame &b, const TangentFrame &c,
    float x, float y, float z)
{
    return {a.tangent*x + b.tangent*y + c.tangent*z, a.bitangent*x + b.bitangent*y + c.bitangent*z,
        a.normal*x + b.normal*y + c.normal*z};
}

ProjectionTangents interpolate(const ProjectionTangents &a, const ProjectionTangents &b, const ProjectionTangents &c,
    float x, float y, float z)
{
    return {a.tangent*x + b.tangent*y + c.tangent*z, a.bitangent*x + b.bitangent*y + c.bitangent*z};
}

ClipVertex clipEdge(const ClipVertex &a, const ClipVertex &b, float t)
{
    const float s = 1 - t;
    // Preserve the attributes before the perspective divide.
    return {a.cameraRelative*s + b.cameraRelative*t, interpolate(a.local, b.local, a.local, s, t, 0),
        interpolate(a.basis, b.basis, a.basis, s, t, 0), interpolate(a.top, b.top, a.top, s, t, 0),
        a.vertexLight*s + b.vertexLight*t};
}

float edge(Uv a, Uv b, Uv point)
{
    return (b.x() - a.x()) * (point.y() - a.y()) - (b.y() - a.y()) * (point.x() - a.x());
}

constexpr int rasterSubpixels = 256;

qint64 rasterCoordinate(float position)
{
    return qint64(std::nearbyint(position * rasterSubpixels));
}

class TriangleCoverage {
    struct Edge {
        qint64 x, y, dx, dy;

        Edge(Uv from, Uv to)
            : x(rasterCoordinate(from.x())), y(rasterCoordinate(from.y())),
              dx(rasterCoordinate(to.x()) - x), dy(rasterCoordinate(to.y()) - y)
        {
        }

        qint64 value(qint64 sampleX, qint64 sampleY) const
        {
            return dx * (sampleY - y) - dy * (sampleX - x);
        }

        qint64 threshold() const
        {
            // In screen coordinates, an upward edge or a rightward horizontal edge is inclusive.
            return dy < 0 || (dy == 0 && dx > 0) ? 0 : 1;
        }
    };

public:
    TriangleCoverage(Uv a, Uv b, Uv c)
        : edgeA_(b, c), edgeB_(c, a), edgeC_(a, b),
          area_(edgeA_.value(rasterCoordinate(a.x()), rasterCoordinate(a.y()))),
          minX_(std::min({a.x(), b.x(), c.x()})), maxX_(std::max({a.x(), b.x(), c.x()})),
          minY_(std::min({a.y(), b.y(), c.y()})), maxY_(std::max({a.y(), b.y(), c.y()}))
    {
    }

    template<typename Sample>
    void scan(QSize size, Uv samplePosition, Sample sample, const std::atomic_bool *cancel) const
    {
        const int left = std::max(0, int(std::ceil(minX_ - samplePosition.x())));
        const int right = std::min(size.width() - 1, int(std::floor(maxX_ - samplePosition.x())));
        const int top = std::max(0, int(std::ceil(minY_ - samplePosition.y())));
        const int bottom = std::min(size.height() - 1, int(std::floor(maxY_ - samplePosition.y())));
        if (left > right || top > bottom || area_ <= 0)
            return;

        const qint64 start = rasterCoordinate(left + samplePosition.x());
        const qint64 stepA = -edgeA_.dy * rasterSubpixels, stepB = -edgeB_.dy * rasterSubpixels;
        const qint64 minA = edgeA_.threshold(), minB = edgeB_.threshold(), minC = edgeC_.threshold();
        const float inverseArea = 1.0f / float(area_);
        for (int y = top; y <= bottom; ++y) {
            if (previewCancelled(cancel))
                return;
            const qint64 sampleY = rasterCoordinate(y + samplePosition.y());
            qint64 w0 = edgeA_.value(start, sampleY), w1 = edgeB_.value(start, sampleY);
            const auto row = std::size_t(y) * size.width();
            for (int x = left; x <= right; ++x, w0 += stepA, w1 += stepB) {
                const qint64 w2 = area_ - w0 - w1;
                if (w0 >= minA && w1 >= minB && w2 >= minC)
                    sample(row + x, float(w0) * inverseArea, float(w1) * inverseArea, float(w2) * inverseArea);
            }
        }
    }

private:
    Edge edgeA_, edgeB_, edgeC_;
    qint64 area_;
    float minX_, maxX_, minY_, maxY_;
};

} // namespace

struct ProjectedTriangle {
    ScreenVertex a, b, c;
    float area;
    SurfaceKind kind;
    bool filterMaps = false;
    bool topProjection = false;
    TextureGradients derivative{};
    Uv depthDerivative{};

    void prepare(bool filter, bool top)
    {
        filterMaps = filter && kind == SurfaceKind::Model;
        topProjection = top && kind == SurfaceKind::Model;
        if (!filterMaps)
            return;

        const Uv weightA = (b.point - c.point) / area;
        const Uv weightB = (c.point - a.point) / area;
        const float depthA = a.reciprocalDepth, depthB = b.reciprocalDepth, depthC = c.reciprocalDepth;
        const QVector4D base = coordinates(c.uv, c.localPosition) * depthC;
        const QVector4D deltaA = coordinates(a.uv, a.localPosition) * depthA - base;
        const QVector4D deltaB = coordinates(b.uv, b.localPosition) * depthB - base;
        derivative.dx = deltaA * weightA.y() + deltaB * weightB.y();
        derivative.dy = -deltaA * weightA.x() - deltaB * weightB.x();
        const Uv depthWeights = weightA * (depthA - depthC) + weightB * (depthB - depthC);
        depthDerivative = {depthWeights.y(), -depthWeights.x()};
    }

    SampleAttributes attributes(float ai, float bi, float ci, float shadingDepth, float sampleDepth) const
    {
        const float wa = ai / shadingDepth, wb = bi / shadingDepth, wc = ci / shadingDepth;
        if (kind == SurfaceKind::Light || kind == SurfaceKind::Backdrop) {
            SampleAttributes sphere{};
            sphere.surface.basis.normal = a.basis.normal*wa + b.basis.normal*wb + c.basis.normal*wc;
            sphere.surface.light = kind == SurfaceKind::Light;
            sphere.surface.reciprocalDepth = sphere.surface.light ? sampleDepth : -sampleDepth;
            return sphere;
        }
        const Vec position = a.localPosition*wa + b.localPosition*wb + c.localPosition*wc;
        const Uv uv = a.uv*wa + b.uv*wb + c.uv*wc;
        const float normalY = a.localNormalY*wa + b.localNormalY*wb + c.localNormalY*wc;
        const auto basis = interpolate(a.basis, b.basis, c.basis, wa, wb, wc);
        const bool frame = kind == SurfaceKind::Frame;
        const Vec vertexLight = frame ? a.vertexLight*wa + b.vertexLight*wb + c.vertexLight*wc : Vec();
        SampleAttributes result{{position, basis, uv, normalY, sampleDepth, frame, vertexLight}, {}, {}};
        if (topProjection)
            result.projectionTangents = interpolate(a.top, b.top, c.top, wa, wb, wc);
        if (filterMaps) {
            const auto coordinatesAtPixel = coordinates(uv, position);
            // Differentiate the perspective divide, including at seams and silhouettes.
            result.gradients = {(derivative.dx - coordinatesAtPixel * depthDerivative.x()) / shadingDepth,
                                (derivative.dy - coordinatesAtPixel * depthDerivative.y()) / shadingDepth};
        }
        return result;
    }

private:
    static QVector4D coordinates(Uv uv, Vec position)
    {
        return {uv.x(), uv.y(), position.x(), position.z()};
    }
};

namespace {

void projectVertex(ClipVertex &vertex, QSize viewport, float focal, Uv jitter)
{
    const auto position = vertex.cameraRelative;
    vertex.reciprocalDepth = 1 / position.z();
    const auto screen = Uv(viewport.width() * 0.5f + position.x() * focal * vertex.reciprocalDepth,
                           viewport.height() * 0.5f - position.y() * focal * vertex.reciprocalDepth) + jitter;
    // Direct3D snaps projected vertices before coverage tests and attribute interpolation.
    vertex.screen = Uv(float(rasterCoordinate(screen.x())) / rasterSubpixels,
                       float(rasterCoordinate(screen.y())) / rasterSubpixels);
    vertex.outside = (vertex.screen.x() < 0 ? 1U : 0) | (vertex.screen.x() > viewport.width() ? 2U : 0) |
        (vertex.screen.y() < 0 ? 4U : 0) | (vertex.screen.y() > viewport.height() ? 8U : 0);
}

ProjectedTriangle prepareTriangle(const ClipVertex &a, const ClipVertex &b, const ClipVertex &c,
    float area, SurfaceKind kind, bool filterMaps, bool topProjection)
{
    const auto screenVertex = [](const ClipVertex &v) {
        return ScreenVertex{v.screen, v.reciprocalDepth, v.local.position, v.local.uv, v.local.normal.y(),
            v.basis, v.top, v.vertexLight};
    };
    ProjectedTriangle triangle{screenVertex(a), screenVertex(b), screenVertex(c), area, kind};
    triangle.prepare(filterMaps, topProjection);
    return triangle;
}

template<typename Draw>
void projectTriangle(QSize viewport, const ClipVertex &a, const ClipVertex &b, const ClipVertex &c,
    float focal, Uv jitter, bool frame, const Draw &draw)
{
    const auto drawProjected = [&](const ClipVertex &v0, const ClipVertex &v1, const ClipVertex &v2) {
        if (v0.outside & v1.outside & v2.outside)
            return;
        const float area = edge(v0.screen, v1.screen, v2.screen);
        if (area >= 1e-7f)
            draw(v0, v1, v2, area, frame);
    };

    const int visible = (a.reciprocalDepth > 0) + (b.reciprocalDepth > 0) + (c.reciprocalDepth > 0);
    if (visible == 3) {
        drawProjected(a, b, c);
        return;
    }
    if (visible == 0)
        return;

    const std::array input = {&a, &b, &c};
    std::array<ClipVertex, 2> intersections;
    std::array<const ClipVertex *, 4> clipped;
    std::size_t intersectionCount = 0;
    std::size_t size = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto &from = *input[(i + 2) % 3];
        const auto &to = *input[i];
        const bool fromInside = from.reciprocalDepth > 0;
        const bool toInside = to.reciprocalDepth > 0;
        if (fromInside != toInside) {
            const float t = (Camera::nearClip - from.cameraRelative.z()) /
                (to.cameraRelative.z() - from.cameraRelative.z());
            auto &intersection = intersections[intersectionCount++];
            intersection = clipEdge(from, to, t);
            projectVertex(intersection, viewport, focal, jitter);
            clipped[size++] = &intersection;
        }
        if (toInside)
            clipped[size++] = &to;
    }
    drawProjected(*clipped[0], *clipped[1], *clipped[2]);
    if (size == 4)
        drawProjected(*clipped[0], *clipped[2], *clipped[3]);
}

constexpr int fractionalOddLimit = 63;
constexpr unsigned tessellationUnit = 1U << 16;

struct TessellatedEdge {
    int segments;
    std::array<unsigned, fractionalOddLimit + 1> points;
};

TessellatedEdge fractionalOddEdge(float factor)
{
    const auto fixedFactor = unsigned(std::nearbyint(factor * tessellationUnit));
    const unsigned halfFactor = (fixedFactor + 1) / 2 + tessellationUnit / 2;
    const unsigned fraction = halfFactor % tessellationUnit;
    const unsigned previous = 2 * (halfFactor / tessellationUnit) - 1;
    const int segments = int(previous) + (fraction ? 2 : 0);
    TessellatedEdge edge{segments, {}};
    const unsigned half = previous / 2;
    const unsigned split = fraction == 0 ? unsigned(segments) :
        half == 0 ? 0 : 2 * (half - std::bit_floor(half)) + 1;
    const unsigned lowerStep = (tessellationUnit + previous / 2) / previous;
    const unsigned upperStep = (tessellationUnit + segments / 2) / unsigned(segments);
    for (unsigned i = 0; i <= unsigned(segments / 2); ++i) {
        const unsigned lower = (i - (i > split)) * lowerStep;
        const unsigned upper = i * upperStep;
        const unsigned position = (lower * (tessellationUnit - fraction) + upper * fraction +
                                   tessellationUnit / 2) / tessellationUnit;
        edge.points[i] = position;
        edge.points[segments - i] = tessellationUnit - position;
    }
    return edge;
}

struct PatchSide {
    int segments;
    std::array<ClipVertex, fractionalOddLimit + 1> vertices;
};

using PatchRings = std::array<std::array<PatchSide, 3>, 2>;

constexpr auto edgeInsertionRanks = [] {
    std::array<int, (fractionalOddLimit + 1) / 2> ranks{};
    for (unsigned i = 1; i < ranks.size(); ++i) {
        const int level = std::countr_zero(i);
        ranks[i] = (int(ranks.size()) >> (level + 1)) + int(i >> (level + 1));
    }
    return ranks;
}();

template<typename Transform, typename Triangle>
void subdividePatch(PatchRings &rings, const std::array<ClipVertex, 3> &corners,
    const std::array<float, 3> &factors, float insideFactor, Transform transform, Triangle triangle)
{
    auto *outer = &rings[0];
    auto *inner = &rings[1];
    for (int side = 0; side < 3; ++side) {
        const auto edge = fractionalOddEdge(factors[side]);
        auto &span = (*outer)[side];
        span.segments = edge.segments;
        const auto &a = corners[side];
        const auto &b = corners[(side + 1) % 3];
        span.vertices[0] = a;
        span.vertices[edge.segments] = b;
        for (int i = 1; i < edge.segments; ++i) {
            const float t = float(edge.points[i]) / tessellationUnit;
            span.vertices[i] = transform(interpolate(a.local, b.local, a.local, 1 - t, t, 0));
        }
    }

    const float minimumInside = *std::ranges::max_element(factors) > 1 + 0.5f / tessellationUnit ?
        1 + 1.0f / tessellationUnit : 1;
    const auto inside = fractionalOddEdge(std::max(insideFactor, minimumInside));
    for (int ring = 1; ring <= inside.segments / 2; ++ring) {
        // Move the edge points into the next barycentric ring using the same fixed grid.
        const unsigned inset = (inside.points[ring] * (2 * tessellationUnit / 3) +
                                tessellationUnit / 2) / tessellationUnit;
        const unsigned halfInset = (inset + 1) / 2;
        const int segments = inside.segments - 2 * ring;
        for (int side = 0; side < 3; ++side) {
            const auto &a = corners[side].local;
            const auto &b = corners[(side + 1) % 3].local;
            const auto &c = corners[(side + 2) % 3].local;
            auto &span = (*inner)[side];
            span.segments = segments;
            for (int i = 0; i < segments; ++i) {
                const unsigned t = inside.points[ring + i];
                const unsigned alongA = side == 2 ? tessellationUnit - inset - (t - halfInset) :
                    tessellationUnit - t - halfInset;
                const unsigned alongB = tessellationUnit - alongA - inset;
                span.vertices[i] = transform(interpolate(a, b, c, float(alongA) / tessellationUnit,
                    float(alongB) / tessellationUnit, float(inset) / tessellationUnit));
            }
        }
        for (int side = 0; side < 3; ++side) {
            const auto &outside = (*outer)[side];
            auto &span = (*inner)[side];
            span.vertices[segments] = (*inner)[(side + 1) % 3].vertices[0];
            int edgeIndex = 0, ringIndex = 0;
            const auto advanceEdge = [&] {
                triangle(outside.vertices[edgeIndex], outside.vertices[edgeIndex + 1], span.vertices[ringIndex]);
                ++edgeIndex;
            };
            const auto advanceRing = [&] {
                triangle(outside.vertices[edgeIndex], span.vertices[ringIndex + 1], span.vertices[ringIndex]);
                ++ringIndex;
            };
            if (ring == 1) {
                // The first strip joins independently tessellated edges in vertex insertion order.
                const int edgeHalf = outside.segments / 2;
                const int ringHalf = segments / 2 + 1;
                if (edgeHalf > 0)
                    advanceEdge();
                for (std::size_t i = 1; i < edgeInsertionRanks.size(); ++i) {
                    if (edgeInsertionRanks[i] < ringHalf)
                        advanceRing();
                    if (edgeInsertionRanks[i] < edgeHalf)
                        advanceEdge();
                }
                advanceRing();
                advanceEdge();
                for (std::size_t i = edgeInsertionRanks.size() - 1; i > 0; --i) {
                    if (edgeInsertionRanks[i] < edgeHalf)
                        advanceEdge();
                    if (edgeInsertionRanks[i] < ringHalf)
                        advanceRing();
                }
                if (edgeHalf > 0)
                    advanceEdge();
            } else {
                // Subsequent strips share a spacing pattern, with diagonals mirrored about the middle.
                advanceEdge();
                const int middle = (segments + 1) / 2;
                for (int i = 0; i < middle; ++i) {
                    advanceRing();
                    advanceEdge();
                }
                for (int i = middle; i < segments; ++i) {
                    advanceEdge();
                    advanceRing();
                }
                advanceEdge();
            }
        }
        std::swap(outer, inner);
    }
    triangle((*outer)[0].vertices[0], (*outer)[1].vertices[0], (*outer)[2].vertices[0]);
}

template<typename Draw>
void drawMesh(QSize viewport, const Mesh &mesh, const Camera &camera, const Pose &pose,
    const QImage &height, const PreviewSettings &settings, float displacementScale, bool interactive, bool frame,
    Vec lightPosition, Vec illumination, bool topProjection, const std::atomic_bool *cancel, const Draw &draw)
{
    if (previewCancelled(cancel))
        return;
    const float focal = Camera::focalLength(viewport);
    const HeightSampler sampleHeight(height);
    const auto transform = [&](const Vertex &vertex) {
        float displacement = 0;
        if (displacementScale != 0) {
            float value = sampleHeight(uvTransform(vertex.uv, settings));
            if (pose.projection.top) {
                const float top = sampleHeight(projectionUv(vertex.position, settings));
                const float blend = smoothstep(0.25f, 0.75f, std::abs(vertex.normal.y() * 0.8f));
                value = std::lerp(value, top, blend);
            }
            displacement = (value - pose.projection.displacementOffset) * displacementScale;
        }
        const Vec position = pose.position(vertex.position + vertex.normal * displacement);
        const Vec normal = pose.normal(vertex.normal);
        const Vec tangent = pose.position(vertex.tangent).normalized();
        const TangentFrame basis{tangent, Vec::crossProduct(normal, tangent) * vertex.handedness, normal};
        ProjectionTangents top;
        if (topProjection) {
            // Unity builds this basis at each tessellated vertex and interpolates its columns.
            const Vec local = std::abs(vertex.normal.z()) == 1 ? Vec(1, 0, 0) :
                Vec(-vertex.normal.y(), vertex.normal.x(), 0).normalized();
            top.tangent = pose.position(local).normalized();
            top.bitangent = Vec::crossProduct(normal, top.tangent).normalized();
        }
        const Vec vertexLight = frame ? vertexPointLight(position, normal, lightPosition, illumination) : Vec();
        ClipVertex result{position - camera.position, vertex, basis, top, vertexLight};
        if (result.cameraRelative.z() >= Camera::nearClip)
            projectVertex(result, viewport, focal, camera.jitter);
        return result;
    };

    const auto triangle = [&](const ClipVertex &a, const ClipVertex &b, const ClipVertex &c) {
        projectTriangle(viewport, a, b, c, focal, camera.jitter, frame, draw);
    };

    struct SurfaceVertex {
        ClipVertex displaced;
        Vec base;
        unsigned outside;
    };
    const bool subdivide = topProjection || (displacementScale != 0 && !height.isNull());
    float displacementBound = 0;
    if (subdivide && displacementScale != 0) {
        const float offset = pose.projection.displacementOffset;
        const float heightBound = height.isNull() ? std::abs(flatHeight - offset) :
            std::max(std::abs(offset), std::abs(1 - offset));
        float normalLengthSquared = 0;
        for (const auto &vertex : mesh.vertices)
            normalLengthSquared = std::max(normalLengthSquared, vertex.normal.lengthSquared());
        const float scale = std::max({std::abs(pose.scale.x()), std::abs(pose.scale.y()), std::abs(pose.scale.z())});
        displacementBound = heightBound * std::abs(displacementScale) * scale * std::sqrt(normalLengthSquared);
    }

    const float halfWidth = viewport.width() * 0.5f, halfHeight = viewport.height() * 0.5f;
    const std::array<Vec, 6> clipPlanes = {{
        {focal, 0, halfWidth + camera.jitter.x()}, {-focal, 0, halfWidth - camera.jitter.x()},
        {0, -focal, halfHeight + camera.jitter.y()}, {0, focal, halfHeight - camera.jitter.y()},
        {0, 0, 1}, {0, 0, -1}
    }};
    std::array<float, 6> clipDistance = {0, 0, 0, 0, Camera::nearClip, -Camera::farClip};
    for (std::size_t i = 0; i < clipPlanes.size(); ++i)
        clipDistance[i] -= displacementBound * clipPlanes[i].length();

    std::vector<SurfaceVertex> vertices;
    vertices.reserve(mesh.vertices.size());
    for (const auto &vertex : mesh.vertices) {
        Vec base;
        unsigned outside = 0;
        if (subdivide) {
            base = pose.position(vertex.position) - camera.position;
            for (std::size_t i = 0; i < clipPlanes.size(); ++i) {
                if (Vec::dotProduct(base, clipPlanes[i]) < clipDistance[i])
                    outside |= 1U << i;
            }
        }
        const auto displaced = transform(vertex);
        vertices.push_back({displaced, base, outside});
    }

    const auto indices = std::span(mesh.indices);
    const float maxFactor = interactive ? 3 : fractionalOddLimit;
    const float tessellationScale = viewport.height() / displacementEdgePixels;
    const auto edgeFactor = [&](Vec a, Vec b) {
        return std::max(1.0f, (a - b).length() * tessellationScale / std::max(0.001f, ((a + b) * 0.5f).length()));
    };
    std::optional<PatchRings> rings;
    if (subdivide)
        rings.emplace();
    for (std::size_t i = 0; i < indices.size(); i += 3) {
        if (previewCancelled(cancel))
            return;
        const auto &a = vertices[indices[i]];
        const auto &b = vertices[indices[i + 1]];
        const auto &c = vertices[indices[i + 2]];
        if (subdivide) {
            // A patch outside a common plane stays outside even at maximum displacement.
            if (a.outside & b.outside & c.outside)
                continue;
            const float ab = edgeFactor(a.base, b.base), bc = edgeFactor(b.base, c.base), ca = edgeFactor(c.base, a.base);
            if (ab > 1 || bc > 1 || ca > 1) {
                subdividePatch(*rings, {a.displaced, b.displaced, c.displaced},
                    {std::min(ab, maxFactor), std::min(bc, maxFactor), std::min(ca, maxFactor)},
                    std::min((ab + bc + ca) / 3, maxFactor), transform, triangle);
                continue;
            }
        }
        triangle(a.displaced, b.displaced, c.displaced);
    }
}

template<typename Transform, typename Draw>
void projectSphere(QSize viewport, float focal, Uv jitter, bool backFaces, const Transform &transform, const Draw &draw)
{
    const auto &mesh = sceneSphereMesh();
    std::vector<ClipVertex> vertices;
    vertices.reserve(mesh.vertices.size());
    for (const auto &source : mesh.vertices) {
        auto vertex = transform(source);
        if (vertex.cameraRelative.z() >= Camera::nearClip)
            projectVertex(vertex, viewport, focal, jitter);
        vertices.push_back(vertex);
    }
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3)
        projectTriangle(viewport, vertices[mesh.indices[i]], vertices[mesh.indices[i + (backFaces ? 2 : 1)]],
            vertices[mesh.indices[i + (backFaces ? 1 : 2)]], focal, jitter, false, draw);
}

template<typename Draw>
void drawSphere(QSize viewport, const Camera &camera, Vec position, QQuaternion orientation, float scale,
    SurfaceKind kind, const Draw &draw)
{
    const auto center = position - camera.position;
    const auto transform = [&](const Vertex &source) {
        ClipVertex vertex{};
        vertex.basis.normal = orientation.rotatedVector(source.normal);
        vertex.cameraRelative = center + orientation.rotatedVector(source.position * scale);
        return vertex;
    };
    projectSphere(viewport, Camera::focalLength(viewport), camera.jitter, kind == SurfaceKind::Backdrop, transform,
        [&](const auto &a, const auto &b, const auto &c, float area, bool) { draw(a, b, c, area, kind); });
}

template<typename Draw>
void drawScene(QSize viewport, View view, const Camera &camera, const Pose &pose,
    const QImage &height, const PreviewSettings &settings, bool interactive, bool topProjection,
    Vec lightPosition, Vec illumination, QQuaternion lightOrientation, const std::atomic_bool *cancel, const Draw &draw)
{
    if (!previewCancelled(cancel) && lightMarkerInView(viewport, camera, lightPosition))
        drawSphere(viewport, camera, lightPosition, lightOrientation, 1, SurfaceKind::Light, draw);
    const auto drawSurface = [&](const auto &a, const auto &b, const auto &c, float area, bool frame) {
        draw(a, b, c, area, frame ? SurfaceKind::Frame : SurfaceKind::Model);
    };
    if (view == View::Plane || view == View::Texture) {
        const auto frame = planeFramePose(view, pose, settings);
        drawMesh(viewport, previewMesh(view, true), camera, frame, {}, settings, 0, interactive, true,
            lightPosition, illumination, false, cancel, drawSurface);
    }
    drawMesh(viewport, previewMesh(view), camera, pose, height, settings, displacementScale(view, settings),
        interactive, false, {}, {}, topProjection, cancel, drawSurface);
    if (!previewCancelled(cancel))
        drawSphere(viewport, camera, skyCenter, {}, skyRadius, SurfaceKind::Backdrop, draw);
}

} // namespace

Rotation Rotation::fromAngles(float yaw, float pitch)
{
    return {std::cos(yaw), std::sin(yaw), std::cos(pitch), std::sin(pitch)};
}

Vec Rotation::forward(Vec v) const
{
    const float y = v.y() * cx - v.z() * sx;
    const float z = v.z() * cx + v.y() * sx;
    return {v.x() * cy + z * sy, y, z * cy - v.x() * sy};
}

Vec Rotation::inverse(Vec v) const
{
    const float x = v.x() * cy - v.z() * sy;
    const float z = v.z() * cy + v.x() * sy;
    return {x, v.y() * cx + z * sx, z * cx - v.y() * sx};
}

float Camera::focalLength(QSize viewport)
{
    return viewport.height() * 0.8660254038f;  // Vertical field of view of 60 degrees.
}

Vec Camera::ray(QSize viewport, Uv pixel) const
{
    const float focal = focalLength(viewport);
    pixel -= jitter;
    return {(pixel.x() - viewport.width() * 0.5f) / focal, (viewport.height() * 0.5f - pixel.y()) / focal, 1};
}

Vec Pose::position(Vec point) const
{
    return direction({point.x() * scale.x(), point.y() * scale.y(), point.z() * scale.z()});
}

Vec Pose::direction(Vec vector) const
{
    return rotation.forward(authored.forward(vector));
}

Vec Pose::normal(Vec vector) const
{
    return direction({vector.x() / scale.x(), vector.y() / scale.y(), vector.z() / scale.z()}).normalized();
}

const Fragment &Raster::pixel(int x, int y) const
{
    return fragments[std::size_t(y) * size.width() + x];
}

Pose modelPose(View view, Rotation rotation, float textureAspect, std::optional<SurfaceProjection> projection)
{
    constexpr float pi = std::numbers::pi_v<float>;
    const bool flat = view == View::Plane || view == View::Texture;
    const float authoredYaw = view == View::Cube ? -0.5f * pi : pi;
    const float x = flat ? std::sqrt(textureAspect) : view == View::Sphere ? 1.2f : 1;
    const Vec scale = flat ? Vec(x, 1 / x, 1) : Vec(x, x, x);
    return {rotation, Rotation::fromAngles(authoredYaw, 0), scale,
        projection.value_or(flat ? SurfaceProjection{} : SurfaceProjection{0.25f, true})};
}

Vec initialLightEulerDegrees()
{
    static const Vec rotation = QQuaternion(0.88111955f, 0.27781594f, -0.36497170f, 0.11507514f).toEulerAngles();
    return rotation;
}

QQuaternion lightRotation(Uv orbit)
{
    constexpr float degrees = 180 / std::numbers::pi_v<float>;
    const Vec angles = initialLightEulerDegrees() + Vec(orbit.y() * degrees, orbit.x() * degrees, 0);
    return QQuaternion::fromEulerAngles(angles);
}

Vec lightPosition(Uv orbit)
{
    return lightRotation(orbit).rotatedVector({0, 0, -20});
}

const Mesh &sceneSphereMesh()
{
    static const auto sphere = [] {
        auto mesh = loadMesh("scene-sphere");
        // Normalize the shared mesh to the light marker's unit radius.
        for (auto &vertex : mesh.vertices)
            vertex.position *= 2;
        return mesh;
    }();
    return sphere;
}

std::vector<FaceUv> captureProbeCoordinates(int side)
{
    const QSize size(side, side);
    const auto faceTexels = std::size_t(side) * side;
    std::vector<FaceUv> directions(faceTexels * cubeFaceCount);
    rows(QSize(side * side, cubeFaceCount), [&](int face) {
        auto *output = directions.data() + face * faceTexels;
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                output[std::size_t(y) * side + x] = {face, texelDirection(x, side), texelDirection(y, side)};

        // Each probe view looks outward from the center of the scene sphere with a 90-degree field of view.
        const Vec forward = faceDirection(face, 0, 0);
        const Vec right = faceDirection(face, 1, 0) - forward;
        const Vec up = forward - faceDirection(face, 0, 1);
        const auto transform = [&](const Vertex &source) {
            const auto position = source.position * skyRadius;
            ClipVertex vertex{};
            vertex.cameraRelative = {Vec::dotProduct(position, right), Vec::dotProduct(position, up),
                Vec::dotProduct(position, forward)};
            vertex.basis.normal = source.normal;
            return vertex;
        };
        projectSphere(size, side * 0.5f, {}, true, transform,
            [&](const ClipVertex &a, const ClipVertex &b, const ClipVertex &c, float, bool) {
                const TriangleCoverage coverage(a.screen, b.screen, c.screen);
                const Vec na = a.basis.normal * a.reciprocalDepth;
                const Vec nb = b.basis.normal * b.reciprocalDepth;
                const Vec nc = c.basis.normal * c.reciprocalDepth;
                coverage.scan(size, {0.5f, 0.5f}, [&](std::size_t i, float wa, float wb, float wc) {
                    // Normalizing cancels the shared perspective divisor.
                    output[i] = cubeUv((na * wa + nb * wb + nc * wc).normalized());
                }, nullptr);
            });
    });
    return directions;
}

bool lightMarkerInView(QSize viewport, const Camera &camera, Vec light)
{
    if (viewport.isEmpty())
        return false;
    const Vec center = light - camera.position;
    if (center.z() + 1 <= Camera::nearClip || center.z() - 1 >= Camera::farClip)
        return false;
    const float focal = Camera::focalLength(viewport);
    const float right = (viewport.width() * 0.5f + std::abs(camera.jitter.x())) / focal;
    const float top = (viewport.height() * 0.5f + std::abs(camera.jitter.y())) / focal;
    return std::abs(center.x()) <= center.z() * right + std::hypot(1.0f, right) &&
        std::abs(center.y()) <= center.z() * top + std::hypot(1.0f, top);
}

float displacementScale(View view, const PreviewSettings &settings)
{
    return view == View::Texture ? 0 : settings.parallax / settings.tilingX;
}

Pose planeFramePose(View view, const Pose &plane, const PreviewSettings &settings)
{
    auto frame = plane;
    frame.scale.setZ(plane.scale.z() + displacementScale(view, settings));
    frame.projection = {};
    return frame;
}

std::optional<float> autofocusDepth(QSize viewport, const Camera &camera, View view, const Pose &pose, Vec light)
{
    if (viewport.isEmpty())
        return {};
    const auto &collider = focusCollider(view);
    const auto &vertices = collider.mesh.vertices;
    const auto toLocal = [&](Vec world) {
        const Vec axes = pose.authored.inverse(pose.rotation.inverse(world));
        return Vec(axes.x() / pose.scale.x(), axes.y() / pose.scale.y(), axes.z() / pose.scale.z());
    };
    const auto raycast = [&](Vec origin, Vec direction) -> std::optional<float> {
        constexpr float range = 100;
        float nearest = range;
        const Vec fromLight = origin - light;
        const float towardLight = Vec::dotProduct(fromLight, direction);
        const float lightDiscriminant = towardLight * towardLight - fromLight.lengthSquared() + 1;
        if (lightDiscriminant >= 0) {
            const float distance = -towardLight - std::sqrt(lightDiscriminant);
            if (distance >= 0)
                nearest = std::min(nearest, distance);
        }

        const Vec local = toLocal(origin);
        const Vec ray = toLocal(direction);
        if (collider.bounds.intersects(local, ray, nearest)) {
            for (const auto &[bounds, indices] : collider.batches) {
                if (!bounds.intersects(local, ray, nearest))
                    continue;
                for (std::size_t i = 0; i < indices.size(); i += 3) {
                    const Vec a = vertices[indices[i]].position;
                    const Vec ab = vertices[indices[i + 1]].position - a;
                    const Vec ac = vertices[indices[i + 2]].position - a;
                    const Vec across = Vec::crossProduct(ray, ac);
                    const float determinant = Vec::dotProduct(ab, across);
                    if (determinant <= 0.00000001f)
                        continue;
                    const Vec fromA = local - a;
                    const float u = Vec::dotProduct(fromA, across);
                    if (u < 0 || u > determinant)
                        continue;
                    const Vec along = Vec::crossProduct(fromA, ab);
                    const float v = Vec::dotProduct(ray, along);
                    if (v < 0 || u + v > determinant)
                        continue;
                    const float distance = Vec::dotProduct(ac, along) / determinant;
                    if (distance >= 0)
                        nearest = std::min(nearest, distance);
                }
            }
        }
        return nearest < range ? std::optional<float>(nearest) : std::nullopt;
    };

    // The original traces an integer grid from the lower left and measures camera-space depth.
    const Camera unjittered{camera.position};
    const int stepX = viewport.width() / 10;
    const int stepY = viewport.height() / 10;
    float total = 0;
    int hits = 0;
    for (int y = 0; y <= 10; ++y) {
        for (int x = 0; x <= 10; ++x) {
            const Vec ray = unjittered.ray(viewport, Uv(x * stepX, viewport.height() - y * stepY)).normalized();
            const Vec origin = unjittered.position + ray * (Camera::nearClip / ray.z());
            if (const auto distance = raycast(origin, ray)) {
                total += Camera::nearClip + *distance * ray.z();
                ++hits;
            }
        }
    }
    return hits ? std::optional<float>(total / hits) : std::nullopt;
}

const Mesh &previewMesh(View view, bool frame)
{
    if (frame) {
        static const auto box = loadMesh("frame");
        return box;
    }
    return surfaceMesh(view);
}

std::optional<Uv> textureUvAt(QSize viewport, const Camera &camera, const Pose &pose, Uv pixel, std::optional<Vec> light)
{
    static const auto plane = [] {
        const auto &vertices = previewMesh(View::Texture).vertices;
        const auto point = [&](Uv uv) {
            const auto vertex = std::ranges::find_if(vertices, [&](const auto &v) { return v.uv == uv; });
            if (vertex == vertices.end())
                throw Error("The preview plane is missing a texture corner.");
            return vertex->position;
        };
        return std::array{point({0, 0}), point({1, 0}), point({0, 1})};
    }();
    const Vec origin = pose.position(plane[0]);
    const Vec horizontal = pose.position(plane[1] - plane[0]);
    const Vec vertical = pose.position(plane[2] - plane[0]);
    const Vec normal = Vec::crossProduct(horizontal, vertical);
    const Vec ray = camera.ray(viewport, pixel);
    const float denominator = Vec::dotProduct(ray, normal);
    if (!(denominator > 1e-5f))
        return {};
    const float distance = Vec::dotProduct(origin - camera.position, normal) / denominator;
    if (distance < Camera::nearClip)
        return {};
    const Vec hit = camera.position + ray * distance - origin;
    const float u = Vec::dotProduct(hit, horizontal) / horizontal.lengthSquared();
    const float v = 1 - Vec::dotProduct(hit, vertical) / vertical.lengthSquared();
    if (!(u >= 0 && u <= 1 && v >= 0 && v <= 1))
        return {};
    if (light) {
        // The light marker has a sphere collider, so it can intercept the ray before the plane.
        const Vec center = *light - camera.position;
        const float along = Vec::dotProduct(ray, center);
        const float squared = ray.lengthSquared();
        const float discriminant = along * along - squared * (center.lengthSquared() - 1);
        if (discriminant >= 0) {
            const float nearest = (along - std::sqrt(discriminant)) / squared;
            if (nearest >= Camera::nearClip && nearest < distance)
                return {};
        }
    }
    return Uv(u, v);
}

Uv uvTransform(Uv uv, const PreviewSettings &settings)
{
    return {uv.x() * settings.tilingX + settings.offsetX,
        1 - (uv.y() * settings.tilingY + settings.offsetY)};
}

Uv projectionUv(Vec position, const PreviewSettings &settings)
{
    const float u = position.x() * settings.tilingX * 0.14f + settings.offsetX + 0.5f;
    const float v = position.z() * settings.tilingY * 0.14f + settings.offsetY + 0.5f;
    return {u, 1 - v};
}

float heightSample(const QImage &height, Uv uv)
{
    return HeightSampler(height)(uv);
}

float smoothstep(float low, float high, float value)
{
    const float t = std::clamp((value - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}

void rasterize(Raster &target, QSize viewport, View view, const Camera &camera, const Pose &pose,
    const QImage &height, const PreviewSettings &settings, bool interactive, bool textureMipmaps,
    Vec lightPosition, Vec illumination, const std::atomic_bool *cancel, QQuaternion lightOrientation)
{
    target.size = viewport;
    target.fragments.resize(std::size_t(viewport.width()) * viewport.height());
    const bool filterMaps = view != View::Texture || textureMipmaps;
    const bool topProjection = view != View::Texture && pose.projection.top;
    if (filterMaps)
        target.gradients.resize(target.fragments.size());
    else
        target.gradients = std::vector<TextureGradients>{};
    if (topProjection)
        target.projectionTangents.resize(target.fragments.size());
    else
        target.projectionTangents = std::vector<ProjectionTangents>{};
    for (auto &pixel : target.fragments)
        pixel.reciprocalDepth = 0;

    const auto draw = [&](const ClipVertex &a, const ClipVertex &b, const ClipVertex &c, float area, SurfaceKind kind) {
        std::optional<ProjectedTriangle> triangle;
        const TriangleCoverage coverage(a.screen, b.screen, c.screen);
        coverage.scan(viewport, {0.5f, 0.5f},
            [&](std::size_t i, float w0, float w1, float w2) {
                const float ai = w0 * a.reciprocalDepth, bi = w1 * b.reciprocalDepth, ci = w2 * c.reciprocalDepth;
                const float depth = ai + bi + ci;
                if (depth <= std::max(std::abs(target.fragments[i].reciprocalDepth), farReciprocalDepth))
                    return;
                if (!triangle)
                    triangle = prepareTriangle(a, b, c, area, kind, filterMaps, topProjection);
                const auto sample = triangle->attributes(ai, bi, ci, depth, depth);
                target.fragments[i] = sample.surface;
                if (triangle->filterMaps)
                    target.gradients[i] = sample.gradients;
                if (triangle->topProjection)
                    target.projectionTangents[i] = sample.projectionTangents;
            }, cancel);
    };
    drawScene(viewport, view, camera, pose, height, settings, interactive, topProjection, lightPosition, illumination,
        lightOrientation, cancel, draw);
}

SpatialRaster::SpatialRaster(QSize viewport, View view, const Camera &camera, const Pose &pose, const QImage &height,
    const PreviewSettings &settings, bool interactive, bool textureMipmaps, Vec lightPosition, Vec illumination,
    const std::atomic_bool *cancel, QQuaternion lightOrientation)
    : pixels_(std::size_t(viewport.width()) * viewport.height())
{
    const bool filterMaps = view != View::Texture || textureMipmaps;
    const bool topProjection = view != View::Texture && pose.projection.top;
    const auto draw = [&](const ClipVertex &a, const ClipVertex &b, const ClipVertex &c, float area, SurfaceKind kind) {
        const TriangleCoverage coverage(a.screen, b.screen, c.screen);
        const auto id = quint32(triangles_.size() + 1);
        bool hits = false;
        for (int s = 0; s < previewSpatialSamples; ++s) {
            const Uv sample = Uv(0.5f, 0.5f) + spatialSampleOffsets[s];
            coverage.scan(viewport, sample,
                [&](std::size_t i, float w0, float w1, float w2) {
                    const float depth = w0 * a.reciprocalDepth + w1 * b.reciprocalDepth + w2 * c.reciprocalDepth;
                    auto &previous = pixels_[i][s];
                    if (depth > std::max(previous.reciprocalDepth, farReciprocalDepth)) {
                        previous = {id, depth};
                        hits = true;
                    }
                }, cancel);
        }
        if (hits)
            triangles_.push_back(prepareTriangle(a, b, c, area, kind, filterMaps, topProjection));
    };
    drawScene(viewport, view, camera, pose, height, settings, interactive, topProjection, lightPosition, illumination,
        lightOrientation, cancel, draw);
}

SpatialRaster::~SpatialRaster() = default;

SampleAttributes SpatialRaster::attributes(const Sample &sample, Uv pixelCenter, Uv sampleOffset) const
{
    if (sample.triangle == 0)
        return {};
    const auto &triangle = triangles_[sample.triangle - 1];
    const auto &a = triangle.a, &b = triangle.b, &c = triangle.c;
    const auto weights = [&](Uv point) {
        const float w0 = edge(b.point, c.point, point) / triangle.area;
        const float w1 = edge(c.point, a.point, point) / triangle.area;
        return std::array{w0 * a.reciprocalDepth, w1 * b.reciprocalDepth, (1 - w0 - w1) * c.reciprocalDepth};
    };
    const auto [ai, bi, ci] = weights(pixelCenter);
    const float depth = ai + bi + ci;
    if (depth > 0)
        return triangle.attributes(ai, bi, ci, depth, sample.reciprocalDepth);

    // A near-clipped primitive can have no finite extrapolation at the pixel center.
    const auto [sa, sb, sc] = weights(pixelCenter + sampleOffset);
    const float depthAtSample = sa + sb + sc;
    const float fallbackDepth = depthAtSample > 0 ? depthAtSample : sample.reciprocalDepth;
    auto attributes = triangle.attributes(sa, sb, sc, fallbackDepth, sample.reciprocalDepth);
    attributes.atPixelCenter = false;
    return attributes;
}

} // namespace materialize::preview_geometry
