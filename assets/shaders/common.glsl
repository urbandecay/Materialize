// SPDX-License-Identifier: GPL-3.0-only
const float nearPlane = 0.3;
const float farPlane = 1000.0;
const float depthA = (farPlane + nearPlane) / (farPlane - nearPlane);
const float depthB = 2.0 * farPlane * nearPlane / (farPlane - nearPlane);
const float frameDepthBase = 4.0;
const float lightDepthBase = 8.0;

vec3 roundHdr(vec3 color)
{
    return vec3(unpackHalf2x16(packHalf2x16(color.rg)),
        unpackHalf2x16(packHalf2x16(vec2(color.b, 0))).x);
}

float clipDepth(float distance)
{
    return depthA * distance - depthB;
}

float windowDepth(float distance)
{
    return (clipDepth(distance) / distance) * 0.5 + 0.5;
}

vec3 safeNormalize(vec3 v)
{
    float lengthSquared = dot(v, v);
    return lengthSquared > 0.00000001 ? v * inversesqrt(lengthSquared) : vec3(0);
}

vec2 d3dLinearTexel(vec2 uv, ivec2 size)
{
    // Match the 16.8 texel coordinates used for Direct3D's linear filtering.
    precise vec2 texel = uv * vec2(size) - 0.5;
    return roundEven(texel * 256) / 256.0;
}

vec4 sampleBaseLevel(sampler2D image, vec2 uv)
{
    ivec2 size = textureSize(image, 0);
    vec2 texel = d3dLinearTexel(uv, size);
    return textureLod(image, (texel + 0.5) / vec2(size), 0);
}

struct TextureFootprint {
    float lod;
    int samples;
    vec2 stepUv;
};

TextureFootprint textureFootprint(vec2 dimensions, vec2 dx, vec2 dy, float anisotropy, float lastLevel)
{
    vec2 x = dx * dimensions, y = dy * dimensions;
    float xx = dot(x, x), yy = dot(y, y);
    if (xx + yy <= 1)
        return TextureFootprint(0, 1, vec2(0));

    float xy = dot(x, y);
    float separation = sqrt((xx - yy) * (xx - yy) + 4 * xy * xy);
    float major = sqrt((xx + yy + separation) * 0.5);
    if (!(major > 1) || isinf(major))
        return TextureFootprint(0, 1, vec2(0));

    float minor = abs(x.x * y.y - x.y * y.x) / major;
    float ratio = clamp(major / max(1.0, minor), 1, anisotropy);
    float lod = min(log2(major / ratio), lastLevel);
    int samples = int(ceil(ratio - 1e-4));
    if (samples == 1 || lod >= lastLevel)
        return TextureFootprint(lod, 1, vec2(0));

    vec2 direction = normalize(xx >= yy ? vec2(separation + xx - yy, 2 * xy) :
                                          vec2(2 * xy, separation + yy - xx));
    return TextureFootprint(lod, samples, (dx * direction.x + dy * direction.y) / samples);
}
