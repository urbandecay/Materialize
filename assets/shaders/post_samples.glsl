// SPDX-License-Identifier: GPL-3.0-only
vec2 postTexel(vec2 uv, vec2 size)
{
    vec2 texel = uv * size - 0.5;
    return roundEven(texel * 256) * (1.0 / 256.0);
}

vec2 postSampleUv(vec2 uv, vec2 size)
{
    return (postTexel(uv, size) + 0.5) / size;
}

vec4 samplePost(sampler2D image, vec2 uv, int mipLevel)
{
    return textureLod(image, postSampleUv(uv, vec2(textureSize(image, mipLevel))), float(mipLevel));
}

vec4 samplePost(sampler2D image, vec2 uv)
{
    return samplePost(image, uv, 0);
}

vec3 limitHdr(vec3 color)
{
    return clamp(color, vec3(0.0001), vec3(100));
}
