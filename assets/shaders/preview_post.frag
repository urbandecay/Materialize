// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) out vec4 result;

// The render target and masks use top-down rows to match the desktop image.
uniform vec2 targetSize;
uniform sampler2D source;
uniform sampler2D auxiliary;
uniform sampler2D noiseMap;
uniform sampler2D dirtMap;
uniform sampler2D vignetteMap;
uniform sampler2D flareImage;
uniform sampler2D exposureData;
uniform int pass;
uniform bool halfPrecision;
uniform bool useGpuExposure;
uniform bool hasPreviousAverage;
uniform vec3 previousAverage;

uniform vec2 stride;
uniform float threshold;
uniform vec2 focusViewport;
uniform float focalDepth;
uniform float maxDistance;
uniform float maxBlur;
uniform float radius;
uniform float exposure;
uniform vec4 amount;
uniform int dirtMip;
uniform int vignetteMip;
uniform int packedExposureBytes;

vec3 mip(vec2 uv, bool thresholded)
{
    vec2 size = vec2(textureSize(source, 0));
    // Each axis uses only two snapped positions across the four taps.
    vec2 first = postSampleUv(uv, size);
    vec2 last = postSampleUv(uv + vec2(stride.x, -stride.y), size);
    vec3 a = textureLod(source, first, 0).rgb;
    vec3 b = textureLod(source, vec2(first.x, last.y), 0).rgb;
    vec3 c = textureLod(source, vec2(last.x, first.y), 0).rgb;
    vec3 d = textureLod(source, last, 0).rgb;
    if (thresholded) {
        float cutoff = useGpuExposure ? texelFetch(exposureData, ivec2(1, 0), 0).g : threshold;
        return (max(a - cutoff, vec3(0)) + max(b - cutoff, vec3(0)) +
            max(c - cutoff, vec3(0)) + max(d - cutoff, vec3(0))) * 0.25;
    }
    return limitHdr((a + b + c + d) * 0.25);
}

vec3 blur(vec2 uv)
{
    const float weights[7] = float[](0.1438749, 0.1367508, 0.1167897, 0.08794503,
        0.05592986, 0.02708518, 0.007124048);
    vec3 color = fma(samplePost(source, uv).rgb, vec3(weights[0]),
        samplePost(source, fma(stride, vec2(1), uv)).rgb * weights[1]);
    for (int i = 2; i < weights.length(); ++i)
        color = fma(samplePost(source, fma(stride, vec2(i), uv)).rgb, vec3(weights[i]), color);
    for (int i = 1; i < weights.length(); ++i)
        color = fma(samplePost(source, fma(-stride, vec2(i), uv)).rgb, vec3(weights[i]), color);
    return color;
}

vec3 ghosts(vec2 uv)
{
    const float scales[7] = float[](0.6, 0.8, 2.0, 6.0, -3.0, -1.0, -0.5);
    const vec3 tints[7] = vec3[](vec3(0.1, 0.3, 1), vec3(0.7, 0.21, 0.07),
        vec3(0.49, 0.07, 0.7), vec3(0.1, 0.9, 1), vec3(0.1, 0.9, 0.2), vec3(0.7, 0.35, 0.21),
        vec3(0.3, 0.5, 1));
    vec3 color = vec3(0);
    for (int i = 0; i < scales.length(); ++i) {
        vec2 at = vec2(0.5) + (uv - vec2(0.5)) * scales[i];
        vec3 value = samplePost(source, at).rgb * tints[i];
        if (i >= 2 && i <= 4)
            value *= samplePost(auxiliary, at).rgb;
        color += value;
    }
    return color;
}

vec2 focusData(ivec2 pixel)
{
    float reciprocalDepth = texelFetch(source, pixel, 0).a;
    reciprocalDepth -= reciprocalDepth >= 8 ? 8 : reciprocalDepth >= 4 ? 4 : 0;
    float depth = reciprocalDepth > 0 ? 1.0 / reciprocalDepth : 1000;
    float delta = depth - focalDepth;
    float front = smoothstep(-maxDistance * 0.5, 0.0, delta);
    float back = 1 - smoothstep(0.0, maxDistance, delta);
    vec2 focus = vec2(sqrt(1 - front * back), clamp(delta / (maxDistance * 2) + 0.5, 0.0, 1.0));
    return unpackHalf2x16(packHalf2x16(focus));
}

vec3 defocus(ivec2 pixel)
{
    const vec2 corners[4] = vec2[](vec2(-1, -1), vec2(-1, 1), vec2(1, 1), vec2(1, -1));
    vec2 origin = texelFetch(auxiliary, pixel, 0).rg;
    float originWeight = smoothstep(radius * 0.5, radius, origin.x * maxBlur);
    float jitter = texelFetch(noiseMap, pixel, 0).r;
    float depthWeight = sqrt(radius / 16);
    precise vec2 uv = vec2(gl_FragCoord.x, targetSize.y - gl_FragCoord.y) * (vec2(1) / targetSize);
    precise vec2 pixelSize = vec2(1) / focusViewport;
    vec3 color = texelFetch(source, pixel, 0).rgb;
    float weights = 1;
    for (int i = 0; i < corners.length(); ++i) {
        precise vec2 delta = mix(corners[i], corners[(i + 1) % 4], jitter);
        precise vec2 tap = fma(delta * pixelSize, vec2(radius), uv);
        vec2 boundary = roundEven(tap * focusViewport);
        vec2 at = vec2(boundary.x, focusViewport.y - boundary.y) / focusViewport;
        vec2 nearby = samplePost(auxiliary, at).rg;
        float inFront = clamp((nearby.y - origin.y) * 100000, -1.0, 1.0);
        float nearbyWeight = smoothstep(radius * 0.5, radius, nearby.x * maxBlur);
        float sharedWeight = (1 - abs(originWeight - nearbyWeight)) * originWeight;
        float farther = mix(nearbyWeight, sharedWeight, max(0.0, inFront));
        float closer = mix(originWeight, sharedWeight, max(0.0, -inFront));
        float weight = clamp(mix(farther, closer, depthWeight), 0.0001, 1.0);
        color += samplePost(source, at).rgb * weight;
        weights += weight;
    }
    return color / weights;
}

vec3 compose(ivec2 pixel, vec2 uv)
{
    vec3 light = vec3(0);
    if (amount.x > 0)
        light += samplePost(auxiliary, uv).rgb * amount.x;
    if (amount.y > 0)
        light += samplePost(flareImage, uv).rgb * amount.y;
    if (amount.z > 0)
        light += light * samplePost(dirtMap, uv, dirtMip).rgb * amount.z;
    float scale = useGpuExposure ? texelFetch(exposureData, ivec2(1, 0), 0).r : exposure;
    vec3 color = texelFetch(source, pixel, 0).rgb * scale + light;
    if (amount.w > 0)
        color *= mix(vec3(1), samplePost(vignetteMap, uv, vignetteMip).rgb, amount.w);
    return color * (0.98 + texelFetch(noiseMap, pixel, 0).r * 0.04);
}

float exposureAlpha(ivec2 pixel)
{
    if (pixel.y != 0 || pixel.x >= packedExposureBytes)
        return 1.0;

    // Store the three reduced color values and the bloom threshold in the first row's alpha bytes.
    int value = pixel.x / 4;
    float component = value < 3 ? texelFetch(exposureData, ivec2(0, 0), 0)[value] :
        texelFetch(exposureData, ivec2(1, 0), 0).g;
    uint bits = floatBitsToUint(component);
    return float((bits >> (8 * (pixel.x % 4))) & 255u) / 255.0;
}

#ifdef PREVIEW_POST_EXPOSURE
vec2 updateExposure(vec3 sampleColor)
{
    // A fresh exposure sample advances one tick, with the same rounding as the CPU.
    precise vec3 average = sampleColor;
    if (hasPreviousAverage && any(notEqual(previousAverage, sampleColor)))
        average = previousAverage * 0.97 + sampleColor * 0.03;
    precise float luminance = max(0.0001, average.r * 0.2 + average.g * 0.5 + average.b * 0.3);
    precise float scale = (luminance + 0.1 * (0.3 - luminance)) / luminance;
    precise float cutoff = average.r * 0.3 + average.g * 0.5 + average.b * 0.2 + threshold;
    return vec2(scale, cutoff);
}
#endif

void main()
{
    vec2 uv = gl_FragCoord.xy / targetSize;
#ifdef PREVIEW_POST_EXPOSURE
    vec3 color = pass == 0 ? samplePost(source, uv).rgb : mip(halfPrecision ? uv : vec2(0.5), false);
    result = !halfPrecision && gl_FragCoord.x > 1.0 ? vec4(updateExposure(color), 0, 1) : vec4(color, 1);
#else
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    switch (pass) {
    case 1: result = vec4(mip(uv, false), 1); break;
    case 2: result = vec4(mip(uv, true), 1); break;
    case 3: result = vec4(blur(uv), 1); break;
    case 4: result = vec4(ghosts(uv), 1); break;
    case 5: result = vec4(focusData(pixel), 0, 1); break;
    case 6: result = vec4(defocus(pixel), 1); break;
    case 7: result = vec4(compose(pixel, uv), exposureAlpha(pixel)); break;
    }
#endif
    if (halfPrecision)
        result.rgb = roundHdr(result.rgb);
}
