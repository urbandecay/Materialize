// SPDX-License-Identifier: GPL-3.0-only

uniform vec4 diffuseMasks;
uniform vec4 diffuseSpots;
uniform vec3 diffuseLevels;
uniform int propertyView;
uniform int propertyIsolate;
uniform vec4 propertyParameters;
uniform float propertyBias;
uniform vec3 firstHsl, secondHsl;
uniform vec3 firstWeights, secondWeights;
uniform vec4 firstLevels, secondLevels;

vec3 textureHsl(vec3 color)
{
    float high = max(max(color.r, color.g), color.b);
    float low = min(min(color.r, color.g), color.b);
    float delta = high - low;
    float sum = high + low;
    float lightness = sum * 0.5;
    if (delta == 0)
        return vec3(0, 0, lightness);
    float saturation = delta / (lightness < 0.5 ? sum : 2 - high - low);
    vec3 offsets = fma(vec3(high) - color, vec3(1.0 / 6), vec3(delta * 0.5)) / delta;
    float hue;
    if (high == color.r)
        hue = offsets.b - offsets.g;
    else if (high == color.g)
        hue = 1.0 / 3 + offsets.r - offsets.b;
    else
        hue = 2.0 / 3 + offsets.g - offsets.r;
    if (hue < 0)
        hue += 1;
    else if (hue > 1)
        hue -= 1;
    return vec3(hue, saturation, lightness);
}

vec3 editDiffuse(vec3 source, vec3 detail, vec3 average)
{
    const vec3 luminanceWeights = vec3(0.3, 0.5, 0.2);
    float brightness = dot(source, luminanceWeights);
    float hot = diffuseSpots.x, dark = diffuseSpots.y;
    float highlights = smoothstep(1 - hot, 1 - hot + sqrt(hot) + 0.01, brightness);
    float darkMask = smoothstep(dark - sqrt(dark) - 0.01, dark, brightness);
    float spotMask = 1 - (1 - highlights) * darkMask;
    vec3 color = mix(source, average, spotMask) - average;
    float light = dot(color, luminanceWeights) * 2;
    float high = pow(clamp(light, 0.001, 0.99), diffuseMasks.x);
    float low = pow(clamp(-light, 0.001, 0.99), diffuseMasks.z);
    color += vec3(0.5);
    color = mix(color, color * (1 - diffuseMasks.y), high);
    color = mix(color, 1 - (1 - color) * (1 - diffuseMasks.w), low);

    float colorMask = 1 - clamp(high * diffuseMasks.y + low * diffuseMasks.w * 2 + spotMask, 0, 1);
    float overlayMask = clamp(2 * (1 - (1 - high * diffuseMasks.y) * (1 - low * diffuseMasks.w)) + 0.1, 0, 1);
    color = clamp(color * mix(vec3(1), 1 + (source - detail) * diffuseSpots.z, overlayMask), 0, 1);
    vec2 hueSat = textureHsl(source).xy;
    float lightness = (min(min(color.r, color.g), color.b) + max(max(color.r, color.g), color.b)) * 0.5;
    vec3 k = mod(vec3(0, 8, 4) + hueSat.x * 12, 12);
    vec3 restored = lightness - hueSat.y * min(lightness, 1 - lightness) * clamp(min(k - 3, 9 - k), -1, 1);
    color = mix(color, restored, diffuseSpots.w * colorMask);
    color = clamp((color - 0.5) * diffuseLevels.x + 0.5 + diffuseLevels.y, 0, 1);
    return clamp(mix(vec3(dot(color, luminanceWeights)), color, diffuseLevels.z), 0, 1);
}

float propertyMask(vec3 color, vec3 reference, vec3 weights, vec4 levels)
{
    if (levels.w == 0 || dot(weights, vec3(1)) == 0)
        return 0;
    vec3 difference = abs(color - reference);
    difference.x = 2 * min(difference.x, 1 - difference.x);
    float similarity = dot(1 - difference, weights);
    if (levels.x == levels.y)
        return similarity > levels.x ? 1 : 0;
    float t = clamp((similarity - levels.x) / (levels.y - levels.x), 0, 1);
    return t * t * (3 - 2 * t);
}

float editProperty(vec3 source, vec3 detail, vec3 filtered, float metal, bool preview)
{
    vec3 hsl = textureHsl(filtered);
    float first = propertyMask(hsl, firstHsl, firstWeights, firstLevels);
    float second = propertyMask(hsl, secondHsl, secondWeights, secondLevels);
    if (preview && propertyIsolate != 0)
        return propertyIsolate == 1 ? first : second;
    float value = mix(mix(propertyParameters.x, secondLevels.z, second), firstLevels.z, first);
    if (propertyView == 2)
        value = mix(value, propertyParameters.y, metal);
    float overlay = clamp(1 + dot(source - detail, vec3(0.3, 0.5, 0.2)) * propertyParameters.z, 0, 10);
    // The Windows player applies the Smoothness overlay before preview levels and after export levels.
    bool previewSmoothness = preview && propertyView == 2;
    if (previewSmoothness)
        value *= overlay;
    value = clamp((value - 0.5) * propertyParameters.w + 0.5 + propertyBias, 0, 1);
    return previewSmoothness ? value : clamp(value * overlay, 0, 1);
}

vec3 combineNormalBands(vec3 bands[7], float weights[7], float inverseWeightSum)
{
    precise vec3 total = fma(bands[0], vec3(weights[0]), bands[1] * weights[1]);
    for (int i = 2; i < 7; ++i)
        total = fma(bands[i], vec3(weights[i]), total);
    return total * inverseWeightSum;
}

vec3 shapeNormal(vec3 weighted, vec3 levels, bool directX)
{
    const float epsilon = 0.001;
    vec3 normal = weighted * 2 - 1;
    float combinedLength = length(normal);
    if (combinedLength == 0)
        return vec3(0);
    normal /= combinedLength;
    if (levels.x > 0) {
        vec3 angular = safeNormalize(vec3(normal.xy, epsilon)) * levels.y;
        angular.z = max(1 - levels.y, epsilon);
        normal = mix(normal, safeNormalize(angular), levels.x);
    }
    float strength = levels.z;
    // The Windows export pass writes black for an undefined zero-to-zero power.
    if (strength == 0 && normal.z <= 0)
        return vec3(0);
    float z = strength == 0 ? 1 : pow(clamp(normal.z, 0, 1), strength);
    normal = vec3(normal.xy * strength, z);
    float adjustedLength = length(normal);
    if (adjustedLength == 0)
        return vec3(0);
    normal /= adjustedLength;
    if (directX)
        normal.y = -normal.y;
    return normal * 0.5 + 0.5;
}

float edgeMultiplyAdd(float a, float b, float c)
{
    // Some drivers split float fma and lose the sign at the zero contrast threshold.
    precise double sum = double(a) * double(b) + double(c);
    return float(sum);
}

float combineEdgeBands(float bands[7], float weights[7], float inverseWeightSum)
{
    precise float total = bands[0] * weights[0] + bands[1] * weights[1];
    for (int i = 2; i < 7; ++i)
        total = edgeMultiplyAdd(bands[i], weights[i], total);
    return total * inverseWeightSum;
}

float shapeEdge(float weighted, vec4 shape, vec2 levels)
{
    float delta = fma(weighted, 2, -1);
    float magnitude = abs(delta);
    float pinched = shape.z == 1 ? magnitude : pow(magnitude, shape.z);
    bool isEdge = delta > 0;
    precise float shaped = fma(pinched * (isEdge ? shape.x : shape.y), isEdge ? 0.5 : -0.5, 0.5);
    const float contrastPivot = 0.5;
    float contrasted = edgeMultiplyAdd(shaped - contrastPivot, levels.x, contrastPivot);
    if (contrasted < 0)
        return 0;
    return clamp((shape.w == 1 ? contrasted : pow(contrasted, shape.w)) + levels.y, 0, 1);
}
