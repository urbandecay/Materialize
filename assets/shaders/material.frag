// SPDX-License-Identifier: GPL-3.0-only
in Surface {
    vec3 local;
    vec3 normal;
    mat3 basis;
    vec3 topTangent;
    vec3 topBitangent;
    vec2 uv;
    vec3 world;
    vec3 vertexLight;
    float distance;
} surface;

layout(location = 0) out vec4 hdr;

uniform sampler2D albedos;
uniform sampler2D normals;
uniform sampler2D appliedNormals;
uniform sampler2D metals;
uniform sampler2D gloss;
uniform sampler2D occlusion;
uniform sampler2D edges;
uniform sampler2D heights;
uniform sampler2D previewMap;
uniform sampler2D comparisonMap;
uniform sampler2D diffuseDetailMap;
uniform sampler2D diffuseAverageMap;
uniform samplerCube reflectionProbe;
uniform sampler2DArray normalBandsXY;
uniform sampler2DArray normalBandsZ;
uniform float manualAnisotropy;

uniform vec4 tiling;
uniform float metallicMultiplier;
uniform float smoothnessMultiplier;
uniform float edgePower;
uniform float occlusionPower;
uniform bool topProjection;
uniform bool hdrColor;
uniform bool splitView;
uniform bool edgeView;
uniform bool occlusionView;
uniform bool diffuseView;
uniform bool normalHeightView;
uniform bool diffuseHeightView;
uniform bool isolateHeightMask;
uniform vec4 heightLevels;
uniform float previewBandWeights[7];
uniform float heightBandContrasts[7];
uniform float inverseHeightWeightSum;
uniform bool previewHasFrequencyWeights;
uniform bool normalView;
uniform vec3 normalLevels;
uniform float inverseNormalWeightSum;
uniform vec4 edgeShape;
uniform vec2 edgeLevels;
uniform float inverseEdgeWeightSum;
uniform vec3 occlusionLevels;
uniform bool alignmentView;
uniform vec2 alignmentCorners[4];
uniform vec2 alignmentScale;
uniform int alignmentHighlight;
uniform float reveal;
uniform bool frame;
uniform bool flipNormalGreen;
uniform mat3 inverseEnvironment;
uniform vec3 cameraPosition;
uniform vec3 lightPosition;
uniform vec3 illumination;
uniform float vertexLightAttenuation;
#ifdef MATERIAL_DEFAULT_PROPERTIES
uniform vec4 propertyDefaults;
#endif

struct Maps {
    vec3 albedo;
    vec3 normal;
    float metallic;
    float smoothness;
    float ao;
    float edge;
};

vec2 tiledUv(vec2 uv)
{
    vec2 transformed = uv * tiling.xy + tiling.zw;
    return vec2(transformed.x, 1 - transformed.y);
}

vec4 sampleMaterial(sampler2D map, vec2 uv, vec2 dx, vec2 dy)
{
    int levels = textureQueryLevels(map);
    if (levels <= 1)
        return sampleBaseLevel(map, uv);
    if (manualAnisotropy == 0)
        return textureGrad(map, uv, dx, dy);

    // Match the software preview's footprint on drivers with a lower anisotropy limit.
    TextureFootprint footprint = textureFootprint(vec2(textureSize(map, 0)), dx, dy,
        manualAnisotropy, float(levels - 1));
    vec2 tapUv = uv - footprint.stepUv * (0.5 * (footprint.samples - 1));
    vec4 sum = textureLod(map, tapUv, footprint.lod);
    for (int i = 1; i < footprint.samples; ++i) {
        tapUv += footprint.stepUv;
        sum += textureLod(map, tapUv, footprint.lod);
    }
    return sum / footprint.samples;
}

Maps readMaps(vec2 uv, vec2 dx, vec2 dy, float draftAmount)
{
    vec3 normal = draftAmount > 0 ? sampleMaterial(normals, uv, dx, dy).rgb : vec3(0);
    if (draftAmount < 1)
        normal = mix(sampleMaterial(appliedNormals, uv, dx, dy).rgb, normal, draftAmount);
    normal = normal * 2 - 1;
    if (flipNormalGreen)
        normal.y = -normal.y;
#ifdef MATERIAL_DEFAULT_PROPERTIES
    return Maps(sampleMaterial(albedos, uv, dx, dy).rgb, normal,
        propertyDefaults.x, propertyDefaults.y, propertyDefaults.z, propertyDefaults.w);
#else
    return Maps(sampleMaterial(albedos, uv, dx, dy).rgb, normal,
        sampleMaterial(metals, uv, dx, dy).r, sampleMaterial(gloss, uv, dx, dy).r,
        sampleMaterial(occlusion, uv, dx, dy).r, sampleMaterial(edges, uv, dx, dy).r);
#endif
}

float fifthPower(float v)
{
    float squared = v * v;
    return squared * squared * v;
}

vec3 lightSurface(vec3 albedo, vec3 normal, vec3 view, vec3 diffuseLighting, vec3 reflection,
                  float metallic, float smoothness)
{
    const float dielectric = 0.2209163;
    vec3 specColor = mix(vec3(dielectric), albedo, metallic);
    float transmission = (1 - dielectric) * (1 - metallic);
    vec3 diffuse = albedo * transmission;
    float perceptual = 1 - smoothness;
    float roughness = max(perceptual * perceptual, 0.002);

    float nv = clamp(abs(dot(normal, view)), 0, 1);
    float grazing = clamp(smoothness + 1 - transmission, 0, 1);
    vec3 probeFresnel = mix(specColor, vec3(grazing), fifthPower(1 - nv));
    float surfaceReduction = 1 - 0.28 * roughness * perceptual;
    vec3 indirect = diffuse * diffuseLighting + reflection * probeFresnel * surfaceReduction;
    // The backing frame already receives vertex lighting. Shade the material
    // per pixel so its mapped normals affect both diffuse and glossy light.
    if (frame)
        return indirect;
    vec3 ray = lightPosition - surface.world;
    float squared = max(dot(ray, ray), 1e-6);
    vec3 light = ray * inversesqrt(squared);
    float nl = clamp(dot(normal, light), 0, 1);
    if (nl <= 0)
        return indirect;

    // Unity Standard in gamma space, mirrored in preview_renderer.cpp.
    vec3 h = safeNormalize(light + view);
    float nh = clamp(dot(normal, h), 0, 1);
    float lh = clamp(dot(light, h), 0, 1);
    float scatter = 2 * perceptual * lh * lh - 0.5;
    float disney = (1 + scatter * fifthPower(1 - nl)) * (1 + scatter * fifthPower(1 - nv));
    float a2 = roughness * roughness;
    float d = nh * nh * (a2 - 1) + 1;
    float visibility = 0.5 / (2 * nl * nv * (1 - roughness) + (nl + nv) * roughness + 1e-5);
    float ggx = sqrt(max(1e-4, visibility * a2 / (d * d + 1e-7)));
    vec3 fresnel = mix(specColor, vec3(1), fifthPower(1 - lh));
    vec3 radiance = illumination * (nl / (1 + vertexLightAttenuation * squared));
    return indirect + radiance * (diffuse * disney + fresnel * ggx);
}

#ifdef MAP_EDITOR_VIEW
float alignmentLineDistance(vec2 point, vec2 a, vec2 b)
{
    vec2 edge = b - a;
    float squaredLength = dot(edge, edge);
    float t = squaredLength == 0 ? 0 : clamp(dot(point - a, edge) / squaredLength, 0, 1);
    return distance(point, a + t * edge);
}

vec3 alignmentSample(sampler2D image, vec2 uv)
{
    vec2 border = 0.5 / vec2(textureSize(image, 0));
    return sampleBaseLevel(image, clamp(uv, border, 1 - border)).rgb;
}

vec3 alignmentColor(vec2 uv)
{
    vec2 point = uv * alignmentScale;
    vec2 tl = alignmentCorners[0], tr = alignmentCorners[1], bl = alignmentCorners[2], br = alignmentCorners[3];
    float dotDistance = min(min(distance(point, tl), distance(point, tr)),
        min(distance(point, bl), distance(point, br)));
    float edgeDistance = min(min(alignmentLineDistance(point, tl, tr), alignmentLineDistance(point, tr, br)),
        min(alignmentLineDistance(point, br, bl), alignmentLineDistance(point, bl, tl)));
    float markers = 1 - smoothstep(0.024, 0.025, dotDistance);
    float guides = 1 - smoothstep(0.004, 0.005, edgeDistance);
    float highlight = alignmentHighlight < 0 ? 0 :
        1 - smoothstep(0.009, 0.010, distance(point, alignmentCorners[alignmentHighlight]));
    vec3 target = vec3(1, 0.5, 0);
    vec3 base = mix(alignmentSample(comparisonMap, uv), vec3(1), markers * 0.5);
    base = mix(base, vec3(1), guides * 0.3);
    base = mix(base, target, highlight);
    vec3 corrected = mix(alignmentSample(previewMap, uv), vec3(1), markers * 0.2);
    corrected = mix(corrected, vec3(1), guides * 0.2);
    corrected = mix(corrected, target, highlight * 0.5);
    return mix(base, corrected, smoothstep(reveal - 0.01, reveal + 0.01, uv.x));
}

float diffuseHeight(vec2 uv)
{
    float average = pow(clamp(sampleBaseLevel(diffuseAverageMap, uv).r, 0, 1), 0.45);
    float base = sampleBaseLevel(albedos, uv).r;
    if (isolateHeightMask)
        return base - average + 0.5;
    float bands[7] = float[7](base, sampleBaseLevel(normals, uv).r,
        sampleBaseLevel(metals, uv).r, sampleBaseLevel(gloss, uv).r,
        sampleBaseLevel(occlusion, uv).r, sampleBaseLevel(edges, uv).r, sampleBaseLevel(heights, uv).r);
    for (int i = 0; i < 7; ++i)
        bands[i] = fma(pow(clamp(bands[i], 0, 1), 0.45) - average, heightBandContrasts[i], 0.5);
    precise float sum = bands[0] * previewBandWeights[0] + bands[1] * previewBandWeights[1];
    for (int i = 2; i < 7; ++i)
        sum = fma(bands[i], previewBandWeights[i], sum);
    return sum * inverseHeightWeightSum;
}

float previewEdgeBands(vec2 uv)
{
    float bands[7] = float[7](sampleBaseLevel(albedos, uv).r, sampleBaseLevel(normals, uv).r,
        sampleBaseLevel(metals, uv).r, sampleBaseLevel(gloss, uv).r, sampleBaseLevel(occlusion, uv).r,
        sampleBaseLevel(edges, uv).r, sampleBaseLevel(heights, uv).r);
    return combineEdgeBands(bands, previewBandWeights, inverseEdgeWeightSum);
}

vec3 previewNormalBands(vec2 uv)
{
    ivec2 size = textureSize(normalBandsXY, 0).xy;
    vec2 sampleUv = (d3dLinearTexel(uv, size) + 0.5) / vec2(size);
    vec3 bands[7];
    for (int i = 0; i < 7; ++i) {
        vec3 location = vec3(sampleUv, i);
        bands[i] = vec3(textureLod(normalBandsXY, location, 0).rg, textureLod(normalBandsZ, location, 0).r);
    }
    return combineNormalBands(bands, previewBandWeights, inverseNormalWeightSum);
}
#endif

void main()
{
    float depth = 1 / surface.distance + (frame ? frameDepthBase : 0);
#ifndef MATERIAL_VIEW
    if (!frame) {
        vec2 uv = vec2(surface.uv.x, 1 - surface.uv.y);
        vec3 color = sampleMaterial(previewMap, uv, dFdx(uv), dFdy(uv)).rgb;
#ifdef MAP_EDITOR_VIEW
        if (alignmentView) {
            color = alignmentColor(uv);
        } else if (normalView) {
            float blend = splitView ? smoothstep(reveal - 0.01, reveal + 0.01, uv.x) : 1;
            vec3 before = blend < 1 ? sampleBaseLevel(comparisonMap, uv).rgb : vec3(0);
            vec3 draft = blend > 0 && previewHasFrequencyWeights ?
                shapeNormal(previewNormalBands(uv), normalLevels, flipNormalGreen) : vec3(0);
            color = mix(before, draft, blend);
        } else if (normalHeightView || diffuseHeightView) {
            float blend = splitView ? smoothstep(reveal - 0.01, reveal + 0.01, uv.x) : 1;
            vec3 source = splitView ? sampleBaseLevel(comparisonMap, uv).rgb : vec3(0);
            color = source;
            if (blend > 0) {
                float height = heightLevels.w;
                if (diffuseHeightView && isolateHeightMask) {
                    height = diffuseHeight(uv);
                } else if (!diffuseHeightView || previewHasFrequencyWeights) {
                    height = diffuseHeightView ? diffuseHeight(uv) : sampleBaseLevel(previewMap, uv).r;
                    float value = clamp(fma(height - 0.5, heightLevels.x, heightLevels.y) + 0.5, 0, 1);
                    bool aboveMidpoint = value > 0.5;
                    float distance = 2 * (aboveMidpoint ? value : 1 - value) - 1;
                    float gained = fma(pow(distance, heightLevels.z), 0.5, 0.5);
                    height = aboveMidpoint ? gained : 1 - gained;
                    if (heightLevels.w > 0.5)
                        height = 1 - height;
                }
                color = mix(source, vec3(height), blend);
            }
        } else if (edgeView) {
            float weighted = inverseEdgeWeightSum > 0 ? previewEdgeBands(uv) : 0.5;
            color = vec3(shapeEdge(weighted, edgeShape, edgeLevels));
        } else if (occlusionView) {
            float shifted = mix(color.r, color.g, occlusionLevels.x) + occlusionLevels.z;
            // The released D3D shader's upper clamp returns 1 when its power calculation produces NaN.
            color = vec3(shifted < 0 || occlusionLevels.y == 0 ? 1 : clamp(pow(shifted, occlusionLevels.y), 0, 1));
        } else if (diffuseView) {
            float amount = smoothstep(reveal - 0.01, reveal + 0.01, uv.x);
            if (amount > 0)
                color = mix(color, editDiffuse(color, sampleBaseLevel(diffuseDetailMap, uv).rgb,
                    sampleBaseLevel(diffuseAverageMap, uv).rgb), amount);
        } else if (propertyView != 0) {
            float amount = smoothstep(reveal - 0.01, reveal + 0.01, uv.x);
            if (amount > 0)
                color = mix(color, vec3(editProperty(color, sampleBaseLevel(diffuseDetailMap, uv).rgb,
                    sampleBaseLevel(diffuseAverageMap, uv).rgb, sampleBaseLevel(metals, uv).r, true)), amount);
        } else if (splitView)
            color = mix(sampleBaseLevel(comparisonMap, uv).rgb, color,
                        smoothstep(reveal - 0.01, reveal + 0.01, uv.x));
#endif
        hdr = hdrColor ? vec4(roundHdr(color), depth) : vec4(color, 1);
        return;
    }
#endif

    vec2 uv = tiledUv(surface.uv);
    vec2 uvDx = dFdx(uv), uvDy = dFdy(uv);
    vec2 projected = (surface.local.xz * tiling.xy) * 0.14 + tiling.zw + 0.5;
    vec2 projector = vec2(projected.x, 1 - projected.y);
    vec2 topDx = dFdx(projector), topDy = dFdy(projector);
#ifdef SHELL_VIEW
    gl_FragDepth = gl_FragCoord.z;
#endif
#ifdef RELIEF_VIEW
    if (!frame)
        applyRelief(heights, surface.local, surface.normal, surface.world - cameraPosition,
            surface.uv, tiling.xy, topProjection, uv, projector, depth);
#endif
    const float frameGray = 128.0 / 255.0;
    const float neutralSlope = -1.0 / 255.0;
    vec3 frameNormal = vec3(neutralSlope, flipNormalGreen ? -neutralSlope : neutralSlope, 1);
    float draftAmount = splitView ? smoothstep(reveal - 0.01, reveal + 0.01, surface.uv.x) : 1;
    Maps values = frame ? Maps(vec3(frameGray), frameNormal, 0, frameGray, 1, frameGray) :
        readMaps(uv, uvDx, uvDy, draftAmount);
    vec3 n = safeNormalize(surface.basis * values.normal);
    // Use the surface normal where the shipped shader has no finite emission direction.
    vec3 emissionDirection = n;
    if (topProjection) {
        float topBias = abs(surface.normal.y * 3) - 1.5;
        float topHeight = sampleMaterial(heights, projector, topDx, topDy).r + topBias;
        float blend = smoothstep(-0.11, 0.11, sampleMaterial(heights, uv, uvDx, uvDy).r - topHeight);
        if (blend < 1) {
            Maps top = readMaps(projector, topDx, topDy, draftAmount);
            top.normal.x *= surface.normal.y <= 0 ? 1 : -1;
            vec3 projectedDirection = surface.topTangent * top.normal.x + surface.topBitangent * top.normal.y;
            if (dot(projectedDirection, projectedDirection) > 0)
                emissionDirection = projectedDirection;
            values.albedo = mix(top.albedo, values.albedo, blend);
            values.metallic = mix(top.metallic, values.metallic, blend);
            values.smoothness = mix(top.smoothness, values.smoothness, blend);
            values.ao = mix(top.ao, values.ao, blend);
            values.edge = mix(top.edge, values.edge, blend);
        }
    }

    vec3 albedo = clamp(values.albedo * (1 + (values.edge - 0.5) * (frame ? 1 : edgePower)), 0, 1);
    float metallic = clamp(values.metallic * metallicMultiplier, 0, 1);
    float smoothness = clamp(values.smoothness * (frame ? 1 : smoothnessMultiplier), 0, 1);
    float ao = pow(clamp(values.ao * (values.edge + 0.5), 0, 1), max(occlusionPower, 0.001));
    vec3 eye = safeNormalize(cameraPosition - surface.world);

    float rough = 1 - smoothness;
    float mip = rough * (1.7 - 0.7 * rough) * 6;
    vec3 reflected = inverseEnvironment * reflect(-eye, n);
    vec3 reflection = textureLod(reflectionProbe, reflected, mip).rgb * ao;
    vec3 emission = dot(emissionDirection, emissionDirection) > 0 ?
        textureLod(reflectionProbe, inverseEnvironment * emissionDirection, 7).rgb : vec3(0);
    vec3 diffuseLighting = frame ?
        max(vec3(0), 1.055 * pow(max(vec3(0), surface.vertexLight), vec3(1.0 / 2.4)) - 0.055) * ao : vec3(0);
    vec3 color = lightSurface(albedo, n, eye, diffuseLighting,
        reflection, metallic, smoothness) + albedo * emission * (ao * 0.5);
    hdr = hdrColor ? vec4(roundHdr(color), depth) : vec4(color, 1);
}
