// SPDX-License-Identifier: GPL-3.0-only
layout(triangles, fractional_odd_spacing, ccw) in;

in PatchVertex {
    vec3 position;
    vec3 normal;
    vec4 tangent;
    vec2 uv;
} patchVertices[];

out Surface {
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

uniform sampler2D heights;
uniform vec4 tiling;
uniform float displacement;
uniform float shellDepth;
uniform int shape;
uniform float displacementOffset;
uniform bool topProjection;
uniform mat3 modelTransform;
uniform mat3 normalTransform;
uniform vec3 cameraPosition;
uniform vec3 lightPosition;
uniform vec3 illumination;
uniform float vertexLightAttenuation;
uniform bool frame;
uniform vec2 clipScale;
uniform vec2 clipOffset;

vec2 surfaceUv(vec2 uv)
{
    vec2 transformed = uv * tiling.xy + tiling.zw;
    return vec2(transformed.x, 1 - transformed.y);
}

vec2 topUv(vec3 position)
{
    vec2 uv = (position.xz * tiling.xy) * 0.14 + tiling.zw + 0.5;
    return vec2(uv.x, 1 - uv.y);
}

vec3 vertexPointLight(vec3 world, vec3 normal)
{
    vec3 ray = lightPosition - world;
    float squared = max(dot(ray, ray), 0.000001);
    float cosine = max(0, dot(normal, ray) * inversesqrt(squared));
    vec3 gamma = illumination * (cosine / (1 + vertexLightAttenuation * squared));
    return gamma * (gamma * (gamma * 0.305306011 + 0.682171111) + 0.012522878);
}

void main()
{
    vec3 w = gl_TessCoord;
    surface.local = patchVertices[0].position*w.x + patchVertices[1].position*w.y + patchVertices[2].position*w.z;
    surface.normal = patchVertices[0].normal*w.x + patchVertices[1].normal*w.y + patchVertices[2].normal*w.z;
    vec4 tangent = patchVertices[0].tangent*w.x + patchVertices[1].tangent*w.y + patchVertices[2].tangent*w.z;
    surface.uv = patchVertices[0].uv*w.x + patchVertices[1].uv*w.y + patchVertices[2].uv*w.z;

    vec3 worldNormal = safeNormalize(normalTransform * surface.normal);
    vec3 worldTangent = safeNormalize(modelTransform * tangent.xyz);
    surface.basis = mat3(worldTangent, cross(worldNormal, worldTangent) * tangent.w, worldNormal);
    if (topProjection) {
        vec3 localTop = abs(surface.normal.z) == 1 ? vec3(1, 0, 0) :
            safeNormalize(vec3(-surface.normal.y, surface.normal.x, 0));
        surface.topTangent = safeNormalize(modelTransform * localTop);
        surface.topBitangent = safeNormalize(cross(worldNormal, surface.topTangent));
    }

    // Cover rays entering the open plane through a side of the slab.
    // Back-project its base onto the outer sheet, then clip in chart space
    // during tracing. A displaced base keeps its original parameterization.
    if (shellDepth > 0 && shape == 1 && displacement == 0) {
        vec3 eye = inverse(modelTransform) * cameraPosition;
        vec2 low = min(vec2(0), eye.xy + 5.0);
        vec2 high = max(vec2(0), eye.xy - 5.0);
        vec2 extension = mix(low, high, surface.local.xy * 0.1 + 0.5)
            * min(1.0, shellDepth / max(eye.z, 0.001));
        surface.local.xy += extension;
        surface.uv += extension * vec2(-0.1, 0.1);
    }
    float depth = 0;
    if (displacement != 0) {
        float height = sampleBaseLevel(heights, surfaceUv(surface.uv)).r;
        if (topProjection) {
            float top = sampleBaseLevel(heights, topUv(surface.local)).r;
            height = mix(height, top, smoothstep(0.25, 0.75, abs(surface.normal.y * 0.8)));
        }
        depth = (height - displacementOffset) * displacement;
    }
    surface.world = modelTransform * (surface.local + surface.normal * (depth + shellDepth));
    surface.vertexLight = frame ? vertexPointLight(surface.world, worldNormal) : vec3(0);
    vec3 view = surface.world - cameraPosition;
    surface.distance = view.z;
    gl_Position = vec4(view.xy * clipScale + clipOffset * view.z,
                       clipDepth(view.z), view.z);
}
