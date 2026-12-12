// SPDX-License-Identifier: GPL-3.0-only
layout(vertices = 3) out;

in Vertex {
    vec3 position;
    vec3 normal;
    vec4 tangent;
    vec2 uv;
} vertices[];

out PatchVertex {
    vec3 position;
    vec3 normal;
    vec4 tangent;
    vec2 uv;
} patchVertices[];

uniform float tessellationScale;
uniform float displacementBound;
uniform mat3 modelTransform;
uniform vec3 cameraPosition;
uniform vec2 clipScale;
uniform vec2 clipOffset;

float edgeFactor(vec3 a, vec3 b)
{
    float cameraDistance = distance((a + b) * 0.5, cameraPosition);
    return length(a - b) * tessellationScale / max(cameraDistance, 0.001);
}

bool outsideView(vec3 a, vec3 b, vec3 c)
{
    vec3 points[3] = vec3[3](a, b, c);
    vec4 farthest = vec4(-1e20);
    vec4 slope = vec4(1 + clipOffset.x, 1 - clipOffset.x,
                      1 + clipOffset.y, 1 - clipOffset.y);
    vec4 scale = vec4(clipScale.x, -clipScale.x, clipScale.y, -clipScale.y);
    for (int i = 0; i < 3; ++i) {
        vec3 point = points[i] - cameraPosition;
        farthest = max(farthest, slope * point.z + scale * point.xxyy);
    }
    vec4 margin = sqrt(slope * slope + scale * scale) * displacementBound;
    return any(lessThan(farthest, -margin));
}

void main()
{
    patchVertices[gl_InvocationID].position = vertices[gl_InvocationID].position;
    patchVertices[gl_InvocationID].normal = vertices[gl_InvocationID].normal;
    patchVertices[gl_InvocationID].tangent = vertices[gl_InvocationID].tangent;
    patchVertices[gl_InvocationID].uv = vertices[gl_InvocationID].uv;
    if (gl_InvocationID == 0) {
        vec3 edges = vec3(1);
        if (tessellationScale > 0) {
            vec3 a = modelTransform * vertices[0].position;
            vec3 b = modelTransform * vertices[1].position;
            vec3 c = modelTransform * vertices[2].position;
            edges = outsideView(a, b, c) ? vec3(0) :
                max(vec3(edgeFactor(b, c), edgeFactor(c, a), edgeFactor(a, b)), vec3(1));
        }
        gl_TessLevelOuter[0] = edges.x;
        gl_TessLevelOuter[1] = edges.y;
        gl_TessLevelOuter[2] = edges.z;
        gl_TessLevelInner[0] = (edges.x + edges.y + edges.z) / 3;
    }
}
