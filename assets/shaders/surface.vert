// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) in vec3 vertexPosition;
layout(location = 1) in vec3 vertexNormal;
layout(location = 2) in vec4 vertexTangent;
layout(location = 3) in vec2 vertexUv;

out Vertex {
    vec3 position;
    vec3 normal;
    vec4 tangent;
    vec2 uv;
} vertex;

void main()
{
    vertex.position = vertexPosition;
    vertex.normal = vertexNormal;
    vertex.tangent = vertexTangent;
    vertex.uv = vertexUv;
    gl_Position = vec4(vertexPosition, 1);
}
