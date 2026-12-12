// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;

uniform vec3 center;
uniform float radius;
uniform vec2 clipScale;
uniform vec2 clipOffset;

out vec3 backdropNormal;

void main()
{
    backdropNormal = normal;
    vec3 relative = center + position * radius;
    gl_ClipDistance[0] = relative.z - nearPlane;
    gl_ClipDistance[1] = farPlane - relative.z;
    gl_Position = vec4(relative.xy * clipScale + clipOffset * relative.z, clipDepth(relative.z), relative.z);
}
