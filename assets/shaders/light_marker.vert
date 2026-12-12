// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;

uniform vec3 center;
uniform mat3 orientation;
uniform vec2 clipScale;
uniform vec2 clipOffset;

out vec3 markerNormal;
out vec3 cameraRelative;

void main()
{
    markerNormal = orientation * normal;
    cameraRelative = center + orientation * position;
    gl_Position = vec4(cameraRelative.xy * clipScale + clipOffset * cameraRelative.z,
        clipDepth(cameraRelative.z), cameraRelative.z);
}
