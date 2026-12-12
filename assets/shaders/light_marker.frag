// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) out vec4 hdr;

in vec3 markerNormal;
in vec3 cameraRelative;

uniform vec3 lightColor;
uniform bool hdrColor;
uniform samplerCube reflectionProbe;
uniform mat3 inverseEnvironment;
uniform float reflectionWeight;

void main()
{
    vec3 reflected = reflect(safeNormalize(cameraRelative), markerNormal);
    vec3 reflection = textureLod(reflectionProbe, inverseEnvironment * reflected, 6).rgb;
    vec3 color = lightColor * 5 + reflection * reflectionWeight;
    hdr = hdrColor ? vec4(roundHdr(color), lightDepthBase + gl_FragCoord.w) : vec4(color, 1);
}
