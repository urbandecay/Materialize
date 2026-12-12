// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) out vec4 hdr;
in vec3 backdropNormal;

uniform bool hdrColor;
#ifdef FILTERED_BACKGROUND
uniform samplerCube filteredBackground;
#else
uniform samplerCube reflectionProbe;
#endif
uniform mat3 inverseEnvironment;

void main()
{
    vec3 normal = safeNormalize(inverseEnvironment * backdropNormal);
#ifdef FILTERED_BACKGROUND
    vec3 color = textureLod(filteredBackground, normal, 0).rgb;
#else
    vec3 color = blurBackground(reflectionProbe, normal);
#endif
    hdr = hdrColor ? vec4(roundHdr(color), -gl_FragCoord.w) : vec4(color, 1);
}
