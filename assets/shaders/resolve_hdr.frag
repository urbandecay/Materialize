// SPDX-License-Identifier: GPL-3.0-only
layout(binding = 0) uniform sampler2DMS samples;
layout(location = 0) out vec4 hdr;

void main()
{
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 a = texelFetch(samples, p, 0);
    vec3 b = texelFetch(samples, p, 1).rgb;
    vec3 c = texelFetch(samples, p, 2).rgb;
    vec3 d = texelFetch(samples, p, 3).rgb;
    // Alpha carries tagged depth. Averaging across a silhouette would
    // invent a focus distance between the foreground and the backdrop.
    hdr = vec4(((a.rgb + b) + (c + d)) * 0.25, a.a);
}
