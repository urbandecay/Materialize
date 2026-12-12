// SPDX-License-Identifier: GPL-3.0-only
vec3 blurBackground(samplerCube probe, vec3 direction)
{
    vec3 color = vec3(0);
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                vec3 tap = direction + vec3(x, y, z) * 0.025;
                color += textureLod(probe, tap, 1).rgb;
            }
        }
    }
    return color * (0.7 / 27.0);
}
