// SPDX-License-Identifier: GPL-3.0-only
void main()
{
    vec2 corners[3] = vec2[3](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
    gl_Position = vec4(corners[gl_VertexID], 1, 1);
}
