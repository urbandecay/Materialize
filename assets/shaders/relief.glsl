// SPDX-License-Identifier: GPL-3.0-only
// Mode numbers match Relief in material.h. t increases from peaks to valleys.
uniform sampler2D coneMap;
uniform mat3 modelTransform;
uniform float reliefDepth;
uniform int reliefMode, reliefSamples, refineSteps, shape;
uniform bool adaptive;
const int basic = 1, steep = 2, pom = 3, contact = 4, binaryRelief = 5, relaxedCone = 6, robustCone = 7;

float elevation(sampler2D field, vec2 uv)
{
    return textureLod(field, uv, 0).r;
}

// The inverse local surface differential includes UV handedness, tile scale
// and non-square texel density. Degenerate charts give zero translation.
vec2 chartDelta(vec3 delta, vec3 x, vec3 y, vec2 dx, vec2 dy)
{
    vec3 n = cross(x, y);
    float area2 = dot(n, n);
    if (area2 < 1e-20) return vec2(0);
    return (dx*dot(cross(delta, y), n) + dy*dot(cross(x, delta), n))/area2;
}

float gridStep(vec2 uv, vec2 ray, vec2 size)
{
    vec2 pixel = uv*size-0.5;
    vec2 speed = ray*size;
    vec2 next = (1.0-fract(pixel*sign(speed)))/max(abs(speed), vec2(1e-9));
    return min(next.x, next.y);
}

float traceHeight(sampler2D field, vec2 start, vec2 ray, int count)
{
    float gap = 1.0-elevation(field, start);
    if (reliefMode == basic || gap <= 0) return gap;
    float t = 0, lo = 0, above = gap;
    float speed = length(ray);
    vec2 size = vec2(textureSize(field, 0));
    for (int i = 0; i < count; ++i) {
        lo = t;
        above = gap;
        float stepSize = 1.0/float(count);
        if (reliefMode == relaxedCone || reliefMode == robustCone) {
            vec2 uv = start+t*ray;
            float ratio = textureLod(coneMap, uv, 0).r;
            stepSize = ratio*gap/max(speed+ratio, 1e-9);
            // Bán et al. (2024), algorithm 1: allow progress to the
            // next bilinear cell boundary even for very narrow cones.
            if (reliefMode == robustCone)
                stepSize = max(stepSize, gridStep(uv, ray, size));
            else if (stepSize < 1e-5)
                stepSize = 1e-5;
        }
        t = min(1.0, t+max(1e-7, stepSize));
        gap = 1.0-t-elevation(field, start+t*ray);
        if (gap <= 0 || t >= 1) break;
    }
    if (reliefMode == steep || gap > 0) return t;
    if (reliefMode == pom)
        return mix(lo, t, above/max(above-gap, 1e-9));
    if (reliefMode == contact) {
        float increment=(t-lo)/float(refineSteps);
        for (int i = 1; i < refineSteps; ++i) {
            float test = lo+increment*float(i);
            if (test+elevation(field, start+test*ray) >= 1) return test;
        }
        return t;
    }
    // Binary relief and relaxed cones bisect. Robust cones bracket
    // successive secant estimates, stopping at texture precision.
    for (int i = 0; i < refineSteps; ++i) {
        float fraction = reliefMode == robustCone ? above/max(above-gap, 1e-9) : 0.5;
        float test = mix(lo, t, fraction);
        float g = 1.0-test-elevation(field, start+test*ray);
        if (abs(g) < 1e-5) return test;
        if (g > 0) { lo = test; above = g; }
        else { t = test; gap = g; }
    }
    return reliefMode == robustCone ? mix(lo, t, above/max(above-gap, 1e-9)) : t;
}

#ifdef SHELL_VIEW
// Local distance from the base surface, calibrated at the interpolated
// shell entry. The proxy follows the original tessellated displacement.
float shellHeight(vec3 entry, vec3 delta, vec3 n)
{
    if (shape == 0) return length(entry+delta)-length(entry);
    if (shape == 3) {
        float radial = length(entry.xz+delta.xz)-length(entry.xz);
        return max(radial+length(entry.xz)-3.58, abs(entry.y+delta.y)-3.58)
             - max(length(entry.xz)-3.58, abs(entry.y)-3.58);
    }
    if (shape == 2) {
        vec3 a = abs(entry+delta), b = abs(entry);
        return max(a.x, max(a.y, a.z))-max(b.x, max(b.y, b.z));
    }
    return dot(delta, n);
}

float shellGap(sampler2D field, vec3 entry, vec3 n, vec3 travel, vec2 start,
               vec2 ray, vec2 chart, vec2 chartRay, float t)
{
    vec2 point = chart+t*chartRay;
    if (shape == 1 && any(greaterThan(abs(point-0.5), vec2(0.5)))) return 1;
    return 1.0+shellHeight(entry, t*travel, n)/reliefDepth-elevation(field, start+t*ray);
}

float traceShell(sampler2D field, vec3 entry, vec3 n, vec3 travel, vec2 start,
                 vec2 ray, vec2 chart, vec2 chartRay, int count)
{
    float lo = 0, hi = 0;
    for (int i = 0; i <= count; ++i) {
        hi = float(i)/float(count);
        if (shellGap(field, entry, n, travel, start, ray, chart, chartRay, hi) <= 0) {
            for (int j = 0; j < refineSteps; ++j) {
                float mid=(lo+hi)*0.5;
                if (shellGap(field, entry, n, travel, start, ray, chart, chartRay, mid) > 0) lo = mid;
                else hi = mid;
            }
            return hi;
        }
        lo = hi;
    }
    discard;
}
#endif

void applyRelief(sampler2D field, vec3 local, vec3 normal, vec3 worldRay,
                 vec2 chart, vec2 tile, bool top, inout vec2 uv, inout vec2 projector,
                 inout float depth)
{
    vec3 x = dFdx(local), y = dFdy(local);
    vec2 dx = dFdx(uv), dy = dFdy(uv);
    vec3 dir = safeNormalize(inverse(modelTransform)*worldRay);
    vec3 n = safeNormalize(normal);
    float cosine = clamp(-dot(dir, n), 0.0, 1.0);
    bool cap = top && abs(n.y) > 0.5;
    vec2 start = cap ? projector : uv;
    vec2 pdx = dFdx(projector), pdy = dFdy(projector);
    float footprint = cap ? max(length(pdx), length(pdy)) : max(length(dx), length(dy));
    float quality = mix(1.0, 0.4, cosine)*mix(1.0, 0.5, smoothstep(0.01, 0.06, footprint));
    int count = clamp(adaptive ? int(ceil(quality*reliefSamples)) : reliefSamples, 4, 128);
#ifdef SHELL_VIEW
    vec3 travel = dir*min(reliefDepth*2.1/max(cosine, 0.02), sqrt(32.0*reliefDepth)+2.0*reliefDepth);
    if (shape == 1) travel = dir*reliefDepth*1.0001/max(cosine, 0.001);
#else
    vec3 travel = dir*reliefDepth/max(cosine, 0.12);
#endif
    vec2 shift = chartDelta(travel, x, y, dx, dy);
    if (any(isnan(shift)) || any(isinf(shift))) shift = vec2(0);
    shift = clamp(shift, vec2(-2), vec2(2));
    vec2 topShift = travel.xz*tile*vec2(0.14, -0.14);
    vec2 ray = cap ? topShift : shift;
#ifdef SHELL_VIEW
    vec3 entry = local+n*reliefDepth;
    float t = traceShell(field, entry, n, travel, start, ray, chart, shift/vec2(tile.x, -tile.y), count);
    float hitZ = worldRay.z+(modelTransform*travel).z*t;
    gl_FragDepth = windowDepth(hitZ);
    depth = 1.0/hitZ;
#else
    float t = traceHeight(field, start, ray, count);
#endif
    uv += shift*t;
    projector += topShift*t;
}
