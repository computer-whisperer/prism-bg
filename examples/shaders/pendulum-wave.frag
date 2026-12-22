//!title Pendulum Wave
//!description Enamelled pendulums wind from a straight line into snakes and back every five minutes.
//!author Claude Opus 5.6
//!luminance bright
// Pendulum Wave. Enamelled bobs swing from a brass rail, seen from above.
// Neighbours differ by one swing in five minutes, so a straight line winds
// into snakes, splits into two and three strands, and then falls back in step.
//
//   prism-bg --shader examples/shaders/pendulum-wave.frag --fps 60
#version 450
layout(location = 0) in vec2 fragCoord;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform Push {
    vec2 iResolution;
    float iTime;
    float _pad;
    vec2 iOutputOffset;
    vec2 iOutputSize;
    vec2 iGlobalResolution;
    float iRefWhite;
    float iMaxLum;
} pc;

uint pcg(uint v) {
    v = v * 747796405u + 2891336453u;
    uint s = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (s >> 22u) ^ s;
}

vec2 hash22(vec2 p) {
    uvec2 q = uvec2(ivec2(floor(p)));
    uint h = pcg(q.x ^ pcg(q.y));
    return vec2(h, pcg(h)) / 4294967296.0;
}

float noise(vec2 p) {
    vec2 i = floor(p), f = smoothstep(0.0, 1.0, fract(p));
    return mix(mix(hash22(i).x, hash22(i + vec2(1, 0)).x, f.x),
               mix(hash22(i + vec2(0, 1)).x, hash22(i + 1.0).x, f.x), f.y);
}

float cover(float d, float aa) {
    return 1.0 - smoothstep(-aa, aa, d);
}

const float PITCH = 0.062;
const float SWING = 0.335;
const float CYCLE = 300.0;
const float RADIUS = 0.0235;

vec3 enamel(float u) {
    // Ink blue, sea green, straw, vermilion, plum.
    vec3 c = mix(vec3(0.016, 0.075, 0.235), vec3(0.012, 0.31, 0.32), smoothstep(0.0, 0.27, u));
    c = mix(c, vec3(0.93, 0.55, 0.085), smoothstep(0.25, 0.52, u));
    c = mix(c, vec3(0.83, 0.085, 0.030), smoothstep(0.50, 0.76, u));
    return mix(c, vec3(0.20, 0.018, 0.105), smoothstep(0.76, 1.0, u));
}

// Bob centre above the rail line, and its height over the table.
vec2 bob(float i, float row) {
    float swings = 46.0 + i;
    float a = cos(6.2831853 * fract(swings * pc.iTime / CYCLE + 0.5 * row));
    return vec2(SWING * a, 0.050 + 0.085 * a * a);
}

float segment(vec2 p, vec2 a, vec2 b) {
    vec2 u = p - a, v = b - a;
    return length(u - v * clamp(dot(u, v) / max(dot(v, v), 1e-6), 0.0, 1.0));
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    // One rail for each row of monitors, so that none lands on a bezel.
    float rows = max(1.0, round(pc.iGlobalResolution.y / 1300.0));
    float unit = max(pc.iGlobalResolution.y, 1.0) / rows;
    float row = clamp(floor(g.y / unit), 0.0, rows - 1.0);
    vec2 p = vec2(g.x / unit, g.y / unit - row - 0.5);
    float count = max(1.0, floor(pc.iGlobalResolution.x / unit / PITCH));
    p.x -= 0.5 * (pc.iGlobalResolution.x / unit - count * PITCH);
    float aa = 0.75 * pc.iOutputSize.y / pc.iResolution.y / unit;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    const vec2 CAST = vec2(0.40, -0.52); // shadow offset per unit of height
    const vec3 LIGHT = normalize(vec3(-0.42, 0.55, 0.92));

    // Limewashed table, with a shallow groove milled under each bob.
    vec3 col = vec3(0.86, 0.795, 0.685);
    col *= 0.96 + 0.05 * noise(p * vec2(1.6, 2.3) + 11.0 * row)
         + 0.035 * noise(g * 0.8);
    col *= 1.05 - 0.13 * smoothstep(-0.5, 0.5, -p.y);
    float i0 = floor(p.x / PITCH);
    float gx = p.x - (i0 + 0.5) * PITCH;
    float inside = step(0.0, i0) * step(i0, count - 1.0);
    float slot = max(abs(gx) - 0.0026, abs(p.y) - SWING - 0.025);
    float lip = smoothstep(-0.004, 0.004, gx);
    col = mix(col, col * mix(0.66, 0.92, lip), inside * cover(slot, aa));
    col += 0.10 * inside * cover(max(abs(gx - 0.0036) - 0.0008, slot - 0.002), aa);

    // Shadows first: they fall across neighbouring grooves.
    float shade = 1.0;
    const float RAIL = 0.150;
    for (float k = -2.0; k <= 1.0; ++k) {
        float i = i0 + k;
        if (i < 0.0 || i >= count) continue;
        vec2 b = bob(i, row);
        vec2 at = vec2((i + 0.5) * PITCH, b.x);
        vec2 foot = at + CAST * b.y;
        float soft = 0.004 + 0.16 * b.y;
        float d = length(p - foot) - RADIUS;
        shade *= 1.0 - 0.60 * (1.0 - smoothstep(-soft, soft, d));
        float thread = segment(p, foot, vec2(at.x, 0.0) + CAST * RAIL) - 0.0009;
        shade *= 1.0 - 0.16 * (1.0 - smoothstep(-0.003, 0.003, thread));
    }
    float railShade = abs(p.y - CAST.y * RAIL) - 0.012;
    shade *= 1.0 - 0.45 * (1.0 - smoothstep(-0.014, 0.014, railShade));
    col *= mix(vec3(0.42, 0.43, 0.55), vec3(1), shade);

    // Bobs, then threads. Bobs never leave their own column.
    if (inside > 0.5) {
        vec2 b = bob(i0, row);
        vec2 q = vec2(gx, p.y - b.x);
        float r = RADIUS * (1.0 + 0.55 * (b.y - 0.05));
        float d = length(q) - r;
        if (d < 2.0 * aa) {
            vec3 n = vec3(q / r, 0.0);
            n.z = sqrt(max(0.0, 1.0 - dot(n.xy, n.xy)));
            float u = fract((i0 + 0.5) / count + 0.5 * row);
            vec3 base = enamel(1.0 - abs(2.0 * u - 1.0));
            float lit = max(dot(n, LIGHT), 0.0);
            vec3 c = base * (0.20 + 0.95 * lit);
            // The table bounces warm light on to the lower rim.
            c += base * vec3(0.42, 0.34, 0.24) * pow(1.0 - n.z, 2.0);
            // A window with one glazing bar, reflected in the enamel.
            vec2 w = n.xy - vec2(-0.37, 0.47);
            w.x += 0.35 * w.y;
            float pane = max(abs(w.x) - 0.155, abs(w.y) - 0.165);
            pane = max(pane, 0.018 - abs(w.x));
            c += vec3(1.0, 0.95, 0.86) * cover(pane, 0.03)
               * (0.42 + 0.55 * (peak - 1.0));
            c += vec3(0.20, 0.23, 0.27) * pow(1.0 - n.z, 4.0);
            float cap = length(q) - 0.0052;
            c = mix(c, vec3(0.86, 0.58, 0.22) * (0.55 + 0.6 * lit), cover(cap, aa));
            col = mix(col, c, cover(d, aa));
        }
        float thread = max(abs(gx) - 0.00085, max(p.y - max(b.x, 0.0), min(b.x, 0.0) - p.y));
        col = mix(col, vec3(0.13, 0.10, 0.09), 0.85 * cover(thread, aa));
    }

    // The rail: turned brass, with a collar at each thread.
    float collar = inside * cover(abs(gx) - 0.0060, aa);
    float half_ = 0.0095 + 0.0040 * collar;
    float y = p.y / half_;
    if (abs(p.y) < half_ + 2.0 * aa) {
        float band = 0.5 + 0.5 * y;
        vec3 brass = mix(vec3(0.17, 0.075, 0.016), vec3(0.84, 0.52, 0.17), smoothstep(0.0, 0.62, band));
        brass = mix(brass, vec3(0.40, 0.21, 0.055), smoothstep(0.80, 1.0, band));
        brass *= 0.94 + 0.10 * noise(vec2(p.x * 9.0, p.y * 900.0));
        brass += vec3(1.0, 0.82, 0.50) * peak * 0.75 * exp(-90.0 * (band - 0.69) * (band - 0.69));
        col = mix(col, brass, cover(abs(p.y) - half_, aa));
    }
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
