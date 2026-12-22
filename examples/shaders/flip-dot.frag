//!title Flip-Dot
//!description Dithered swells clatter across a flip-disc wall, and one monitor shows your local time.
//!author Claude Opus 5.6
//!luminance dark
// Flip-Dot. A wall of electromagnetic display discs, each painted yellow on
// one side. Dithered swells roll across every monitor, and the output below
// the middle of the desktop shows the local time. Each minute sweeps in from
// the left.
//
//   prism-bg --shader examples/shaders/flip-dot.frag --fps 60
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
    vec4 iMouse;
    vec4 iDate;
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

float cover(float d, float aa) {
    return 1.0 - smoothstep(-aa, aa, d);
}

const float PITCH = 20.0;  // logical px between discs
const float TICK = 0.42;   // seconds between display updates
const float FLIP = 0.20;   // seconds for one disc to turn over

// 5x7 digits, one row per entry, top row first, bit 4 at the left.
const int FONT[70] = int[70](
    14, 17, 19, 21, 25, 17, 14,   4, 12,  4,  4,  4,  4, 14,
    14, 17,  1,  2,  4,  8, 31,  31,  2,  4,  2,  1, 17, 14,
     2,  6, 10, 18, 31,  2,  2,  31, 16, 30,  1,  1, 17, 14,
     6,  8, 16, 30, 17, 17, 14,  31,  1,  2,  4,  8,  8,  8,
    14, 17, 17, 14, 17, 17, 14,  14, 17, 17, 15,  1,  2, 12);

// Is this cell part of HH:MM? c counts from the clock's bottom-left.
bool clockCell(ivec2 c, int minutes) {
    if (c.x < 0 || c.x >= 27 || c.y < 0 || c.y >= 7) return false;
    if (c.x >= 12 && c.x < 15) return c.x == 13 && (c.y == 2 || c.y == 4);
    int x = c.x < 12 ? c.x : c.x - 15;
    int place = (c.x < 12 ? 0 : 2) + (x >= 6 ? 1 : 0);
    x = x % 6;
    if (x == 5) return false;
    int hour = minutes / 60, minute = minutes % 60;
    int digit = place == 0 ? hour / 10 : place == 1 ? hour % 10
              : place == 2 ? minute / 10 : minute % 10;
    return ((FONT[digit * 7 + 6 - c.y] >> (4 - x)) & 1) == 1;
}

float bayer(ivec2 c) {
    c &= 7;
    int v = 0;
    for (int i = 0; i < 3; ++i) {
        int x = (c.x >> i) & 1, y = (c.y >> i) & 1;
        v |= (((x ^ y) << 1) | y) << (2 * (2 - i));
    }
    return (float(v) + 0.5) / 64.0;
}

// Brightness of the rolling swell, 0..1.
float swell(vec2 c, float t) {
    c *= 0.062;
    vec2 q = c + 0.9 * vec2(sin(0.43 * c.y + 0.11 * t), sin(0.37 * c.x - 0.09 * t));
    float h = sin(0.80 * q.x + 0.35 * q.y - 0.34 * t)
            + 0.7 * sin(-0.42 * q.x + 0.93 * q.y + 0.23 * t)
            + 0.4 * sin(1.51 * q.x - 0.88 * q.y - 0.29 * t);
    h = 0.5 + h / 4.2;
    // Steep front, long back: light catches one side of each crest.
    return 0.80 * h * h * h + 0.55 * smoothstep(0.70, 0.98, h);
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    float aa = 0.75 * pc.iOutputSize.y / pc.iResolution.y / PITCH;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    vec2 cell = floor(g / PITCH);
    vec2 q = g / PITCH - cell - 0.5;
    vec2 h = hash22(cell);

    // Exactly one output of a gapless desktop contains this point.
    vec2 anchor = pc.iGlobalResolution * vec2(0.5, 0.4) - pc.iOutputOffset;
    bool host = all(greaterThanEqual(anchor, vec2(0))) && all(lessThan(anchor, pc.iOutputSize));
    int scale = pc.iOutputSize.x >= 1500.0 ? 3 : pc.iOutputSize.x >= 1200.0 ? 2 : 1;
    vec2 span = vec2(27, 7) * float(scale);
    vec2 corner = floor((pc.iOutputOffset + 0.5 * pc.iOutputSize) / PITCH - 0.5 * span);
    vec2 inClock = cell - corner;

    float turned;  // 0 black face, 1 yellow face, between while turning
    vec2 away = max(max(-inClock, inClock - span + 1.0), 0.0);
    float margin = host ? length(away) : 1e3;
    if (margin < 2.5) {
        // The half keeps an exact multiple from rounding into the cell below.
        ivec2 c = ivec2(floor((inClock + 0.5) / float(scale)));
        float s = pc.iDate.w - 0.9 * inClock.x / span.x - 0.12 * h.x;
        int now = int(floor(s / 60.0));
        float turn = smoothstep(0.0, FLIP, s - 60.0 * float(now));
        now = (now + 1440) % 1440;
        bool to = clockCell(c, now), from = clockCell(c, (now + 1439) % 1440);
        turned = mix(float(from), float(to), turn);
    } else {
        // Drivers are not in step: each disc has its own place in the tick.
        float beat = pc.iTime / TICK + h.x;
        float k = floor(beat);
        float threshold = 0.05 + 0.95 * bayer(ivec2(cell));
        float calm = smoothstep(2.0, 11.0, margin);
        float to = step(threshold, calm * swell(cell, k * TICK));
        float from = step(threshold, calm * swell(cell, (k - 1.0) * TICK));
        turned = mix(from, to, smoothstep(0.0, FLIP / TICK, beat - k));
    }

    // Moulded black panel, with a recess for every disc.
    float well = length(q) - 0.465;
    vec3 col = vec3(0.0125, 0.0130, 0.0145);
    col *= 1.0 + 0.9 * smoothstep(0.40, 0.5, max(abs(q.x), abs(q.y)));
    col = mix(col, vec3(0.0035) * (1.0 - 0.8 * q.y), cover(well, aa));

    // The disc turns on its diagonal pivot.
    float angle = 3.14159265 * turned + (turned > 0.0 && turned < 1.0 ? 0.0 : 0.16 * (h.y - 0.5));
    float cs = cos(angle), sn = sin(angle);
    const vec2 AXIS = vec2(0.70710678);
    const vec2 ACROSS = vec2(-0.70710678, 0.70710678);
    vec2 e = vec2(dot(q, AXIS), dot(q, ACROSS));
    float squash = max(abs(cs), 0.07);
    vec2 f = vec2(e.x, e.y / squash);
    float disc = (length(f) - 0.435) * mix(squash, 1.0, 0.35);
    // Clearance for the electromagnet's pole.
    disc = max(disc, 0.075 - length(q - 0.435 * ACROSS * sign(cs) * squash));

    vec3 n = vec3(ACROSS * sn, abs(cs));
    float facing = max(dot(n, normalize(vec3(-0.25, 0.75, 0.80))), 0.0);
    vec3 yellow = vec3(0.93, 0.86, 0.012) * (0.16 + 0.82 * facing);
    vec3 black = vec3(0.026, 0.027, 0.031) * (0.3 + 1.2 * facing) + 0.006 * smoothstep(-0.4, 0.4, q.y);
    vec3 paint = cs < 0.0 ? yellow : black;
    paint *= 0.93 + 0.14 * h.x;
    // Fluorescent edges glint as they come round to the lamp.
    paint += vec3(1.0, 0.86, 0.16) * 0.55 * peak * pow(sn, 6.0) * step(0.02, turned) * step(turned, 0.98);
    float shadow = length(vec2(e.x, e.y / squash) - vec2(-0.035, -0.045)) - 0.45;
    col *= 1.0 - 0.6 * cover(shadow, 0.05);
    col = mix(col, paint, cover(disc, aa));
    float pivot = length(vec2(abs(e.x) - 0.452, e.y)) - 0.030;
    col = mix(col, vec3(0.055, 0.056, 0.060), cover(pivot, aa));

    // A work lamp somewhere above the wall.
    vec2 uv = g / max(pc.iGlobalResolution, vec2(1));
    col *= 0.82 + 0.24 * smoothstep(0.0, 1.0, uv.y);
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
