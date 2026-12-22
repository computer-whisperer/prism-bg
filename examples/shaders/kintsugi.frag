//!title Kintsugi
//!description Indigo glaze cracks, fills with molten gold and heals.
//!author Claude Opus 5.6
//!luminance dark
// Kintsugi. Indigo glaze cracks, molten gold runs into the breaks, and new
// glaze slowly closes over them. Each shard was set back a little crooked, so
// the painted waves and the reflected window never quite line up.
//
//   prism-bg --shader examples/shaders/kintsugi.frag --fps 30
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

// Float hash for the noise lattice: integer multiplies are slow on some GPUs.
vec2 lattice(vec2 p) {
    vec3 q = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.xx + q.yz) * q.zy);
}

vec2 noise2(vec2 p) {
    vec2 i = floor(p), f = smoothstep(0.0, 1.0, fract(p));
    return mix(mix(lattice(i), lattice(i + vec2(1, 0)), f.x),
               mix(lattice(i + vec2(0, 1)), lattice(i + 1.0), f.x), f.y);
}

float noise(vec2 p) {
    return noise2(p).x;
}

float cover(float d, float aa) {
    return 1.0 - smoothstep(-aa, aa, d);
}

const float CYCLE = 160.0;

struct Crack {
    float d;    // distance to the nearest break
    vec2 away;  // unit vector that crosses it
    vec2 id;    // shard
    vec2 at;    // its middle
};

// Voronoi borders: find the nearest site, then the closest bisector.
Crack shatter(vec2 p, float salt) {
    vec2 n = floor(p), f = p - n;
    vec2 mg = vec2(0), mr = vec2(0);
    float best = 1e3;
    for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
        vec2 c = vec2(i, j);
        vec2 r = c + 0.04 + 0.92 * lattice(n + c + salt) - f;
        float d = dot(r, r);
        if (d < best) { best = d; mr = r; mg = c; }
    }
    Crack k = Crack(1e3, vec2(0, 1), n + mg, p + mr);
    for (int j = -2; j <= 2; ++j)
    for (int i = -2; i <= 2; ++i) {
        vec2 c = mg + vec2(i, j);
        vec2 r = c + 0.04 + 0.92 * lattice(n + c + salt) - f;
        vec2 v = r - mr;
        if (dot(v, v) < 1e-5) continue;
        v = normalize(v);
        float d = dot(0.5 * (mr + r), v);
        if (d < k.d) { k.d = d; k.away = v; }
    }
    return k;
}

// Overlapping wave scales; returns brush-line strength.
float seigaiha(vec2 p, float aa) {
    const float R = 0.105;
    // Lower rows overlap upper ones: test from the front.
    float row = floor(p.y / (0.5 * R));
    for (float k = -1.0; k <= 2.0; ++k) {
        float j = row - 2.0 + k;
        float shift = mod(j, 2.0) * R;
        float x = mod(p.x + shift + R, 2.0 * R) - R;
        float r = length(vec2(x, p.y - j * 0.5 * R)) / R;
        if (r < 1.0) {
            float ring = abs(fract(r * 4.0 + 0.5) - 0.5) / 4.0 * R;
            return cover(ring - 0.0021, aa) * step(0.2, r);
        }
    }
    return 0.0;
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    // Constant shard size per monitor, whatever the size of the desktop.
    vec2 p = g / 1080.0;
    float aa = 0.75 * pc.iOutputSize.y / pc.iResolution.y / 1080.0;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    float t = pc.iTime;

    // Ragged fracture lines: a slow bend plus a fine tremor.
    vec2 q = p + 0.20 * (noise2(p * 1.9) - 0.5)
               + 0.030 * (noise2(p * 11.0) - 0.5)
               + 0.006 * (noise2(p * 53.0) - 0.5);
    const float BIG = 2.1, SMALL = 5.3;
    Crack k = shatter(q * BIG, 0.0);
    k.d /= BIG;
    k.at /= BIG;
    vec2 shard = k.id;
    // About a third of the shards broke again.
    if (hash22(shard + 311.0).x < 0.36) {
        Crack s = shatter(q * SMALL + 7.7, 90.0);
        s.d = s.d / SMALL + 0.0012;
        shard = shard * 13.0 + s.id;
        s.at = (s.at - 7.7) / SMALL;
        if (s.d < k.d) k = s; else k.at = s.at;
    }
    vec2 h = hash22(shard + 77.0) - 0.5;

    // Where this place is in its life: whole, cracked, filled, healed.
    float age = fract(t / CYCLE + 0.86 * noise(p * 0.55 + 5.0) + 0.07 * noise(p * 6.0) + 0.17);
    float cracked = smoothstep(0.000, 0.035, age);
    float filled = smoothstep(0.075, 0.095, age);
    float healing = smoothstep(0.90, 0.995, age);
    float heat = filled * exp(-34.0 * max(age - 0.085, 0.0));
    float wide = 0.0055 * (0.55 + 0.95 * noise(p * 7.0 + 3.0));

    // Glaze: indigo ground, cobalt brushwork, pooled darker by the breaks.
    vec2 crooked = p + 0.16 * h + 0.16 * h.x * vec2(-(p.y - k.at.y), p.x - k.at.x);
    float brush = seigaiha(crooked, aa) * (0.45 + 0.75 * noise(crooked * 16.0));
    vec3 col = mix(vec3(0.0065, 0.0125, 0.038), vec3(0.010, 0.024, 0.066), noise(p * 2.7));
    col = mix(col, vec3(0.036, 0.098, 0.225), 0.75 * brush);
    col *= 0.86 + 0.25 * noise(p * 170.0);

    // The same tall window, tilted by every shard.
    vec2 lamp = (0.5 + 0.42 * vec2(sin(0.031 * t + 0.8), sin(0.043 * t)))
              * pc.iGlobalResolution / 1080.0;
    vec2 ripple = 0.10 * (noise2(p * 3.3 + 60.0) - 0.5);
    vec2 w = p - lamp + 0.62 * h + ripple;
    w = vec2(w.x + 0.36 * w.y, w.y);
    float pane = max(abs(w.x) - 0.30, abs(w.y) - 0.46);
    pane = max(pane, 0.014 - min(abs(w.x), abs(abs(w.y) - 0.155)));
    col += vec3(0.105, 0.135, 0.175) * (1.0 - smoothstep(-0.012, 0.030, pane))
         * (0.75 + 0.5 * h.y);
    vec2 toLamp = lamp - p;
    float glow = exp(-0.55 * dot(toLamp, toLamp));
    col *= 0.95 + 0.65 * glow;

    // Shard edges chip and catch the light while the break is open.
    float open = cracked * (1.0 - healing);
    float edge = k.d - wide * open;
    col += vec3(0.075, 0.095, 0.13) * open * exp(-pow((k.d - wide * 1.5) / 0.0022, 2.0))
         * (0.35 + 0.65 * max(dot(k.away, normalize(toLamp + 1e-4)), 0.0));
    col *= 1.0 - 0.45 * open * exp(-max(edge, 0.0) / 0.006);
    col = mix(col, vec3(0.0008, 0.0009, 0.0016), cracked * cover(k.d - 0.30 * wide, aa));

    // Gold stands proud of the glaze, as a rounded and slightly beaten bead.
    float bead = wide * filled * (1.0 - healing);
    if (bead > 0.0002 && k.d < bead + 2.0 * aa) {
        float s = clamp(k.d / bead, 0.0, 1.0);
        vec3 n = vec3(k.away * s * 0.92, sqrt(1.0 - 0.846 * s * s));
        n.xy += 0.55 * (noise2(p * 130.0) - 0.5);
        n = normalize(n);
        vec3 l = normalize(vec3(toLamp / (1.0 + 0.8 * length(toLamp)), 0.62));
        float spec = max(dot(n, normalize(l + vec3(0, 0, 1))), 0.0);
        vec3 gold = vec3(0.66, 0.365, 0.070) * (0.16 + 0.75 * max(dot(n, l), 0.0));
        gold += vec3(1.0, 0.72, 0.29) * (0.55 * pow(spec, 12.0) + 0.95 * peak * pow(spec, 90.0))
              * (0.50 + 0.75 * glow);
        gold += vec3(1.0, 0.27, 0.030) * heat * (0.55 + 0.75 * peak) * (1.0 - 0.45 * s);
        col = mix(col, gold, cover(k.d - bead, aa));
    }
    col += vec3(0.50, 0.105, 0.010) * heat * exp(-k.d / 0.016) * 0.42;
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
