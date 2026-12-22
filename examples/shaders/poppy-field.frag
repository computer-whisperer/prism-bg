//!title Poppy Field
//!description Gusts bend the stems and tip the blooms in a botanical print.
//!author GPT-6.3-Astra
//!luminance bright
// Poppy field. Three passes of botanical ink on warm paper. A gust travels
// along the desktop, bending each stalk and tipping the flower with it.
//
//   prism-bg --shader examples/shaders/poppy-field.frag --fps 30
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

const float TAU = 6.2831853;
const vec3 ink = vec3(0.009, 0.044, 0.050);

float hash(vec2 p) {
    vec3 q = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

float cover(float d, float aa) {
    return 1.0 - smoothstep(-aa, aa, d);
}

vec3 flower(vec3 col, vec2 p, float seed, float aa) {
    // A scalloped silhouette, with a darker overlap at each petal seam.
    float r = length(p);
    float angle = atan(p.y, p.x + 1e-6);
    float petal = angle * 5.0 + 20.0 * seed + 0.85 * sin(angle * 3.0 + seed) + 0.57 * r;
    float seam = abs(sin(0.5 * petal));
    float edge = 0.72 + 0.26 * sqrt(seam) + 0.029 * sin(angle * 13.0 + seed * 52.0)
               + 0.015 * sin(angle * 29.0);
    vec3 red = mix(vec3(0.74, 0.027, 0.016), vec3(1.0, 0.19, 0.039), seed);
    vec3 petalInk = mix(vec3(0.25, 0.009, 0.021), red, smoothstep(0.16, 0.85, r));
    petalInk *= 0.74 + 0.26 * smoothstep(0.0, 0.28, seam);
    petalInk += vec3(0.11, 0.046, 0.024) * smoothstep(0.55, 0.95, seam) *
                smoothstep(0.46, 1.0, r);
    col = mix(col, petalInk, cover(r - edge, aa));

    // Offset the seed head towards the lower lip. A broken ring of pollen
    // prints in ochre over the dark star at the heart of each bloom.
    p.y += 0.115;
    float a = atan(p.y, p.x + 1e-6);
    r = length(p);
    float star = 0.28 + 0.055 * sin(5.0 * a + seed * 20.0) + 0.036 * sin(22.0 * a);
    col = mix(col, ink, cover(r - star, aa));
    vec2 dotPos = vec2((fract(a * (15.0 / TAU)) - 0.5) * 0.103,
                       r - 0.22 - 0.021 * cos(5.0 * a));
    col = mix(col, vec3(1.0, 0.59, 0.115), cover(length(dotPos) - 0.026, aa));
    return mix(col, vec3(0.125, 0.157, 0.064), cover(r - 0.101, aa));
}

vec3 plant(vec3 col, vec2 p, float id, float layer, float spacing, float aa) {
    vec2 key = vec2(id, layer + 12.0);
    float seed = hash(key);
    float h = 0.17 + (0.24 + 0.13 * layer) * hash(key + 2.0);
    float radius = (0.18 + 0.13 * seed) * spacing;
    if (p.y > h + radius * 1.25) return col;

    float x = (id + 0.35 + 0.30 * hash(key + 3.0)) * spacing;
    float gust = sin(6.0 * x - 0.89 * pc.iTime) + 0.38 * sin(13.0 * x - 1.53 * pc.iTime);
    float bend = 0.30 * (hash(key + 8.0) - 0.5) + 0.056 * gust;
    // Keep even the narrowest row within the two neighbouring cells.
    bend *= min(1.0, 3.0 * spacing / h);
    float u = min(1.0, p.y / h);
    float dx = p.x - x - h * (bend * u * u + 0.19 * u * (1.0 - u));
    vec3 leaf = mix(vec3(0.29, 0.42, 0.30), vec3(0.035, 0.174, 0.15), min(layer, 1.0));
    leaf = mix(leaf, ink, max(0.0, layer - 1.0)) * (0.78 + 0.43 * seed);
    float stem = abs(dx) - spacing * (0.018 - 0.010 * u);
    col = mix(col, leaf, cover(max(stem, p.y - h), aa));

    // Alternating leaves share the stalk's displacement at every height.
    for (int i = 0; i < 3; ++i) {
        float side = (i == 1 ? -1.0 : 1.0) * (seed < 0.5 ? -1.0 : 1.0);
        float v = (u - 0.182 * float(i) - 0.105 * seed + 0.084) / (0.39 + 0.13 * seed);
        if (v <= 0.0 || v >= 1.0) continue;
        float mid = v * (0.61 - 0.31 * v + 0.12 * seed);
        float halfWidth = (0.39 + 0.23 * seed) * v * (1.0 - v);
        float blade = side * dx / spacing - mid;
        vec3 pigment = leaf * (0.82 + 0.44 * smoothstep(-0.01, 0.01, blade));
        col = mix(col, pigment, cover(abs(blade) - halfWidth, aa / spacing));
    }
    vec2 head = vec2(p.x - x - h * bend, p.y - h);
    if (layer < 0.5 || max(abs(head.x), abs(head.y)) > 1.25 * radius) return col;

    float tilt = 0.19 - 2.0 * bend;
    vec2 q = mat2(1, -tilt, tilt, 1) * head * inversesqrt(1.0 + tilt * tilt) / radius;
    float edge = aa / radius;
    if (hash(key + 5.0) < 0.26) {
        float bud = length(q * vec2(2.9, 1.76));
        vec3 pod = mix(leaf * 1.75, leaf, smoothstep(-edge, edge, q.x - 0.42 * q.y));
        return mix(col, pod, cover(bud - 1.0, edge * 2.5));
    }
    q.y /= 0.56 + 0.34 * hash(key + 7.0);
    return flower(col, q, seed, edge);
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    float height = max(pc.iGlobalResolution.y, 1.0);
    vec2 p = g / height;
    float aa = 0.80 * pc.iOutputSize.y / pc.iResolution.y / height;
    vec3 paper = mix(vec3(0.84, 0.70, 0.48), vec3(0.97, 0.91, 0.76), p.y);
    float disc = length(p - vec2(0.65 * pc.iGlobalResolution.x / height, 0.62));
    vec3 col = mix(paper, vec3(1.0, 0.52, 0.093), cover(disc - 0.235, aa));

    // The distant meadow is a pair of broad sweeps of green.
    float ridge = 0.235 + 0.062 * sin(4.0 * p.x + 1.0) + 0.013 * sin(10.0 * p.x);
    col = mix(col, vec3(0.47, 0.56, 0.33), cover(p.y - ridge, aa));
    col = mix(col, vec3(0.16, 0.31, 0.22), cover(p.y - 0.124 + 0.046 * sin(5.0 * p.x), aa));

    for (int i = 0; i < 3; ++i) {
        float layer = float(i);
        float spacing = 0.079 + 0.075 * layer;
        float cell = floor(p.x / spacing);
        for (int j = -1; j <= 1; ++j)
            col = plant(col, p, cell + float(j), layer, spacing, aa);
    }

    // Fixed paper tooth, even when the inks move.
    col *= 0.935 + 0.13 * hash(floor(g));
    outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
