//!title Murmuration
//!description A flock of starlings folds and stretches over a derelict pier at sunset.
//!author Claude Opus 5.6
//!luminance bright
// Murmuration. Starlings gather at dusk over the ribs of a derelict pier.
// The flock is a stack of thin slices through one folding volume. Birds live
// on a grid in the folded space, so they bunch and stretch with the turns.
//
//   prism-bg --shader examples/shaders/murmuration.frag --fps 30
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

const int SLICES = 11;

// Screen offset from the flock's centre -> position in the unfolded flock.
vec2 unfold(vec2 q, float z, float t) {
    float a = 0.42 * sin(0.13 * t) + 0.30 * z;
    q = mat2(cos(a), -sin(a), sin(a), cos(a)) * q;
    q.y += 0.125 * sin(3.1 * q.x + 0.41 * t + 0.9 * z)
         + 0.045 * sin(6.7 * q.x - 0.63 * t + 2.0 * z);
    q.x += 0.120 * sin(5.2 * q.y + 0.33 * t - 1.3 * z);
    return q;
}

// Fraction of the light that the birds block.
float flock(vec2 p, float aa) {
    float t = pc.iTime;
    float halfW = 0.5 * pc.iGlobalResolution.x / max(pc.iGlobalResolution.y, 1.0);
    vec2 centre = vec2(max(halfW - 0.55, 0.12) * sin(0.047 * t + 0.4),
                       0.63 + 0.075 * sin(0.119 * t));
    vec2 q = p - centre;
    if (abs(q.x) > 1.05 || abs(q.y) > 0.55) return 0.0;

    const float CELL = 0.0092;
    float clear = 1.0;
    for (int i = 0; i < SLICES; ++i) {
        float z = (float(i) + 0.5) / float(SLICES) * 2.0 - 1.0;
        vec2 u = unfold(q, z, t);
        // The body pinches and swells along its length.
        float girth = 0.150 * (1.0 + 0.62 * sin(3.4 * u.x + 0.37 * t));
        float r = length(vec3(u / vec2(0.74, girth), 0.9 * z));
        if (r > 1.35) continue;
        float density = 1.0 - smoothstep(0.35, 1.12, r + 0.55 * (noise(u * 9.0 + 7.0 * z) - 0.5));

        // Birds stream through the shape, each slice at its own speed.
        vec2 g = u / CELL + vec2(t * (3.4 + 0.9 * z), 0.6 * t * z) + 37.0 * float(i);
        vec2 id = floor(g);
        vec2 h = hash22(id + 1009.0 * float(i));
        float here = smoothstep(0.0, 0.12, density * 0.92 - h.x);
        if (here <= 0.0) continue;
        vec2 k = hash22(id + 1009.0 * float(i) + 517.0);
        vec2 d = (g - id - 0.5 - 0.46 * (k - 0.5)) * CELL;

        // Measure the bird in screen space, so that folds do not smear it.
        const float E = 0.002;
        mat2 fold = mat2((unfold(q + vec2(E, 0), z, t) - u) / E,
                         (unfold(q + vec2(0, E), z, t) - u) / E);
        d = inverse(fold) * d;
        // Wings catch the light together as a turn runs through the flock.
        float turn = 0.5 + 0.5 * sin(7.0 * u.x + 4.0 * u.y - 1.15 * t);
        float beat = 0.5 + 0.5 * sin(t * (13.0 + 5.0 * h.y) + 40.0 * k.x);
        float size = 0.00125 * (0.62 + 0.58 * turn) * (1.0 + 0.22 * z) * here;
        d.y -= (0.62 * beat - 0.18) * abs(d.x);
        float bird = length(d / vec2(1.75, 0.58)) - size;
        clear *= 1.0 - 0.94 * cover(bird, aa) * min(1.0, 1.6 * size / aa);
    }
    return 1.0 - clear;
}

vec3 sky(vec2 p, vec2 sun, float peak) {
    float y = clamp(p.y, 0.0, 1.0);
    vec3 col = mix(vec3(1.0, 0.45, 0.15), vec3(0.83, 0.37, 0.29), smoothstep(0.0, 0.20, y));
    col = mix(col, vec3(0.39, 0.29, 0.40), smoothstep(0.13, 0.47, y));
    col = mix(col, vec3(0.095, 0.155, 0.29), smoothstep(0.38, 1.0, y));
    float r = length(p - sun);
    col += vec3(0.62, 0.27, 0.05) * exp(-4.2 * r);
    // Long bars of cloud, lit from beneath.
    vec2 q = vec2(p.x * 1.5 - 0.006 * pc.iTime, p.y * 13.0);
    float bar = 0.6 * noise(q) + 0.28 * noise(q * vec2(2.7, 2.1)) + 0.12 * noise(q * 6.0);
    bar = smoothstep(0.50, 0.78, bar) * smoothstep(0.05, 0.22, y);
    col = mix(col, mix(vec3(1.0, 0.36, 0.17), vec3(0.17, 0.16, 0.28), smoothstep(0.1, 0.75, y)),
              0.62 * bar);
    // The glow can exceed white, so the disc must never replace it with less.
    return mix(col, max(col, vec3(1.0, 0.90, 0.56) * peak), cover(r - 0.047, 0.0014));
}

// Skeleton of an iron pier head: x from its middle, y from the waterline.
float pier(vec2 p) {
    float x = abs(p.x);
    float d = max(abs(p.y - 0.050) - 0.0034, x - 0.30);
    // Piles lean outwards and are cross-braced.
    float bay = (fract(p.x / 0.04) - 0.5) * 0.04;
    float pile = abs(abs(bay) - 0.0115 - 0.05 * (0.05 - p.y)) - 0.0015;
    float brace = max(abs(abs(bay) - abs(p.y - 0.024) * 0.62) - 0.0008, x - 0.28);
    d = min(d, max(min(pile, brace), max(abs(p.y - 0.024) - 0.027, x - 0.296)));
    // Pavilion: bare hoops, with a lantern on top.
    vec2 q = vec2(x, p.y - 0.053);
    float shell = length(q / vec2(0.150, 0.118)) - 1.0;
    float ribs = 1e3;
    for (int i = 0; i < 6; ++i) {
        float w = 0.150 * (float(i) + 0.5) / 5.5;
        ribs = min(ribs, abs(length(q * vec2(0.118 / w, 1.0)) - 0.118)
                         * mix(w / 0.118, 1.0, smoothstep(0.05, 0.11, q.y)) - 0.0013);
    }
    float rails = min(abs(q.y - 0.034), min(abs(q.y - 0.066), abs(q.y - 0.094))) - 0.0011;
    float frame = max(min(ribs, rails), max(shell * 0.1, -q.y));
    d = min(d, frame);
    d = min(d, max(x - 0.010, abs(q.y - 0.124) - 0.008));
    d = min(d, max(x - 0.0011, abs(q.y - 0.146) - 0.022));
    // One end pavilion still stands; the other has lost its roof.
    vec2 e = vec2(p.x + 0.245, p.y - 0.053);
    d = min(d, max(max(abs(e.x) - 0.036, abs(e.y - 0.020) - 0.020),
                   0.0050 - abs((fract(e.x / 0.018) - 0.5) * 0.018)));
    d = min(d, max(abs(e.x) - 0.95 * (0.080 - e.y), abs(e.y - 0.052) - 0.013));
    e.x = p.x - 0.245;
    d = min(d, max(abs((fract(e.x / 0.018) - 0.5) * 0.018) - 0.0014,
                   max(max(abs(e.x) - 0.036, -e.y), e.y - 0.026 - 0.42 * e.x)));
    return d;
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    float height = max(pc.iGlobalResolution.y, 1.0);
    float width = pc.iGlobalResolution.x / height;
    vec2 p = (g - vec2(0.5 * pc.iGlobalResolution.x, 0)) / height;
    float aa = 0.75 * pc.iOutputSize.y / pc.iResolution.y / height;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    const float SEA = 0.135;

    vec2 s = vec2(p.x, p.y - SEA);
    float wave = 0.0;
    if (s.y < 0.0) {
        float far = 1.0 / (0.016 - s.y);
        vec2 q = vec2(p.x * far * 0.75, far * 1.9);
        wave = noise(q + vec2(0.3, 0.45) * pc.iTime)
             + noise(q * 2.3 - vec2(0.5, -0.7) * pc.iTime) - 1.0;
        s = vec2(p.x + 0.10 * wave * (-s.y + 0.01), -s.y * (1.35 + 0.9 * wave));
    }
    vec2 sun = vec2(-0.21 * width, 0.028);
    vec3 col = sky(s, sun, peak);
    float birds = flock(vec2(s.x, s.y + SEA), p.y < SEA ? 3.0 * aa : aa);
    col = mix(col, vec3(0.040, 0.030, 0.052), birds);
    vec2 q = vec2(s.x - 0.23 * width, s.y);
    if (abs(q.x) < 0.33 && s.y < 0.25)
        col = mix(col, vec3(0.030, 0.020, 0.036), cover(pier(q), p.y < SEA ? 2.5 * aa : aa));
    if (p.y < SEA) {
        float depth = (SEA - p.y) / SEA;
        col = mix(col * vec3(0.84, 0.64, 0.56), vec3(0.055, 0.060, 0.11), 0.15 + 0.62 * depth);
        // A broken road of light under the sun.
        float road = exp(-pow((p.x - sun.x) / (0.035 + 0.16 * depth), 2.0));
        col += vec3(1.0, 0.44, 0.13) * road * smoothstep(0.12, 0.75, wave) * (0.35 + 0.55 * peak);
    }
    col += (hash22(floor(g * 2.0)).x - 0.5) * 0.006;
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
