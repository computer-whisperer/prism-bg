//!title Highline
//!description Red gondolas glide over a valley of pines and snowy peaks.
//!author GPT-6.3-Astra
//!luminance bright
// Highline. A scarlet cable car above an alpine valley, in the flat inks
// of a travel poster. The cable and the wheel trucks use the same curve.
//
//   prism-bg --shader examples/shaders/highline.frag --fps 30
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

float cover(float d, float aa) {
    return 1.0 - smoothstep(-aa, aa, d);
}

float hash(vec2 p) {
    vec3 q = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// Polygonal ridges. Each fold has a sunlit face and a cool blue face.
float ridge(float x, float seed) {
    float i = floor(x);
    return mix(hash(vec2(i, seed)), hash(vec2(i + 1.0, seed)), fract(x));
}

vec3 mountains(vec3 col, vec2 p, float k, float aa) {
    float x = p.x * (2.6 + k) + k * 13.7;
    float h = 0.34 - 0.064 * k + 0.37 * ridge(x, 3.0)
            + 0.106 * ridge(3.1 * x, 6.0) + 0.033 * ridge(13.0 * x, 9.0)
            + 0.013 * ridge(39.0 * x, 1.0);
    // The windward edges of snow fields break into long diagonal fingers.
    float u = x + 1.37 * p.y;
    float v = x - 2.03 * p.y;
    float fold = ridge(3.0 * u, 2.0) + 0.42 * ridge(9.0 * v, 4.0)
               + 0.2 * ridge(32.0 * u, 7.0);
    float sun = smoothstep(0.74 - aa * 8.0, 0.74 + aa * 8.0, fold);
    float snow = 0.45 + 0.096 * ridge(13.0 * u, 3.0)
               + 0.076 * ridge(7.0 * v, 8.0) - 0.1 * (fold - 0.7);
    vec3 ice = mix(vec3(0.39, 0.63, 0.77), vec3(1.0, 0.95, 0.79), sun);
    vec3 rock = mix(vec3(0.038, 0.138, 0.226), vec3(0.16, 0.33, 0.44), sun);
    vec3 mountain = mix(rock, ice, cover(snow - p.y, 2.0 * aa));
    float mist = 0.23 * (1.0 - k) + 0.58 * (1.0 - smoothstep(0.18, 0.5, p.y));
    return mix(col, mix(mountain, vec3(0.72, 0.82, 0.81), mist), cover(p.y - h, aa));
}

vec3 forest(vec3 col, vec2 p, float k, float aa) {
    float base = 0.26 - 0.153 * k + 0.105 * sin(4.1 * p.x + 2.9 * k)
               + 0.054 * ridge(p.x * 6.0, k + 8.0);
    vec3 pine = mix(vec3(0.031, 0.158, 0.193), vec3(0.004, 0.042, 0.067), k);
    float size = 0.017 + 0.017 * k;
    float x = p.x / size;
    float seed = hash(vec2(floor(x), k));
    float y = (p.y - base) / (size * (1.4 + 3.1 * seed));
    float tier = fract(4.0 * max(y, 0.0));
    float branch = (1.0 - y) * (0.65 - 0.23 * tier);
    float d = (abs(fract(x) - 0.5) - branch) * size;
    return mix(col, pine, cover(min(p.y - base, d), aa));
}

float cable(float x) {
    float span = fract(x / 2.3 + 0.36) - 0.5;
    return 0.727 + 1.44 * span * span;
}

float box(vec2 p, vec2 b, float r) {
    vec2 d = abs(p) - b + r;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r;
}

vec3 gondola(vec3 col, vec2 p, float x, float aa, float peak) {
    vec3 metal = vec3(0.008, 0.033, 0.051);
    float dx = p.x - x;
    float y = cable(x) - p.y;
    float wheelX = dx < 0.0 ? -0.014 : 0.014;
    float wheel = length(vec2(dx - wheelX, cable(x + wheelX) - p.y)) - 0.006;
    float bar = max(abs(cable(p.x) - p.y - 0.006) - 0.002, abs(dx) - 0.019);
    float hanger = max(abs(dx - 0.008 * sin(58.0 * y)) - 0.003, abs(y - 0.034) - 0.030);
    col = mix(col, metal, cover(min(wheel, min(bar, hanger)), aa));

    vec2 q = vec2(dx, y - 0.116);
    float hull = box(q, vec2(0.074, 0.055), 0.015);
    vec3 red = mix(vec3(0.91, 0.048, 0.018), vec3(0.46, 0.013, 0.014),
                   smoothstep(0.027, 0.052, dx));
    vec3 paint = mix(red, metal, cover(q.y + 0.046, aa));
    paint = mix(paint, vec3(1.0, 0.76, 0.47), cover(abs(q.y - 0.023) - 0.0025, aa));
    float pane = box(q + vec2(0, 0.012), vec2(0.067, 0.026), 0.006);
    pane = max(pane, 0.003 - abs(abs(dx) - 0.024));
    vec3 window = mix(metal, vec3(0.105, 0.31, 0.40), smoothstep(-0.01, 0.02, -q.y));
    float shine = abs(dx + 0.53 * q.y - 0.044 * sin(5.0 * x));
    window += vec3(0.27, 0.44, 0.51) * cover(shine - 0.008, aa);
    window += vec3(1.0, 0.89, 0.66) * peak * cover(shine - 0.0014, aa);
    paint = mix(paint, window, cover(pane, aa));
    paint = mix(paint, metal, cover(0.048 - q.y, aa));
    return mix(col, paint, cover(hull, aa));
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    float height = max(pc.iGlobalResolution.y, 1.0);
    vec2 p = (g - vec2(0.5 * pc.iGlobalResolution.x, 0)) / height;
    float aa = 0.85 * pc.iOutputSize.y / pc.iResolution.y / height;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    vec3 col = mix(vec3(0.86, 0.90, 0.78), vec3(0.076, 0.45, 0.64),
                   smoothstep(0.32, 1.05, p.y));
    float sun = length(p - vec2(-0.22 * pc.iGlobalResolution.x / height, 0.805));
    col = mix(col, vec3(1.0, 0.78, 0.36), cover(sun - 0.102, aa));
    float bank = floor(p.y * 19.0);
    float cloud = ridge(p.x * 3.6 - pc.iTime * 0.032, bank);
    float band = abs(fract(p.y * 19.0) - 0.27 - 0.46 * hash(vec2(bank, 6.0)));
    col = mix(col, vec3(1.0, 0.97, 0.85), 0.42 * smoothstep(0.54, 0.97, cloud)
              * cover(band - cloud * 0.12, aa * 19.0));

    col = mountains(col, p, 0.0, aa);
    col = mountains(col, p, 1.0, aa);
    if (p.y < 0.55) {
        col = forest(col, p, 0.0, aa);
        col = forest(col, p, 1.0, aa);
    }
    col = mix(col, vec3(0.009, 0.032, 0.054), cover(abs(p.y - cable(p.x)) - 0.0017, aa));
    float offset = -0.15 + mod(0.036 * pc.iTime, 0.98);
    float x = offset + 0.98 * round((p.x - offset) / 0.98);
    if (abs(p.x - x) < 0.09 && p.y > 0.53)
        col = gondola(col, p, x, aa, peak);

    col *= 0.96 + 0.08 * hash(floor(g));
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
