//!title Koi Garden
//!description Koi flick their tails as they swim beneath lily pads and pink blooms.
//!author GPT-6.3-Astra
//!luminance bright
// Koi Garden. A sunlit pond seen from above. Each fish follows the
// tangent of its path, with the stroke growing stronger towards the tail.
//
//   prism-bg --shader examples/shaders/koi-garden.frag --fps 30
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

vec3 koi(vec3 col, vec2 p, float lane, float t, float aa) {
    float dir = lane == 1.0 ? -1.0 : 1.0;
    float spacing = 1.04 + lane * 0.095;
    float offset = mod(dir * t * 0.067 * spacing, 8.0 * spacing)
                 + spacing * (lane == 1.0 ? 0.98 : 0.22 + 0.25 * lane);
    float i = round((p.x - offset) / spacing);
    float x = offset + i * spacing;
    float seed = hash(vec2(mod(i, 8.0), lane + 3.0));
    float bend = x * 5.7 + 2.5 * lane + 6.28 * seed;
    float y = 0.20 + 0.30 * lane + 0.108 * sin(bend);
    float size = 0.194 + 0.044 * seed;
    vec2 v = (p - vec2(x, y)) / size;
    if (dot(v, v) > 2.56) return col;
    vec2 fwd = dir * normalize(vec2(1.0, 0.108 * 5.7 * cos(bend)));
    vec2 q = vec2(dot(v, fwd), dot(v, vec2(-fwd.y, fwd.x)));
    aa /= size;
    float phase = 3.4 * t + 11.0 * seed;
    float stroke = 0.60 - q.x;
    q.y -= 0.105 * stroke * stroke * sin(phase + 3.2 * q.x);
    float u = clamp((q.x + 0.65) / 1.45, 0.0, 1.0);
    float width = (0.045 + 0.27 * u) * sqrt(4.0 * u * (1.0 - u));
    float body = max(abs(q.y) - width, max(-0.65 - q.x, q.x - 0.80));
    vec2 shadow = v + vec2(-0.065, 0.20);
    col *= 1.0 - 0.37 * exp2(-4.0 * dot(shadow, shadow));

    // Translucent paired fins and a forked fan, all in the bent body frame.
    vec2 fin = vec2(q.x - 0.16, abs(q.y) - 0.23);
    fin.x += fin.y * (0.76 + 0.26 * sin(phase));
    float paddle = length(fin * vec2(1.35, 1)) - 0.155;
    float tail = max(abs(q.y) - 0.063 + 0.46 * (q.x + 0.57),
                     length(vec2(q.x + 0.762, abs(q.y) - 0.198)) - 0.280);
    float ray = abs(q.y) / max(0.16, -0.36 - q.x);
    float comb = sin(tail < paddle ? 63.0 * ray : 84.0 * fin.x);
    col = mix(col, vec3(1.0, 0.91, 0.68), (0.63 + 0.16 * comb) * cover(min(paddle, tail), aa));
    if (body > aa) return col;

    vec3 ivory = vec3(1.0, 0.94, 0.78);
    vec3 red = mix(vec3(0.97, 0.036, 0.008), vec3(1.0, 0.34, 0.01), seed * seed);
    vec3 ink = vec3(0.013, 0.027, 0.042);
    float spots = sin(q.x * 15.0 + 7.0 * seed + sin(q.y * 10.0))
                + 0.54 * cos(q.y * 18.0 - 13.0 * q.x) + 0.26 * sin(q.x * 32.0 + q.y * 21.0);
    vec3 skin = mix(ivory, red, cover(spots - 0.29, 11.0 * aa));
    float sumi = sin(q.x * 25.0 + seed * 35.0) + cos(27.0 * q.y + 9.0 * q.x);
    if (seed > 0.41) skin = mix(skin, ink, cover(1.23 - sumi, aa * 19.0));
    skin *= 0.68 + 0.32 * smoothstep(0.0, 0.16, -body);
    float scales = cos(89.0 * q.x + 1.7 * cos(56.0 * q.y));
    skin *= 1.0 - 0.07 * smoothstep(0.28, 1.0, scales) * cover(q.x - 0.31, aa)
          * (1.0 - smoothstep(0.006, 0.030, aa));
    skin += 0.19 * cover(abs(q.y + 0.016) - 0.018, 0.033);
    float eye = length(vec2(q.x - 0.59, abs(q.y) - 0.144));
    skin = mix(skin, ivory, cover(eye - 0.034, aa));
    skin = mix(skin, ink, cover(eye - 0.023, aa));
    return mix(col, skin, cover(body, aa));
}

vec3 pad(vec3 col, vec2 q, float angle, float aa) {
    float r = length(q);
    if (r > 1.5) return col;
    col *= 1.0 - 0.52 * cover(length(q + vec2(0.07, 0.22)) - 0.91, 0.24);
    float a = atan(q.y, q.x + 0.00001) + angle;
    float d = r - 0.95 - 0.034 * sin(5.0 * a) - 0.011 * sin(29.0 * a);
    d = max(d, (cos(a) * 0.19 - abs(sin(a))) * r);
    vec3 leaf = mix(vec3(0.035, 0.29, 0.126), vec3(0.49, 0.73, 0.095),
                    0.47 + 0.23 * q.y + 0.23 * cos(angle));
    float vein = abs(sin(a * 7.0 + 0.2 * r)) * r;
    leaf += vec3(0.17, 0.14, 0.05) * (1.0 - smoothstep(0.0, 0.09, vein)) * (1.0 - r);
    leaf += 0.18 * cover(-d - 0.02, aa);
    return mix(col, leaf, cover(d, aa));
}

vec3 lotus(vec3 col, vec2 q, float aa) {
    float r = length(q);
    if (r > 1.25) return col;
    col *= 1.0 - 0.42 * cover(length(q + vec2(0.05, 0.12)) - 0.77, 0.30);
    float a = atan(q.y, q.x + 0.00001);
    for (int i = 0; i < 3; ++i) {
        float k = float(i);
        float petal = mod(a + k * 1.12, 0.78539816) - 0.39269908;
        vec2 s = r * vec2(cos(petal), sin(petal)) / (1.0 - 0.23 * k);
        float d = length((s - vec2(0.49, 0)) * vec2(1, 2.9)) - 0.51;
        vec3 pink = mix(vec3(0.89, 0.095, 0.30), vec3(1, 0.94, 0.91), s.x);
        col = mix(col, pink, cover(d, aa));
    }
    return mix(col, vec3(1, 0.66, 0.025), cover(r - 0.15, aa));
}

void main() {
    // Run the swimming paths along the longer axis of the pond.
    vec2 p = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    if (pc.iGlobalResolution.x < pc.iGlobalResolution.y) p = p.yx;
    float h = max(1.0, min(pc.iGlobalResolution.x, pc.iGlobalResolution.y));
    p /= h;
    float aa = 0.8 * pc.iOutputSize.y / pc.iResolution.y / h;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    float t = pc.iTime;
    float pool = 0.55 + 0.18 * sin(p.x * 5.8 + p.y * 3.2) + 0.25 * p.y;
    vec3 col = mix(vec3(0.004, 0.078, 0.145), vec3(0.074, 0.65, 0.53), pool);
    for (int j = 0; j < 3; ++j) col = koi(col, p, float(j), t, aa);

    vec2 w = 23.0 * p;
    w += 0.85 * sin(w.yx * 0.83 + 0.43 * t) + 0.4 * cos(1.48 * w - 0.49 * t);
    float ripple = sin(w.x) + sin(w.y) + 0.6 * sin(0.69 * w.x + w.y + t * 0.72);
    col += vec3(0.42, 0.93, 0.86) * (0.067 / (1.0 + 41.0 * ripple * ripple));
    col += peak * vec3(1, 0.97, 0.73) * smoothstep(2.48, 2.60, ripple);

    for (int i = 0; i < 2; ++i) {
        float row = float(i);
        float x = p.x - 0.12 - 0.77 * row;
        float id = round(x / 1.22);
        float s = hash(vec2(id, row + 2.0));
        vec2 q = vec2(x - id * 1.22, p.y - mix(0.11, 0.89, row));
        q += 0.013 * sin(vec2(0.48, 0.61) * t + 9.0 * s);
        q.y += 0.14 * (s - 0.5);
        float a = s * 6.28 + 0.10 * sin(t * 0.57);
        col = pad(col, (q - vec2(0.196, 0.05)) / 0.096, a + 2.3, aa / 0.096);
        col = pad(col, (q + vec2(0.133, 0.098)) / 0.115, a - 1.5, aa / 0.115);
        col = pad(col, q / 0.158, a, aa / 0.158);
        col = lotus(col, (q - vec2(0.092, 0.041 - 0.093 * row)) / 0.083, aa / 0.083);
    }
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
