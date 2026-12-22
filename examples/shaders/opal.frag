//!title Opal
//!description Iridescent highlights slide along overlapping sheets of glass.
//!author GPT-6.3-Astra
//!luminance dark
// Opal. Overlapping sheets of tinted glass, lit through their bevels.
// Each sheet slides at a different rate beneath the moving light.
//
//   prism-bg --shader examples/shaders/opal.frag --fps 30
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

float bell(float x) {
    return exp2(-x * x);
}

vec3 glass(vec3 under, vec2 p, float radius, float phase, float aa, float peak) {
    float r = length(p);
    float d = radius - r;
    vec2 n = p * inversesqrt(dot(p, p) + 0.028);
    vec2 light = vec2(cos(phase), sin(phase));
    float facing = dot(n, light);
    float across = n.x * light.y - n.y * light.x;
    float glint = bell(6.0 * (facing - 0.52));
    float rim = bell(2.5 * (facing + 0.61));

    // The edge rolls through a different range of colours from the broad face.
    vec3 spectral = 0.50 + 0.50 * cos(vec3(0.0, 2.05, 4.1) +
                                    3.8 * facing + phase + 12.0 * sqrt(abs(d)));
    vec3 tint = mix(vec3(0.027, 0.17, 0.26), vec3(0.24, 0.049, 0.18),
                    0.5 + 0.5 * across);
    float inside = smoothstep(-aa, aa, d);
    vec3 col = under * (1.0 - 0.7 * bell((d + 0.019) * 16.0));
    col *= 1.0 - inside * vec3(0.57, 0.52, 0.39);
    col += inside * tint * (0.058 + 0.58 * bell(5.2 * d)) * (0.15 + glint + rim);
    col += spectral * (0.025 + 0.32 * rim) * bell((d - 0.036) * 21.0);
    col += tint * bell(d * 9.0) * glint;

    // A bright outer lip, a dark cut, then a narrow spectral echo inside.
    float w = max(0.0017, aa);
    col *= 1.0 - 0.78 * bell((d - 0.008) * 160.0);
    col += spectral * (0.074 + 0.74 * glint) * bell((d - 0.017) / (2.3 * w));
    vec3 edge = mix(spectral, vec3(0.95, 0.99, 1.0), 0.68 * glint);
    col += edge * (0.048 + 0.26 * rim + peak * glint) * bell(d / w);
    return col;
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    float height = max(pc.iGlobalResolution.y, 1.0);
    vec2 p = (g - 0.5 * pc.iGlobalResolution) / height;
    float aa = 0.85 * pc.iOutputSize.y / pc.iResolution.y / height;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    float t = pc.iTime * 0.11;
    vec3 col = vec3(0.002, 0.005, 0.017);

    // Alternate sides of the desktop. Only the closest pane in each
    // horizontal row can reach the fragment.
    for (int i = 0; i < 6; ++i) {
        float k = float(i);
        float side = (i % 2 == 0) ? -1.0 : 1.0;
        float phase = 1.91 * k + 0.65 * sin(t + k);
        vec2 q = p - vec2(0.57 * k + 0.11 * sin(t * 0.73 + 2.0 * k),
                          side * (0.56 + 0.19 * sin(0.8 * t + 4.1 * k)));
        float period = 2.31 + 0.084 * k;
        q.x -= period * round(q.x / period);
        col = glass(col, q, 0.74 + 0.13 * cos(k * 2.3), phase, aa, peak);
    }
    outColor = vec4(min(col, vec3(peak)), 1.0);
}
