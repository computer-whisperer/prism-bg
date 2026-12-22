//!title Signal Weave
//!description Sparks trace interlaced ribbons of copper and turquoise.
//!author GPT-6.3-Astra
//!luminance dark
// Signal Weave. Copper and turquoise conductors interlace over dark enamel.
// Glints run along the strands and disappear beneath each crossing.
//
//   prism-bg --shader examples/shaders/signal-weave.frag --fps 30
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

float glow(float x) {
    return exp2(-x * x);
}

// x is measured across the ribbon, y runs continuously along its length.
vec3 ribbon(vec3 col, vec2 p, float dir, float aa, float peak) {
    float lane = round(p.x);
    float x = p.x - lane;
    float d = abs(x);
    if (d > 0.46) return col;
    float seed = hash(vec2(lane + 3.0, dir));
    float t = pc.iTime;
    vec3 metal = dir > 0.0 ? vec3(0.83, 0.38, 0.108) : vec3(0.029, 0.54, 0.57);
    vec3 hot = mix(metal, vec3(1.0, 0.94, 0.73), 0.48);

    // The upper ribbon casts a soft shadow across the lower one.
    col *= 1.0 - 0.92 * (1.0 - smoothstep(0.14, 0.38, abs(x + 0.042)));
    float phase = 3.141593 * p.y + 0.24 * sin(t * 0.37 + lane);
    float wash = 0.48 + 0.37 * sin(phase + lane * 3.141593) + 0.15 * cos(2.0 * phase);
    float rail = abs(d - 0.132);
    float bead = mod(p.y * dir - t * (0.28 + 0.24 * seed) + 4.0 * seed + 1.6, 3.2) - 1.6;
    float trail = glow(bead / (bead < 0.0 ? 0.42 : 0.066));
    float shine = glow(bead / 0.068);
    float stripe = glow(x / 0.033);

    vec3 face = metal * (0.042 + 0.13 * wash + 0.024 * cos(x * 329.0));
    face *= 0.40 + 0.60 * smoothstep(0.052, 0.075, d);
    face += metal * (0.16 + 0.42 * wash) * cover(rail - 0.017, aa);
    face += hot * wash * cover(abs(rail - 0.013) - 0.0045, aa);
    face += hot * (0.17 + 0.24 * wash) * cover(abs(d - 0.067) - 0.004, aa);
    face += metal * (0.052 + 0.98 * trail) * stripe;
    face += hot * (0.63 * trail + peak * shine) * cover(abs(x) - 0.013, aa);
    face += hot * peak * cover(length(vec2(x, bead)) - 0.034, aa);

    col = mix(col, face, cover(d - 0.164, aa));
    return col + metal * glow(d / 0.124) * (0.17 * trail + 0.55 * shine);
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    float scale = 3.1 / max(pc.iGlobalResolution.y, 1.0);
    vec2 p = (g - pc.iGlobalResolution * 0.5) * scale;
    float aa = 0.85 * scale * pc.iOutputSize.y / pc.iResolution.y;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    vec3 col = vec3(0.002, 0.005, 0.013) + vec3(0.009, 0.017, 0.03) * glow(length(p) * 0.46);
    p = 0.70710678 * vec2(p.x + p.y, p.x - p.y);
    p += vec2(0.184, -0.184) * sin(3.141593 * p.yx);

    // Change drawing order halfway between tracks, out of reach of both
    // the crossing and its shadow.
    if (mod(round(p.x) + round(p.y), 2.0) == 0.0) {
        col = ribbon(col, p, 1.0, aa, peak);
        col = ribbon(col, p.yx, -1.0, aa, peak);
    } else {
        col = ribbon(col, p.yx, -1.0, aa, peak);
        col = ribbon(col, p, 1.0, aa, peak);
    }
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
