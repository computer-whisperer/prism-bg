//!title Moon Jellies
//!description Translucent jellyfish pulse and drift upward through shafts of blue light.
//!author GPT-6.3-Astra
//!luminance dark
// Moon jellies. A pulse travels from the bell down the trailing arms.
// Layers rise at different rates through shafts of blue light.
//
//   prism-bg --shader examples/shaders/moon-jellies.frag --fps 30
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

// Local units are bell radii. The lower rim is an ellipse seen from below.
vec3 jelly(vec2 p, float phase, float seed, float aa, float peak) {
    float beat = sin(phase);
    vec3 hue = mix(vec3(0.045, 0.60, 0.97), vec3(0.83, 0.15, 0.56), seed);
    vec3 light = mix(hue, vec3(0.79, 0.99, 1.0), 0.48);
    float w = 0.90 + 0.10 * beat;
    float h = 0.81 - 0.13 * beat;
    float x = p.x / w;
    float y = p.y - 0.09 * x * x;
    vec3 col = hue * 0.115 * exp2(-1.4 * dot(p, p));

    if (p.y < 0.20) {
        float z = max(-p.y, 0.0);
        float twist = phase - z * 3.7;
        float dx = p.x - z * (0.078 * sin(twist * 0.46) + 0.053 * cos(twist));
        // Four ruffled oral arms, then the longer, hair-fine tendrils.
        float arms = 0.0;
        for (int i = 0; i < 4; ++i) {
            float k = float(i);
            float curl = twist + k * 1.71;
            float dist = dx - (0.20 + 0.084 * z) * sin(curl + 0.42 * sin(8.0 * z));
            float width = 0.075 + 0.045 * sin(11.0 * z + curl);
            arms += glow(dist / width) * (0.45 + 0.35 * sin(14.0 * z + 2.4 * k + twist));
        }
        col += light * (0.29 * arms) * (1.0 - smoothstep(0.35, 2.25, z))
             * cover(p.y - 0.06, 0.11);
        float threads = 0.0;
        for (int i = 0; i < 9; ++i) {
            float k = float(i);
            float s = (k - 4.0) * 0.213;
            float lengthScale = 2.45 + 0.81 * sin(k * 7.2 + seed * 18.0);
            float bend = (w - 0.14 * z) * s + 0.06 * sin(1.13 * twist + 2.2 * k);
            float width = max(aa, 0.011);
            float d = (dx - bend) / width;
            threads += glow(d) * (0.011 / width) * (1.0 - smoothstep(0.3, lengthScale, z));
        }
        col += hue * 0.65 * threads * cover(p.y - 0.02, 0.06);
    }

    if (abs(x) < 1.1 && y > -0.30) {
        float rim = sqrt(max(0.0, 1.0 - x * x));
        float bottom = y + 0.19 * rim;
        float r = length(vec2(x, max(y, 0.0) / h));
        float mask = cover(max(r - 1.0, -bottom), aa);
        // The radial ribs converge above the crown. Grazing rays pick up
        // more pigment through the curved skin than rays through the centre.
        float angle = atan(x, max(0.01, 1.21 - y / h));
        float rib = pow(0.5 + 0.5 * cos(27.0 * angle + 0.82 * sin(phase)), 5.0);
        float edge = glow((r - 0.98) / max(aa, 0.030));
        float lip = glow((bottom - 0.017 * sin(29.0 * x)) / max(aa, 0.027));
        col += mask * hue * (0.20 + 0.56 * r * r * r + 0.23 * rib);
        col += light * (0.33 * edge + 0.71 * lip) * peak * mask;
        col += light * 0.38 * glow((y - 0.14 * rim) * 16.0) * mask;
        col += vec3(0.57, 0.85, 1.0) * glow((r - 0.84) * 14.0)
             * glow((x + 0.33) * 3.7) * mask;
    }
    return col;
}

vec3 shoal(vec2 p, vec2 spacing, float speed, float t, float aa, float peak) {
    p.y -= speed * t;
    // Stagger the columns. A whole jelly, including the longest tendril,
    // fits inside its cell for every beat.
    p.y += spacing.y * hash(vec2(floor(p.x / spacing.x), 17.0));
    vec2 id = floor(p / spacing);
    float seed = hash(id);
    float phase = 2.05 * t + 12.0 * seed;
    float size = spacing.y * (0.102 + 0.064 * hash(id + 1.7));
    vec2 centre = vec2(0.5 + 0.14 * sin(0.35 * t + 23.0 * seed),
                       0.704 + 0.056 * (seed - 0.5) - 0.008 * cos(phase));
    vec2 q = (fract(p / spacing) - centre) * spacing / size;
    if (abs(q.x) > 1.35 || q.y < -3.4 || q.y > 1.35) return vec3(0);
    float fade = 1.0 - smoothstep(1.08, 1.35, max(abs(q.x), q.y));
    return jelly(q, phase, seed, aa / size, peak) * fade;
}

void main() {
    float height = max(pc.iGlobalResolution.y, 1.0);
    vec2 p = (pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize) / height;
    float aa = 0.80 * pc.iOutputSize.y / pc.iResolution.y / height;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    float t = pc.iTime;
    float u = p.x - 0.38 * p.y;
    float rays = 0.46 + 0.21 * sin(11.3 * u - t * 0.17)
               + 0.15 * cos(25.1 * u + 0.19 * t) + 0.10 * sin(46.4 * u - t * 0.09);
    vec3 col = vec3(0.0019, 0.004, 0.018) + vec3(0.006, 0.123, 0.187)
             * rays * exp2(3.6 * (p.y - 1.0));

    // Pull back on narrow desktops to keep multiple bells in view.
    float zoom = 1.0 + 0.65 * (1.0 - smoothstep(0.55, 1.1, pc.iGlobalResolution.x / height));
    p *= zoom;
    aa *= zoom;
    vec2 s = (p - vec2(0, t * 0.014)) * 22.0;
    float dust = hash(floor(s));
    vec2 d = fract(s) - 0.5 + 0.32 * sin(vec2(35, 14) * dust + t * 0.45);
    col += vec3(0.35, 0.8, 1) * dust * dust * 0.35 * exp2(-600.0 * dot(d, d));

    col += 0.28 * shoal(p + vec2(0.03, 0.25), vec2(0.39, 0.62), 0.017, t, aa, 1.0);
    col += shoal(p + vec2(0.12, 0.69), vec2(0.86, 1.37), 0.042, t, aa, peak);
    outColor = vec4(min(col, vec3(peak)), 1.0);
}
