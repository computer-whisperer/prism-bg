//!title Night Ferry
//!description A ferry crosses a moonlit harbour, breaking up the reflected skyline with its wake.
//!author GPT-6.3-Astra
//!luminance dark
// Night ferry. A harbour at blue hour, with one crossing for the whole
// desktop. The water reflects the same skyline and boat as the air above.
//
//   prism-bg --shader examples/shaders/night-ferry.frag --fps 30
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

float hash(vec2 p) {
    vec3 q = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

float noise(vec2 p) {
    vec2 i = floor(p), f = smoothstep(0.0, 1.0, fract(p));
    return mix(mix(hash(i), hash(i + vec2(1,0)), f.x),
               mix(hash(i + vec2(0,1)), hash(i + 1.0), f.x), f.y);
}

float cover(float d, float aa) {
    return 1.0 - smoothstep(-aa, aa, d);
}

vec3 harbour(vec2 p, float moonX, float aa, float peak) {
    vec2 m = p - vec2(moonX, 0.286);
    float r = length(m);
    vec3 sky = mix(vec3(0.003, 0.006, 0.026), vec3(0.064, 0.115, 0.235),
                   exp(-4.8 * p.y));
    sky += vec3(0.49, 0.105, 0.045) * exp(-11.0 * p.y) *
           (0.63 + 0.37 * cos(4.0 * m.x));
    sky += vec3(0.27, 0.13, 0.10) * exp(-9.0 * r);
    sky += vec3(1.0, 0.76, 0.48) * cover(r - 0.055, aa) * peak;

    // Wind shears thin banks of mist across the moon.
    vec2 q = p * vec2(4, 43) - vec2(pc.iTime * 0.027, 0.0);
    float mist = smoothstep(0.52, 0.91, 0.69 * noise(q) + 0.31 * noise(2.4 * q));
    sky = mix(sky, vec3(0.080, 0.048, 0.103), 0.58 * mist);

    // Skip layers above their maximum possible ridgeline or roof height.
    if (p.y > 0.192 + aa) return sky;
    for (int i = 0; i < 2; ++i) {
        float k = float(i);
        if (p.y > 0.192 - 0.052 * k + aa) break;
        vec2 u = vec2(p.x * (3.8 + k), 7.0 * k);
        float h = 0.064 - 0.052 * k + 0.098 * noise(u) + 0.023 * noise(u * 3.8)
                + 0.007 * noise(u * 16.0);
        vec3 hill = mix(vec3(0.103, 0.058, 0.104), vec3(0.025, 0.030, 0.066), k);
        sky = mix(sky, hill + vec3(0.11, 0.032, 0.02) * exp(-19.0 * p.y),
                  cover(p.y - h, aa));
    }

    // Quayside blocks with intermittent lit windows and lamps at the waterline.
    if (p.y > 0.095 + aa) return sky;
    float block = p.x * 34.0;
    float seed = hash(vec2(floor(block), 8.0));
    float h = 0.014 + 0.052 * seed * seed + 0.029 * noise(vec2(p.x * 5.0, 8.0));
    float roof = h - 0.006 * step(0.35, abs(fract(block) - 0.5));
    vec3 quay = vec3(0.005, 0.011, 0.028) * (0.7 + seed);
    vec2 cells = vec2(block * 5.0, p.y * 151.0);
    vec2 d = (abs(fract(cells) - 0.5) - vec2(0.19, 0.14)) / vec2(170, 151);
    vec3 lamp = mix(vec3(1.0, 0.34, 0.085), vec3(0.17, 0.76, 1.0), step(0.74, seed));
    quay += lamp * cover(max(d.x, d.y), aa) * smoothstep(0.76, 1.0, hash(floor(cells)));
    vec2 light = vec2((fract(block) - 0.5) / 34.0, p.y - 0.006);
    quay += lamp * seed * seed * (0.23 + peak * cover(length(light) - 0.0016, aa))
          * exp(-19000.0 * dot(light, light));
    return mix(sky, quay, cover(p.y - roof, aa));
}

vec3 ferry(vec3 col, vec2 p, float aa, float peak) {
    // Sloping bow, two passenger decks, wheelhouse, funnel and mast.
    float hull = max(abs(p.x - 0.34 * p.y) - 0.110 - 0.54 * p.y, p.y - 0.016);
    float decks = max(abs(p.x + 0.006) - 0.092, p.y - 0.042);
    float bridge = max(abs(p.x - 0.048) - 0.027, p.y - 0.055);
    float funnel = max(abs(p.x + 0.032 + 0.18 * p.y) - 0.010, p.y - 0.064);
    float mast = max(abs(p.x - 0.039) - 0.0012, p.y - 0.079);
    float body = min(min(hull, decks), min(bridge, min(funnel, mast)));
    vec3 paint = vec3(0.002, 0.005, 0.014);
    paint += vec3(0.25, 0.044, 0.016) * cover(abs(p.y - 0.010) - 0.0018, aa);
    float row = abs(fract((p.y - 0.016) / 0.013) - 0.5) * 0.013;
    float pane = abs(fract(p.x * 86.0) - 0.5) / 86.0;
    float windows = max(max(row - 0.0034, pane - 0.004), 0.016 - p.y);
    windows = max(windows, min(decks, bridge) + 0.002);
    paint += vec3(0.59, 0.079, 0.011) * cover(abs(p.y - 0.057) - 0.003, aa)
           * cover(funnel, aa);
    paint += vec3(1.0, 0.51, 0.15) * cover(windows, aa) * peak *
             (0.5 + 0.5 * hash(floor(vec2(p.x * 86.0, (p.y - 0.016) / 0.013))));
    col = mix(col, paint, cover(body, aa));
    float beacon = length(p - vec2(0.039, 0.079));
    return col + vec3(1.0, 0.06, 0.01) * (peak * cover(beacon - 0.002, aa)
                                         + 0.45 * exp(-120.0 * beacon));
}

void main() {
    float height = max(pc.iGlobalResolution.y, 1.0);
    float width = pc.iGlobalResolution.x / height;
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    vec2 p = g / height - vec2(0, 0.41);
    float aa = 0.8 * pc.iOutputSize.y / pc.iResolution.y / height;
    float peak = max(1.0, pc.iMaxLum / max(pc.iRefWhite, 1.0));
    float t = pc.iTime;
    float boatX = mod(0.32 * width + 0.18 + t * 0.026, width + 0.72) - 0.18;
    vec2 boat = p - vec2(boatX, -0.159 + 0.0016 * sin(1.7 * t));
    vec2 samplePos = p;
    float wave = 0.0;
    if (p.y < 0.0) {
        vec2 q = vec2(p.x * 18.0, 124.0 * p.y / (1.0 - p.y * 1.15));
        wave = noise(q + vec2(t * 0.38, -t * 0.51))
             + noise(2.1 * q - vec2(t * 0.56, t * 0.78)) - 1.0;
        samplePos = vec2(p.x + wave * (0.012 - p.y * 0.23),
                         -p.y * (0.81 + 0.53 * wave));
    }
    vec3 col = harbour(samplePos, width * 0.71, aa * (p.y < 0.0 ? 2.0 : 1.0), peak);
    if (p.y < 0.0) {
        col *= vec3(0.37, 0.52, 0.69) * (1.0 + 0.65 * wave);
        float wake = abs(boat.y - 0.105 * (boat.x + 0.09) - 0.009 * wave);
        col += vec3(0.18, 0.27, 0.32) * exp(-200.0 * wake) *
               smoothstep(-0.49, -0.10, boat.x) * (1.0 - smoothstep(-0.10, 0.0, boat.x));
    }
    if (abs(boat.x) < 0.17 && abs(boat.y) < 0.14) {
        if (boat.y >= 0.0) {
            col = ferry(col, boat, aa, peak);
        } else {
            vec2 mirror = vec2(boat.x + 0.029 * wave, -boat.y * (0.59 + 0.54 * wave));
            vec3 reflection = ferry(vec3(0), mirror, aa, peak);
            col = mix(col, reflection * 0.53, 0.78 * (1.0 - smoothstep(0.0, 0.14, -boat.y))
                      * cover(abs(mirror.x) - 0.115, 0.014));
        }
    }
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
