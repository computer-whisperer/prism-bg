//!title Constellation
//!description The northern stars wheel around Polaris while a pen of light traces their figures.
//!author Claude Opus 5.6
//!luminance dark
// Constellation. A star chart centred on the north celestial pole, turning once
// every 24 minutes. The 19 figures use real positions, magnitudes and tints,
// and the Milky Way and the dashed ecliptic lie where they should. The scale
// follows the desktop, so its corners always reach just past the equator.
//
//   prism-bg --shader examples/shaders/constellation.frag --fps 30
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

// Chart plane: degrees from the pole, with right ascension running clockwise.
// STARS holds position, magnitude and warmth. RANGES holds each figure's first
// and past-the-end star, then the same for its lines, in drawing order. A
// star shared by two figures is listed twice, with magnitude 9 to hide one.
const vec4 STARS[123] = vec4[](
    vec4(0.58, -0.46, 2.00, 0.30), vec4(-0.41, 3.38, 4.30, 0.00), vec4(-2.53, 7.55, 4.20, 0.40),
    vec4(-6.83, 10.12, 4.30, 0.00), vec4(-6.16, 12.84, 4.90, 0.00), vec4(-11.64, 13.95, 3.00, 0.00),
    vec4(-11.65, 10.74, 2.10, 0.80), vec4(-27.40, -6.87, 1.80, 0.60), vec4(-32.54, -8.44, 2.40, 0.00),
    vec4(-36.30, -0.98, 2.40, 0.00), vec4(-32.90, 2.22, 3.30, 0.00), vec4(-33.10, 7.95, 1.80, 0.00),
    vec4(-32.74, 12.56, 2.20, 0.00), vec4(-36.29, 18.40, 1.90, 0.00), vec4(30.83, -1.24, 2.30, 0.00),
    vec4(32.94, -5.88, 2.20, 0.70), vec4(28.39, -7.17, 2.20, 0.00), vec4(27.70, -10.88, 2.70, 0.00),
    vec4(23.12, -12.61, 3.40, 0.00), vec4(20.89, 17.75, 2.50, 0.00), vec4(15.35, 11.92, 3.20, 0.00),
    vec4(12.32, 1.11, 3.20, 0.60), vec4(22.69, 7.19, 3.50, 0.60), vec4(28.26, 14.58, 3.40, 0.80),
    vec4(-0.57, 38.51, 2.20, 0.90), vec4(-4.85, 37.39, 2.80, 0.50), vec4(-4.22, 34.56, 4.10, 0.00),
    vec4(-0.94, 33.12, 3.70, 0.70), vec4(6.95, 21.23, 3.10, 0.60), vec4(8.97, 17.57, 3.80, 0.00),
    vec4(1.58, 17.20, 3.60, 0.00), vec4(-5.39, 23.69, 3.20, 0.00), vec4(-11.59, 26.03, 2.70, 0.50),
    vec4(-15.49, 27.35, 4.00, 0.00), vec4(-19.43, 24.19, 3.30, 0.70), vec4(-21.94, 13.23, 3.70, 0.00),
    vec4(-19.99, 2.94, 3.90, 0.00), vec4(-20.51, -2.57, 3.80, 0.90), vec4(28.95, 34.08, 1.30, 0.00),
    vec4(28.92, 40.47, 2.20, 0.30), vec4(26.68, 48.00, 3.90, 0.60), vec4(23.92, 57.24, 3.10, 0.70),
    vec4(37.16, 41.93, 2.50, 0.60), vec4(19.85, 40.24, 2.90, 0.00), vec4(8.22, 50.56, 0.00, 0.00),
    vec4(10.17, 51.39, 4.30, 0.00), vec4(12.50, 51.61, 4.30, 0.90), vec4(14.57, 55.43, 3.30, 0.00),
    vec4(12.28, 55.29, 3.50, 0.00), vec4(37.70, 71.84, 0.80, 0.00), vec4(35.50, 71.01, 2.70, 0.90),
    vec4(21.43, 73.06, 3.00, 0.00), vec4(49.22, 76.32, 3.20, 0.00), vec4(31.67, 80.91, 3.40, 0.00),
    vec4(27.04, 90.94, 3.40, 0.00), vec4(25.07, -23.11, 3.80, 0.90), vec4(25.26, -26.34, 2.90, 0.40),
    vec4(25.22, -31.23, 1.80, 0.30), vec4(23.77, -34.88, 3.00, 0.00), vec4(25.40, -43.06, 2.90, 0.00),
    vec4(30.34, -49.57, 2.90, 0.00), vec4(33.42, -35.89, 2.10, 0.00), vec4(60.87, -2.23, 2.10, 0.00),
    vec4(58.27, -10.09, 3.30, 0.80), vec4(51.88, -16.29, 2.10, 1.00), vec4(40.87, -24.53, 2.10, 0.80),
    vec4(60.87, -2.23, 9.00, 0.00), vec4(60.07, 15.04, 2.40, 1.00), vec4(72.63, 17.86, 2.50, 0.00),
    vec4(74.70, -4.31, 2.80, 0.00), vec4(74.57, 26.60, 3.40, 0.00), vec4(74.37, 38.63, 3.50, 0.00),
    vec4(66.45, 44.76, 2.40, 0.90), vec4(8.27, -43.22, 0.10, 0.50), vec4(0.09, -45.05, 1.90, 0.00),
    vec4(0.07, -52.79, 2.60, 0.00), vec4(9.00, -60.73, 1.70, 0.00), vec4(15.43, -54.70, 2.70, 0.90),
    vec4(-23.32, -53.23, 1.60, 0.00), vec4(-27.48, -55.54, 1.10, 0.60), vec4(-12.36, -63.68, 3.00, 0.90),
    vec4(-6.76, -67.15, 2.90, 1.00), vec4(-23.29, -63.91, 3.50, 0.00), vec4(-12.07, -72.60, 1.90, 0.00),
    vec4(1.75, -82.57, 0.50, 1.00), vec4(12.67, -82.68, 1.60, 0.00), vec4(11.01, -89.63, 2.20, 0.00),
    vec4(9.44, -90.71, 1.70, 0.00), vec4(7.72, -91.62, 1.80, 0.00), vec4(5.32, -99.53, 2.10, 0.00),
    vec4(19.36, -96.27, 0.10, 0.00), vec4(27.50, -65.26, 3.50, 0.60), vec4(31.49, -67.37, 3.70, 0.60),
    vec4(26.35, -68.60, 0.90, 1.00), vec4(6.71, -68.53, 3.00, 0.00), vec4(9.00, -60.73, 9.00, 0.00),
    vec4(-55.20, -36.59, 3.00, 0.50), vec4(-54.38, -33.73, 3.90, 0.80), vec4(-59.93, -29.01, 3.40, 0.00),
    vec4(-63.58, -29.66, 2.10, 0.80), vec4(-64.56, -34.58, 3.50, 0.00), vec4(-68.96, -36.51, 1.40, 0.00),
    vec4(-73.09, -14.80, 3.30, 0.00), vec4(-75.34, -3.59, 2.10, 0.00), vec4(-68.09, -13.82, 2.60, 0.00),
    vec4(-58.77, 39.51, -0.10, 0.80), vec4(-47.31, 41.49, 2.40, 0.60), vec4(-37.29, 42.70, 3.50, 0.60),
    vec4(-34.78, 35.37, 3.50, 0.60), vec4(-40.72, 31.84, 3.00, 0.00), vec4(-47.01, 36.68, 3.60, 0.80),
    vec4(-35.10, 46.98, 4.10, 0.00), vec4(-37.52, 47.96, 3.70, 0.00), vec4(-37.50, 50.99, 2.20, 0.00),
    vec4(-35.91, 52.61, 3.80, 0.00), vec4(-34.44, 53.86, 4.60, 0.00), vec4(-32.13, 54.33, 4.10, 0.80),
    vec4(-26.15, 63.32, 2.80, 0.60), vec4(-19.67, 54.99, 2.80, 0.40), vec4(-16.86, 48.22, 3.50, 0.60),
    vec4(-10.36, 52.17, 3.20, 0.90), vec4(-15.21, 57.08, 3.90, 0.00), vec4(-12.70, 63.91, 3.10, 0.00));
const ivec2 LINES[118] = ivec2[](
    ivec2(0, 1), ivec2(1, 2), ivec2(2, 3), ivec2(3, 4), ivec2(4, 5), ivec2(5, 6),
    ivec2(6, 3), ivec2(13, 12), ivec2(12, 11), ivec2(11, 10), ivec2(10, 9), ivec2(9, 8),
    ivec2(8, 7), ivec2(7, 10), ivec2(14, 15), ivec2(15, 16), ivec2(16, 17), ivec2(17, 18),
    ivec2(23, 19), ivec2(19, 20), ivec2(20, 21), ivec2(21, 22), ivec2(22, 23), ivec2(20, 22),
    ivec2(25, 26), ivec2(26, 27), ivec2(27, 24), ivec2(24, 25), ivec2(27, 28), ivec2(28, 29),
    ivec2(29, 30), ivec2(30, 31), ivec2(31, 32), ivec2(32, 33), ivec2(33, 34), ivec2(34, 35),
    ivec2(35, 36), ivec2(36, 37), ivec2(38, 39), ivec2(39, 40), ivec2(40, 41), ivec2(43, 39),
    ivec2(39, 42), ivec2(44, 45), ivec2(45, 46), ivec2(46, 47), ivec2(47, 48), ivec2(48, 45),
    ivec2(51, 50), ivec2(50, 49), ivec2(49, 52), ivec2(49, 53), ivec2(53, 54), ivec2(55, 56),
    ivec2(56, 57), ivec2(57, 58), ivec2(58, 59), ivec2(59, 60), ivec2(57, 61), ivec2(62, 63),
    ivec2(63, 64), ivec2(64, 65), ivec2(66, 67), ivec2(67, 68), ivec2(68, 69), ivec2(69, 66),
    ivec2(68, 70), ivec2(70, 71), ivec2(71, 72), ivec2(73, 74), ivec2(74, 75), ivec2(75, 76),
    ivec2(76, 77), ivec2(77, 73), ivec2(81, 80), ivec2(80, 78), ivec2(78, 79), ivec2(79, 82),
    ivec2(82, 83), ivec2(84, 85), ivec2(85, 86), ivec2(86, 87), ivec2(87, 88), ivec2(88, 84),
    ivec2(88, 89), ivec2(89, 90), ivec2(90, 86), ivec2(94, 93), ivec2(93, 92), ivec2(92, 91),
    ivec2(91, 95), ivec2(96, 97), ivec2(97, 98), ivec2(98, 99), ivec2(99, 100), ivec2(100, 101),
    ivec2(101, 102), ivec2(102, 103), ivec2(103, 104), ivec2(104, 99), ivec2(102, 104), ivec2(105, 106),
    ivec2(106, 107), ivec2(107, 108), ivec2(108, 109), ivec2(109, 110), ivec2(110, 105), ivec2(111, 112),
    ivec2(112, 113), ivec2(113, 114), ivec2(114, 115), ivec2(115, 116), ivec2(117, 118), ivec2(118, 119),
    ivec2(119, 120), ivec2(120, 121), ivec2(121, 118), ivec2(121, 122));
const int FIGURES = 19;
const vec3 BOUNDS[FIGURES] = vec3[](
    vec3(-5.53, 6.75, 9.45), vec3(-31.85, 4.98, 14.13), vec3(28.03, -6.92, 7.51), vec3(20.29, 9.43, 11.52),
    vec3(-6.48, 17.97, 24.87), vec3(28.50, 45.66, 12.45), vec3(11.40, 52.99, 4.00), vec3(35.33, 80.98, 15.99),
    vec3(28.60, -36.34, 13.69), vec3(50.87, -13.38, 14.98), vec3(67.38, 20.22, 25.60), vec3(7.75, -51.97, 10.32),
    vec3(-17.12, -62.92, 12.72), vec3(10.56, -91.05, 12.22), vec3(19.10, -64.66, 12.98), vec3(-64.86, -20.09, 19.55),
    vec3(-46.78, 37.27, 12.20), vec3(-34.83, 50.65, 4.56), vec3(-18.26, 56.06, 10.72));
const ivec4 RANGES[FIGURES] = ivec4[](
    ivec4(0, 7, 0, 7), ivec4(7, 14, 7, 14), ivec4(14, 19, 14, 18), ivec4(19, 24, 18, 24),
    ivec4(24, 38, 24, 38), ivec4(38, 44, 38, 43), ivec4(44, 49, 43, 48), ivec4(49, 55, 48, 53),
    ivec4(55, 62, 53, 59), ivec4(62, 66, 59, 62), ivec4(66, 73, 62, 69), ivec4(73, 78, 69, 74),
    ivec4(78, 84, 74, 79), ivec4(84, 91, 79, 87), ivec4(91, 96, 87, 91), ivec4(96, 105, 91, 101),
    ivec4(105, 111, 101, 107), ivec4(111, 117, 107, 112), ivec4(117, 123, 112, 118));

const float PI = 3.14159265;
const float DAY = 1440.0;    // seconds per turn
const float CYCLE = 96.0;    // seconds between drawings of the same figure
const float REACH = 100.0;   // degrees from the pole to a desktop corner

uint pcg(uint v) {
    v = v * 747796405u + 2891336453u;
    uint s = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (s >> 22u) ^ s;
}

vec4 hash24(vec2 cell) {
    uvec2 q = uvec2(ivec2(cell));
    uint a = pcg(q.x ^ pcg(q.y)), b = pcg(a), c = pcg(b), d = pcg(c);
    return vec4(a, b, c, d) / 4294967296.0;
}

float noise(vec2 p) {
    vec2 i = floor(p), f = smoothstep(0.0, 1.0, fract(p));
    return mix(mix(hash24(i).x, hash24(i + vec2(1, 0)).x, f.x),
               mix(hash24(i + vec2(0, 1)).x, hash24(i + 1.0).x, f.x), f.y);
}

float fbm(vec2 p) {
    float sum = 0.0, a = 0.5;
    for (int i = 0; i < 4; ++i, a *= 0.5) {
        sum += a * noise(p);
        p = mat2(1.6, 1.2, -1.2, 1.6) * p + 17.3;
    }
    return sum;
}

vec3 tint(float warmth) {
    return mix(vec3(0.72, 0.85, 1.12), vec3(1.25, 0.78, 0.46), warmth);
}

// A hairline `d` pixels away, never thinner than the pixel grid can carry.
float hairline(float d, float width, float aa) {
    float w = max(width, aa);
    return width / w * exp(-d * d / (w * w));
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    vec2 middle = 0.5 * pc.iGlobalResolution;
    float aa = 0.75 * pc.iOutputSize.y / pc.iResolution.y;
    float scale = length(middle) / REACH;  // logical pixels per degree
    float peak = clamp(pc.iMaxLum / max(pc.iRefWhite, 1.0), 1.0, 4.0);

    // Seen from inside, the sky turns anticlockwise.
    float turn = 2.0 * PI * pc.iTime / DAY + 0.6;
    float ct = cos(turn), st = sin(turn);
    vec2 q = g - middle;
    vec2 u = vec2(ct * q.x + st * q.y, ct * q.y - st * q.x) / scale;
    float polar = length(u);
    vec2 along = u / max(polar, 1e-4);
    vec3 dir = vec3(along * sin(radians(polar)), cos(radians(polar)));

    vec3 col = mix(vec3(0.0050, 0.0085, 0.0210), vec3(0.0016, 0.0026, 0.0080),
                   smoothstep(0.0, REACH, polar));

    // The Milky Way: brightest towards Sagittarius, split by the Great Rift.
    float lat = degrees(asin(clamp(dot(dir, vec3(-0.8676, 0.1981, 0.4560)), -1.0, 1.0)));
    float core = 0.5 + 0.5 * dot(dir, vec3(-0.0550, 0.8734, -0.4838));
    float cloud = fbm(u * 0.085 + 40.0);
    float spine = lat + 9.0 * (cloud - 0.47);
    float band = exp(-spine * spine / 110.0) * (0.35 + 0.65 * core);
    float rift = smoothstep(0.42, 0.62, fbm(u * 0.16 - 11.0)) * exp(-lat * lat / 30.0);
    float milk = band * (0.25 + 1.5 * cloud * cloud) * (1.0 - 0.75 * rift);
    col += milk * mix(vec3(0.030, 0.042, 0.072), vec3(0.066, 0.052, 0.052), core * band);

    // Chart lines: a ring every 30 degrees, a spoke every two hours, and the
    // ecliptic in dashes of one day's travel of the Sun, times five.
    float ring = abs(mod(polar + 15.0, 30.0) - 15.0);
    float hour = atan(u.y, u.x) * 6.0 / PI;
    float spoke = abs(fract(hour + 0.5) - 0.5) * PI / 6.0 * polar;
    float chart = hairline(ring * scale, 0.55, aa)
                + hairline(spoke * scale, 0.55, aa) * smoothstep(9.0, 11.0, polar);
    col += vec3(0.014, 0.024, 0.042) * chart;
    float ecliptic = dot(dir, vec3(0.0, 0.3978, 0.9175));
    float sun = degrees(atan(dot(dir, vec3(0.0, -0.9175, 0.3978)), dir.x));
    float dash = smoothstep(0.06, 0.12, abs(fract(sun / 5.0) - 0.5));
    col += vec3(0.055, 0.034, 0.012) * dash
         * hairline(ecliptic / max(fwidth(ecliptic), 1e-6) * aa / 0.75, 0.7, aa);

    // Unnamed stars, on a grid that keeps its density at any desktop size.
    for (int k = 0; k < 2; ++k) {
        float cell = k == 0 ? 34.0 : 71.0;
        vec2 at = u * scale / cell;
        vec4 h = hash24(floor(at) + float(k) * 512.0);
        vec2 away = (fract(at) - 0.12 - 0.76 * h.xy) * cell;
        float r = max(k == 0 ? 0.65 : 0.95, aa);
        float keep = step(h.z, k == 0 ? 0.42 + 1.6 * milk : 0.5);
        float shine = (k == 0 ? 0.13 : 0.34) * (0.25 + h.w * h.w);
        col += keep * shine * tint(fract(h.w * 7.0) * 0.8) * exp(-dot(away, away) / (r * r));
    }

    float margin = 46.0 / scale;
    for (int i = 0; i < FIGURES; ++i) {
        vec3 b = BOUNDS[i];
        if (distance(u, b.xy) > b.z + margin) continue;
        ivec4 range = RANGES[i];

        // Pen timing: draw, hold, fade, rest. Neighbours are far out of step.
        float count = float(range.w - range.z);
        float t = mod(pc.iTime + CYCLE * fract(float(i) * 0.618034 + 0.12), CYCLE);
        float pen = t / 1.4;
        float shown = 1.0 - smoothstep(56.0, 66.0, t);
        float line = 0.0, nib = 0.0;
        for (int j = range.z; j < range.w; ++j) {
            float drawn = clamp(pen - float(j - range.z), 0.0, 1.0);
            if (drawn <= 0.0 || shown <= 0.0) break;
            drawn = drawn * drawn * (3.0 - 2.0 * drawn);
            vec2 a = STARS[LINES[j].x].xy, ab = STARS[LINES[j].y].xy - a;
            // Lines stop short of the stars they join.
            float len = length(ab) * scale;
            float gap = min(9.0 / len, 0.3);
            float reach = mix(gap, 1.0 - gap, drawn);
            float s = clamp(dot(u - a, ab) / dot(ab, ab), gap, reach);
            float d = length(u - a - ab * s) * scale;
            line = max(line, hairline(d, 0.85, aa));
            vec2 tip = (u - a - ab * reach) * scale;
            nib += step(drawn, 0.999) * exp(-dot(tip, tip) / 14.0);
        }
        col += shown * line * vec3(0.30, 0.22, 0.115);
        col += nib * vec3(1.0, 0.74, 0.38) * (0.6 + 0.4 * peak);

        // A figure's stars brighten a little as the pen reaches them.
        float lit = smoothstep(0.0, count, pen) * shown;
        for (int j = range.x; j < range.y; ++j) {
            vec4 s = STARS[j];
            vec2 away = (u - s.xy) * scale;
            float d2 = dot(away, away);
            if (d2 > 2000.0 || s.z > 8.0) continue;
            float power = exp2(-0.62 * s.z);
            float twinkle = 1.0 + 0.16 * sin(pc.iTime * (1.7 + 0.31 * float(j % 7)) + float(j) * 2.4);
            float r = max((1.15 + 1.5 * power) * clamp(scale / 14.0, 1.0, 1.7), aa);
            float glow = exp(-d2 / (r * r)) * (0.55 + 1.6 * power)
                       + 0.16 * power / (1.0 + d2 / 14.0) * smoothstep(2000.0, 300.0, d2);
            col += tint(s.w) * glow * twinkle * (0.8 + 0.3 * lit) * mix(1.0, peak, 0.35);
        }
    }
    outColor = vec4(clamp(col, 0.0, peak), 1.0);
}
