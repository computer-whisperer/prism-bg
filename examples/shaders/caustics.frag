//!title Caustics
//!description Sunlight refracts through a rippling pool and dances over the tiled floor.
//!author Claude Opus 5.6
//!luminance bright
// Caustics. A swimming pool seen from above, with lane lines that run the whole
// desktop. The light is traced rather than drawn: for each point on the floor
// it finds where the ray crossed the surface, and brightens by how tightly the
// waves squeezed the light around that ray, separately for red, green and blue.
//
//   prism-bg --shader examples/shaders/caustics.frag --fps 30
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

const float METRE = 330.0;   // logical pixels
const float TILE = 0.18;
const int WAVES = 11;

// Slope of the surface, and its curvature as (xx, yy, xy).
struct Surface {
    vec2 slope;
    vec3 bend;
};

// Sine waves from every side, as in a pool whose walls send them back. Short
// waves are lower, so that each one bends the light about equally.
Surface waves(vec2 p) {
    Surface s = Surface(vec2(0), vec3(0));
    float k = 3.0;
    for (int i = 0; i < WAVES; ++i) {
        float angle = float(i) * 2.399963 + 0.4;
        vec2 dir = vec2(cos(angle), sin(angle));
        float phase = k * dot(dir, p) + 0.17 * sqrt(9.8 * k) * pc.iTime + float(i * i) * 1.7;
        float c = cos(phase), a = 1.0 / (k * sqrt(k));
        s.slope += a * k * c * dir;
        s.bend -= a * k * k * sin(phase) * vec3(dir * dir, dir.x * dir.y);
        k *= 1.19;
    }
    return s;
}

const float DEPTH = 0.090;   // how far a unit slope moves the light on the floor

// How much light lands per unit area when the waves focus it with strength z.
float gather(vec3 bend, float z) {
    float det = (1.0 + z * bend.x) * (1.0 + z * bend.y) - z * z * bend.z * bend.z;
    return 1.0 / (abs(det) + 0.07);
}

float hash(vec2 p) {
    uvec2 q = uvec2(ivec2(p));
    uint v = (q.x * 1597334677u) ^ (q.y * 3812015801u);
    v = (v ^ (v >> 15u)) * 2246822519u;
    v = (v ^ (v >> 13u)) * 3266489917u;
    return float(v ^ (v >> 16u)) / 4294967296.0;
}

void main() {
    vec2 g = pc.iOutputOffset + fragCoord / pc.iResolution * pc.iOutputSize;
    vec2 p = (g - 0.5 * pc.iGlobalResolution) / METRE;
    float px = pc.iOutputSize.y / pc.iResolution.y / METRE;
    float peak = clamp(pc.iMaxLum / max(pc.iRefWhite, 1.0), 1.0, 4.0);

    // Looking down through the surface shifts the floor about.
    Surface top = waves(p);
    vec2 floorAt = p + 0.030 * top.slope;

    // Newton's method for the ray that lands here: s + depth * slope(s) = floor.
    // Lowering the floor in steps keeps each guess close to its answer.
    vec2 s = floorAt;
    Surface w;
    for (int i = 1; i <= 5; ++i) {
        float z = DEPTH * min(float(i) / 4.0, 1.0);
        w = waves(s);
        vec2 miss = s + z * w.slope - floorAt;
        float a = 1.0 + z * w.bend.x, d = 1.0 + z * w.bend.y, b = z * w.bend.z;
        float det = max(a * d - b * b, 0.2);
        vec2 move = vec2(d * miss.x - b * miss.y, a * miss.y - b * miss.x) / det;
        s -= move * min(1.0, 0.09 / max(length(move), 1e-5));
    }
    w = waves(s);
    vec3 light = vec3(gather(w.bend, DEPTH * 0.95), gather(w.bend, DEPTH), gather(w.bend, DEPTH * 1.05));

    // Tiles, and a dark lane line down the middle of each lane.
    vec2 t = floorAt / TILE;
    vec2 id = floor(t);
    vec2 edge = (0.5 - abs(fract(t) - 0.5)) * TILE;
    float grout = 1.0 - smoothstep(0.0035 - px, 0.0035 + px, min(edge.x, edge.y));
    vec3 tile = vec3(0.20, 0.62, 0.68) * (0.92 + 0.14 * hash(id));
    float row = mod(id.y + 4.0, 19.0);
    if (row < 2.0) tile = vec3(0.018, 0.085, 0.20) * (0.85 + 0.3 * hash(id + 71.0));
    tile = mix(tile, vec3(0.50, 0.80, 0.80), 0.6 * grout);

    vec3 col = tile * (vec3(0.30, 0.42, 0.46) + vec3(0.52, 0.50, 0.46) * light);

    vec3 over = max(col - 0.8, 0.0);
    float room = peak - 0.8;
    col = min(col, 0.8) + room * over / (over + room);
    outColor = vec4(col, 1.0);
}
