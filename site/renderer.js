// Runs prism-bg's Vulkan GLSL wallpapers, unmodified, on WebGL2.
//
// The push-constant block has the same offsets as std140, so it becomes a
// uniform block as is. Offscreen passes are drawn upside down to match
// Vulkan's y-down textures, which keeps the shaders' own y-flips correct.

const VERTEX = `#version 300 es
uniform vec2 uSize;
uniform float uFlip;
out vec2 fragCoord;
void main() {
    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    fragCoord = (p * 0.5 + 0.5) * uSize;
    gl_Position = vec4(p.x, p.y * uFlip, 0.0, 1.0);
}`;

// Linear light to sRGB, with half a code value of dither against banding.
const ENCODE = `
vec3 prismEncode(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    c = mix(1.055 * pow(max(c, 1e-6), vec3(1.0 / 2.4)) - 0.055, c * 12.92,
            vec3(lessThanEqual(c, vec3(0.0031308))));
    float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    return c + (n - 0.5) / 255.0;
}`;

const SHOW = `#version 450
layout(location = 0) in vec2 fragCoord;
layout(location = 0) out vec4 outColor;
layout(push_constant) uniform Push { vec2 iResolution; } pc;
layout(set = 1, binding = 0) uniform sampler2D iChannel0;
void main() {
    vec2 uv = fragCoord / pc.iResolution;
    outColor = texture(iChannel0, vec2(uv.x, 1.0 - uv.y));
}`;

/** Vulkan GLSL 450 to GLSL ES 3.00. `toScreen` adds the sRGB encode. */
export function translate(source, toScreen) {
    const body = source
        .replace(/^\s*#version.*$/gm, '')
        .replace(/layout\s*\(\s*push_constant\s*\)/g, 'layout(std140)')
        .replace(/layout\s*\(\s*location\s*=\s*0\s*\)\s*in\b/g, 'in')
        .replace(/layout\s*\(\s*set\s*=\s*\d+\s*,\s*binding\s*=\s*\d+\s*\)\s*uniform/g, 'uniform');
    const head = '#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n';
    if (!toScreen) return head + body;
    // On screen y points up, so dFdy has the opposite sign to Vulkan's.
    return `${head}#define dFdy(v) (-dFdy(v))\n#define main prismMain\n${body}\n#undef main\n${ENCODE}
void main() { prismMain(); outColor = vec4(prismEncode(outColor.rgb), 1.0); }`;
}

/** Split a .frag into passes, following the format in src/shadergraph.rs. */
export function parseGraph(source) {
    const block = source.match(/\/\*!prism([\s\S]*?)\*\//);
    const meta = block ? JSON.parse(block[1]) : {};
    const text = block ? source.replace(block[0], '') : source;
    const sections = { common: '' };
    let name = null;
    for (const line of text.split('\n')) {
        const mark = line.match(/^\s*\/\/!(common|pass\s+(\w+))\s*$/);
        if (mark) sections[name = mark[2] ?? 'common'] = '';
        else if (name) sections[name] += line + '\n';
    }
    const channels = meta.channels ?? {};
    if (!name && /\biPrevFrame\b/.test(text.replace(/\/\/.*$/gm, ''))) {
        return {
            textures: {},
            passes: [
                { name: 'feedback', source: text, channels: { iPrevFrame: 'feedback' } },
                { name: 'image', source: SHOW, channels: { iChannel0: 'feedback' } },
            ],
        };
    }
    const route = pass => Object.fromEntries(Object.entries(channels[pass] ?? {})
        .map(([n, from]) => [`iChannel${n}`, from === 'self' ? pass : from]));
    const pass = n => ({ name: n, source: name ? sections.common + sections[n] : text, channels: route(n) });
    return { textures: meta.textures ?? {}, passes: [...(meta.buffers ?? []), 'image'].map(pass) };
}

export class Renderer {
    constructor(canvas) {
        this.canvas = canvas;
        const gl = this.gl = canvas.getContext('webgl2', {
            alpha: true, antialias: false, depth: false, powerPreference: 'high-performance',
        });
        if (!gl) throw new Error('This browser has no WebGL2.');
        this.setup();
    }

    setup() {
        const gl = this.gl;
        this.parallel = gl.getExtension('KHR_parallel_shader_compile');
        gl.getExtension('EXT_color_buffer_float') ?? gl.getExtension('EXT_color_buffer_half_float');
        this.ubo = gl.createBuffer();
        gl.bindBuffer(gl.UNIFORM_BUFFER, this.ubo);
        gl.bufferData(gl.UNIFORM_BUFFER, 96, gl.DYNAMIC_DRAW);
        gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, this.ubo);
        gl.bindVertexArray(gl.createVertexArray());
        this.data = new ArrayBuffer(96);
        this.scene = null;
        this.loading = 0;
    }

    /** Compile a scene. Resolves false if a later load() overtook this one. */
    async load(source, url) {
        const ticket = ++this.loading;
        const graph = parseGraph(source);
        const scene = { passes: [], textures: {}, targets: [], feedback: graph.passes.length > 1 };
        try {
            for (const [name, spec] of Object.entries(graph.textures)) {
                scene.textures[name] = await this.image(new URL(spec.path ?? spec, url), spec.srgb);
            }
            scene.passes = graph.passes.map(p => this.compile(p));
            for (const pass of scene.passes) await this.link(pass);
        } catch (error) {
            this.free(scene);
            throw error;
        }
        if (ticket !== this.loading) {
            this.free(scene);
            return false;
        }
        this.free(this.scene);
        this.scene = scene;
        return true;
    }

    compile({ name, source, channels }) {
        const gl = this.gl, program = gl.createProgram();
        const shaders = [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, translate(source, name === 'image')]]
            .map(([type, text]) => {
                const shader = gl.createShader(type);
                gl.shaderSource(shader, text);
                gl.compileShader(shader);
                gl.attachShader(program, shader);
                return shader;
            });
        gl.linkProgram(program);
        return { name, channels, program, shaders };
    }

    async link(pass) {
        const gl = this.gl, { program, shaders } = pass;
        while (this.parallel && !gl.isContextLost()
            && !gl.getProgramParameter(program, this.parallel.COMPLETION_STATUS_KHR)) {
            await new Promise(done => setTimeout(done, 8));
        }
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            const log = shaders.map(s => gl.getShaderInfoLog(s)).join('') || gl.getProgramInfoLog(program);
            throw new Error(`${pass.name} pass: ${log}`);
        }
        shaders.forEach(s => gl.deleteShader(s));
        gl.uniformBlockBinding(program, gl.getUniformBlockIndex(program, 'Push'), 0);
        pass.size = gl.getUniformLocation(program, 'uSize');
        pass.flip = gl.getUniformLocation(program, 'uFlip');
        gl.useProgram(program);
        pass.inputs = Object.entries(pass.channels).map(([uniform, from], unit) => {
            gl.uniform1i(gl.getUniformLocation(program, uniform), unit);
            return from;
        });
    }

    async image(url, srgb) {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`${url}: ${response.status}`);
        // prism-bg's decoder premultiplies, and Clouds is tuned to that.
        const bitmap = await createImageBitmap(await response.blob(),
            { colorSpaceConversion: 'none', premultiplyAlpha: 'premultiply' });
        const gl = this.gl, texture = this.texture(gl.REPEAT);
        gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
        return texture;
    }

    texture(wrap) {
        const gl = this.gl, texture = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        return texture;
    }

    /** One output's offscreen buffers: a ping-pong pair for each named pass. */
    target(index, width, height) {
        const gl = this.gl, scene = this.scene, old = scene.targets[index];
        if (old?.width === width && old.height === height) return old;
        if (old) this.freeTarget(old);
        const buffers = {};
        for (const { name } of scene.passes.slice(0, -1)) {
            const sides = [0, 1].map(() => {
                const texture = this.texture(gl.CLAMP_TO_EDGE);
                gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, width, height);
                const framebuffer = gl.createFramebuffer();
                gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
                gl.clearColor(0, 0, 0, 0);
                gl.clear(gl.COLOR_BUFFER_BIT);
                return { texture, framebuffer };
            });
            buffers[name] = { sides, latest: 0 };
        }
        return scene.targets[index] = { width, height, buffers, frame: 0 };
    }

    /**
     * Draw one frame on every output.
     * outputs: [{ x, y, w, h, view: [x, y, w, h] }], where x/y/w/h is the
     * output's place in the desktop (logical px, y-up) and view its rectangle
     * on the canvas (device px, y-up). desktop: [w, h] in logical px.
     */
    draw(outputs, desktop, time, delta = 0, date = localDate()) {
        const gl = this.gl;
        if (!this.scene || gl.isContextLost()) return;
        const floats = new Float32Array(this.data), ints = new Int32Array(this.data);
        outputs.forEach((out, index) => {
            const [vx, vy, vw, vh] = out.view;
            const target = this.target(index, vw, vh);
            // The offsets of the push-constant block; 203/203 is SDR.
            floats.set([vw, vh, time, 0, out.x, out.y, out.w, out.h, ...desktop, 203, 203,
                0, 0, 0, 0, ...date, delta]);
            ints[21] = target.frame++;
            gl.bufferSubData(gl.UNIFORM_BUFFER, 0, this.data);
            for (const pass of this.scene.passes) {
                gl.useProgram(pass.program);
                pass.inputs.forEach((from, unit) => {
                    const buffer = target.buffers[from];
                    gl.activeTexture(gl.TEXTURE0 + unit);
                    gl.bindTexture(gl.TEXTURE_2D,
                        buffer ? buffer.sides[buffer.latest].texture : this.scene.textures[from]);
                });
                const buffer = target.buffers[pass.name];
                const next = buffer && 1 - buffer.latest;
                gl.bindFramebuffer(gl.FRAMEBUFFER, buffer ? buffer.sides[next].framebuffer : null);
                gl.viewport(...(buffer ? [0, 0, vw, vh] : [vx, vy, vw, vh]));
                gl.uniform2f(pass.size, vw, vh);
                gl.uniform1f(pass.flip, buffer ? -1 : 1);
                // The oversized triangle is clipped to the viewport.
                gl.drawArrays(gl.TRIANGLES, 0, 3);
                if (buffer) buffer.latest = next;
            }
        });
    }

    freeTarget(target) {
        for (const { sides } of Object.values(target.buffers)) {
            for (const { texture, framebuffer } of sides) {
                this.gl.deleteTexture(texture);
                this.gl.deleteFramebuffer(framebuffer);
            }
        }
    }

    free(scene) {
        if (!scene) return;
        scene.passes.forEach(p => this.gl.deleteProgram(p.program));
        Object.values(scene.textures).forEach(t => this.gl.deleteTexture(t));
        scene.targets.forEach(t => this.freeTarget(t));
    }
}

/** iDate: year, month from 0, day, seconds since local midnight. */
export function localDate(now = new Date()) {
    return [now.getFullYear(), now.getMonth(), now.getDate(),
        now.getHours() * 3600 + now.getMinutes() * 60 + now.getSeconds() + now.getMilliseconds() / 1000];
}
