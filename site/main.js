import { Renderer } from './renderer.js';

const $ = id => document.getElementById(id);
const REPO = 'https://github.com/computer-whisperer/prism-bg';
const FRAME = 1000 / 30;
const narrow = matchMedia('(max-width: 640px)');
const still = matchMedia('(prefers-reduced-motion: reduce)');
const scenes = await (await fetch('scenes.json')).json();

// Desktops, in logical pixels with y up, as prism-bg sees them. The last two
// numbers count the bezel gaps to the left of and below each screen.
const LAYOUTS = {
    'One monitor': () => narrow.matches ? [[0, 0, 1080, 1200, 0, 0]] : [[0, 0, 1920, 1080, 0, 0]],
    'Two monitors': () => [[0, 0, 1920, 1080, 0, 0], [1920, 0, 1920, 1080, 1, 0]],
    'Three monitors, one of them portrait': () =>
        [[0, 0, 1080, 1920, 0, 0], [1080, 160, 1920, 1080, 1, 0], [3000, 160, 1920, 1080, 2, 0]],
    'Six monitors': () => [0, 1].flatMap(row => [0, 1, 2].map(col => [col * 1920, row * 1080, 1920, 1080, col, row])),
};
const extent = screens => [0, 1].map(axis => Math.max(...screens.map(s => s[axis] + s[axis + 2])));

const shaderUrl = scene => new URL(`shaders/${scene.file}.frag`, document.baseURI);
async function loadInto(renderer, scene) {
    const url = shaderUrl(scene), response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    return renderer.load(await response.text(), url);
}

/** A scene and its clock. `warm` frames are run faster than real time. */
class Player {
    constructor(renderer) { this.renderer = renderer; this.time = 0; this.warm = 0; }
    async load(scene) {
        const ticket = this.ticket = {};
        if (!await loadInto(this.renderer, scene) || ticket !== this.ticket) return false;
        this.scene = scene;
        this.restart();
        return true;
    }
    restart() {
        this.time = this.scene.at;
        this.warm = this.scene.warm ?? 0;
    }
    draw(outputs, desktop, delta) {
        const extra = Math.min(this.warm, 8);
        this.warm -= extra;
        for (let i = 0; i < extra; i++) this.renderer.draw(outputs, desktop, this.time += 1 / 30, 1 / 30);
        this.renderer.draw(outputs, desktop, this.time += delta, delta);
    }
}

// --- The wall ---

const wall = $('wall'), live = $('live');
let scene, layout = narrow.matches ? 'One monitor' : 'Three monitors, one of them portrait';
let playing = !still.matches, visible = true, quality = 1;
let outputs = [], desktop = [1, 1], stage = null, arranged = '';

const status = text => { $('status').textContent = text; };

function useStage() {
    try {
        stage = new Player(new Renderer(live));
    } catch {
        live.hidden = true;
        playing = false;
        for (const id of ['play', 'fullscreen']) $(id).hidden = true;
        status('This browser has no WebGL2, so you are seeing stills.');
    }
}

function arrange() {
    const full = document.fullscreenElement === wall;
    let screens = LAYOUTS[layout](), gap = narrow.matches ? 8 : 14, box = $('space').getBoundingClientRect();
    if (full) {
        const zoom = Math.max(1, 1600 / innerWidth);
        screens = [[0, 0, innerWidth * zoom, innerHeight * zoom, 0, 0]];
        box = { width: innerWidth, height: innerHeight };
    }
    desktop = extent(screens);
    const gaps = [4, 5].map(i => gap * Math.max(...screens.map(s => s[i])));
    // In a narrow window the stage is as tall as the screens need.
    const tall = !full && matchMedia('(max-width: 860px)').matches;
    const scale = Math.min((box.width - gaps[0]) / desktop[0], tall ? Infinity : (box.height - gaps[1]) / desktop[1]);
    const width = desktop[0] * scale + gaps[0], height = desktop[1] * scale + gaps[1];
    wall.style.width = `${width}px`;
    wall.style.height = `${height}px`;

    // Draw a little above the display's own density: these are miniatures.
    const area = screens.reduce((sum, s) => sum + s[2] * s[3], 0) * scale * scale;
    const density = Math.min(full ? devicePixelRatio : Math.max(devicePixelRatio, 1.5), Math.sqrt(3.2e6 / area)) * quality;
    const arrangement = JSON.stringify([screens, width, density]);
    if (arrangement === arranged) return;
    arranged = arrangement;
    live.width = Math.round(width * density);
    live.height = Math.round(height * density);

    wall.querySelectorAll('.screen').forEach(s => s.remove());
    outputs = screens.map(([x, y, w, h, gx, gy]) => {
        const left = x * scale + gx * gap, bottom = y * scale + gy * gap;
        const div = document.createElement('div');
        div.className = 'screen';
        Object.assign(div.style, {
            left: `${left}px`, bottom: `${bottom}px`, width: `${w * scale}px`, height: `${h * scale}px`,
        });
        // Spread the still over the whole desktop, cropped to its proportions.
        const cover = Math.max(width, height * 1.6);
        div.style.backgroundSize = `${cover}px auto`;
        div.style.backgroundPosition = `${(width - cover) / 2 - left}px ${(height - cover / 1.6) / 2 - (height - bottom - h * scale)}px`;
        live.before(div);
        return { x, y, w, h, view: [left, bottom, w * scale, h * scale].map(v => Math.round(v * density)) };
    });
    showStill();
    if (!stage?.renderer.scene) return;
    // Resizing cleared the buffers, so a scene built on its own past starts over.
    if (stage.scene.warm) stage.restart();
    refresh();
}

/** Draw now, even when paused. A scene that has to grow gets a head start. */
function refresh() {
    if (!playing) for (let i = 0; i < 150 && stage.warm; i++) stage.draw(outputs, desktop, 0);
    stage.draw(outputs, desktop, 0);
}

function showStill() {
    if (!scene) return;
    for (const div of wall.querySelectorAll('.screen')) div.style.backgroundImage = `url("stills/${scene.file}.webp")`;
}

async function select(next) {
    if (scene === next) return;
    scene = next;
    document.documentElement.dataset.light = scene.luminance ?? 'dark';
    $('title').textContent = scene.title;
    $('description').textContent = scene.description;
    $('author').textContent = `By ${scene.author}${scene.credit ? `, after ${scene.credit}` : ''}`;
    $('command').textContent = `prism-bg --shader examples/shaders/${scene.file}.frag --fps 30`;
    $('source').href = `${REPO}/blob/main/examples/shaders/${scene.file}.frag`;
    live.setAttribute('aria-label', `${scene.title}. ${scene.description}`);
    for (const a of $('gallery').querySelectorAll('a')) {
        a.toggleAttribute('aria-current', a.hash === `#${scene.file}`);
    }
    showStill();
    if (!stage) return;
    status('');
    try {
        if (!await stage.load(next)) return;
        slow.length = 0;
        refresh();
        live.hidden = false;
    } catch (error) {
        if (scene !== next) return;
        console.error(error);
        live.hidden = true;
        status('This scene does not run on your graphics driver, so you are seeing a still.');
    }
}

function setPlaying(on) {
    playing = on;
    $('play').textContent = on ? 'Pause' : 'Play';
}

/** Trade resolution for speed, and stop if that is not enough. */
const slow = [];
function adapt(interval) {
    slow.push(interval);
    if (slow.length < 24) return;
    const typical = slow.sort((a, b) => a - b)[12];
    slow.length = 0;
    if (typical < 45) return;
    if (quality > 0.4) {
        quality *= 0.75;
        arrange();
    } else if (typical > 150) {
        setPlaying(false);
        status('Paused, because this scene is too heavy for your graphics hardware.');
    }
}

// --- The gallery ---

$('gallery').append(...scenes.map(({ file, title, description, author, luminance }) => {
    const item = document.createElement('li');
    item.dataset.light = luminance ?? '';
    item.innerHTML = `<a href="#${file}"><span class="thumb"><img src="stills/${file}.webp" width="800" height="500" loading="lazy" alt=""></span><strong></strong><small></small><small class="author"></small></a>`;
    item.querySelector('strong').textContent = title;
    item.querySelector('small').textContent = description;
    item.querySelector('.author').textContent = author;
    return item;
}));

// One small canvas moves to whichever card the mouse is over.
const small = Object.assign(document.createElement('canvas'), { width: 640, height: 400 });
const cardOutput = [{ x: 0, y: 0, w: 1600, h: 1000, view: [0, 0, 640, 400] }];
let preview = null, hovered = null;
small.setAttribute('aria-hidden', 'true');

$('gallery').addEventListener('pointerover', async event => {
    const card = event.target.closest('a');
    if (event.pointerType !== 'mouse' || card === hovered || still.matches || !stage) return;
    leave();
    hovered = card;
    if (!card) return;
    await new Promise(done => setTimeout(done, 120));
    if (hovered !== card) return;
    try {
        preview ??= new Player(new Renderer(small));
        card.querySelector('.thumb').append(small);
        const loaded = await preview.load(scenes.find(s => `#${s.file}` === card.hash));
        if (loaded && hovered === card) {
            preview.draw(cardOutput, [1600, 1000], 0);
            small.classList.add('ready');
        }
    } catch (error) {
        console.error(error);
    }
});
$('gallery').addEventListener('pointerleave', leave);
function leave() {
    hovered = null;
    small.classList.remove('ready');
    small.remove();
}

// --- Controls ---

for (const name of Object.keys(LAYOUTS)) {
    const screens = LAYOUTS[name](), [w, h] = extent(screens);
    const label = document.createElement('label');
    label.title = name;
    label.innerHTML = `<input type="radio" name="layout"><span><svg viewBox="0 0 ${w} ${h}" aria-hidden="true">${screens.map(([x, y, sw, sh]) => `<rect x="${x + 60}" y="${h - y - sh + 60}" width="${sw - 120}" height="${sh - 120}"/>`).join('')}</svg></span>`;
    const input = label.querySelector('input');
    input.checked = name === layout;
    input.setAttribute('aria-label', name);
    input.addEventListener('change', () => { layout = name; quality = 1; slow.length = 0; arrange(); });
    $('layouts').append(label);
}

function step(by) {
    const next = scenes[(scenes.indexOf(scene) + by + scenes.length) % scenes.length];
    history.replaceState(null, '', `#${next.file}`);
    select(next);
}
$('previous').addEventListener('click', () => step(-1));
$('next').addEventListener('click', () => step(1));
$('play').addEventListener('click', () => { status(''); slow.length = 0; setPlaying(!playing); });
$('fullscreen').hidden = !document.fullscreenEnabled;
$('fullscreen').addEventListener('click', () => wall.requestFullscreen());
document.addEventListener('fullscreenchange', arrange);
addEventListener('keydown', event => {
    if (document.fullscreenElement !== wall) return;
    if (event.key === 'ArrowLeft') step(-1);
    if (event.key === 'ArrowRight') step(1);
});

$('filter').addEventListener('change', ({ target }) => {
    // As with --dark-hours, an untagged scene suits any time.
    for (const item of $('gallery').children) {
        item.hidden = Boolean(target.value && item.dataset.light && item.dataset.light !== target.value);
    }
});

for (const button of document.querySelectorAll('.copy')) {
    button.addEventListener('click', async () => {
        try {
            await navigator.clipboard.writeText($(button.dataset.copy).textContent);
            button.textContent = 'Copied';
        } catch {
            getSelection().selectAllChildren($(button.dataset.copy));
            button.textContent = 'Selected';
        }
        setTimeout(() => { button.textContent = 'Copy'; }, 1500);
    });
}

const fromHash = () => scenes.find(s => `#${s.file}` === location.hash);
addEventListener('hashchange', () => {
    if (!fromHash()) return;
    select(fromHash());
    scrollTo({ top: 0 });
});

live.addEventListener('webglcontextlost', event => { event.preventDefault(); live.hidden = true; });
live.addEventListener('webglcontextrestored', () => {
    stage.renderer.setup();
    const again = scene;
    scene = null;
    select(again);
});

// --- Start ---

const hour = new Date().getHours();
const opening = scenes.find(s => s.luminance === (hour >= 7 && hour < 19 ? 'bright' : 'dark'));
useStage();
setPlaying(playing);
arrange();
select(fromHash() ?? opening);
new ResizeObserver(arrange).observe($('space'));
new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; slow.length = 0; }).observe(wall);

let last = performance.now();
requestAnimationFrame(function tick(now) {
    requestAnimationFrame(tick);
    const interval = now - last;
    if (interval < FRAME - 4) return;
    last = now;
    // After a hidden tab, carry on from where the scene was.
    const delta = Math.min(interval, 100) / 1000;
    if (playing && visible && stage?.renderer.scene && !live.hidden) {
        stage.draw(outputs, desktop, delta);
        if (interval < 1000) adapt(interval);
    }
    if (small.classList.contains('ready')) preview.draw(cardOutput, [1600, 1000], delta);
});
