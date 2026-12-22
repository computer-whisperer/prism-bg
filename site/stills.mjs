// Renders the gallery stills with the site's own renderer, in Chromium.
//
//   node site/stills.mjs            every scene
//   node site/stills.mjs kintsugi   just these
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { open } from './browser.mjs';

const site = fileURLToPath(new URL('.', import.meta.url));
execFileSync(process.execPath, [`${site}build.mjs`, '--no-stills'], { stdio: 'inherit' });
const wanted = process.argv.slice(2);
const scenes = JSON.parse(readFileSync(`${site}dist/scenes.json`, 'utf8'))
    .filter(s => !wanted.length || wanted.includes(s.file));
mkdirSync(`${site}stills`, { recursive: true });

const browser = await open();
try {
    await browser.send('Page.navigate', { url: `${browser.origin}/scenes.json` });
    await new Promise(done => setTimeout(done, 300));
    for (const scene of scenes) {
        const encoded = await browser.evaluate(`(async () => {
            const { Renderer } = await import('/renderer.js');
            const scene = ${JSON.stringify(scene)};
            // Drawn at twice the size of the still, then scaled down.
            const canvas = Object.assign(document.createElement('canvas'), { width: 1600, height: 1000 });
            const renderer = new Renderer(canvas);
            const url = new URL('/shaders/' + scene.file + '.frag', location);
            await renderer.load(await (await fetch(url)).text(), url);
            const output = [{ x: 0, y: 0, w: 1600, h: 1000, view: [0, 0, 1600, 1000] }];
            const date = [2026, 0, 1, 10 * 3600 + 8 * 60 + 30];
            for (let i = -(scene.warm ?? 0); i <= 0; i++) {
                renderer.draw(output, [1600, 1000], scene.at + i / 30 + (scene.warm ?? 0) / 30, 1 / 30, date);
            }
            const still = Object.assign(document.createElement('canvas'), { width: 800, height: 500 });
            const context = still.getContext('2d');
            context.imageSmoothingQuality = 'high';
            context.drawImage(canvas, 0, 0, 800, 500);
            renderer.gl.getExtension('WEBGL_lose_context').loseContext();
            return still.toDataURL('image/webp', 0.82).split(',')[1];
        })()`);
        writeFileSync(`${site}stills/${scene.file}.webp`, Buffer.from(encoded, 'base64'));
    }
    if (browser.messages.length) console.error(browser.messages.join('\n'));
    console.log(`${scenes.length} stills in ${site}stills`);
} finally {
    await browser.close();
}
