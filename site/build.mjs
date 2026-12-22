// Assembles the GitHub Pages site into site/dist. Needs only Node.
//
//   node site/build.mjs && python3 -m http.server -d site/dist
//
// The shaders and textures are copied unmodified; renderer.js translates them
// in the browser. Titles, descriptions and authors come from the `//!` tags at
// the top of each shader; site/scenes.json sets the order and start times.
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const site = fileURLToPath(new URL('.', import.meta.url));
const examples = `${site}../examples`;
const dist = `${site}dist`;

const listed = JSON.parse(readFileSync(`${site}scenes.json`, 'utf8'));
const shipped = readdirSync(`${examples}/shaders`).filter(f => f.endsWith('.frag')).map(f => f.slice(0, -5));

const TAGS = ['title', 'description', 'author', 'credit', 'luminance'];
function tags(file) {
    const source = readFileSync(`${examples}/shaders/${file}.frag`, 'utf8');
    return Object.fromEntries(TAGS.map(tag => [tag, source.match(new RegExp(`^//!${tag} (.+)$`, 'm'))?.[1].trim() ?? null]));
}

const problems = [
    ...shipped.filter(f => !listed.some(s => s.file === f)).map(f => `${f}.frag has no entry in site/scenes.json`),
    ...listed.filter(s => !shipped.includes(s.file)).map(s => `scenes.json lists ${s.file}, but there is no such shader`),
];
for (const file of shipped) {
    const found = tags(file);
    for (const tag of ['title', 'description', 'author']) if (!found[tag]) problems.push(`${file}.frag has no //!${tag} line`);
}
// stills.mjs passes --no-stills, because it is about to make them.
if (!process.argv.includes('--no-stills')) {
    problems.push(...listed.filter(s => !existsSync(`${site}stills/${s.file}.webp`))
        .map(s => `${s.file} has no still; run: node site/stills.mjs ${s.file}`));
}
if (problems.length) {
    console.error(problems.join('\n'));
    process.exit(1);
}

const scenes = listed.map(scene => ({ ...scene, ...tags(scene.file) }));

rmSync(dist, { recursive: true, force: true });
mkdirSync(dist);
for (const file of ['index.html', 'style.css', 'main.js', 'renderer.js']) cpSync(`${site}${file}`, `${dist}/${file}`);
if (existsSync(`${site}stills`)) cpSync(`${site}stills`, `${dist}/stills`, { recursive: true });
cpSync(`${examples}/shaders`, `${dist}/shaders`, { recursive: true, filter: f => !f.includes('feature_demos') });
cpSync(`${examples}/textures`, `${dist}/textures`, { recursive: true });
writeFileSync(`${dist}/scenes.json`, JSON.stringify(scenes));
console.log(`${scenes.length} scenes in ${dist}`);
