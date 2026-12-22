// A headless Chromium with a throwaway profile, driven over the DevTools
// protocol, plus a static server for site/dist. CHROMIUM overrides the binary.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const TYPES = {
    '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
    '.json': 'application/json', '.webp': 'image/webp', '.png': 'image/png',
};

export async function open() {
    const dist = fileURLToPath(new URL('dist', import.meta.url));
    const server = createServer(async (request, response) => {
        const path = normalize(new URL(request.url, 'http://x').pathname).replace(/\/$/, '/index.html');
        try {
            const body = await readFile(join(dist, path));
            response.writeHead(200, { 'content-type': TYPES[extname(path)] ?? 'text/plain' }).end(body);
        } catch {
            response.writeHead(404).end();
        }
    });
    await new Promise(done => server.listen(0, '127.0.0.1', done));
    const origin = `http://127.0.0.1:${server.address().port}`;

    const profile = mkdtempSync(join(tmpdir(), 'prism-bg-site-'));
    const chromium = spawn(process.env.CHROMIUM ?? 'chromium', [
        '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
        '--use-angle=gl-egl', '--enable-gpu', '--ignore-gpu-blocklist', '--hide-scrollbars',
        '--no-first-run', 'about:blank',
    ], { stdio: ['ignore', 'ignore', 'pipe'] });
    const exited = new Promise(done => chromium.once('exit', done));
    const endpoint = await new Promise((done, fail) => {
        let log = '';
        chromium.once('error', fail);
        chromium.once('exit', () => fail(new Error(`chromium exited early:\n${log}`)));
        chromium.stderr.on('data', chunk => {
            const found = (log += chunk).match(/DevTools listening on (ws:\S+)/);
            if (found) done(found[1]);
        });
    });
    const { host } = new URL(endpoint);
    const [tab] = await (await fetch(`http://${host}/json/list`)).json();
    const socket = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise(done => socket.addEventListener('open', done, { once: true }));

    let id = 0;
    const waiting = new Map(), messages = [];
    socket.addEventListener('message', ({ data }) => {
        const message = JSON.parse(data);
        if (message.id) {
            const { done, fail } = waiting.get(message.id);
            waiting.delete(message.id);
            message.error ? fail(new Error(message.error.message)) : done(message.result);
        } else if (message.method === 'Runtime.exceptionThrown') {
            messages.push(message.params.exceptionDetails.exception?.description);
        } else if (message.method === 'Log.entryAdded' && message.params.entry.level === 'error') {
            messages.push(`${message.params.entry.text} ${message.params.entry.url ?? ''}`);
        } else if (message.method === 'Runtime.consoleAPICalled' && /error|warning/.test(message.params.type)) {
            messages.push(message.params.args.map(a => a.value ?? a.description).join(' '));
        }
    });
    const send = (method, params = {}) => new Promise((done, fail) => {
        waiting.set(++id, { done, fail });
        socket.send(JSON.stringify({ id, method, params }));
    });
    for (const domain of ['Page', 'Runtime', 'Log']) await send(`${domain}.enable`);

    return {
        origin, messages, send,
        async evaluate(expression) {
            const { result, exceptionDetails } = await send('Runtime.evaluate',
                { expression, awaitPromise: true, returnByValue: true });
            if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
            return result.value;
        },
        async close() {
            socket.close();
            chromium.kill();
            await exited;
            server.close();
            rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
        },
    };
}
