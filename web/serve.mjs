// Serve the chat and two cached GGUFs over loopback. No inference or microphone data here.
import { createServer } from 'node:http';
import { createReadStream, readFileSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const hub = process.env.HF_HUB_CACHE || join(process.env.HF_HOME || join(homedir(), '.cache/huggingface'), 'hub');
const repo = join(hub, 'models--LiquidAI--LFM3-Audio-2B-GGUF');
let models = process.argv[2];
if (!models) {
  try {
    models = join(repo, 'snapshots', readFileSync(join(repo, 'refs/main'), 'utf8').trim());
  } catch {
    console.log('No cached model. Download or select the GGUF files in the browser.');
  }
}
const types = { html: 'text/html', js: 'text/javascript', wasm: 'application/wasm', wgsl: 'text/plain', gguf: 'application/octet-stream' };
createServer((req, res) => {
  if (req.url === '/') return res.writeHead(302, { Location: '/web/lfm.html' }).end();
  const path = req.url;
  let file;
  if (/^\/(web\/[\w.-]+\.(html|js|wasm)|kernels\/webgpu\/[\w.-]+\.wgsl)$/.test(path)) file = join(root, path);
  if (models && /^\/models\/(mmproj-)?LFM3-Audio-2B-(Q8_0|Q4_K_M|Q4_0)\.gguf$/.test(path)) file = join(models, path.slice(8));
  const stat = file && statSync(file, { throwIfNoEntry: false });
  if (!stat?.isFile()) return res.writeHead(404).end();
  const size = stat.size;
  const range = req.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
  const start = range ? Number(range[1]) : 0;
  const end = range?.[2] ? Math.min(size - 1, Number(range[2])) : size - 1;
  if (start > end) return res.writeHead(416).end();
  if (range) res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`);
  res.writeHead(range ? 206 : 200, {
    'Content-Type': types[path.split('.').pop()],
    'Content-Length': end - start + 1,
    'Accept-Ranges': 'bytes',
  });
  if (req.method === 'HEAD') return res.end();
  createReadStream(file, { start, end }).on('error', () => res.destroy()).pipe(res);
}).listen(8787, '127.0.0.1', () => console.log('http://127.0.0.1:8787/web/lfm.html'));
