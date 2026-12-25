// The Linux shell keeps stdin open for the lifetime of the window.
import { spawn } from 'node:child_process';
import { accessSync, constants } from 'node:fs';
import { copyFile, mkdir, readFile, rename, rm } from 'node:fs/promises';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

function executable(name) {
  for (const dir of process.env.PATH.split(path.delimiter)) {
    if (!path.isAbsolute(dir)) continue;
    const file = path.join(dir, name);
    try {
      accessSync(file, constants.X_OK);
      return file;
    } catch {
      // Continue through the desktop session's PATH.
    }
  }
  return '';
}

const [engine, readyFile, ...args] = process.argv.slice(2);
const pending = readyFile + '.engine';
const apiPort = '19391';
process.umask(0o077);
await mkdir('internal/rag/res', { recursive: true });
for (const name of ['ner.json', 'synonym.json']) {
  const target = path.join('internal/rag/res', name);
  await copyFile(new URL(`./res/${name}`, import.meta.url), `${target}.tmp`);
  await rename(`${target}.tmp`, target);
}
await rm(pending, { force: true });
const child = spawn(engine, [...args, '--port', apiPort, '--ui-ready-file', pending], {
  stdio: ['ignore', 'inherit', 'inherit'],
  env: {
    ...process.env,
    RAGFLOW_INGESTOR_HOST: '127.0.0.1', RAGFLOW_INGESTOR_PORT: '19393',
    RAGFLOW_SYNCER_HOST: '127.0.0.1', RAGFLOW_SYNCER_PORT: '19394',
  },
});

let closing = false;
let bridge;
function stop() {
  if (closing) return;
  closing = true;
  process.stdin.destroy();
  void bridge?.shutdown();
  if (child.exitCode === null && !child.signalCode) {
    child.kill('SIGTERM');
    // The Go API allows thirty seconds to finish its outstanding requests.
    setTimeout(() => child.kill('SIGKILL'), 35000).unref();
  }
}

child.once('exit', (code) => {
  if (!closing) process.exitCode = code || 1;
  stop();
});
child.once('error', (error) => {
  console.error('Desktop engine failed to start', error.message);
  process.exitCode = 1;
  stop();
});
process.stdin.once('end', stop).resume();
process.once('SIGTERM', stop);
process.once('SIGINT', stop);

try {
  const deadline = Date.now() + 55000;
  while (!closing) {
    const data = await readFile(pending, 'utf8').catch((error) => {
      if (error.code !== 'ENOENT') throw error;
    });
    if (!data) {
      if (Date.now() >= deadline) throw new Error('Desktop startup timed out');
      await delay(100);
      continue;
    }
    const { url, pid } = JSON.parse(data);
    if (pid !== child.pid || !/^http:\/\/127\.0\.0\.1:\d+\/$/.test(url)) {
      throw new Error('Unexpected desktop UI address');
    }
    Object.assign(process.env, {
      RAGFLOW_DESKTOP_API_PORT: apiPort,
      RAGFLOW_BRIDGE_HOME: path.resolve('bridge'),
      RAGFLOW_BRIDGE_HOST: '127.0.0.1',
      RAGFLOW_BRIDGE_PORT: '43190',
      RAGFLOW_BRIDGE_ALLOWED_HOSTS: '127.0.0.1:43190',
      RAGFLOW_BRIDGE_ALLOWED_ORIGINS: new URL(url).origin,
    });
    for (const name of ['codex', 'codebuddy', 'dsh', 'claude']) {
      process.env[`RAGFLOW_BRIDGE_${name.toUpperCase()}_BIN`] ||= executable(name);
    }
    bridge = await import('./server.mjs');
    if (closing) await bridge.shutdown();
    else await rename(pending, readyFile);
    break;
  }
} catch (error) {
  console.error('Desktop startup failed', error.message);
  process.exitCode = 1;
  stop();
}
