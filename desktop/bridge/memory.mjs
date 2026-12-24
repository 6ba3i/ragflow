import { constants } from 'node:fs';
import { mkdir, open, readdir, rename, unlink, lstat } from 'node:fs/promises';
import { createHash, randomUUID } from 'node:crypto';
import path from 'node:path';

const MAX_BYTES = 1024 * 1024;
const hash = (content) => createHash('sha256').update(content).digest('hex');

function failure(status, message, extra = {}) {
  return Object.assign(new Error(message), { status, ...extra });
}

function pageName(value = 'MEMORY.md') {
  if (typeof value !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}\.md$/.test(value)) {
    throw failure(400, 'invalid memory page name');
  }
  return value;
}

async function directory(location) {
  await mkdir(location, { recursive: true, mode: 0o700 });
  const stat = await lstat(location);
  if (!stat.isDirectory() || stat.isSymbolicLink()) throw failure(400, 'unsafe memory directory');
}

async function read(location, maxBytes = MAX_BYTES) {
  let file;
  try {
    file = await open(location, constants.O_RDONLY | constants.O_NOFOLLOW);
    const stat = await file.stat();
    if (!stat.isFile()) throw failure(400, 'memory must be a regular file');
    if (stat.size > maxBytes) throw failure(413, 'memory content too large');
    return await file.readFile('utf8');
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  } finally {
    await file?.close();
  }
}

async function atomicWrite(location, content) {
  const temporary = `${location}.${randomUUID()}.tmp`;
  let file;
  try {
    file = await open(temporary, 'wx', 0o600);
    await file.writeFile(content, 'utf8');
    await file.sync();
    await file.close();
    file = null;
    await rename(temporary, location);
  } finally {
    await file?.close();
    await unlink(temporary).catch((error) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
}

export function createMemoryStore(home) {
  const root = path.join(path.resolve(home), 'memory');
  const archive = path.join(path.resolve(home), 'memory-history');
  let queue = Promise.resolve();

  function serialized(operation) {
    const pending = queue.then(operation);
    queue = pending.catch(() => {});
    return pending;
  }

  async function get(value = 'MEMORY.md') {
    const name = pageName(value);
    const content = await read(path.join(root, name));
    return { path: name, content: content ?? '', revision: hash(content ?? ''), exists: content !== null };
  }

  async function list() {
    let entries;
    try {
      entries = await readdir(root, { withFileTypes: true });
    } catch (error) {
      if (error.code === 'ENOENT') return [];
      throw error;
    }
    const pages = [];
    for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.isFile() && /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}\.md$/.test(entry.name)) {
        const { content, ...page } = await get(entry.name);
        pages.push({ ...page, bytes: Buffer.byteLength(content) });
      }
    }
    return pages;
  }

  async function snapshot(page, source) {
    if (!page.exists) return;
    await directory(archive);
    const location = path.join(archive, `${page.path}.${page.revision}.json`);
    let file;
    try {
      file = await open(location, 'wx', 0o600);
      await file.writeFile(JSON.stringify({ ...page, source, savedAt: new Date().toISOString() }));
      await file.sync();
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
    } finally {
      await file?.close();
    }
  }

  async function writePage({ path: value = 'MEMORY.md', content, revision }, source) {
    const name = pageName(value);
    if (typeof content !== 'string' || typeof revision !== 'string') {
      throw failure(400, 'memory content and revision are required');
    }
    if (Buffer.byteLength(content) > MAX_BYTES) throw failure(413, 'memory content too large');
    await directory(root);
    const current = await get(name);
    if (current.revision !== revision) throw failure(409, 'memory revision conflict', { revision: current.revision });
    await snapshot(current, 'previous');
    // Recheck disk edits after the durable snapshot, immediately before replacing the page.
    const latest = await get(name);
    if (latest.revision !== revision || latest.exists !== current.exists) {
      throw failure(409, 'memory revision conflict', { revision: latest.revision });
    }
    await atomicWrite(path.join(root, name), content);
    const saved = { path: name, content, revision: hash(content), exists: true };
    await snapshot(saved, source);
    return saved;
  }

  async function history(value = 'MEMORY.md') {
    const name = pageName(value);
    let entries;
    try {
      entries = await readdir(archive);
    } catch (error) {
      if (error.code === 'ENOENT') return [];
      throw error;
    }
    const versions = [];
    for (const entry of entries) {
      if (entry.startsWith(`${name}.`) && /^[a-f0-9]{64}\.json$/.test(entry.slice(name.length + 1))) {
        const stored = await read(path.join(archive, entry), MAX_BYTES * 6);
        if (stored === null) continue;
        const { content, ...version } = JSON.parse(stored);
        versions.push({ ...version, bytes: Buffer.byteLength(content) });
      }
    }
    return versions.sort((a, b) => b.savedAt.localeCompare(a.savedAt));
  }

  function restore({ path: value = 'MEMORY.md', revision, targetRevision }) {
    return serialized(async () => {
      const name = pageName(value);
      if (typeof targetRevision !== 'string' || !/^[a-f0-9]{64}$/.test(targetRevision)) {
        throw failure(400, 'invalid memory history revision');
      }
      const raw = await read(path.join(archive, `${name}.${targetRevision}.json`), MAX_BYTES * 6);
      if (raw === null) throw failure(404, 'memory history revision not found');
      const stored = JSON.parse(raw);
      if (stored.path !== name || hash(stored.content) !== targetRevision) throw failure(409, 'memory history is inconsistent');
      return writePage({ path: name, content: stored.content, revision }, 'restore');
    });
  }

  return {
    get,
    list,
    save: (input) => serialized(() => writePage(input, 'manual')),
    history,
    restore,
  };
}
