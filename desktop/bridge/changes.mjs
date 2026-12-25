import { constants } from 'node:fs';
import { lstat, open, opendir } from 'node:fs/promises';
import { createHash } from 'node:crypto';

const MAX_FILE_BYTES = 32 * 1024;
const MAX_SNAPSHOT_BYTES = 1024 * 1024;
const MAX_FILES = 500;
const MAX_ENTRIES = 3000;
const EXCLUDED_DIRECTORIES = new Set(['node_modules', 'vendor', 'dist', 'build', 'target', 'coverage', 'deps']);
const TEXT_FILE = /\.(?:[cm]?[jt]sx?|json|md|txt|css|less|scss|html|go|rs|toml|yaml|yml|sh|sql|xml|svg)$/i;
const SENSITIVE_NAME = /(?:^|[._-])(?:env|secrets?|credentials?|tokens?|passwords?|private|auth|oauth|accounts?|api[_-]?keys?|keyring|keychain|id_rsa|id_ed25519)(?:$|[._-])|\.(?:pem|key|p12|pfx|keystore)$/i;
const SENSITIVE_CONTENT = /-----BEGIN [^\n]*PRIVATE KEY-----|(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*["'][^"'\s]{8,}["']/i;

async function readRecord(location, name, remaining) {
  const handle = await open(location, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const stat = await handle.stat();
    if (!stat.isFile() || stat.nlink !== 1) return;
    const record = {
      size: stat.size,
      signature: `${stat.size}:${stat.mtimeMs}:${stat.ctimeMs}:${stat.mode}`,
    };
    if (!TEXT_FILE.test(name)) return { ...record, omitted: 'Content unavailable for this file type.' };
    if (stat.size > MAX_FILE_BYTES || stat.size > remaining) {
      return { ...record, omitted: 'Content exceeded the snapshot limit.' };
    }
    const buffer = Buffer.alloc(MAX_FILE_BYTES + 1);
    let length = 0;
    while (length < buffer.length) {
      const result = await handle.read(buffer, length, buffer.length - length, null);
      if (!result.bytesRead) break;
      length += result.bytesRead;
    }
    const after = await handle.stat();
    if (after.nlink !== 1 || length !== stat.size || after.size !== stat.size ||
        after.mtimeMs !== stat.mtimeMs || after.ctimeMs !== stat.ctimeMs) {
      throw new Error('File changed during capture');
    }
    const content = buffer.subarray(0, length);
    if (content.includes(0)) return { ...record, omitted: 'Binary content omitted.' };
    const text = content.toString('utf8');
    if (!visibleText(text)) {
      return { ...record, omitted: 'Content omitted for privacy or unsupported encoding.' };
    }
    return { size: stat.size, text, signature: createHash('sha256').update(content).digest('hex') + ':' + stat.mode };
  } finally {
    await handle.close();
  }
}

export function visiblePath(name) {
  return typeof name === 'string' && name.length > 0 && name.length <= 1024 && !/\p{Cc}|\p{Cf}/u.test(name) && name.split('/').every(part =>
    !part.startsWith('.') && !SENSITIVE_NAME.test(part) && !EXCLUDED_DIRECTORIES.has(part) && !part.startsWith('dist-'));
}

export function visibleText(text) {
  return typeof text === 'string' && Buffer.byteLength(text) <= MAX_FILE_BYTES &&
    !text.includes('\0') && !text.includes('\uFFFD') && !SENSITIVE_CONTENT.test(text);
}

// Only inspect exact approved paths. A missing file is distinct from an unreadable one.
export async function captureFile(root, name) {
  if (process.platform !== 'linux' || !visiblePath(name) || name.startsWith('/')) return;
  const parts = name.split('/');
  const leaf = parts.pop();
  if (!leaf || parts.length > 32) return;
  const flags = constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW;
  let directory;
  try {
    directory = await open(root, flags);
    for (const part of parts) {
      const parent = directory;
      directory = await open(`/proc/self/fd/${parent.fd}/${part}`, flags);
      await parent.close();
    }
    const location = `/proc/self/fd/${directory.fd}/${leaf}`;
    if (!(await lstat(location)).isFile()) return;
    return await readRecord(location, leaf, MAX_FILE_BYTES);
  } catch (error) {
    if (error.code === 'ENOENT') return null;
  } finally {
    await directory?.close().catch(() => {});
  }
}

// Linux descriptor-relative traversal keeps renamed directories and links from escaping the pinned root.
export async function captureWorkspace(root) {
  if (process.platform !== 'linux') throw new Error('Workspace changes require Linux descriptor-relative file access.');
  const files = new Map();
  let bytes = 0;
  let entries = 0;
  let complete = true;
  let omitted = 0;
  const deadline = Date.now() + 2000;
  const bounded = () => files.size >= MAX_FILES || entries >= MAX_ENTRIES || Date.now() >= deadline;
  async function scan(directory, relative = '', depth = 0) {
    const stream = await opendir(`/proc/self/fd/${directory.fd}`);
    try {
      for await (const entry of stream) {
        if (bounded()) {
          complete = false;
          break;
        }
        entries++;
        if (entry.name.startsWith('.') || SENSITIVE_NAME.test(entry.name)) {
          omitted++;
          continue;
        }
        const name = relative + entry.name;
        if (name.length > 1024) {
          complete = false;
          continue;
        }
        const location = `/proc/self/fd/${directory.fd}/${entry.name}`;
        let handle;
        try {
          if (entry.isDirectory()) {
            if (EXCLUDED_DIRECTORIES.has(entry.name) || entry.name.startsWith('dist-')) {
              omitted++;
              continue;
            }
            if (depth >= 12) {
              complete = false;
              continue;
            }
            handle = await open(location, constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW);
            await scan(handle, name + '/', depth + 1);
            continue;
          }
          if (!entry.isFile()) {
            omitted++;
            continue;
          }
          const record = await readRecord(location, entry.name, MAX_SNAPSHOT_BYTES - bytes);
          if (!record) {
            omitted++;
            continue;
          }
          files.set(name, record);
          if (record.text !== undefined) bytes += record.size;
        } catch {
          files.delete(name);
          complete = false;
        } finally {
          await handle?.close();
        }
      }
    } finally {
      await stream.close().catch(() => {});
    }
  }
  const directory = await open(root, constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW);
  try {
    await scan(directory);
  } finally {
    await directory.close();
  }
  return { files, complete, omitted, capturedAt: new Date().toISOString() };
}

export function workspaceChanges(before, after) {
  const changes = [];
  let remaining = MAX_SNAPSHOT_BYTES;
  let truncated = !before.complete || !after.complete;
  for (const name of new Set([...before.files.keys(), ...after.files.keys()])) {
    const previous = before.files.get(name);
    const current = after.files.get(name);
    if (previous?.signature === current?.signature) continue;
    // An incomplete scan cannot establish that an unseen file was created or deleted.
    if ((!previous || !current) && (!before.complete || !after.complete)) continue;
    if (changes.length >= MAX_FILES) {
      truncated = true;
      break;
    }
    const change = {
      path: name,
      kind: !previous ? 'added' : !current ? 'deleted' : 'modified',
      beforeSize: previous?.size ?? 0,
      afterSize: current?.size ?? 0,
    };
    const oldText = previous ? previous.text : '';
    const newText = current ? current.text : '';
    if (oldText !== undefined && newText !== undefined &&
        Buffer.byteLength(oldText) + Buffer.byteLength(newText) <= remaining) {
      change.before = oldText;
      change.after = newText;
      remaining -= Buffer.byteLength(oldText) + Buffer.byteLength(newText);
    } else {
      change.omitted = previous?.omitted || current?.omitted || 'Content exceeded the response limit.';
    }
    changes.push(change);
  }
  return {
    startedAt: before.capturedAt,
    capturedAt: after.capturedAt,
    changes,
    incomplete: truncated,
    omitted: before.omitted + after.omitted,
    warning: 'Workspace changes can include edits made outside this chat. Hidden and sensitive paths, links and generated directories are excluded.',
  };
}
