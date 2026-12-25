import { constants } from 'node:fs';
import { mkdir, open, readdir, rename, unlink, lstat, link } from 'node:fs/promises';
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

async function existingDirectory(location) {
  try {
    const stat = await lstat(location);
    if (!stat.isDirectory() || stat.isSymbolicLink()) throw failure(400, 'unsafe memory directory');
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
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

async function atomicWrite(location, content, create = false) {
  const temporary = `${location}.${randomUUID()}.tmp`;
  let file;
  try {
    file = await open(temporary, 'wx', 0o600);
    await file.writeFile(content, 'utf8');
    await file.sync();
    await file.close();
    file = null;
    if (create) {
      try {
        await link(temporary, location);
      } catch (error) {
        if (error.code === 'EEXIST') throw failure(409, 'memory page already exists');
        throw error;
      }
    } else {
      await rename(temporary, location);
    }
  } finally {
    await file?.close();
    await unlink(temporary).catch((error) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
}

export function createChatStore(home) {
  const root = path.join(home, 'chats');
  const summaries = new Map();
  const valid = id => typeof id === 'string' && /^session_[a-f0-9]{24}$/.test(id);
  async function get(id) {
    if (!valid(id)) throw failure(400, 'Invalid chat ID');
    await existingDirectory(root);
    const raw = await read(path.join(root, id + '.json'), MAX_BYTES * 8);
    if (!raw) throw failure(404, 'Saved chat unavailable');
    const chat = JSON.parse(raw);
    if (chat?.id !== id || typeof chat.provider !== 'string' ||
        typeof chat.createdAt !== 'string' || !Number.isFinite(Date.parse(chat.createdAt)) ||
        !Array.isArray(chat.messages) || chat.messages.length > 512 ||
        chat.messages.some(item => !['user', 'assistant'].includes(item?.role) || typeof item.text !== 'string' ||
          (item.decisions !== undefined && (!Array.isArray(item.decisions) || item.decisions.length > 32 ||
            item.decisions.some(d => typeof d?.status !== 'string' || (d.outcome != null && typeof d.outcome !== 'string'))))) ||
        (chat.nativeId !== undefined && (typeof chat.nativeId !== 'string' || !chat.nativeId || chat.nativeId.length > 1024))) {
      throw failure(409, 'Invalid saved chat');
    }
    return chat;
  }

  async function list() {
    await directory(root);
    const rows = [];
    let unreadable = 0;
    const present = new Set();
    for (const name of await readdir(root)) {
      if (!name.endsWith('.json') || !valid(name.slice(0, -5))) continue;
      const id = name.slice(0, -5);
      present.add(id);
      try {
        const info = await lstat(path.join(root, name), { bigint: true });
        const stamp = [info.ino, info.size, info.ctimeNs].join(':');
        let entry = summaries.get(id);
        if (entry?.stamp !== stamp) {
          const { provider, createdAt, messages } = await get(id);
          const title = messages.find(message => message.role === 'user')?.text;
          entry = { stamp, row: { id, provider, createdAt, count: messages.length, title: title?.slice(0, 100) } };
          summaries.set(id, entry);
        }
        rows.push(entry.row);
      } catch {
        summaries.delete(id);
        unreadable++;
      }
    }
    for (const id of summaries.keys()) if (!present.has(id)) summaries.delete(id);
    return { chats: rows.sort((a,b) => b.createdAt.localeCompare(a.createdAt)), unreadable };
  }

  function recorder(session, chat) {
    const { chatId: id, provider } = session;
    const messages = chat ? [...chat.messages] : [];
    const createdAt = chat?.createdAt ?? new Date().toISOString();
    let writes = Promise.resolve();
    let size = messages.reduce((bytes, item) => bytes + Buffer.byteLength(item.text), 0);
    let revision = 0;
    let committed = 0;
    let limitError;
    const actions = new Map();
    let nextProgressSave = 0;
    function save(checkpointTurn) {
      if (limitError) return writes.then(() => ({ error: limitError }));
      if (committed === revision && !checkpointTurn) return;
      // Until settlement, a crash must leave an incomplete turn and the original resume identity.
      const target = revision;
      const identity = session.context ? chat : {nativeId: session.nativeId, model: session.savedModel};
      const snapshot = {
        id, provider, createdAt, nativeId: identity?.nativeId, model: identity?.model,
        messages: structuredClone(messages),
      };
      if (checkpointTurn) {
        for (const row of snapshot.messages) {
          if (row.turnId === checkpointTurn) row.status = 'interrupted';
        }
      }
      writes = writes.then(async () => {
        if (!checkpointTurn && committed === target) return;
        try {
          const changes = await session.activity.report();
          const content = JSON.stringify({ ...snapshot, changes });
          if (Buffer.byteLength(content) > MAX_BYTES * 8) return { error: 'Chat save limit reached.' };
          await directory(root);
          await atomicWrite(path.join(root, id + '.json'), content);
          if (!checkpointTurn) committed = target;
          return { saved: true };
        } catch {
          return { error: 'Could not save chat. Check the desktop data folder.' };
        }
      });
      return writes;
    }
    return (event, turnId) => {
      // Only the local changes report carries file evidence. Keep it out of transcript and Memory.
      if (event.type === 'request_resolved' && event.kind === 'approval' && turnId) {
        const user = messages.findLast(row => row.turnId === turnId && row.role === 'user');
        if (!user || user.decisions?.length >= 32) return;
        const decision = { status: event.status };
        (user.decisions ??= []).push(decision);
        if (event.status === 'approved' && event.itemId) actions.set(event.itemId, decision);
        revision++;
        return save(turnId);
      }
      if (event.type === 'tool_update' && actions.has(event.itemId) &&
          ['completed', 'failed', 'declined', 'cancelled'].includes(event.status)) {
        actions.get(event.itemId).outcome = event.status;
        actions.delete(event.itemId);
        revision++;
        return save(turnId);
      }
      if (event.type === 'turn_completed' || event.type === 'terminal') {
        actions.clear();
        session.activity.completeTurn(messages, turnId);
      }
      const modelChanged = event.type === 'models' && session.ready && session.savedModel &&
        !session.context && !turnId && messages.length > 0;
      if (modelChanged || event.type === 'turn_completed' || event.type === 'terminal') {
        if (limitError) return writes.then(() => ({ error: limitError }));
        if (modelChanged) revision++;
        if (turnId && !['completed', 'end_turn'].includes(event.status)) {
          const status = event.type === 'terminal' ? 'interrupted' : event.status || 'failed';
          for (const message of messages) {
            if (message.turnId === turnId) message.status = status;
          }
        }
        return save();
      }
      if (limitError || !turnId || !['user_message','assistant_delta','assistant_message'].includes(event.type)
          || typeof event.text !== 'string') return;
      const role = event.type === 'user_message' ? 'user' : 'assistant';
      const key = role === 'user' ? event.id : turnId + ':' + (event.itemId || 'assistant');
      const previous = messages.find(message => message.id === key);
      const append = previous && event.type === 'assistant_delta';
      size += Buffer.byteLength(event.text) - (previous && !append ? Buffer.byteLength(previous.text) : 0);
      if (size > MAX_BYTES || (!previous && messages.length >= 512)) {
        limitError = 'Chat save limit reached. Earlier saved turns are still available.';
        return writes.then(() => ({ error: limitError }));
      }
      if (previous) previous.text = append ? previous.text + event.text : event.text;
      else messages.push({ id: key, turnId, role, text: event.text,
        ...(role === 'user' && { submissionId: event.submissionId, fingerprint: session.submission?.fingerprint }) });
      revision++;
      if (role === 'user' || Date.now() >= nextProgressSave) {
        nextProgressSave = Date.now() + 5000;
        return save(turnId);
      }
    };
  }
  return { get, list, recorder };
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
    await existingDirectory(root);
    const content = await read(path.join(root, name));
    const revision = hash(content ?? '');
    let managed = await state(name);
    if (managed?.revision !== revision && managed?.previous?.revision === revision) managed = managed.previous;
    return { path: name, content: content ?? '', revision, exists: content !== null, protected: content !== null && (!managed || managed.protected || managed.revision !== revision) };
  }

  async function state(name) {
    await existingDirectory(archive);
    const content = await read(path.join(archive, `${name}.state.json`), 4096);
    return content === null ? null : JSON.parse(content);
  }

  async function recordState(name, value) {
    await directory(archive);
    await atomicWrite(path.join(archive, `${name}.state.json`), JSON.stringify(value));
  }

  async function names() {
    await existingDirectory(root);
    let entries;
    try {
      entries = await readdir(root, { withFileTypes: true });
    } catch (error) {
      if (error.code === 'ENOENT') return [];
      throw error;
    }
    return entries.filter((entry) => entry.isFile() && /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}\.md$/.test(entry.name))
      .map((entry) => entry.name).sort((a, b) => a.localeCompare(b));
  }

  async function list() {
    const pages = [];
    for (const name of await names()) {
      const { content, ...page } = await get(name);
      pages.push({ ...page, bytes: Buffer.byteLength(content) });
    }
    return pages;
  }

  async function snapshot(page, source) {
    if (!page.exists) return;
    await directory(archive);
    const location = path.join(archive, `${page.path}.${page.revision}.json`);
    try {
      await atomicWrite(location, JSON.stringify({ ...page, source, savedAt: new Date().toISOString() }), true);
    } catch (error) {
      if (error.status !== 409) throw error;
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
    if (!current.exists && (await names()).length >= 512) throw failure(413, 'memory page limit reached; update an existing page');
    await snapshot(current, 'previous');
    // Recheck disk edits after the durable snapshot, immediately before replacing the page.
    const latest = await get(name);
    if (latest.revision !== revision || latest.exists !== current.exists) {
      throw failure(409, 'memory revision conflict', { revision: latest.revision });
    }
    const saved = { path: name, content, revision: hash(content), exists: true, protected: source !== 'compiled' };
    const managed = { protected: saved.protected, revision: saved.revision };
    // Keep both revisions recognizable if the process exits around the page replacement.
    await recordState(name, { ...managed, previous: { revision: current.revision, protected: current.protected } });
    const warnings = [];
    try {
      // shortcut: external editors cannot join this process lock, use bridge saves for coordinated edits.
      await atomicWrite(path.join(root, name), content, !current.exists);
    } catch (error) {
      if (await read(path.join(root, name)).catch(() => null) !== content) throw error;
      warnings.push('The saved content was confirmed on disk after a write error.');
    }
    try { await snapshot(saved, source); }
    catch { warnings.push('The page was saved, but its new history entry could not be archived.'); }
    try { await recordState(name, managed); }
    catch { warnings.push('The page was saved, but its protection metadata still needs finalization.'); }
    if (warnings.length) saved.warning = warnings.join(' ');
    return saved;
  }

  async function history(value = 'MEMORY.md') {
    const name = pageName(value);
    await existingDirectory(archive);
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
        const stored = await read(path.join(archive, entry), MAX_BYTES * 6 + 4096);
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
      await existingDirectory(archive);
      const raw = await read(path.join(archive, `${name}.${targetRevision}.json`), MAX_BYTES * 6 + 4096);
      if (raw === null) throw failure(404, 'memory history revision not found');
      const stored = JSON.parse(raw);
      if (stored.path !== name || hash(stored.content) !== targetRevision) throw failure(409, 'memory history is inconsistent');
      return writePage({ path: name, content: stored.content, revision }, 'restore');
    });
  }

  function compile({ id, provider, messages, createdAt }) {
    return serialized(async () => {
      if (typeof id !== 'string' || !id || id.length > 512 || typeof provider !== 'string' || provider.length > 100) {
        throw failure(400, 'memory source session and provider are required');
      }
      if (!Array.isArray(messages) || messages.length > 512) throw failure(400, 'invalid memory source messages');
      const selected = messages.filter((message) => message && (message.role === 'user' || message.role === 'assistant'));
      if (!selected.length) return { skipped: true, reason: 'no conversation messages' };
      if (selected.some((message) => typeof message.text !== 'string' || Buffer.byteLength(message.text) > MAX_BYTES)) {
        throw failure(400, 'invalid memory source text');
      }
      if (selected.reduce((bytes, message) => bytes + Buffer.byteLength(message.text), 0) > MAX_BYTES) {
        throw failure(413, 'memory source content too large');
      }
      const name = `conversation-${hash(id).slice(0, 24)}.md`;
      const current = await get(name);
      if (current.exists && current.protected) {
        return { ...current, skipped: true, reason: 'manual edits are protected' };
      }
      const plain = (value) => String(value ?? '').replace(/[\r\n`]/g, ' ').slice(0, 512);
      const sections = selected.map((message, position) => {
        const provenance = `Source message ${plain(message.id || position + 1)}${message.turnId ? `, turn ${plain(message.turnId)}` : ''}`;
        return `## ${message.role === 'user' ? 'User' : 'Assistant'}\n\n${provenance}\n\n${message.text}`;
      });
      const content = `# Conversation memory\n\nSource session ${plain(id)}\n\nProvider ${plain(provider)}\n\nCreated ${plain(createdAt)}\n\nCompilation preserves the opted-in conversation verbatim and makes no inferred claims.\n\n${sections.join('\n\n')}\n`;
      if (Buffer.byteLength(content) > MAX_BYTES) throw failure(413, 'compiled Memory page exceeds 1 MiB including provenance');
      if (content === current.content) return current;
      return writePage({ path: name, content, revision: current.revision }, 'compiled');
    });
  }

  async function search(query, allowedPages) {
    if (typeof query !== 'string' || !query.trim()) throw failure(400, 'memory query is required');
    if (query.length > 512) throw failure(400, 'memory query exceeds 512 characters');
    if (allowedPages !== undefined && !Array.isArray(allowedPages)) throw failure(400, 'invalid memory page scope');
    const scopedNames = allowedPages === undefined ? await names() : [...new Set(allowedPages.map(pageName))];
    if (allowedPages !== undefined && scopedNames.length > 512) throw failure(413, 'too many memory pages in search scope');
    const terms = [...new Set(query.toLocaleLowerCase().match(/[\p{L}\p{N}_-]+/gu) || [])];
    if (!terms.length || terms.length > 32) throw failure(400, 'memory query must contain between 1 and 32 terms');
    const results = [];
    for (const name of scopedNames) {
      const page = await get(name);
      if (!page.exists) continue;
      const lines = page.content.split('\n');
      for (let line = 0; line < lines.length; line++) {
        const lower = lines[line].toLocaleLowerCase();
        const score = terms.filter((term) => lower.includes(term)).length;
        if (!score) continue;
        results.push({ path: name, revision: page.revision, line: line + 1, citation: `${name}:${line + 1}`, snippet: lines[line].slice(0, 500), score });
        results.sort((a, b) => b.score - a.score || a.path.localeCompare(b.path) || a.line - b.line);
        if (results.length > 20) results.pop();
      }
    }
    return results;
  }

  return {
    get,
    list,
    save: (input) => serialized(() => writePage(input, 'manual')),
    history,
    restore,
    compile,
    search,
  };
}
