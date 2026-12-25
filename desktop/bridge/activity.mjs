import os from 'node:os';
import path from 'node:path';
import { captureFile, visiblePath, visibleText } from './changes.mjs';
import { approvalTargets } from './targets.mjs';

const MAX_ACTIONS = 128;
const MAX_BYTES = 512 * 1024;
const outcomes = new Set(['completed', 'failed', 'declined', 'cancelled']);
const bytes = value => Buffer.byteLength(JSON.stringify(value));

function toolName(params) {
  if (['Edit', 'Write', 'Bash', 'Read', 'Glob', 'Grep'].includes(params.tool)) return params.tool;
  if (params.command) return 'Command';
  if (params.changes || params.content) return 'File operation';
  return params.permissions ? 'Permission grant' : 'Tool';
}

// Derive targets solely from the reviewed proposal. Text links and saved history never authorize reads.
export function reviewTargets(root, params) {
  const home = os.homedir();
  const cwd = typeof params.cwd === 'string' && path.isAbsolute(params.cwd) ? params.cwd : root;
  const files = [];
  const paths = new Map();
  for (const target of approvalTargets(params)) {
    const raw = target.path;
    if (raw.split('/').includes('..')) continue;
    const absolute = raw.startsWith('~/') ? path.join(home, raw.slice(2)) : path.resolve(cwd, raw);
    const internal = absolute.startsWith(root + '/');
    const name = internal ? path.relative(root, absolute) : absolute;
    if (!visiblePath(name)) continue;
    const file = { path: name, kind: target.kind };
    for (const key of ['before', 'after', 'diff']) {
      if (visibleText(target[key])) file[key] = target[key];
    }
    files.push(file);
    if (process.platform === 'linux' && paths.size < 8 && (internal || absolute.startsWith(home + '/'))) {
      paths.set(name, internal ? [root, name] : ['/', absolute.slice(1)]);
    }
  }
  return { files, paths, tool: toolName(params) };
}

export async function captureTargets(paths) {
  const records = new Map();
  for (const [name, [root, relative]] of paths) {
    const record = await captureFile(root, relative);
    if (record !== undefined) records.set(name, record);
  }
  return records;
}

function comparison(file, before, after) {
  const old = before.get(file.path);
  const current = after.get(file.path);
  if (old === undefined || current === undefined) return file;
  const same = old?.signature === current?.signature;
  const kind = same ? 'unchanged' : !old ? 'added' : !current ? 'deleted' : 'modified';
  const result = { path: file.path, verified: true, kind };
  if (!same && (!old || old.text !== undefined) && (!current || current.text !== undefined)) {
    result.before = old?.text ?? '';
    result.after = current?.text ?? '';
  }
  return result;
}

function addReferences(history, messages) {
  const references = new Set(history.references);
  for (const message of messages) {
    if (message.role !== 'assistant' || references.size >= 32) continue;
    for (const match of message.text.matchAll(/\]\((~?\/[^()\r\n]{1,1024})\)/g)) {
      if (visiblePath(match[1])) references.add(match[1]);
      if (references.size >= 32) break;
    }
  }
  history.references = [...references];
}

function earlierActivity(messages) {
  const activity = [];
  for (const message of messages) {
    for (const decision of message.decisions ?? []) {
      if (decision.status !== 'approved') continue;
      activity.push({ id: 'prior-' + activity.length, tool: 'Earlier approval',
        status: outcomes.has(decision.outcome) ? decision.outcome : 'unknown', files: [] });
    }
  }
  const history = { activity: activity.slice(-MAX_ACTIONS), activityTruncated: activity.length > MAX_ACTIONS, references: [] };
  if (activity.length) addReferences(history, messages);
  return history;
}

export function savedActivity(chat) {
  const history = chat?.changes;
  if (!history) return earlierActivity(chat?.messages ?? []);
  const valid = Array.isArray(history.activity) && history.activity.length <= MAX_ACTIONS &&
    Array.isArray(history.references) && history.references.length <= 32 && history.references.every(visiblePath) &&
    history.activity.every(row => typeof row?.id === 'string' && typeof row.tool === 'string' &&
      (row.at === undefined || typeof row.at === 'string') && typeof row.status === 'string' &&
      Array.isArray(row.files) && row.files.length <= 32 && row.files.every(file => visiblePath(file?.path) &&
        (file.verified === undefined || typeof file.verified === 'boolean') &&
        typeof file.kind === 'string' && ['before', 'after', 'diff'].every(key =>
          file[key] === undefined || visibleText(file[key])))) && bytes(history) <= MAX_BYTES;
  if (!valid) return { ...earlierActivity(chat.messages), activityTruncated: true };
  return {
    activity: history.activity.map(row => row.status === 'pending' ? { ...row, status: 'unknown' } : row),
    activityTruncated: history.activityTruncated === true,
    references: history.references,
  };
}

// Keep only local, displayable evidence. Neither saved paths nor approval IDs are replayed.
export function createActivity(chat) {
  const history = savedActivity(chat);
  const active = new Map();
  const scans = new Set();
  let missingTarget = false;

  function trim() {
    if (history.activity.length <= MAX_ACTIONS && bytes(history) <= MAX_BYTES) return;
    history.activityTruncated = true;
    let remaining = MAX_BYTES - bytes({ ...history, activity: [] });
    for (let i = history.activity.length - 1; i >= 0; i--) {
      const row = history.activity[i];
      if (bytes(row) + 1 > remaining) {
        row.files = row.files.map(({ path, kind, verified }) => ({ path, kind, verified }));
      }
      remaining -= bytes(row) + 1;
      if (remaining < 0 || history.activity.length - i > MAX_ACTIONS) {
        history.activity.splice(0, i + 1);
        break;
      }
    }
  }

  function approve(pending, before) {
    const { event, targets } = pending;
    const row = { id: event.requestId, at: new Date().toISOString(), tool: targets.tool,
      status: event.itemId ? 'pending' : 'unknown', files: targets.files };
    if (!row.files.length) missingTarget = true;
    history.activity.push(row);
    trim();
    const key = event.itemId || event.requestId;
    const previous = active.get(key);
    if (previous) {
      active.delete(key);
      settle(previous);
    }
    if (active.size >= 32) {
      row.status = 'unknown';
      history.activityTruncated = true;
      return;
    }
    active.set(key, { row, before, paths: targets.paths, turnId: event.turnId });
  }

  function finish() {
    for (const action of active.values()) settle(action);
    active.clear();
  }

  function update(event) {
    if (event.type === 'turn_completed') return finish();
    if (event.type !== 'tool_update' || !outcomes.has(event.status)) return;
    const action = active.get(event.itemId);
    if (!action || (action.turnId && event.turnId && action.turnId !== event.turnId)) return;
    active.delete(event.itemId);
    settle(action, event.status);
  }

  function settle({ row, before, paths }, status = 'unknown') {
    row.status = status;
    if (!before?.size) return;
    const scan = captureTargets(paths).then(after => {
      row.files = row.files.map(file => comparison(file, before, after));
      trim();
    }).finally(() => scans.delete(scan));
    scans.add(scan);
  }

  function completeTurn(messages, turnId) {
    if (missingTarget && turnId) {
      addReferences(history, messages.filter(row => row.turnId === turnId));
      trim();
    }
    missingTarget = false;
  }

  async function report() {
    await Promise.all(scans);
    return history;
  }

  return { approve, update, finish, completeTurn, report };
}
