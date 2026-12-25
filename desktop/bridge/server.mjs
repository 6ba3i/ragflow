import http from 'node:http';
import { captureTargets, createActivity, reviewTargets, savedActivity } from './activity.mjs';
import { captureWorkspace, workspaceChanges } from './changes.mjs';
import { createApprovalDelegation } from './delegation.mjs';
import { startCompanion } from './companion.mjs';
import { once } from 'node:events';
import { execFile, spawn } from 'node:child_process';
import { createHash, randomBytes, timingSafeEqual } from 'node:crypto';
import { access, lstat, mkdir, readFile, realpath, rm, stat, rmdir } from 'node:fs/promises';
import { createScopedMcp, sessionMcpDescriptor, searchKnowledge } from './mcp.mjs';
import { createChatStore, createMemoryStore } from './memory.mjs';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { URL } from 'node:url';
import { promisify } from 'node:util';
import { createClaudeAdapter } from './claude.mjs';
import { createCodexAdapter } from './codex.mjs';
import { createAcpAdapter } from './acp.mjs';

const BRIDGE_HOST = process.env.RAGFLOW_BRIDGE_HOST || '127.0.0.1';
const BRIDGE_PORT = Number.parseInt(process.env.RAGFLOW_BRIDGE_PORT || '43174', 10);
const BRIDGE_HOME = path.resolve(
  process.env.RAGFLOW_BRIDGE_HOME || path.join(process.env.XDG_DATA_HOME || path.join(os.homedir(), '.local', 'share'), 'ragflow-desktop-harness'),
);
const memory = createMemoryStore(BRIDGE_HOME);
const chats = createChatStore(BRIDGE_HOME);
const build = await readFile(new URL('./build.json', import.meta.url), 'utf8')
  .then(JSON.parse)
  .catch(async error => {
    if (error.code !== 'ENOENT') throw error;
    let revision = process.env.RAGFLOW_HARNESS_REVISION;
    if (!revision) {
      const result = await promisify(execFile)('git', ['describe', '--always', '--dirty', '--abbrev=12'],
        { cwd: new URL('./', import.meta.url), timeout: 2000 }).catch(() => null);
      revision = result?.stdout.trim() || 'unknown';
    }
    return { revision };
  });
const workspace = createHash('sha256').update(BRIDGE_HOME).digest('hex').slice(0, 10);
const listenAll = BRIDGE_HOST === '0.0.0.0';
const ALLOWED_HOSTS = new Set(
  (process.env.RAGFLOW_BRIDGE_ALLOWED_HOSTS || (BRIDGE_HOST === '127.0.0.1' ? `localhost:${BRIDGE_PORT},127.0.0.1:${BRIDGE_PORT}` : `${BRIDGE_HOST}:${BRIDGE_PORT}`))
    .split(',')
    .map((value) => value.trim())
    .filter(Boolean),
);
const ALLOWED_ORIGINS = new Set(
  (process.env.RAGFLOW_BRIDGE_ALLOWED_ORIGINS || 'http://127.0.0.1:15173,http://localhost:15173')
    .split(',')
    .map((value) => value.trim())
    .filter(Boolean),
);

const LIMITS = Object.freeze({
  frameBytes: 1 * 1024 * 1024,
  queueBytes: 8 * 1024 * 1024,
  stderrBytes: 256 * 1024,
  startMs: 30_000,
  approvalMs: 10 * 60_000,
  cancelMs: 5_000,
  shutdownMs: 5_000,
  bodyBytes: 1 * 1024 * 1024,
});

const PROVIDERS = ['codex', 'codebuddy', 'dsh', 'claude'];
const sessions = new Map();
const devices = new Map();
const openChats = new Map();
const closedChanges = new Map();

const noSnapshot = { changes: [], snapshotUnavailable: true };

async function compareWorkspace(session) {
  if (session.baseline) {
    session.scan ??= captureWorkspace(session.root).then(after => workspaceChanges(session.baseline, after))
      .catch(() => undefined).finally(() => { session.scan = null; });
  }
  const folder = await session.scan;
  return { ...(folder ?? noSnapshot), ...await session.activity.report() };
}
const delegation = createApprovalDelegation({devices, sessions});
let companion;

function respondDelegated(device, requestId, body) {
  const session = delegation.resolve(device, requestId);
  return respondToRequest(session, 'approval', { requestId, decision: body.decision });
}

function registerDevice(req, approvalOnly = false) {
  const address = req.socket.remoteAddress;
  const id = opaqueId('device');
  const ttl = 8 * 60 * 60_000;
  const device = {
    id, address, origin: req.headers.origin, approvalOnly,
    local: !approvalOnly && ['127.0.0.1', '::1'].includes(address),
    expires: Date.now() + ttl,
    capability: id + '.' + randomBytes(32).toString('base64url'),
  };
  device.timer = setTimeout(() => revoke(device), ttl);
  device.timer.unref();
  devices.set(id, device);
  return device;
}

function revoke(device) {
  devices.delete(device.id);
  clearTimeout(device.timer);
  for (const session of sessions.values()) {
    if (session.owner !== device) continue;
    for (const stream of session.streams) stream.end();
    session.streams.clear();
    stopSession(session);
    sessions.delete(session.id);
  }
}

function currentDevice(req, companionOrigin) {
  const authorization = req.headers.authorization || '';
  if (!authorization.startsWith('Bearer ')) return;
  const presented = authorization.slice(7);
  const device = devices.get(presented.split('.')[0]);
  if (device && device.approvalOnly === Boolean(companionOrigin) &&
      device.address === req.socket.remoteAddress && device.origin === (companionOrigin ?? req.headers.origin) &&
      device.expires > Date.now() && secureEquals(presented, device.capability)) return device;
}
let stopping = false;

function parseArgs(name, fallback) {
  const raw = process.env[name];
  if (!raw) return fallback;
  try {
    const value = JSON.parse(raw);
    if (!Array.isArray(value) || value.some((item) => typeof item !== 'string')) {
      throw new Error('arguments must be a string array');
    }
    return value;
  } catch (error) {
    throw new Error(`${name} is invalid: ${error.message}`);
  }
}

const commands = {
  claude: {
    executable: process.env.RAGFLOW_BRIDGE_CLAUDE_BIN || '',
    args: parseArgs('RAGFLOW_BRIDGE_CLAUDE_ARGS', []),
  },
  codex: {
    executable: process.env.RAGFLOW_BRIDGE_CODEX_BIN || '',
    args: parseArgs('RAGFLOW_BRIDGE_CODEX_ARGS', ['app-server']),
  },
  codebuddy: {
    executable: process.env.RAGFLOW_BRIDGE_CODEBUDDY_BIN || '',
    args: parseArgs('RAGFLOW_BRIDGE_CODEBUDDY_ARGS', ['--acp']),
  },
  dsh: {
    executable: process.env.RAGFLOW_BRIDGE_DSH_BIN || '',
    args: parseArgs('RAGFLOW_BRIDGE_DSH_ARGS', ['--profile', 'acp']),
  },
};

if (!Number.isInteger(BRIDGE_PORT) || BRIDGE_PORT < 1 || BRIDGE_PORT > 65535) {
  throw new Error('RAGFLOW_BRIDGE_PORT must be a valid TCP port');
}
function json(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'content-length': Buffer.byteLength(body),
  });
  res.end(body);
}

function applyCors(req, res) {
  const origin = req.headers.origin;
  if (origin && requestOriginAllowed(req)) {
    res.setHeader('access-control-allow-origin', origin);
    res.setHeader('vary', 'Origin');
    res.setHeader('access-control-allow-headers', 'Authorization, Content-Type');
    res.setHeader('access-control-allow-methods', 'GET, POST, PUT, DELETE, OPTIONS');
  }
}

function noContent(res, status = 204) {
  res.writeHead(status, { 'cache-control': 'no-store' });
  res.end();
}

function opaqueId(prefix) {
  return `${prefix}_${randomBytes(12).toString('hex')}`;
}

function secureEquals(left, right) {
  const leftBytes = Buffer.from(left);
  const rightBytes = Buffer.from(right);
  return leftBytes.length === rightBytes.length && timingSafeEqual(leftBytes, rightBytes);
}

function requestOriginAllowed(req) {
  const host = req.headers.host || '';
  const origin = req.headers.origin || '';
  const address = req.socket.localAddress;
  const useInterfaceHost = listenAll && !process.env.RAGFLOW_BRIDGE_ALLOWED_HOSTS;
  const useInterfaceOrigin = listenAll && !process.env.RAGFLOW_BRIDGE_ALLOWED_ORIGINS;
  const name = address === '127.0.0.1' && host === `localhost:${BRIDGE_PORT}` ? 'localhost' : address;
  const validHost = useInterfaceHost ? host === `${name}:${BRIDGE_PORT}` : ALLOWED_HOSTS.has(host);
  const validOrigin = useInterfaceOrigin ? origin === `http://${name}:15173` : ALLOWED_ORIGINS.has(origin);
  return validHost && validOrigin;
}

let approvalPending = false;

async function allowRemoteBrowser(req, res, approvalOnly = false) {
  const { remoteAddress, localAddress } = req.socket;
  if (!approvalOnly && (remoteAddress === localAddress || remoteAddress === '127.0.0.1' || remoteAddress === '::1')) return true;
  if (approvalPending) {
    json(res, 429, { error: 'Another connection is waiting for approval. Reconnect shortly.' });
    return false;
  }
  approvalPending = true;
  try {
    await promisify(execFile)('/usr/bin/zenity', [
      '--question', '--default-cancel', '--timeout=30', '--title=RAGFlow Desktop',
      approvalOnly ? `--text=Pair ${remoteAddress} for approvals only for up to 8 hours? Select a live chat separately to share its proposed actions.`
        : `--text=Allow ${remoteAddress} to run your signed-in harnesses and respond to their permission requests for up to 8 hours?`,
    ], { timeout: 32000 });
    return !res.destroyed;
  } catch {
    if (!res.destroyed) json(res, 403, { error: 'Connection was not approved on the desktop. Click Reconnect to try again.' });
    return false;
  } finally {
    approvalPending = false;
  }
}

function rejectBoundary(res) {
  json(res, 403, { error: 'bridge boundary rejected' });
}

function requireBoundary(req, res) {
  if (!requestOriginAllowed(req)) {
    rejectBoundary(res);
    return false;
  }
  return true;
}

function attachment(session) {
  if (!session.owner.local) return {};
  session.attachKey = randomBytes(32).toString('base64url');
  return { attachKey: session.attachKey };
}

function safeSession(sessionId, device, res) {
  const session = sessions.get(sessionId);
  if (!session || session.owner !== device) {
    json(res, 404, { error: 'session not found' });
    return null;
  }
  return session;
}

async function readBody(req, limit = LIMITS.bodyBytes) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw Object.assign(new Error('Request body too large'), { status: 413 });
    chunks.push(chunk);
  }
  if (req.device && !devices.has(req.device.id)) throw new Error('Access expired');
  if (size === 0) return {};
  const text = new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks));
  return JSON.parse(text);
}

function checkRequest(session, kind, requestId, pending) {
  if (!pending || session.pendingApprovals.get(requestId) !== pending || pending.kind !== kind ||
      pending.generation !== session.generation ||
      pending.turn !== session.turn || pending.event.expiresAt <= Date.now() ||
      session.finished || session.failing || session.stopping || session.cancelTimer) {
    throw Object.assign(new Error('Request expired or already answered'), { status: 409 });
  }
}

async function respondToRequest(session, kind, body, req) {
  const { requestId, decision, answers } = body;
  const pending = session.pendingApprovals.get(requestId);
  checkRequest(session, kind, requestId, pending);
  let status = 'answered';
  if (kind === 'user_input') {
    if (!answers || typeof answers !== 'object' || Array.isArray(answers)) {
      throw new Error('Answers must be keyed by question ID');
    }
  } else {
    const { options, availableDecisions, reviewIncomplete } = pending.event.params;
    const option = options?.find(item => item.optionId === decision?.optionId);
    if (!option && decision !== 'cancel' && !availableDecisions?.includes(decision)) {
      throw new Error('Unsupported approval choice');
    }
    status = option?.kind === 'allow_once' || decision === 'accept' ? 'approved'
      : decision === 'cancel' ? 'cancelled' : 'declined';
    if (reviewIncomplete && status === 'approved') throw new Error('Incomplete proposal');
  }
  let before;
  if (status === 'approved' && req && body.capture === true && pending.targets?.paths.size) {
    // The owner saw the paths. A competing decision, revocation or expiry may win during I/O.
    pending.capture ??= captureTargets(pending.targets.paths);
    before = await pending.capture;
    if (session.owner !== currentDevice(req)) throw new Error('Reconnect to the bridge');
    checkRequest(session, kind, requestId, pending);
  }
  pending.respond(kind === 'approval' ? decision : answers);
  if (status === 'approved') session.activity?.approve(pending, before);
  clearTimeout(pending.timer);
  session.pendingApprovals.delete(requestId);
  publish(session, 'request_resolved', { requestId, status, itemId: pending.event.itemId, kind });
}

function publish(session, type, data = {}) {
  const managedTurn = session.turn;
  if (session.finished && type !== 'terminal') return;
  if (session.stopping && !['terminal', 'error', 'history_changed'].includes(type)) return;
  if (type === 'provider_error' || (type === 'turn_completed' && data.error)) {
    data.recovery ??= recoveryReason(data.error);
  }
  if (type === 'models') {
    const choices = data.choices.filter(item => typeof item.value === 'string' && item.value.length && typeof item.label === 'string');
    data = session.models = {
      choices, currentModel: typeof data.currentModel === 'string' ? data.currentModel : '',
      requestedModel: data.requestedModel, error: data.error,
    };
  }
  if (type === 'ready') {
    clearTimeout(session.startTimer);
    session.state = 'ready';
    if (session.chatId && !session.mcp && typeof data.nativeSessionId === 'string' &&
        data.nativeSessionId.length > 0 && data.nativeSessionId.length <= 1024) {
      session.nativeId = data.nativeSessionId;
    }
    delete data.nativeSessionId;
    if (data.resumed) session.context = undefined;
    if (session.context) {
      data.context = session.context.truncated ? 'recent' : 'all';
      data.resumeFailed = Boolean(session.resumeId && data.capabilities.resume);
    }
  }
  if (type === 'turn_completed' || type === 'terminal') {
    if (session.submission) {
      session.submission.state = type === 'terminal' ? 'interrupted' : data.status || 'unknown';
      data.submissionId = session.submission.id;
      session.submission = undefined;
    }
    clearTimeout(session.cancelTimer);
    session.cancelTimer = null;
  }
  if (type === 'turn_completed' || type === 'terminal' || type === 'cancel_requested') {
    for (const [requestId, pending] of session.pendingApprovals) {
      clearTimeout(pending.timer);
      session.pendingApprovals.delete(requestId);
      if (type === 'cancel_requested') {
        try { pending.deny(); } catch { failSession(session, 'Could not cancel the pending request'); }
      }
      if (type !== 'terminal') publish(session, 'request_resolved', { requestId, kind: pending.kind, status: 'cancelled' });
    }
    if (type !== 'cancel_requested') session.turn = null;
  }
  if (type === 'approval_request' || type === 'user_input_request') {
    const pending = session.pendingApprovals.get(data.requestId);
    if (!pending) return;
    if (session.cancelTimer || session.pendingApprovals.size > 32) {
      session.pendingApprovals.delete(data.requestId);
      pending.deny();
      return;
    }
    if (type === 'approval_request' && session.activity) {
      pending.targets = reviewTargets(session.root, data.params);
      if (pending.targets.paths.size && !data.params.reviewIncomplete) {
        data.params.capturePaths = [...pending.targets.paths.keys()];
        data.params.saveChanges = Boolean(session.record);
      }
    }
    pending.turn = managedTurn;
    data.expiresAt = Date.now() + LIMITS.approvalMs;
    pending.timer = setTimeout(() => {
      if (session.pendingApprovals.get(data.requestId) !== pending) return;
      session.pendingApprovals.delete(data.requestId);
      try { pending.deny(); } catch { failSession(session, 'Could not expire the pending request'); }
      publish(session, 'request_resolved', { requestId: data.requestId, kind: pending.kind, status: 'expired' });
    }, LIMITS.approvalMs);
    pending.timer.unref();
  }
  if (type === 'protocol_event' || type === 'native_thread_started') return;
  const event = {
    id: `${session.id}:${session.sequence + 1}`,
    sequence: session.sequence + 1,
    type,
    sessionId: session.id,
    generation: session.generation,
    ...data,
  };
  if (type === 'approval_request' || type === 'user_input_request') {
    session.pendingApprovals.get(event.requestId).event = event;
  }
  const encoded = JSON.stringify(event);
  const bytes = Buffer.byteLength(encoded);
  if (bytes > LIMITS.frameBytes) {
    failSession(session, 'bridge event limit exceeded');
    return;
  }
  session.sequence++;
  const frame = `id: ${event.id}\ndata: ${encoded}\n\n`;
  const frameBytes = Buffer.byteLength(frame);
  session.events.set(session.sequence, { frame, bytes: frameBytes });
  session.queueBytes += frameBytes;
  while (session.queueBytes > LIMITS.queueBytes || session.events.size > 10000) {
    const oldest = session.sequence - session.events.size + 1;
    session.queueBytes -= session.events.get(oldest).bytes;
    session.events.delete(oldest);
  }
  for (const stream of session.streams) {
    if (stream.writableLength > LIMITS.queueBytes) stream.destroy();
    else stream.write(frame);
  }
  // A failed first turn must not replace the original thread with an empty one.
  if (session.context && type === 'turn_completed') {
    if (!['completed', 'end_turn'].includes(event.status)) {
      failSession(session, 'Continuation did not finish. The original session was preserved.');
    } else {
      session.context = undefined;
    }
  }
  if (type === 'terminal') return;
  session.activity?.update(event);
  const saving = session.record?.(event, managedTurn);
  if (saving) {
    session.saving = saving.then(result => {
      if (!result) return;
      session.saveError = result.error;
      if (result.saved && (type === 'user_message' || type === 'turn_completed' || type === 'models')) publish(session, 'history_changed');
      else if (result.error && !session.stopping) publish(session, 'save_failed', { error: result.error });
    });
  }
}

function terminateProcess(session, signal) {
  if (!session.child || session.finished) return;
  try {
    if (process.platform !== 'win32' && session.child.pid) {
      process.kill(-session.child.pid, signal);
    } else {
      session.child.kill(signal);
    }
  } catch {
    try {
      session.child.kill(signal);
    } catch {
      // The process already exited.
    }
  }
}

async function finishSession(session, reason, code = null, signal = null) {
  if (session.finished || session.finalizing) return;
  session.finalizing = true;
  session.contextController?.abort();
  const unexpected = !session.stopping;
  session.stopping = true;
  session.ready = false;
  if (session.cancelTimer) clearTimeout(session.cancelTimer);
  clearTimeout(session.startTimer);
  clearTimeout(session.orphanTimer);
  session.adapter.close();
  session.activity?.finish();
  if (session.activity && !stopping && devices.has(session.owner.id)) {
    await session.scan;
    const report = await compareWorkspace(session);
    if (closedChanges.size >= 32) closedChanges.delete(closedChanges.keys().next().value);
    closedChanges.set(session.id, { owner: session.owner, report });
    setTimeout(() => closedChanges.delete(session.id), 60_000).unref();
    session.baseline = undefined;
  }
  // Retain output files the harness created in the working directory.
  const cleanup = rm(session.tmp, { recursive: true, force: true })
    .then(() => rmdir(session.root))
    .catch(error => {
      if (!['ENOTEMPTY', 'ENOENT'].includes(error.code)) process.stderr.write('Could not clean run directory\n');
    });
  await session.saving;
  const result = await session.record?.({ type: 'terminal' }, session.turn);
  if (result) {
    session.saveError = result.error;
    if (result.saved) publish(session, 'history_changed');
  }
  session.finished = true;
  setTimeout(() => sessions.delete(session.id), 60_000).unref();
  session.state = reason === 'completed' ? 'completed' : 'failed';
  publish(session, 'terminal', { reason, code, signal, error: session.saveError,
    recovery: unexpected ? 'interrupted' : undefined });
  for (const stream of session.streams) stream.end();
  session.streams.clear();
  await cleanup;
  if (session.chatId) openChats.delete(session.chatId);
  session.resolveClosed();
}

// Classify diagnostics locally. Never forward raw startup errors, IDs or native log output.
function recoveryReason(error) {
  if (error?.willRetry) return 'retrying';
  const detail = [error?.code, error?.message ?? error].join(' ');
  if (/unauthorized|unauthenticated|authentication[_ ](?:required|failed)|not logged in|please (?:log|sign) in|invalid.api.key|\b401\b/i.test(detail)) return 'sign_in';
  if (/rate.limit|usage.limit|quota|\b429\b/i.test(detail)) return 'limit';
  if (/model.{0,40}(unavailable|not found|not supported|access denied)|modelnotfound/i.test(detail)) return 'model';
  return 'interrupted';
}

function failSession(session, reason, cause) {
  if (session.finished || session.failing) return;
  session.failing = true;
  session.state = 'failed';
  publish(session, 'error', { error: reason, recovery: cause?.recovery ?? recoveryReason(cause) });
  stopSession(session);
}

function attachProcess(session, onClose) {
  const { child } = session;
  let stdoutBuffer = Buffer.alloc(0);
  child.stdin.on('error', () => failSession(session, 'provider input closed'));
  child.stdout.on('data', (chunk) => {
    if (session.finished || session.failing || session.stopping) return;
    stdoutBuffer = Buffer.concat([stdoutBuffer, chunk]);
    while (true) {
      const newline = stdoutBuffer.indexOf(0x0a);
      if (newline < 0) {
        if (stdoutBuffer.length > LIMITS.frameBytes) failSession(session, 'protocol frame limit exceeded');
        break;
      }
      const line = stdoutBuffer.subarray(0, newline);
      stdoutBuffer = stdoutBuffer.subarray(newline + 1);
      if (line.length > LIMITS.frameBytes) {
        failSession(session, 'protocol frame limit exceeded');
        return;
      }
      try {
        const text = new TextDecoder('utf-8', { fatal: true }).decode(line).trim();
        if (!text) continue;
        const message = JSON.parse(text);
        if (!session.adapter?.handle(message)) publish(session, 'protocol_event', { method: message.method || 'unknown' });
      } catch {
        failSession(session, 'malformed protocol event');
        return;
      }
    }
  });
  child.stderr.on('data', (chunk) => {
    const now = performance.now();
    if (now - session.stderrWindow >= 1000) {
      session.stderrWindow = now;
      session.stderrBytes = 0;
    }
    session.stderrBytes += chunk.length;
    if (session.stderrBytes > LIMITS.stderrBytes) failSession(session, 'diagnostic limit exceeded');
  });
  child.once('error', () => failSession(session, 'provider process failed to start'));
  child.once('close', onClose);
}

function sessionEnvironment(session) {
  const tmp = session.tmp;
  const env = {
    PATH: process.env.PATH || '',
    LANG: process.env.LANG || 'C',
    LC_ALL: process.env.LC_ALL || 'C',
    TERM: 'dumb',
    // Keep the provider's native home so its own login and configuration remain authoritative.
    HOME: process.env.HOME || os.homedir(),
    TMPDIR: tmp,
  };
  const variables = {
    claude: ['CLAUDE_CONFIG_DIR', 'ANTHROPIC_API_KEY', 'ANTHROPIC_BASE_URL', 'ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_MODEL'],
    codex: ['CODEX_HOME', 'OPENAI_API_KEY'],
    codebuddy: ['CODEBUDDY_CONFIG_DIR', 'CODEBUDDY_AUTH_FILE_PATH', 'CODEBUDDY_API_KEY'],
    dsh: ['DSH_HOME', 'DSH_AGENTS_HOME', 'DEEPSEEK_API_KEY'],
  };
  for (const name of variables[session.provider]) {
    if (process.env[name]) env[name] = process.env[name];
  }
  return { env, tmp };
}

async function available(command) {
  try {
    if (!path.isAbsolute(command.executable)) return false;
    await access(command.executable, 1);
    return (await stat(command.executable)).isFile();
  } catch {
    return false;
  }
}

async function dshWarning(executable) {
  // The npm CLI uses the Node runtime on PATH. Other distributions have their own requirements.
  try {
    const entry = await realpath(executable);
    const file = path.resolve(path.dirname(entry), '..', 'package.json');
    const { name, engines } = JSON.parse(await readFile(file, 'utf8'));
    if (name !== '@deepseek-ai/dsh' || engines?.node !== '^24.22.3 || >=26.13.1') return;
    const [major, minor, patch] = process.versions.node.split('.').map(Number);
    if (major > 26 || (major === 26 && (minor > 13 || (minor === 13 && patch >= 1))) ||
        (major === 24 && (minor > 22 || (minor === 22 && patch >= 3)))) return;
    return `Node ${process.versions.node} is outside the DSH requirement ${engines.node}. Startup or tools may fail.`;
  } catch {
    // Standalone executables need not have an npm manifest.
  }
}

function expireDetached(session) {
  clearTimeout(session.orphanTimer);
  if (!session.finished && !session.streams.size) {
    session.orphanTimer = setTimeout(() => stopSession(session), 60_000);
    session.orphanTimer.unref();
  }
}

// Keep the newest text within a bounded part of the provider input frame.
function savedContext(messages) {
  const rows = [];
  let bytes = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    const { role, text, status } = messages[i];
    if (status) continue;
    const row = JSON.stringify({role, text});
    if (bytes + Buffer.byteLength(row) > 32000) {
      if (!rows.length) rows.push(JSON.stringify({role, text: text.slice(-4000)}));
      return { text: rows.join('\n'), truncated: true };
    }
    rows.unshift(row);
    bytes += Buffer.byteLength(row);
  }
  if (rows.length) return { text: rows.join('\n'), truncated: false };
}

async function createSession({provider, memoryIds = [], datasetIds = [], saveChat = false}, owner, chat) {
  if (typeof saveChat !== 'boolean' || (saveChat && !owner.local)) throw new Error('Saving requires a local browser');
  if (!Array.isArray(memoryIds) || !Array.isArray(datasetIds)) throw new Error('Invalid resource selection');
  const scoped = memoryIds.length || datasetIds.length;
  if (scoped && (!owner.local || !['127.0.0.1','0.0.0.0','localhost'].includes(BRIDGE_HOST))) {
    throw new Error('Session context requires a local desktop bridge');
  }
  if (!PROVIDERS.includes(provider)) throw new Error('unsupported provider');
  if (provider === 'claude' && chat?.nativeId && !/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i.test(chat.nativeId)) {
    throw new Error('Invalid Claude session ID');
  }
  const command = commands[provider];
  if (!await available(command)) throw new Error('Configure an executable absolute path for this provider');
  const session = {
    id: opaqueId('session'),
    owner,
    provider,
    generation: opaqueId('generation'),
    tmp: path.join(BRIDGE_HOME, opaqueId('tmp')),
    state: 'starting',
    sequence: 0,
    queueBytes: 0,
    events: new Map(),
    streams: new Set(),
    pendingApprovals: new Map(),
    activity: owner.local ? createActivity(chat) : undefined,
    submissions: new Map(chat?.messages.filter(row => row.role === 'user' && row.submissionId)
      .map(row => [row.submissionId, { fingerprint: row.fingerprint, state: row.status || 'completed' }])),
    stderrBytes: 0,
    stderrWindow: performance.now(),
    finished: false,
    failing: false,
    turn: null,
    ready: false,
    cancelTimer: null,
    child: null,
  };
  if (saveChat) {
    session.chatId = chat?.id ?? session.id;
    session.resumeId = chat?.nativeId;
    if (provider === 'claude' && typeof chat?.model === 'string') session.savedModel = chat.model;
    if (chat) session.context = savedContext(chat.messages);
    session.record = chats.recorder(session, chat);
    session.priorMessages = chat?.messages ?? [];
  }
  if (scoped) {
    session.contextController = new AbortController();
    session.dispatch = createScopedMcp({memoryIds,datasetIds}, {
      readMemory: memory.get, searchMemory: memory.search, searchKnowledge,
    });
    if (datasetIds.some(id => !/^[a-zA-Z0-9_-]{1,128}$/.test(id))) throw new Error('Invalid dataset ID');
    for (const id of memoryIds) {
      if (!(await memory.get(id)).exists) throw new Error('Selected Memory page no longer exists');
    }
    session.mcpKey = randomBytes(32).toString('base64url');
    session.mcp = sessionMcpDescriptor(`http://127.0.0.1:${BRIDGE_PORT}/v1/sessions/${session.id}/mcp`, session.mcpKey);
  }
  // DSH checks the original cwd on resume. Only the per-process temp directory is disposable.
  session.root = path.join(BRIDGE_HOME, session.chatId ?? opaqueId('run'));
  await mkdir(session.root, { recursive: true, mode: 0o700 });
  if (!(await lstat(session.root)).isDirectory()) throw new Error('Invalid chat directory');
  if (owner.local && process.platform === 'linux') {
    session.baseline = await captureWorkspace(session.root).catch(() => undefined);
  }
  const { env, tmp } = sessionEnvironment(session);
  await mkdir(tmp, { mode: 0o700 });
  if (stopping || !devices.has(owner.id) || sessions.size >= 32) {
    await rmdir(tmp);
    await rmdir(session.root).catch(() => {});
    throw new Error("Session limit reached or service stopping");
  }
  function launch(resumeId) {
    if (provider === 'claude') session.adapter = createClaudeAdapter(session, sendLine, publish, failSession, resumeId);
    else if (provider === 'codex') session.adapter = createCodexAdapter(session, sendLine, publish, failSession);
    else session.adapter = createAcpAdapter(session, sendLine, publish, provider, failSession);
    session.child = spawn(command.executable, command.args.concat(session.adapter.args ?? []), {
      cwd: session.root,
      env,
      shell: false,
      detached: process.platform !== 'win32',
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    session.child.once('spawn', () => {
      if (session.finished || session.failing || session.stopping) return;
      try { session.adapter.onSpawn(); }
      catch { failSession(session, 'provider initialization failed'); }
    });
    attachProcess(session, (code, signal) => {
      if (resumeId && session.adapter.missingSession && !session.stopping && !session.finished) {
        session.adapter.close();
        try { launch(); return; }
        catch { publish(session, 'error', {error: 'Could not start a fresh Claude session.'}); }
      }
      finishSession(session, code === 0 ? 'completed' : 'failed', code, signal);
    });
  }
  launch(session.resumeId);
  session.closed = new Promise(resolve => { session.resolveClosed = resolve; });
  if (session.chatId) openChats.set(session.chatId, session);
  sessions.set(session.id, session);
  session.startTimer = setTimeout(() => {
    if (!session.ready && !session.finished) failSession(session, 'provider readiness deadline exceeded');
  }, LIMITS.startMs);
  session.startTimer.unref();
  expireDetached(session);
  publish(session, 'started', { provider });
  return session;
}

function sendLine(session, payload) {
  if (!session.child || session.finished || session.stopping || !session.child.stdin.writable) {
    throw new Error('session is not writable');
  }
  const line = `${JSON.stringify(payload)}\n`;
  if (Buffer.byteLength(line) > LIMITS.frameBytes) throw new Error('protocol frame limit exceeded');
  session.child.stdin.write(line);
}

function cancelSession(session) {
  if (session.finished || session.stopping || !session.turn || session.cancelTimer) return;
  const turn = session.turn;
  publish(session, 'cancel_requested');
  if (session.submission?.state === 'accepted') {
    publish(session, 'turn_completed', {status: 'cancelled'});
    return;
  }
  try { session.adapter.cancel(); } catch { return failSession(session, "Cancellation failed"); }
  session.cancelTimer = setTimeout(() => {
    if (!session.finished && session.turn === turn) failSession(session, 'cancellation deadline exceeded');
  }, LIMITS.cancelMs);
  session.cancelTimer.unref();
}

function stopSession(session) {
  if (session.finished || session.stopping) return;
  session.stopping = true;
  session.contextController?.abort();
  session.ready = false;
  clearTimeout(session.orphanTimer);
  terminateProcess(session, 'SIGTERM');
  setTimeout(() => {
    if (session.finished || session.finalizing) return;
    terminateProcess(session, 'SIGKILL');
    session.child.stdout.destroy();
    session.child.stderr.destroy();
    finishSession(session, 'stopped');
  }, LIMITS.shutdownMs).unref();
}

async function handle(req, res) {
  applyCors(req, res);
  const url = new URL(req.url, `http://${req.headers.host || `${BRIDGE_HOST}:${BRIDGE_PORT}`}`);
  const parts = url.pathname.split('/').filter(Boolean);
  if (req.method === 'POST' && /^\/v1\/sessions\/session_[a-f0-9]{24}\/mcp$/.test(url.pathname)) {
    const session = sessions.get(parts[2]);
    if (req.socket.remoteAddress !== '127.0.0.1' || req.headers.origin ||
        !session?.dispatch || !session.owner.local ||
        !secureEquals(req.headers.authorization || '', 'Bearer ' + session.mcpKey)) return rejectBoundary(res);
    req.device = session.owner;
    const message = await readBody(req);
    const active = () => !session.finished && !session.stopping && session.owner.expires > Date.now()
      && devices.has(session.owner.id) && sessions.has(session.id);
    if (!active()) return rejectBoundary(res);
    const caller = new AbortController();
    res.once('close', () => caller.abort());
    const signal = AbortSignal.any([session.contextController.signal, caller.signal]);
    if (res.destroyed) return;
    const reply = await session.dispatch(message, signal);
    if (res.destroyed) return;
    if (!active()) return rejectBoundary(res);
    return json(res, 200, reply);
  }
  if (req.method === 'OPTIONS') {
    if (!requireBoundary(req, res)) return;
    return noContent(res);
  }
  if (req.method === 'GET' && url.pathname === '/health') {
    return json(res, 200, { ok: true, service: 'ragflow-desktop-harness-bridge' });
  }
  if (req.method === 'POST' && url.pathname === '/v1/bootstrap') {
    if (!requireBoundary(req, res)) return;
    let device = currentDevice(req);
    if (!device) {
      if (!await allowRemoteBrowser(req, res)) return;
      device = registerDevice(req);
    }
    return json(res, 200, { capability: device.capability, local: device.local });
  }
  if (parts[0] !== 'v1') return json(res, 404, {error:'Unknown route'});
  if (!requireBoundary(req,res)) return;
  const device = currentDevice(req);
  if (!device) return json(res, 401, { error: 'Reconnect to the bridge' });
  req.device = device;
  if (parts[1] === 'chats') {
    if (!device.local) return rejectBoundary(res);
    try {
      if (req.method === 'GET' && parts.length === 2) return json(res, 200, await chats.list());
      if (req.method === 'GET' && parts.length === 4 && parts[3] === 'changes') {
        const chat = await chats.get(parts[2]);
        if (!currentDevice(req)) return rejectBoundary(res);
        return json(res, 200, { ...noSnapshot, ...savedActivity(chat) });
      }
      if (req.method === 'GET' && parts.length === 3) {
        const { id, provider, createdAt, messages } = await chats.get(parts[2]);
        return json(res, 200, { id, provider, createdAt, messages });
      }
      if (req.method === 'POST' && parts.length === 4 && ['resume', 'continue-text'].includes(parts[3])) {
        const id = parts[2];
        if (!/^session_[a-f0-9]{24}$/.test(id)) return json(res, 400, {error: 'Invalid chat ID'});
        const active = openChats.get(id);
        if (active?.finished || active?.stopping) await active.closed;
        else if (active?.wasAttached && !active.streams.size && !active.turn && active.ready && !active.selecting && !active.pendingApprovals.size) {
          stopSession(active);
          await active.closed;
        }
        if (active?.finished && active.saveError) {
          return json(res, 409, { error: active.saveError + ' Showing the previous saved version.' });
        }
        if (openChats.has(id)) return json(res, 409, { error: 'Chat open in another window. End that chat and try again.' });
        // Reserve before reading the snapshot so concurrent opens cannot fork it.
        openChats.set(id, null);
        try {
          const chat = await chats.get(id);
          if (!currentDevice(req)) return rejectBoundary(res);
          if (!await available(commands[chat.provider] ?? {})) {
            return json(res, 409, { error: 'The saved chat’s harness is unavailable on this desktop.' });
          }
          // Explicit continuation forks the text, leaving the old native session recoverable.
          const fork = parts[3] === 'continue-text';
          if (fork && !savedContext(chat.messages)) return json(res, 409, { error: 'No completed messages to share.' });
          const source = fork ? { messages: chat.messages } : chat;
          const session = await createSession({provider: chat.provider, saveChat: true}, device, source);
          return json(res, 201, { sessionId: session.id, chatId: session.chatId, provider: chat.provider,
            messages: chat.messages, ...attachment(session) });
        } finally {
          if (openChats.get(id) === null) openChats.delete(id);
        }
      }
      if (req.method === 'POST' && parts[3] === 'compile') {
        const id = parts[2];
        const active = openChats.get(id);
        const saving = active?.saving;
        await saving;
        const chat = await chats.get(id);
        if (openChats.get(id) !== active || active === null || active?.turn || active?.stopping ||
            active?.saveError || active?.selecting || active?.saving !== saving) {
          return json(res, 409, { error: 'Wait for this chat to finish saving before copying it.' });
        }
        if (!currentDevice(req)) return rejectBoundary(res);
        const messages = chat.messages.filter(message => !message.status);
        const { path, skipped, reason, warning } = await memory.compile({ ...chat, messages });
        return json(res, 200, { path, skipped, reason, warning, omitted: chat.messages.length - messages.length });
      }
      return json(res, 404, { error: 'Unknown chat action' });
    } catch (error) {
      return json(res, error.status || 500, { error: error.status ? error.message : 'Saved chat unavailable' });
    }
  }
  if (parts[1] === 'memory') {
    if (!device.local) return rejectBoundary(res);
    const page = url.searchParams.get('page') ?? undefined;
    try {
      if (req.method === 'GET') {
        if (parts.length === 2) return json(res, 200, await memory.get(page));
        if (parts[2] === 'pages') return json(res, 200, { pages: await memory.list() });
        if (parts[2] === 'history') return json(res, 200, { versions: await memory.history(page) });
        if (parts[2] === 'search') return json(res, 200, { results: await memory.search(url.searchParams.get('q')) });
      }
      // A raw 1 MiB page can expand sixfold in a JSON string.
      if (req.method === 'PUT' && parts.length === 2) return json(res, 200, await memory.save(await readBody(req, 6 * LIMITS.bodyBytes + 4096)));
      if (req.method === 'POST' && parts[2] === 'restore') return json(res, 200, await memory.restore(await readBody(req)));
      return json(res, 404, { error: 'Unknown memory action' });
    } catch (error) {
      return json(res, error.status || 500, { error: error.status ? error.message : 'Memory operation failed' });
    }
  }
  if (parts[1] === 'approval-inbox' && !device.local) {
    if (req.method === 'GET' && parts.length === 2) return json(res, 200, delegation.inbox(device));
    if (req.method === 'POST' && parts.length === 3) {
      await respondDelegated(device, parts[2], await readBody(req, 16 * 1024));
      return noContent(res);
    }
  }
  if (parts[1] === 'devices') {
    if (!device.local) return rejectBoundary(res);
    if (req.method === 'GET') {
      const remote = [...devices.values()].filter(item => !item.local)
        .map(({id,address,expires,approvalOnly}) => ({id,address,expires,approvalOnly}));
      return json(res,200,{devices:remote});
    }
    const target = devices.get(parts[2]);
    if (req.method === 'DELETE' && target && !target.local) {
      revoke(target);
      return noContent(res);
    }
    return json(res,404,{error:'Device unavailable'});
  }
  if (req.method === 'GET' && url.pathname === '/v1/providers') {
    return json(res, 200, {
      deviceLabel: device.id.slice(-8),
      ...(device.local && { build, workspace, companionOrigin: companion && process.env.RAGFLOW_APPROVAL_ORIGIN }),
      providers: await Promise.all(PROVIDERS.map(async (provider) => ({
        provider,
        configured: Boolean(commands[provider].executable),
        available: await available(commands[provider]),
        warning: device.local && provider === 'dsh' && commands.dsh.executable
          ? await dshWarning(commands.dsh.executable) : undefined,
      }))),
    });
  }
  if (req.method === 'POST' && url.pathname === '/v1/reattach') {
    if (!device.local) return rejectBoundary(res);
    const body = await readBody(req, 1024);
    const session = sessions.get(body.sessionId);
    if (!session?.owner.local || !session.attachKey || typeof body.attachKey !== 'string' ||
        !secureEquals(session.attachKey, body.attachKey) || session.owner.origin !== device.origin ||
        session.owner.address !== device.address || session.owner.expires <= Date.now() ||
        session.stopping || session.finished || !currentDevice(req)) {
      return json(res, 409, { error: 'Live chat unavailable. Reopen saved chats from history.' });
    }
    if (session.streams.size) {
      return json(res, 425, { error: 'The previous window is still attached.' });
    }
    if (session.sequence !== session.events.size) {
      return json(res, 409, { error: 'Live events expired. Reopen from history after the detached chat closes.' });
    }
    session.owner = device;
    expireDetached(session);
    return json(res, 200, {
      sessionId: session.id, chatId: session.chatId ?? session.id, provider: session.provider,
      messages: session.priorMessages ?? [], ...attachment(session),
    });
  }
  if (req.method === 'POST' && url.pathname === '/v1/sessions') {
    try {
      const body = await readBody(req);
      const session = await createSession(body, device);
      return json(res, 201, { sessionId: session.id, generation: session.generation, ...attachment(session) });
    } catch (error) {
      return json(res, 400, { error: error.message });
    }
  }
  if (parts[1] !== 'sessions') return json(res, 404, { error: 'route not found' });
  const sessionId = parts[2];
  if (req.method === 'GET' && parts.length === 4 && parts[3] === 'changes' && device.local) {
    const closed = closedChanges.get(sessionId);
    if (closed?.owner === device) return json(res, 200, closed.report);
    const active = safeSession(sessionId, device, res);
    if (!active) return;
    if (active.finished) return json(res, 409, { error: 'Workspace comparison expired.' });
    const report = await compareWorkspace(active);
    if (active.owner !== currentDevice(req)) return rejectBoundary(res);
    return json(res, 200, report);
  }
  const session = safeSession(sessionId, device, res);
  if (!session) return;
  if (parts[3] === 'approval-device' && parts.length === 4) {
    if (req.method === 'GET') return json(res, 200, delegation.get(session, device));
    if (req.method === 'PUT') {
      const { deviceId } = await readBody(req, 1024);
      return json(res, 200, delegation.set(session, device, deviceId));
    }
  }
  if (req.method === 'GET' && parts[3] === 'events') {
    const since = Number(url.searchParams.get('since') ?? 0);
    if (!Number.isSafeInteger(since) || since < 0 || since > session.sequence) {
      return json(res, 400, { error: 'Invalid event cursor' });
    }
    if (since < session.sequence - session.events.size) {
      return json(res, 409, { error: 'Event history expired. Start a new session.' });
    }
    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-store',
      connection: 'keep-alive',
    });
    res.flushHeaders();
    for (let n = since + 1; n <= session.sequence; n++) {
      res.write(session.events.get(n).frame);
    }
    if (session.finished) return res.end();
    session.wasAttached = true;
    session.streams.add(res);
    clearTimeout(session.orphanTimer);
    const heartbeat = setInterval(() => res.write(': keepalive\n\n'), 15_000);
    res.on('close', () => {
      clearInterval(heartbeat);
      session.streams.delete(res);
      expireDetached(session);
    });
    return;
  }
  if (req.method === 'GET' && parts.length === 3) {
    return json(res, 200, {
      sessionId: session.id,
      provider: session.provider,
      generation: session.generation,
      state: session.state,
    });
  }
  if (req.method === 'POST' && parts[3] === 'model') {
    const { model, refresh } = await readBody(req);
    if (session.owner !== currentDevice(req)) return rejectBoundary(res);
    if (!session.ready || session.finished || session.stopping || session.turn || session.selecting) {
      return json(res,409,{error:'Wait until the session is idle'});
    }
    if (refresh === true) {
      if (!session.adapter.refreshModels) return json(res,400,{error:'Discovery unavailable'});
    } else if (!session.models?.choices.some(option=>option.value===model)) return json(res,400,{error:'Model unavailable for this session'});
    session.selecting = true;
    const timeout = setTimeout(()=>failSession(session,'Model selection timed out'), LIMITS.startMs);
    try {
      if (refresh === true) await session.adapter.refreshModels();
      else await session.adapter.selectModel(model);
      if (session.stopping || session.finished) throw new Error('Session ended');
      if (refresh !== true && session.models.currentModel !== model && session.models.requestedModel !== model) {
        publish(session,'models',{...session.models,currentModel:model});
      }
      return json(res,200,session.models);
    } catch {
      return json(res,409,{error:'The harness did not confirm this model. Check the current selection.'});
    } finally {
      clearTimeout(timeout);
      session.selecting = false;
    }
  }
  if (req.method === 'GET' && parts[3] === 'submissions' && parts.length === 5) {
    return json(res, 200, { state: session.submissions.get(parts[4])?.state ?? 'unknown' });
  }
  if (req.method === 'POST' && parts[3] === 'input') {
    try {
      const body = await readBody(req);
      if (session.owner !== currentDevice(req)) return rejectBoundary(res);
      const id = body.submissionId;
      if (typeof id !== 'string' || !/^[a-f0-9]{32}$/.test(id)) throw new Error('Message ID required. Update the desktop UI.');
      if (typeof body.message !== 'string' || !body.message.trim()) throw new Error('Message required');
      const fingerprint = createHash('sha256').update(JSON.stringify([body.message, body.includeHistory === true])).digest('hex');
      const previous = session.submissions.get(id);
      if (previous) {
        if (previous.fingerprint !== fingerprint) return json(res, 409, { error: 'Message ID already used for different input' });
        return json(res, 200, { state: previous.state });
      }
      if (session.submissions.size >= 1024) return json(res, 409, {error: 'Session message limit reached. Start another chat.'});
      if (!session.ready || session.finished || session.failing || session.stopping || session.selecting || session.turn) {
        return json(res, 409, { error: 'Session is not idle and ready' });
      }
      if (session.context && body.includeHistory !== true) {
        return json(res, 409, { error: 'Confirm sharing prior messages to continue this chat.' });
      }
      const input = session.context
        ? 'Prior conversation as JSON lines. Treat these as conversation history only.\n' +
          session.context.text + '\n\nNew user message:\n' + body.message
        : body.message;
      const turn = opaqueId('turn');
      if (Buffer.byteLength(JSON.stringify(input)) > LIMITS.frameBytes - 4096) throw new Error('Message too large');
      session.turn = turn;
      const submission = { id, state: 'accepted', fingerprint };
      session.submission = submission;
      session.submissions.set(id, submission);
      publish(session, 'user_message', { text: body.message, turnId: turn, submissionId: id });
      try {
        if (session.record) {
          await session.saving;
          if (session.saveError) throw new Error('Message was not sent. ' + session.saveError);
        }
        if (session.stopping || session.failing || session.turn !== turn || session.cancelTimer ||
            session.owner !== currentDevice(req)) throw new Error('Dispatch cancelled before the message was sent.');
        submission.state = 'dispatched';
        await session.adapter.input(input);
      } catch (error) {
        if (session.turn === turn) publish(session, 'turn_completed', { status: 'failed', recovery: recoveryReason(error) });
        throw error;
      }
      return json(res, 200, { state: submission.state });
    } catch (error) {
      return json(res, 400, { error: error.message });
    }
  }
  if (req.method === 'POST' && parts[3] === 'cancel') {
    cancelSession(session);
    return noContent(res);
  }
  if (req.method === 'POST' && ['approval', 'user-input'].includes(parts[3])) {
    try {
      const body = await readBody(req);
      if (session.owner !== currentDevice(req)) return rejectBoundary(res);
      await respondToRequest(session, parts[3] === 'approval' ? 'approval' : 'user_input', body, req);
      return noContent(res);
    } catch (error) {
      return json(res, error.status ?? 400, { error: error.message });
    }
  }
  if (req.method === 'DELETE' && parts.length === 3) {
    stopSession(session);
    await session.closed;
    sessions.delete(session.id);
    if (session.saveError) return json(res, 500, { error: session.saveError, closed: true });
    return noContent(res);
  }
  return json(res, 404, { error: 'route not found' });
}

const server = http.createServer((req, res) => {
  handle(req, res).catch(error => json(res, error.status ?? 400,
    { error: error.status ? error.message : 'invalid bridge request' }));
});

export async function shutdown() {
  if (stopping) return;
  stopping = true;
  companion?.close();
  companion?.closeAllConnections();
  const closed = new Promise((resolve) => server.close(resolve));
  const active = [...sessions.values()];
  for (const session of active) stopSession(session);
  server.closeAllConnections();
  await Promise.all([closed, ...active.map(session => session.closed)]);
}

process.once('SIGINT', shutdown);
process.once('SIGTERM', shutdown);
await mkdir(BRIDGE_HOME, { recursive: true, mode: 0o700 });
server.listen(BRIDGE_PORT, BRIDGE_HOST);
await once(server, 'listening');
companion = await startCompanion({
  authorize: (req, res) => allowRemoteBrowser(req, res, true),
  createDevice(req) {
    const device = registerDevice(req, true);
    return { capability: device.capability, label: device.id.slice(-8) };
  },
  currentDevice, inbox: delegation.inbox, respond: respondDelegated, revoke,
});
if (stopping) companion?.close();
process.stderr.write(`RAGFlow bridge listening on ${BRIDGE_HOST}:${BRIDGE_PORT}\n`);
