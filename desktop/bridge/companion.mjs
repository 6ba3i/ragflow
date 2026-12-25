import https from 'node:https';
import { readFile } from 'node:fs/promises';
import { randomBytes } from 'node:crypto';

const BODY_LIMIT = 16 * 1024;

function page(nonce) {
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAGFlow Approvals</title>
<style nonce="${nonce}">
:root{color-scheme:light dark;font:16px system-ui,sans-serif}
body{margin:0 auto;padding:24px 16px;max-width:720px}
h1{font-size:24px}h2{font-size:18px;overflow-wrap:anywhere}
button{font:inherit;padding:12px 16px;min-height:44px;border:1px solid GrayText;border-radius:6px;cursor:pointer}
button:disabled{cursor:wait;opacity:.6}
article{border-top:1px solid GrayText;padding:16px 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px ui-monospace,monospace}
.actions{display:flex;gap:12px;flex-wrap:wrap}
#status{min-height:24px;overflow-wrap:anywhere}
</style></head><body>
<h1>RAGFlow Approvals</h1>
<p id="device"></p>
<p id="status" role="status" aria-live="polite">Connect to request access.</p>
<button id="connect" type="button">Connect</button>
<button id="disconnect" type="button" hidden>Disconnect</button>
<main id="requests" aria-label="Pending approvals"></main>
<script nonce="${nonce}">
const status = document.getElementById('status');
const requests = document.getElementById('requests');
const connect = document.getElementById('connect');
const disconnect = document.getElementById('disconnect');
let capability = '';
let timer;
let generation = 0;
let busy = false;
async function api(path, body = {}, method = 'POST') {
  const response = await fetch(path, {
    method, cache: 'no-store', credentials: 'omit',
    headers: { 'content-type': 'application/json',
      ...(capability ? { authorization: 'Bearer ' + capability } : {}) },
    ...(method === 'POST' ? { body: JSON.stringify(body) } : {}),
  });
  const result = await response.json();
  if (!response.ok) {
    if (response.status === 401 || response.status === 403) forget();
    throw new Error(result.error || 'Request failed');
  }
  return result;
}
function forget() {
  generation++;
  capability = '';
  document.getElementById('device').textContent = '';
  clearTimeout(timer);
  requests.replaceChildren();
  connect.hidden = false;
  disconnect.hidden = true;
}
function text(tag, value) {
  const element = document.createElement(tag);
  element.textContent = value;
  return element;
}
function render(items) {
  requests.replaceChildren();
  for (const item of items) {
    const article = document.createElement('article');
    article.append(text('h2', item.event.nativeMethod || 'Permission request'));
    if (item.provider) article.append(text('p', item.provider));
    article.append(text('p', 'Expires at ' + new Date(item.event.expiresAt).toLocaleTimeString()));
    const actions = document.createElement('div');
    actions.className = 'actions';
    const params = item.event.params || {};
    for (const [name, value] of Object.entries(params)) {
      if (['options','availableDecisions','reviewIncomplete'].includes(name)) continue;
      article.append(text('strong', name), text('pre', typeof value === 'string' ? value : JSON.stringify(value, null, 2)));
    }
    if (params.reviewIncomplete) article.append(text('p', 'Incomplete information. Review this action on the desktop.'));
    const accept = item.event.nativeMethod === 'item/permissions/requestApproval' ? 'Allow for this turn' : 'Approve once';
    const choices = Array.isArray(params.options)
      ? params.options.filter(option => ['allow_once', 'reject_once'].includes(option.kind))
        .map(option => [option.kind === 'allow_once' ? 'Approve once' : 'Reject',
          { optionId: option.optionId }, option.kind === 'allow_once'])
      : (params.availableDecisions || []).filter(decision => ['accept', 'decline', 'cancel'].includes(decision))
        .map(decision => [decision === 'accept' ? accept : decision === 'cancel' ? 'Cancel' : 'Reject',
          decision, decision === 'accept']);
    if (!choices.length) choices.push(['Cancel', 'cancel', false]);
    for (const [label, decision, approves] of choices) {
      const button = text('button', label);
      button.type = 'button';
      button.disabled = approves && params.reviewIncomplete;
      button.onclick = async () => {
        if (busy || Date.now() >= item.event.expiresAt) return;
        busy = true;
        clearTimeout(timer);
        for (const control of requests.querySelectorAll('button')) control.disabled = true;
        try {
          await api('/v1/approval-inbox/' + encodeURIComponent(item.requestId), { decision });
          status.textContent = 'Response sent.';
        } catch (error) {
          status.textContent = error.message;
        } finally {
          busy = false;
          if (capability) void poll();
        }
      };
      actions.append(button);
    }
    article.append(actions);
    requests.append(article);
  }
}
async function poll() {
  clearTimeout(timer);
  if (!capability || busy) return;
  const started = generation;
  try {
    const result = await api('/v1/approval-inbox', {}, 'GET');
    if (started !== generation) return;
    if (busy) return;
    render(result.approvals);
    status.textContent = result.approvals.length
      ? result.approvals.length + ' pending approvals' : 'No pending approvals.';
  } catch (error) {
    if (started === generation || !capability) {
      requests.replaceChildren();
      status.textContent = error.message;
    }
  } finally {
    if (capability && !document.hidden && started === generation) timer = setTimeout(poll, 2500);
  }
}
connect.onclick = async () => {
  connect.disabled = true;
  status.textContent = 'Waiting for desktop approval...';
  try {
    const result = await api('/pair');
    capability = result.capability;
    document.getElementById('device').textContent = 'Pairing ID · ' + result.label;
    generation++;
    connect.hidden = true;
    disconnect.hidden = false;
    await poll();
  } catch (error) {
    status.textContent = error.message;
  } finally {
    connect.disabled = false;
  }
};
disconnect.onclick = async () => {
  disconnect.disabled = true;
  try {
    await api('/disconnect');
    forget();
    status.textContent = 'Disconnected.';
  } catch (error) {
    status.textContent = error.message;
  } finally {
    disconnect.disabled = false;
  }
};
document.addEventListener('visibilitychange', () => {
  clearTimeout(timer);
  if (!document.hidden && capability && !busy) void poll();
});
</script></body></html>`;
}

function json(res, status, body) {
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(body));
}

async function body(req) {
  let size = 0;
  const chunks = [];
  for await (const chunk of req) {
    size += chunk.length;
    if (size > BODY_LIMIT) throw Object.assign(new Error('Request too large'), { status: 413 });
    chunks.push(chunk);
  }
  const value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks)));
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw Object.assign(new Error('Expected a JSON object'), { status: 400 });
  }
  return value;
}

export async function startCompanion({ authorize, createDevice, currentDevice, inbox, respond, revoke }) {
  const names = ['ORIGIN', 'CERT', 'KEY', 'HOST'];
  const settings = names.map(name => process.env[`RAGFLOW_APPROVAL_${name}`]);
  if (settings.every(value => !value)) return;
  let server;
  try {
    if (settings.some(value => !value)) throw new Error('ORIGIN, CERT, KEY and HOST must all be configured');
    const [configuredOrigin, certPath, keyPath, host] = settings;
    const origin = new URL(configuredOrigin);
    if (origin.protocol !== 'https:' || origin.username || origin.password ||
        origin.pathname !== '/' || origin.search || origin.hash) {
      throw new Error('ORIGIN must be an HTTPS origin');
    }
    if ([authorize, createDevice, currentDevice, inbox, respond, revoke].some(callback => typeof callback !== 'function')) {
      throw new Error('Approval callbacks are required');
    }
    const [cert, key] = await Promise.all([readFile(certPath), readFile(keyPath)]);
    let pairing = false;
    server = https.createServer({ cert, key, minVersion: 'TLSv1.2', maxHeaderSize: 8192 }, async (req, res) => {
      const nonce = randomBytes(18).toString('base64');
      res.setHeader('cache-control', 'no-store');
      res.setHeader('x-content-type-options', 'nosniff');
      res.setHeader('referrer-policy', 'no-referrer');
      res.setHeader('x-frame-options', 'DENY');
      res.setHeader('permissions-policy', 'camera=(), microphone=(), geolocation=()');
      res.setHeader('content-security-policy', `default-src 'none'; script-src 'nonce-${nonce}'; style-src 'nonce-${nonce}'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`);
      if (req.headers.host !== origin.host || (req.headers.origin && req.headers.origin !== origin.origin)) {
        req.resume();
        return json(res, 403, { error: 'Approval boundary rejected' });
      }
      if (req.method === 'GET' && req.url === '/') {
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        return res.end(page(nonce));
      }
      const inboxRead = req.method === 'GET' && req.url === '/v1/approval-inbox' &&
        (req.headers.origin === origin.origin || req.headers['sec-fetch-site'] === 'same-origin');
      if (!inboxRead && (req.method !== 'POST' || req.headers.origin !== origin.origin ||
          req.headers['content-type']?.split(';')[0].trim() !== 'application/json')) {
        req.resume();
        return json(res, 403, { error: 'Same-origin JSON request required' });
      }
      try {
        const payload = inboxRead ? {} : await body(req);
        if (req.url === '/pair') {
          if (pairing) return json(res, 429, { error: 'Another device is awaiting desktop approval' });
          pairing = true;
          try {
            const allowed = await authorize(req, res);
            if (res.destroyed || res.writableEnded) return;
            if (!allowed) return json(res, 403, { error: 'Connection was not approved on the desktop' });
            return json(res, 200, await createDevice(req));
          } finally {
            pairing = false;
          }
        }
        const device = currentDevice(req, origin.origin);
        if (!device) return json(res, 401, { error: 'Connect again to request desktop approval' });
        if (inboxRead) return json(res, 200, await inbox(device));
        const match = /^\/v1\/approval-inbox\/([^/]+)$/.exec(req.url);
        if (match) return json(res, 200, await respond(device, decodeURIComponent(match[1]), payload) || {});
        if (req.url === '/disconnect') {
          await revoke(device);
          return json(res, 200, {});
        }
        return json(res, 404, { error: 'Not found' });
      } catch (error) {
        if (res.destroyed || res.writableEnded) return;
        const status = error.status || (error instanceof SyntaxError || error instanceof TypeError ? 400 : 500);
        json(res, status, { error: status < 500 ? error.message : 'Approval request failed' });
      }
    });
    server.requestTimeout = 40_000;
    server.headersTimeout = 10_000;
    server.maxRequestsPerSocket = 100;
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(Number(origin.port || 443), host, () => {
        server.removeListener('error', reject);
        resolve();
      });
    });
    server.on('error', () => console.error('Approval companion listener failed'));
    console.info(`Approval companion listening at ${origin.origin}`);
    return server;
  } catch {
    server?.close();
    console.error('Approval companion disabled. Check RAGFLOW_APPROVAL_ORIGIN, CERT, KEY and HOST configuration.');
  }
}
