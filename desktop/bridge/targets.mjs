const maxTargets = 32;
const maxText = 64 * 1024;

function validPath(value) {
  return typeof value === 'string' && value.trim() && value.length <= 4096 &&
    !/\p{Cc}/u.test(value);
}

function text(value) {
  return typeof value === 'string' && value.length <= maxText &&
    Buffer.byteLength(value) <= maxText ? value : undefined;
}

// shortcut: Only literal shell words and a few write forms are recognized; add forms when observed.
function shellWords(command) {
  if (typeof command !== 'string' || command.length > maxText) return;
  const words = [];
  let word = '';
  let started = false;
  let quote = '';
  for (let i = 0; i < command.length; i++) {
    const char = command[i];
    if (quote) {
      if (char === quote) quote = '';
      else if (quote === '"' && /[$`]/u.test(char)) return;
      else if (quote === '"' && char === '\\' && /[$`"\\]/u.test(command[i + 1] ?? '')) {
        word += command[++i];
      }
      else word += char;
      continue;
    }
    if (char === "'" || char === '"') {
      if ((!started && command[i + 1] === '~') || (word.startsWith('~') && !word.includes('/'))) return;
      started = true;
      quote = char;
    } else if (char === ' ' || char === '\t') {
      if (started) words.push(word);
      word = '';
      started = false;
    } else if ('>|&'.includes(char)) {
      if (started) words.push(word);
      word = '';
      started = false;
      let operator = char;
      if (command[i + 1] === char) operator += command[++i];
      if (operator === '&' || operator === '||') return;
      words.push({ operator });
    } else if (/[$`\\;()<\n\r*?[\]{}]/u.test(char) || (char === '#' && !started)) return;
    else {
      started = true;
      word += char;
    }
    if (words.length > 256) return;
  }
  if (quote) return;
  if (started) words.push(word);
  return words;
}

function shellTargets(command) {
  let words = shellWords(command);
  if (!words) return [];
  if (/^(?:\/(?:usr\/)?bin\/)?(?:bash|zsh|sh)$/u.test(words[0]) &&
      ['-c', '-lc'].includes(words[1]) && words.length === 3 && typeof words[2] === 'string') {
    words = shellWords(words[2]);
    if (!words) return [];
  }
  const separator = words.findIndex(word => word?.operator === '&&');
  if (separator !== -1) {
    const prefix = words.slice(0, separator);
    if (prefix[0] !== 'mkdir' || prefix[1] !== '-p' || prefix.length < 3 ||
        prefix.slice(2).some(word => !validPath(word) || word.startsWith('-'))) return [];
    words = words.slice(separator + 1);
  }
  const operators = words.filter(word => typeof word === 'object');
  const last = words.at(-1);
  if (!validPath(last) || last.startsWith('-') || last === '--') return [];
  if (operators.length === 1 && ['>', '>>'].includes(words.at(-2)?.operator) &&
      (words.length === 2 || ['printf', 'echo', 'cat'].includes(words[0]))) {
    return [{ path: last, kind: 'write' }];
  }
  if (operators.length === 1 && operators[0].operator === '|') {
    const pipe = words.indexOf(operators[0]);
    if (!['printf', 'echo', 'cat'].includes(words[0])) return [];
    words = words.slice(pipe + 1);
    if (words[0] !== 'tee') return [];
  } else if (operators.length) return [];
  const args = words.slice(1);
  if (['tee', 'touch', 'rm'].includes(words[0])) {
    if (['-a', '-f'].includes(args[0])) {
      if ((words[0] === 'tee' && args[0] !== '-a') ||
          (words[0] === 'rm' && args[0] !== '-f') || words[0] === 'touch') return [];
      args.shift();
    }
    if (args[0] === '--') args.shift();
    if (args.length === 1) return [{ path: last, kind: words[0] === 'rm' ? 'deleted' : 'write' }];
  }
  if (words[0] === 'sed' && args[0] === '-i' && args.length === 3 && typeof args[1] === 'string') {
    const expression = args[1];
    const delimiter = expression[1];
    if (expression[0] === 's' && delimiter && !/[a-zA-Z0-9\\\s]/u.test(delimiter)) {
      const parts = expression.slice(2).split(delimiter);
      if (parts.length === 3 && /^[gi]*$/u.test(parts[2])) return [{ path: last, kind: 'modified' }];
    }
  }
  return [];
}

export function approvalTargets(params) {
  if (!params || typeof params !== 'object' || Array.isArray(params)) return [];
  const targets = [];
  for (const entries of [params.changes, params.content]) {
    if (!Array.isArray(entries) || entries.length > maxTargets) continue;
    for (const change of entries) {
      if (!change || !validPath(change.path) || (entries === params.content && change.type !== 'diff')) continue;
      const type = typeof change.kind === 'string' ? change.kind : change.kind?.type;
      const kind = type === 'add' ? 'added' : type === 'delete' || change.newText === null
        ? 'deleted' : type === 'Write or replace file' || change.oldText === null ? 'write' : 'modified';
      const target = { path: change.path, kind };
      for (const [key, value] of [['before', change.oldText], ['after', change.newText], ['diff', change.diff]]) {
        const content = text(value);
        if (content !== undefined) target[key] = content;
      }
      const destination = change.kind?.move_path;
      if (validPath(destination)) {
        if (targets.length + 2 > maxTargets) return targets;
        targets.push({ path: change.path, kind: 'move source' });
        targets.push({ ...target, path: destination, kind: 'move destination' });
      } else targets.push(target);
      if (targets.length >= maxTargets) return targets.slice(0, maxTargets);
    }
  }
  const command = params.command ?? (params.tool === 'Bash' ? params.permissions?.command : undefined);
  return [...targets, ...shellTargets(command)].slice(0, maxTargets);
}
