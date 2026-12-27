// @ts-check
/* All untrusted trace and source content is rendered with textContent. */
/** @typedef {{message: Record<string, any>, timestamp?: string, event_id?: string, parent_call_id?: string|null}} TraceEvent */
/** @typedef {{task_id: string, context_run_id?: string|null, events: TraceEvent[]|null}} Trace */
/** @typedef {{task: Record<string, any>, answer?: string|null, correct?: boolean|null, duration_seconds?: number, error?: string|null, grading_error?: string|null, metrics?: any[], tool_redundancy?: {total:number, redundant:number, flags:{tool:string,event:number,repeats:number}[]}|null}} Result */
/** @typedef {{report: {run_id: string, created_at?: string, tool_redundancy?: {total:number, redundant:number}, metadata: Record<string, any>, results: Result[]}, traces: {traces: Trace[]}}} Data */
/** @type {Data} */
const data = JSON.parse(document.getElementById('trace-data')?.textContent || '{}');
/** @type {number} */ let selected = 0;
/** @type {HTMLInputElement} */ const search = /** @type {HTMLInputElement} */ (document.getElementById('search'));
/** @type {HTMLSelectElement} */ const filter = /** @type {HTMLSelectElement} */ (document.getElementById('status'));
/** @type {HTMLElement} */ const taskList = /** @type {HTMLElement} */ (document.getElementById('task-list'));
/** @type {HTMLElement} */ const detail = /** @type {HTMLElement} */ (document.getElementById('detail'));

/** @param {string} tag @param {string} [text] @param {string} [className] @returns {HTMLElement} */
function node(tag, text = '', className = '') {
  /** @type {HTMLElement} */ const element = document.createElement(tag);
  element.textContent = text;
  element.className = className;
  return element;
}
/** @param {Result} result @returns {string} */
function status(result) {
  if (result.error != null || result.grading_error != null) return 'error';
  return result.correct === true ? 'pass' : result.correct === false ? 'fail' : 'unscored';
}
/** @param {string} value @returns {string} */
function statusLabel(value) {
  return ({pass:'Passed', fail:'Incorrect', error:'Error', unscored:'Unscored'})[value] || value;
}
/** @param {unknown} value @returns {string} */
function pretty(value) { return typeof value === 'string' ? value : JSON.stringify(value, null, 2) ?? ''; }
/** @param {unknown} value @returns {any} */
function parse(value) { try { return typeof value === 'string' ? JSON.parse(value) : value; } catch { return value; } }
/** @param {unknown} value @returns {string|null} */
function safeUrl(value) {
  try {
    /** @type {URL} */ const url = new URL(String(value));
    return ['https:', 'http:'].includes(url.protocol) ? url.href : null;
  } catch { return null; }
}
/** @param {HTMLElement} parent @param {string} label @param {unknown} value @returns {void} */
function block(parent, label, value) {
  parent.append(node('div', label, 'label'), node('div', pretty(value), 'block'));
}
/** @param {HTMLElement} parent @param {unknown} value @returns {void} */
function raw(parent, value) {
  /** @type {HTMLDetailsElement} */ const disclosure = document.createElement('details');
  disclosure.className = 'raw';
  disclosure.append(node('summary', 'Raw JSON'), node('pre', pretty(value)));
  parent.append(disclosure);
}
/** @param {HTMLElement} parent @param {unknown} value @returns {void} */
function output(parent, value) {
  /** @type {any} */ const decoded = parse(value);
  if (decoded && Array.isArray(decoded.results)) {
    if (decoded.query) block(parent, 'Query', decoded.query);
    parent.append(node('div', `${decoded.results.length} sources`, 'label'));
    /** @type {any} */ let source;
    for (source of decoded.results) {
      if (!source || typeof source !== 'object') { parent.append(node('pre', pretty(source))); continue; }
      /** @type {HTMLElement} */ const card = node('div', '', 'source');
      /** @type {string|null} */ const href = safeUrl(source.url);
      if (href) {
        /** @type {HTMLAnchorElement} */ const link = document.createElement('a');
        link.href = href; link.target = '_blank'; link.rel = 'noopener noreferrer';
        link.textContent = source.title || href; card.append(link, node('div', href, 'muted'));
      } else { card.append(node('h3', source.title || 'Source')); }
      card.append(node('p', source.content || source.text || 'No excerpt available.'));
      parent.append(card);
    }
  } else if (decoded && typeof decoded === 'object' && typeof decoded.text === 'string') {
    block(parent, decoded.title || 'Page content', decoded.text);
  } else { parent.append(node('pre', pretty(decoded))); }
}
/** @param {TraceEvent} event @param {number} start @returns {string} */
function elapsed(event, start) {
  /** @type {number} */ const seconds = (Date.parse(event.timestamp || '') - start) / 1000;
  return Number.isFinite(seconds) ? `+${seconds.toFixed(2)}s` : 'Time unavailable';
}
/** @param {TraceEvent} event @param {TraceEvent|null} result @param {number} start @returns {HTMLDetailsElement} */
function eventCard(event, result, start) {
  /** @type {Record<string, any>} */ const message = event.message;
  /** @type {boolean} */ const tool = message.type === 'tool_call';
  /** @type {any} */ const outcome = (result || event).message.outcome;
  /** @type {boolean} */ const failed = outcome && Object.hasOwn(outcome, 'error');
  /** @type {HTMLDetailsElement} */ const card = document.createElement('details');
  card.className = 'event';
  /** @type {boolean} */ const python = tool && message.name === 'run_python' && typeof message.arguments?.code === 'string';
  /** @type {boolean} */ const shell = tool && message.name === 'run_shell' && typeof message.arguments?.command === 'string';
  card.open = Boolean(python || shell || failed || message.type === 'model_message');
  /** @type {HTMLElement} */ const summary = node('summary');
  /** @type {string} */ const title = tool ? (event.parent_call_id ? '↳ ' : '') + message.name : ({user_message:'Question', model_message:'Model response', tool_result:'Unpaired tool result'})[message.type] || message.type;
  /** @type {string} */ const preview = tool ? pretty(message.arguments?.code ?? message.arguments?.command ?? message.arguments?.query ?? message.arguments?.url ?? message.arguments?.expression ?? message.arguments) : pretty(message.content ?? outcome);
  summary.append(node('span', elapsed(event, start), 'stamp'), node('span', title, 'event-title'), node('span', preview.replace(/\s+/g, ' '), 'event-preview'));
  if (tool) {
    /** @type {string} */ let timing = result ? (failed ? 'Error' : 'Returned') : 'No recorded result';
    /** @type {number} */ const duration = result ? (Date.parse(result.timestamp || '') - Date.parse(event.timestamp || '')) / 1000 : NaN;
    if (Number.isFinite(duration)) timing += ` · ${Math.max(0, duration).toFixed(2)}s`;
    summary.append(node('span', timing, failed ? 'error stamp' : 'stamp'));
  }
  /** @type {HTMLElement} */ const body = node('div', '', 'event-body');
  if (tool) {
    if (python) body.append(node('div', 'Python', 'label'), node('pre', message.arguments.code));
    else if (shell) body.append(node('div', 'Bash', 'label'), node('pre', message.arguments.command));
    else block(body, 'Arguments', pretty(message.arguments));
    body.append(node('div', 'Result', 'label'));
    if (!result) body.append(node('p', 'No result was recorded for this call.', 'muted'));
    else if (failed) body.append(node('div', pretty(outcome.error), 'error-box'));
    else if (python || shell) body.append(node('pre', pretty(outcome?.value)));
    else output(body, outcome?.value);
  } else if (message.type === 'tool_result') {
    if (failed) body.append(node('div', pretty(outcome.error), 'error-box'));
    else output(body, outcome?.value);
  } else { body.append(node('div', pretty(message.content), 'block')); }
  body.append(node('p', `${event.timestamp || 'Timestamp unavailable'} · ${event.event_id || 'No event ID'}`, 'note'));
  raw(body, result ? {call:event, result} : event);
  card.append(summary, body);
  return card;
}
/** @returns {void} */
function renderDetail() {
  detail.replaceChildren();
  /** @type {Result|undefined} */ const row = data.report.results[selected];
  if (!row) { detail.append(node('div', 'No tasks match this filter.', 'empty')); return; }
  /** @type {TraceEvent[]|null} */ const events = data.traces.traces[selected]?.events ?? null;
  /** @type {HTMLElement} */ const heading = node('div', '', 'heading');
  heading.append(node('h2', `Problem ${selected + 1}`), node('span', `${statusLabel(status(row))} · ${(row.duration_seconds || 0).toFixed(2)}s`, status(row)));
  detail.append(heading, node('div', row.task.task_id, 'task-id'), node('p', row.task.question, 'question'));
  /** @type {HTMLElement} */ const answers = node('div', '', 'answers');
  /** @type {[string, unknown]} */ let pair;
  for (pair of [['Agent answer', row.answer ?? 'No answer returned'], ['Reference answer', row.task.final_answer ?? 'Not available']]) {
    /** @type {HTMLElement} */ const answer = node('div', '', 'answer');
    answer.append(node('h3', pair[0]), node('p', pretty(pair[1]))); answers.append(answer);
  }
  detail.append(answers);
  if (row.tool_redundancy) {
    const {total, redundant, flags} = row.tool_redundancy;
    detail.append(node('p', `Potentially redundant calls: ${redundant} of ${total}`, 'note'));
    flags.forEach(({tool, event, repeats}) => {
      detail.append(node('p', `${tool}: event ${event} repeats event ${repeats}`, 'note'));
    });
  }
  if (metadata.system_prompt) {
    /** @type {HTMLDetailsElement} */ const prompt = document.createElement('details');
    prompt.append(node('summary', 'System prompt'), node('pre', metadata.system_prompt));
    detail.append(prompt);
  }
  if (row.error || row.grading_error) detail.append(node('div', row.error || row.grading_error || '', 'error-box'));
  /** @type {HTMLElement} */ const toolbar = node('div', '', 'toolbar');
  toolbar.append(node('h3', 'Recorded timeline'));
  /** @type {HTMLButtonElement} */ const toggle = document.createElement('button');
  toggle.textContent = 'Expand all'; toggle.setAttribute('aria-expanded', 'false');
  toggle.addEventListener('click', () => {
    /** @type {boolean} */ const expand = toggle.getAttribute('aria-expanded') !== 'true';
    detail.querySelectorAll('details.event').forEach((card) => { /** @type {HTMLDetailsElement} */ (card).open = expand; });
    toggle.textContent = expand ? 'Collapse all' : 'Expand all'; toggle.setAttribute('aria-expanded', String(expand));
  });
  toolbar.append(toggle); detail.append(toolbar);
  if (!events || !events.length) {
    detail.append(node('div', events === null ? 'No conversation context was saved for this task.' : 'The saved context contains no events.', 'empty'));
  } else {
    /** @type {Map<string, TraceEvent>} */ const results = new Map();
    /** @type {Set<TraceEvent>} */ const paired = new Set();
    /** @type {TraceEvent} */ let event;
    for (event of events) if (event.message.type === 'tool_result') results.set(event.message.call_id, event);
    for (event of events) if (event.message.type === 'tool_call') {
      /** @type {TraceEvent|undefined} */ const match = results.get(event.message.call_id);
      if (match) paired.add(match);
    }
    /** @type {number} */ const start = Date.parse(events[0].timestamp || '');
    /** @type {HTMLElement} */ const timeline = node('div', '', 'timeline');
    for (event of events) {
      if (paired.has(event)) continue;
      timeline.append(eventCard(event, event.message.type === 'tool_call' ? results.get(event.message.call_id) || null : null, start));
    }
    detail.append(timeline);
  }
  detail.append(node('p', 'Times are relative to the first recorded event. Tool durations use recorded call/result timestamps; internal model reasoning is not recorded.', 'note'));
  if (row.metrics?.length) {
    /** @type {HTMLDetailsElement} */ const metrics = document.createElement('details');
    metrics.className = 'raw'; metrics.append(node('summary', 'Grading details'), node('pre', pretty(row.metrics))); detail.append(metrics);
  }
}
/** @type {string[]} */ const searchText = data.report.results.map((row, index) => JSON.stringify([row, data.traces.traces[index]]).toLowerCase());
/** @returns {void} */
function renderList() {
  /** @type {number[]} */ const visible = data.report.results.map((_, index) => index).filter((index) => (filter.value === 'all' || status(data.report.results[index]) === filter.value) && searchText[index].includes(search.value.toLowerCase()));
  if (!visible.includes(selected)) selected = visible[0] ?? -1;
  taskList.replaceChildren();
  /** @type {number} */ let index;
  for (index of visible) {
    /** @type {number} */ const taskIndex = index;
    /** @type {Result} */ const row = data.report.results[index];
    /** @type {HTMLButtonElement} */ const button = document.createElement('button');
    button.className = 'task'; button.setAttribute('aria-current', String(selected === index));
    /** @type {HTMLElement} */ const meta = node('span', '', 'task-meta');
    meta.append(node('span', `Problem ${index + 1} · ${statusLabel(status(row))}`, status(row)), node('span', `${(row.duration_seconds || 0).toFixed(1)}s`));
    button.append(meta, node('span', row.task.question, 'task-title'));
    button.addEventListener('click', () => { selected = taskIndex; renderList(); renderDetail(); });
    taskList.append(button);
  }
  /** @type {HTMLElement|null} */ const count = document.getElementById('task-count');
  if (count) count.textContent = `${visible.length} of ${data.report.results.length} tasks`;
}
/** @type {Record<string, any>} */ const metadata = data.report.metadata || {};
/** @type {HTMLElement|null} */ const runMeta = document.getElementById('run-meta');
if (runMeta) runMeta.textContent = [metadata.model, metadata.level ? `Level ${metadata.level}` : '', (metadata.tools || []).join(' · '), data.report.created_at ? new Date(data.report.created_at).toLocaleString() : ''].filter(Boolean).join(' / ');
/** @type {HTMLElement|null} */ const summary = document.getElementById('summary');
/** @type {string} */ let category;
for (category of ['pass', 'fail', 'error', 'unscored']) {
  /** @type {number} */ const count = data.report.results.filter((row) => status(row) === category).length;
  summary?.append(node('span', `${count} ${statusLabel(category).toLowerCase()}`, `stat ${category}`));
}
if (data.report.tool_redundancy) {
  const {total, redundant} = data.report.tool_redundancy;
  summary?.append(node('span', `${redundant}/${total} potential repeats`, 'stat'));
}
search.addEventListener('input', () => { renderList(); renderDetail(); });
filter.addEventListener('change', () => { renderList(); renderDetail(); });
renderList(); renderDetail();
