/*
 * Design-space dashboard: constraint filtering, Pareto set and dominance on two objectives.
 *
 * DASH_CORE (pure functions, no DOM access; loadable in node with require() or vm)
 * ---------------------------------------------------------------------------------
 * Data layout: `cols` is columnar, cols[key][i] is a number or null (undefined and NaN count as null);
 * `n` is the number of rows. Row indices are integers 0..n-1.
 *
 * constraints: either {key: [lo, hi]}, {key: {lo, hi}} or [{key, lo, hi}, ...]. lo/hi may be null/undefined
 * for an open side. Both bounds are inclusive.
 *
 * feasible(cols, n, constraints) -> ascending Array of row indices.
 *   A constraint is "narrowed" when lo > (smallest non-null value of that column over all n rows)
 *   or hi < (largest non-null value). A row is feasible when, for every narrowed constraint, its value is
 *   non-null and lo <= value <= hi. Constraints that are not narrowed (range equals or exceeds the full
 *   data range) never exclude anything, including null values.
 *
 * pareto(indices, cols, xKey, xBetter, yKey, yBetter) -> Array of row indices, sorted by x in the
 *   "better is first" direction, then y, then index. xBetter/yBetter are 'min' or 'max'.
 *   Only rows of `indices` with a non-null x and y take part. Row a dominates row b when a is at least as
 *   good as b on both objectives and strictly better on at least one. The result is every row that no other
 *   row dominates. Rows with identical (x, y) are all kept (neither strictly beats the other).
 *   Sort-based O(n log n): sort by (x', y', index) with x' = x for 'min' and -x for 'max' (same for y), then
 *   sweep groups of equal x'. A group survives when its smallest y' is strictly below the smallest y' of all
 *   earlier groups; inside a surviving group only rows at that smallest y' are kept.
 *
 * dominators(i, indices, cols, xKey, xBetter, yKey, yBetter) -> Array of rows j in `indices` (j != i)
 *   that dominate row i under the same rule, sorted by (x', y', index). Empty when row i has a null
 *   x or y. Row i itself need not be in `indices`.
 *
 * Helpers: colRange(col, n) -> {min, max, nulls}; excludedCounts(cols, n, constraints, visible) -> {key: count}
 *   with the number of visible rows (all rows when `visible` is null) that fail that one constraint alone
 *   (0 for constraints that are not narrowed); failedKeys(cols, i, constraints) -> keys of narrowed
 *   constraints that row i fails.
 *
 * In node:  const CORE = require('./dashboard.js');   // or vm.runInContext, then context.DASH_CORE
 */
(function (root) {
  'use strict';

  const isNum = (v) => v !== null && v !== undefined && v === v;

  function colRange(col, n) {
    let min = Infinity, max = -Infinity, nulls = 0;
    for (let i = 0; i < n; i++) {
      const v = col[i];
      if (!isNum(v)) { nulls++; continue; }
      if (v < min) min = v;
      if (v > max) max = v;
    }
    return {min, max, nulls};
  }

  function normalize(constraints) {
    const out = [];
    if (!constraints) return out;
    const list = Array.isArray(constraints)
      ? constraints
      : Object.keys(constraints).map((key) => {
        const c = constraints[key];
        return Array.isArray(c) ? {key, lo: c[0], hi: c[1]} : {key, lo: c.lo, hi: c.hi};
      });
    for (const c of list) {
      out.push({key: c.key, lo: isNum(c.lo) ? c.lo : -Infinity, hi: isNum(c.hi) ? c.hi : Infinity});
    }
    return out;
  }

  function withRanges(cols, n, constraints) {
    return normalize(constraints).map((c) => {
      const col = cols[c.key];
      if (!col) throw new Error('unknown metric ' + c.key);
      const r = colRange(col, n);
      return {key: c.key, col, lo: c.lo, hi: c.hi, narrowed: c.lo > r.min || c.hi < r.max};
    });
  }

  function feasible(cols, n, constraints) {
    const act = withRanges(cols, n, constraints).filter((c) => c.narrowed);
    const out = [];
    for (let i = 0; i < n; i++) {
      let ok = true;
      for (let k = 0; k < act.length; k++) {
        const v = act[k].col[i];
        if (!isNum(v) || v < act[k].lo || v > act[k].hi) { ok = false; break; }
      }
      if (ok) out.push(i);
    }
    return out;
  }

  function excludedCounts(cols, n, constraints, visible) {
    const out = {};
    for (const c of withRanges(cols, n, constraints)) {
      let count = 0;
      if (c.narrowed) {
        for (let i = 0; i < n; i++) {
          if (visible && !visible[i]) continue;
          const v = c.col[i];
          if (!isNum(v) || v < c.lo || v > c.hi) count++;
        }
      }
      out[c.key] = count;
    }
    return out;
  }

  function failedKeys(cols, i, constraints) {
    // n is not needed for a single row but the data range is, so it is taken from the column length.
    const out = [];
    for (const c of withRanges(cols, cols[Object.keys(cols)[0]].length, constraints)) {
      if (!c.narrowed) continue;
      const v = c.col[i];
      if (!isNum(v) || v < c.lo || v > c.hi) out.push(c.key);
    }
    return out;
  }

  function pareto(indices, cols, xKey, xBetter, yKey, yBetter) {
    const xs = cols[xKey], ys = cols[yKey];
    const sx = xBetter === 'max' ? -1 : 1, sy = yBetter === 'max' ? -1 : 1;
    const pts = [];
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      if (isNum(xs[i]) && isNum(ys[i])) pts.push(i);
    }
    pts.sort((a, b) => {
      const dx = sx * xs[a] - sx * xs[b];
      if (dx !== 0) return dx;
      const dy = sy * ys[a] - sy * ys[b];
      if (dy !== 0) return dy;
      return a - b;
    });
    const out = [];
    let best = Infinity, k = 0;
    const m = pts.length;
    while (k < m) {
      const xv = sx * xs[pts[k]];
      let j = k;
      while (j < m && sx * xs[pts[j]] === xv) j++;
      const ymin = sy * ys[pts[k]];
      if (ymin < best) {
        for (let t = k; t < j && sy * ys[pts[t]] === ymin; t++) out.push(pts[t]);
        best = ymin;
      }
      k = j;
    }
    return out;
  }

  function dominators(i, indices, cols, xKey, xBetter, yKey, yBetter) {
    const xs = cols[xKey], ys = cols[yKey];
    if (!isNum(xs[i]) || !isNum(ys[i])) return [];
    const sx = xBetter === 'max' ? -1 : 1, sy = yBetter === 'max' ? -1 : 1;
    const xi = sx * xs[i], yi = sy * ys[i];
    const out = [];
    for (let k = 0; k < indices.length; k++) {
      const j = indices[k];
      if (j === i || !isNum(xs[j]) || !isNum(ys[j])) continue;
      const xj = sx * xs[j], yj = sy * ys[j];
      if (xj <= xi && yj <= yi && (xj < xi || yj < yi)) out.push(j);
    }
    out.sort((a, b) => {
      const dx = sx * xs[a] - sx * xs[b];
      if (dx !== 0) return dx;
      const dy = sy * ys[a] - sy * ys[b];
      if (dy !== 0) return dy;
      return a - b;
    });
    return out;
  }

  const DASH_CORE = {feasible, pareto, dominators, colRange, excludedCounts, failedKeys};
  root.DASH_CORE = DASH_CORE;
  if (typeof module !== 'undefined' && module.exports) module.exports = DASH_CORE;
})(typeof window !== 'undefined' ? window : globalThis);

/* ------------------------------------------------------------------------------------------------
 * Dashboard UI. Runs only in a browser page that contains #dashFig and the two data files.
 * ---------------------------------------------------------------------------------------------- */
/* ------------------------------------------------------------------------------------------------
 * DASH_UPLOAD: pure helpers behind the "Your CSV" tab (no DOM access; loadable in node).
 *
 * parseCSV(text, {delimiter?, maxRows?}) -> {delimiter, header, rows, tooManyRows, unterminatedQuote}
 *   Header row first; comma, semicolon or tab (detected from the file unless given); quoted fields with
 *   embedded delimiters, newlines and "" escapes; CRLF, LF or CR line ends; a leading BOM is dropped; blank
 *   lines and lines with only empty cells are skipped. Every cell is a string. More than maxRows data rows
 *   sets tooManyRows and stops parsing.
 * parseNumber(str, decimalComma) -> finite number or null (empty, missing token or not a number).
 * analyze(parsed) -> {error} or {columns, headers, rows, nRows, delimiter, warnings}; a column is numeric when
 *   at least 80% of its non-empty cells are numbers (NA, N/A, NaN, null, -, ? count as empty).
 * defaultConfig(analysis), buildDataset(analysis, config) -> {error} or {n, cols, metrics, names, hasName,
 *   defX, defY}. cols[key] holds numbers or null, key is "c" + column index.
 * ---------------------------------------------------------------------------------------------- */
(function (root) {
  'use strict';
  const MAX_ROWS = 50000, MAX_BYTES = 20 * 1024 * 1024;
  const MISSING_TOKEN = /^(?:na|n\/a|nan|null|none|nil|-|--|\?)$/i;
  const NUM = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?%?$/;
  const NUM_COMMA = /^[+-]?\d+,\d+(?:[eE][+-]?\d+)?%?$/;

  // Split text into records of string cells with delimiter code D. Stops once `limit` records exist.
  function parseRecords(text, D, limit) {
    const NL = 10, CR = 13, Q = 34;
    const n = text.length;
    const records = [];
    let row = [], i = 0, unterminated = false;
    const finish = () => {
      let blank = true;
      for (let k = 0; k < row.length; k++) if (row[k] !== '' && row[k].trim() !== '') { blank = false; break; }
      if (!blank) records.push(row);
      row = [];
    };
    while (i < n && records.length < limit) {
      let val;
      if (text.charCodeAt(i) === Q) {
        let j = i + 1, out = '', seg = j;
        for (;;) {
          const q = text.indexOf('"', j);
          if (q < 0) { out += text.slice(seg); j = n; unterminated = true; break; }
          if (text.charCodeAt(q + 1) === Q) { out += text.slice(seg, q + 1); j = q + 2; seg = j; continue; }
          out += text.slice(seg, q); j = q + 1; break;
        }
        let k = j;
        while (k < n) { const c = text.charCodeAt(k); if (c === D || c === NL || c === CR) break; k++; }
        val = k > j ? out + text.slice(j, k) : out;
        i = k;
      } else {
        let k = i;
        while (k < n) { const c = text.charCodeAt(k); if (c === D || c === NL || c === CR) break; k++; }
        val = text.slice(i, k);
        i = k;
      }
      row.push(val);
      if (i >= n) { finish(); break; }
      const c = text.charCodeAt(i);
      if (c === D) { i++; if (i >= n) { row.push(''); finish(); } continue; }
      i += (c === CR && text.charCodeAt(i + 1) === NL) ? 2 : 1;
      finish();
    }
    return {records, unterminated};
  }

  function detectDelimiter(text) {
    if (text.charCodeAt(0) === 0xFEFF) text = text.slice(1);
    const sample = text.length > 200000 ? text.slice(0, 200000) : text;
    let best = ',', bestScore = -1;
    for (const d of [',', ';', '\t']) {
      const recs = parseRecords(sample, d.charCodeAt(0), 25).records;
      if (!recs.length || recs[0].length < 2) continue;
      const w = recs[0].length;
      let ok = 0;
      for (const r of recs) if (r.length === w) ok++;
      const score = ok / recs.length * 1000 + w;
      if (score > bestScore) { bestScore = score; best = d; }
    }
    return best;
  }

  function parseCSV(text, opts) {
    opts = opts || {};
    text = String(text);
    if (text.charCodeAt(0) === 0xFEFF) text = text.slice(1);
    const delimiter = opts.delimiter || detectDelimiter(text);
    const maxRows = opts.maxRows || MAX_ROWS;
    const {records, unterminated} = parseRecords(text, delimiter.charCodeAt(0), maxRows + 2);
    const header = records.length ? records[0].map((s) => s.trim()) : null;
    return {
      delimiter, header, rows: records.slice(1, maxRows + 1),
      tooManyRows: records.length > maxRows + 1, unterminatedQuote: unterminated,
    };
  }

  function parseNumber(s, decimalComma) {
    let t = String(s).trim();
    if (!t) return null;
    if (!NUM.test(t)) {
      if (decimalComma && NUM_COMMA.test(t)) t = t.replace(',', '.');
      else return null;
    }
    if (t.charCodeAt(t.length - 1) === 37) t = t.slice(0, -1);
    const v = Number(t);
    return Number.isFinite(v) ? v : null;
  }

  // Direction guess from a column name. Drop, loss and error columns are lower-is-better even when the
  // name also contains "acc" (accuracy_drop).
  function guessBetter(name) {
    const s = name.toLowerCase();
    if (/drop|loss|error|\berr\b/.test(s)) return 'min';
    if (/acc|reduction|throughput|score|efficiency|speedup|fps/.test(s)) return 'max';
    return 'min';
  }

  function normalizeHeader(header) {
    const seen = new Map();
    return header.map((h, j) => {
      let name = h || `Column ${j + 1}`;
      const k = (seen.get(name) || 0) + 1;
      seen.set(name, k);
      return k > 1 ? `${name} (${k})` : name;
    });
  }

  function analyze(parsed) {
    if (!parsed || !parsed.header) return {error: 'The file is empty.'};
    const headers = normalizeHeader(parsed.header);
    const m = headers.length, rows = parsed.rows, n = rows.length;
    if (n < 2) return {error: `The file has ${n} data row${n === 1 ? '' : 's'} below the header. At least 2 rows are needed to compare designs.`};
    const decimalComma = parsed.delimiter === ';';
    let ragged = 0;
    for (const r of rows) if (r.length !== m) ragged++;
    const columns = [];
    let badCells = 0;
    for (let j = 0; j < m; j++) {
      const vals = new Array(n);
      let nNum = 0, nBad = 0, nBlank = 0, min = Infinity, max = -Infinity;
      for (let i = 0; i < n; i++) {
        const raw = rows[i][j];
        const t = raw === undefined ? '' : raw.trim();
        if (t === '' || MISSING_TOKEN.test(t)) { nBlank++; vals[i] = null; continue; }
        const v = parseNumber(t, decimalComma);
        if (v === null) { nBad++; vals[i] = null; continue; }
        nNum++; vals[i] = v;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const numeric = nNum >= 1 && nNum / (nNum + nBad) >= 0.8;
      if (numeric) badCells += nBad;
      columns.push({index: j, name: headers[j], numeric, nNum, nBad, nBlank, min: numeric ? min : null, max: numeric ? max : null, values: numeric ? vals : null, better: guessBetter(headers[j])});
    }
    const numCols = columns.filter((c) => c.numeric);
    if (numCols.length === 0) return {error: 'No numeric columns found. Every column looks like text. Metrics need numbers, for example accuracy or latency, one value per row.'};
    if (numCols.length === 1) return {error: `Only one numeric column found (${numCols[0].name}). At least two are needed to compare designs.`};
    const warnings = [];
    if (parsed.unterminatedQuote) warnings.push('A quoted field was never closed; the text after it was read as one cell.');
    if (ragged) warnings.push(`${ragged} row${ragged === 1 ? ' has' : 's have'} a different number of cells than the header; missing cells are read as empty and extra cells are ignored.`);
    if (badCells) warnings.push(`${badCells} non-numeric cell${badCells === 1 ? '' : 's'} in numeric columns will be treated as missing.`);
    return {columns, headers, rows, nRows: n, delimiter: parsed.delimiter, warnings};
  }

  function defaultConfig(an) {
    const cfg = {nameCol: -1, inc: {}, better: {}, unit: {}};
    for (const c of an.columns) {
      if (!c.numeric) { if (cfg.nameCol < 0) cfg.nameCol = c.index; continue; }
      cfg.inc[c.index] = true; cfg.better[c.index] = c.better; cfg.unit[c.index] = '';
    }
    return cfg;
  }

  function corr(a, b) {
    let n = 0, sa = 0, sb = 0;
    for (let i = 0; i < a.length; i++) if (a[i] !== null && b[i] !== null) { n++; sa += a[i]; sb += b[i]; }
    if (n < 3) return 0;
    const ma = sa / n, mb = sb / n;
    let saa = 0, sbb = 0, sab = 0;
    for (let i = 0; i < a.length; i++) if (a[i] !== null && b[i] !== null) { const da = a[i] - ma, db = b[i] - mb; saa += da * da; sbb += db * db; sab += da * db; }
    return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : 0;
  }

  function buildDataset(an, cfg) {
    const chosen = an.columns.filter((c) => c.numeric && cfg.inc[c.index]);
    if (chosen.length < 2) return {error: 'Include at least two numeric columns. Each one becomes a metric you can constrain and plot.'};
    const cols = {}, metrics = [];
    for (const c of chosen) {
      const key = 'c' + c.index;
      cols[key] = c.values;
      metrics.push({key, label: c.name, unit: (cfg.unit[c.index] || '').trim(), better: cfg.better[c.index] === 'max' ? 'max' : 'min', kind: 'your data', source: 'column in your file'});
    }
    // Default axes: y is the first higher-is-better metric, x the first lower-is-better metric that does not
    // simply mirror y (accuracy_drop next to accuracy). With only one direction present, the first two metrics.
    const hi = metrics.find((m) => m.better === 'max');
    const lows = metrics.filter((m) => m.better === 'min');
    let defX, defY;
    if (hi && lows.length) {
      defY = hi.key;
      const indep = lows.find((m) => Math.abs(corr(cols[m.key], cols[hi.key])) < 0.999);
      defX = (indep || lows[0]).key;
    } else { defX = metrics[0].key; defY = metrics[1].key; }
    const names = new Array(an.nRows);
    for (let i = 0; i < an.nRows; i++) {
      const v = cfg.nameCol >= 0 ? an.rows[i][cfg.nameCol] : '';
      names[i] = v === undefined ? '' : v.trim();
    }
    return {n: an.nRows, cols, metrics, names, hasName: cfg.nameCol >= 0, defX, defY};
  }

  root.DASH_UPLOAD = {parseCSV, detectDelimiter, parseNumber, guessBetter, analyze, defaultConfig, buildDataset, corr, MAX_ROWS, MAX_BYTES};
})(typeof window !== 'undefined' ? window : globalThis);

(() => {
  if (typeof document === 'undefined') return;
  const CORE = window.DASH_CORE;
  const NS = 'http://www.w3.org/2000/svg';
  const C = {ink: '#252a30', muted: '#56616d', line: '#d5dae1', grid: '#e7eaef', blue: '#244fbe', accent: '#b0602a', canvas: '#eef1f5', faint: '#b9c0c9'};
  const STEPS = 1000;

  function el(tag, attrs = {}, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, v);
    if (parent) parent.append(node);
    return node;
  }
  function svgText(parent, x, y, str, attrs = {}) {
    const t = el('text', {x, y, ...attrs}, parent);
    t.textContent = str;
    return t;
  }
  function h(tag, attrs = {}, html) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, v);
    if (html !== undefined) node.innerHTML = html;
    return node;
  }
  const ESC = {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'};
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ESC[c]);
  const nf0 = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});
  const int = (v) => nf0.format(v);
  function fmt(v) {
    if (v === null || v === undefined || v !== v) return 'no value';
    const a = Math.abs(v);
    if (a >= 1000) return int(v);
    if (a >= 100) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }
  function niceTicks(lo, hi, target) {
    const range = hi - lo || 1;
    const raw = range / target;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / mag;
    const step = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
    const dec = (String(+step.toFixed(8)).split('.')[1] || '').length;
    return {ticks: out, dec};
  }

  /* ---------- data ---------- */
  const HW = window.HWNAS_CIFAR10, UR = window.UROP_CIFAR10;
  const root = document.getElementById('dashFig');
  if (!root || !HW || !UR) return;
  // The "Your CSV" tab exists only where the page opts in; the portfolio embed gets a link instead.
  const UPLOAD = root.dataset.upload === 'on' && !!window.DASH_UPLOAD;
  const FULL_URL = 'https://jkhlim125.github.io/Hardware-Decision-Analytics-Tool/';

  const OP_SHORT = ['none', 'skip', '1×1', '3×3', 'pool'];

  function withStats(metrics, cols, n) {
    return metrics.map((m) => {
      const r = CORE.colRange(cols[m.key], n);
      return {...m, min: r.min, max: r.max, nulls: r.nulls};
    });
  }
  const hwDs = (() => {
    const n = HW.meta.n;
    return {
      id: 'hw', n, cols: HW.cols, metrics: withStats(HW.meta.metrics, HW.cols, n), connected: HW.connected,
      name: 'NAS-Bench-201 × HW-NAS-Bench', devices: HW.meta.devices,
    };
  })();
  const urDs = (() => {
    const n = UR.rows.length;
    const cols = {};
    for (const m of UR.meta.metrics) cols[m.key] = UR.rows.map((r) => (r[m.key] === undefined ? null : r[m.key]));
    return {id: 'urop', n, cols, metrics: withStats(UR.meta.metrics, cols, n), rows: UR.rows, name: 'UROP1100 LUT sweep'};
  })();
  const DS = {hw: hwDs, urop: urDs}; // DS.csv is added when the user's file is turned into a dataset
  const indexMetrics = (d) => {
    d.byKey = Object.assign(Object.create(null), Object.fromEntries(d.metrics.map((m) => [m.key, m])));
    d.visCache = {};
  };
  for (const d of Object.values(DS)) indexMetrics(d);
  const devByKey = Object.assign(Object.create(null), Object.fromEntries(hwDs.devices.map((d) => [d.key, d])));

  /* ---------- state ---------- */
  const defaults = (id) => {
    if (id === 'hw') return {x: 'fpga_latency', y: 'acc', c: Object.create(null), sel: -1};
    if (id === 'csv') return {x: DS.csv ? DS.csv.defX : null, y: DS.csv ? DS.csv.defY : null, m2: null, c: Object.create(null), sel: -1};
    return {x: 'slice_reduction', y: 'acc', c: Object.create(null), sel: -1};
  };
  const store = {hw: defaults('hw'), urop: defaults('urop'), csv: defaults('csv')};
  const S = {d: 'hw', dev: 'fpga', dev2: 'edgegpu', hide: true};
  const cur = () => store[S.d];
  const ds = () => DS[S.d];
  // Upload state: phase is 'prompt' (nothing loaded), 'setup' (file parsed, choosing columns) or 'result'.
  const CSV = {phase: 'prompt', fileName: '', analysis: null, cfg: null, err: '', pendingHash: null};
  const csvReady = () => S.d !== 'csv' || (CSV.phase === 'result' && !!DS.csv);
  const nameOf = (i) => { const D = DS.csv; return (D.names[i] || `Row ${i + 1}`); };
  // Plain-text name of a candidate in the current dataset.
  const idLabel = (i) => (S.d === 'csv' ? nameOf(i) : `#${i}`);

  function posToValue(m, t) {
    if (t <= 0) return m.min;
    if (t >= STEPS) return m.max;
    return m.min + (m.max - m.min) * t / STEPS;
  }
  function constraintObject() {
    const out = {};
    const D = ds();
    for (const [key, [a, b]] of Object.entries(cur().c)) {
      if (a <= 0 && b >= STEPS) continue;
      const m = D.byKey[key];
      out[key] = [posToValue(m, a), posToValue(m, b)];
    }
    return out;
  }
  const narrowedKeys = () => Object.entries(cur().c).filter(([, [a, b]]) => a > 0 || b < STEPS).map(([k]) => k);


  /* ---------- DOM skeleton ---------- */
  const panel = root.querySelector('.fig-panel');
  panel.classList.add('dash');
  panel.innerHTML = `
    <div class="dash-top">
      <h3 class="dash-title">Design-space explorer</h3>
      <div class="dash-tabs" role="group" aria-label="Dataset">
        <button type="button" data-ds="hw" aria-pressed="true">NAS-Bench-201 × HW-NAS-Bench</button>
        <button type="button" data-ds="urop" aria-pressed="false">UROP1100 LUT sweep</button>
        ${UPLOAD ? '<button type="button" data-ds="csv" aria-pressed="false">Your CSV</button>' : ''}
      </div>
      <label class="dash-dev dash-hwonly" for="dashDev">Device <select id="dashDev"></select></label>
    </div>
    <p class="sr-only" id="dashReadout" role="status" aria-live="polite"></p>
    ${UPLOAD ? `
    <p class="dash-err" id="dashErr" role="alert" hidden></p>
    <section class="dash-up" id="dashUp" aria-labelledby="dashUpTitle" hidden>
      <div class="dash-upbox" id="dashPrompt">
        <h4 id="dashUpTitle">Load your own data</h4>
        <p class="dash-uptext">Choose a CSV file with one row per design and one column per metric, or drop it anywhere on this panel. The first row is the header; comma, semicolon and tab separators work.</p>
        <div class="dash-uprow">
          <input type="file" id="dashFile" accept=".csv,.tsv,.txt,text/csv,text/tab-separated-values,text/plain" aria-label="Choose a CSV file">
          <button type="button" class="fig-btn" id="dashExample">Try the example file</button>
        </div>
        <p class="dash-note" id="dashPrivacy">Read in your browser; nothing is uploaded or stored.</p>
        <p class="dash-note" id="dashUpStatus" role="status" hidden></p>
      </div>
      <div class="dash-setup" id="dashSetup" hidden></div>
    </section>
    <div class="dash-csvbar" id="dashCsvBar" hidden></div>` : ''}
    <div class="dash-grid" id="dashGrid">
      <details class="dash-cons" id="dashCons" open>
        <summary><span class="dash-cons-title">Constraints<span id="dashNarrowed"></span></span><span class="dash-count" id="dashCount"></span></summary>
        <p class="dash-note" id="dashConsNote">A narrowed range also drops cells that have no value for that metric; a range at its full extent drops nothing.</p>
        <div id="dashRows"></div>
        <div class="dash-cons-foot">
          <label class="dash-hwonly dash-check" for="dashHide"><input type="checkbox" id="dashHide" checked> Hide disconnected cells</label>
          <button type="button" class="fig-btn" id="dashReset">Reset view</button>
        </div>
      </details>
      <div class="dash-keys" id="dashKeys" aria-hidden="true">
        <div class="dash-key"><b id="dashK1"></b><span id="dashK1l"></span></div>
        <div class="dash-key"><b id="dashK2"></b><span id="dashK2l"></span></div>
        <div class="dash-key dash-key-sel"><b id="dashK3"></b><span id="dashK3l"></span></div>
      </div>
      <section class="dash-main" aria-labelledby="dashScatterTitle">
        <div class="dash-bhead">
          <h4 id="dashScatterTitle"></h4>
          <span class="dash-kind" id="dashBadge"></span>
          <details class="dash-axes"><summary>Change axes</summary>
            <div class="dash-axes-body">
              <label for="dashX">X axis <select id="dashX"></select></label>
              <label for="dashY">Y axis <select id="dashY"></select></label>
            </div>
          </details>
        </div>
        <div class="dash-plot" id="dashMain"></div>
        <p class="dash-legend" aria-hidden="true">
          <span><i class="sw sw-par"></i>Pareto front</span><span><i class="sw sw-ok"></i>Meets constraints</span><span><i class="sw sw-no"></i>Outside constraints</span><span><i class="sw sw-sel"></i>Selected</span>
        </p>
        <p class="dash-note" id="dashUndrawn" hidden></p>
        <p class="dash-note dash-hwonly">Accuracy is a single training run; differences of a few tenths of a point are within run-to-run noise.</p>
      </section>
      <section class="dash-side" aria-labelledby="dashDetTitle">
        <div class="dash-bhead"><h4 id="dashDetTitle">Pareto front</h4></div>
        <div class="dash-step">
          <button type="button" class="fig-btn" id="dashPrev" aria-label="Previous Pareto cell">&larr;</button>
          <button type="button" class="fig-btn" id="dashNext" aria-label="Next Pareto cell">&rarr;</button>
          <label for="dashIdx"><span id="dashIdxName">Index</span> <input type="number" id="dashIdx" min="0" step="1"></label>
          <button type="button" class="fig-btn" id="dashClear" hidden>Clear</button>
        </div>
        <div id="dashDetail" class="dash-detail"></div>
      </section>
      <section class="dash-cmp" id="dashCmp" aria-labelledby="dashCmpTitle">
        <div class="dash-bhead"><h4 id="dashCmpTitle">Device comparison</h4>
          <label class="dash-cmp-sel dash-hwonly" for="dashDev2">Compare with <select id="dashDev2"></select></label>
          <label class="dash-cmp-sel dash-csvonly" for="dashCmpM" hidden>Compare with <select id="dashCmpM"></select></label></div>
        <p class="dash-cmpline" id="dashMiniNote"></p>
        <div class="dash-plot dash-mini" id="dashMini"></div>
        <p class="dash-legend" id="dashMiniLegend" aria-hidden="true"></p>
        <p class="dash-note" id="dashMiniFoot"></p>
      </section>
    </div>
    ${UPLOAD ? '' : `<p class="dash-note dash-embedlink"><a href="${FULL_URL}" target="_blank" rel="noopener">Use your own data &rarr; full-screen version</a></p>`}`;
  const $ = (id) => document.getElementById(id);
  const readout = $('dashReadout');

  /* ---------- scatter view ---------- */
  class Scatter {
    constructor(host, o) {
      this.host = host; this.o = o;
      host.classList.add('dash-plotbox');
      host.tabIndex = 0;
      host.setAttribute('role', 'img');
      this.canvas = h('canvas');
      this.svg = el('svg', {class: 'fig-svg dash-svg'});
      this.tip = h('div', {class: 'fig-tip'}); this.tip.hidden = true;
      host.append(this.canvas, this.svg, this.tip);
      this.last = null;
      this.pending = null;
      const near = (e, r) => { const b = host.getBoundingClientRect(); return this.find(e.clientX - b.left - host.clientLeft, e.clientY - b.top - host.clientTop, r); };
      host.addEventListener('mousemove', (e) => {
        const i = near(e, 8);
        if (i < 0) { this.tip.hidden = true; host.style.cursor = ''; return; }
        host.style.cursor = 'pointer';
        const rect = host.getBoundingClientRect();
        this.tip.innerHTML = o.tip(i);
        this.tip.hidden = false;
        const tw = this.tip.offsetWidth;
        const cw = host.clientWidth;
        this.tip.style.left = `${Math.max(Math.min(e.clientX - rect.left - host.clientLeft - tw / 2, cw - tw), 0)}px`;
        this.tip.style.top = `${Math.max(e.clientY - rect.top - host.clientTop - this.tip.offsetHeight - 12, 0)}px`;
      });
      host.addEventListener('mouseleave', () => { this.tip.hidden = true; });
      host.addEventListener('click', (e) => { const i = near(e, 12); if (i >= 0) o.onPick(i); });
      host.addEventListener('keydown', (e) => {
        if (!o.onStep) return;
        if (e.key === 'ArrowRight' || e.key === 'ArrowUp') { e.preventDefault(); o.onStep(1); }
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') { e.preventDefault(); o.onStep(-1); }
      });
      new ResizeObserver(() => {
        const w = Math.round(host.clientWidth);
        if (this.last && Math.abs(w - this.last.w) > 2) (this.o.rerender || (() => this.render(this.spec)))();
      }).observe(host);
    }

    find(px, py, radius) {
      const g = this.grid;
      if (!g) return -1;
      const cx = Math.floor(px / g.cell), cy = Math.floor(py / g.cell);
      const r2 = radius * radius, sel = this.spec.sel;
      let best = -1, bRank = -1, bd = Infinity;
      for (let gy = cy - 1; gy <= cy + 1; gy++) {
        if (gy < 0 || gy >= g.rows) continue;
        for (let gx = cx - 1; gx <= cx + 1; gx++) {
          if (gx < 0 || gx >= g.cols) continue;
          for (let i = g.head[gy * g.cols + gx]; i >= 0; i = g.next[i]) {
            const dx = g.px[i] - px, dy = g.py[i] - py, d = dx * dx + dy * dy;
            if (d > r2) continue;
            const rank = i === sel ? 3 : this.spec.status[i] === 2 ? 2 : this.spec.status[i] === 1 ? 1 : 0;
            if (rank > bRank || (rank === bRank && (d < bd || (d === bd && i < best)))) { bRank = rank; bd = d; best = i; }
          }
        }
      }
      return best;
    }

    render(spec) {
      this.spec = spec;
      const {host, canvas, svg} = this;
      const w = Math.max(1, Math.round(host.clientWidth)), hgt = this.o.height();
      const m = this.o.margin;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(hgt * dpr);
      canvas.style.width = `${w}px`; canvas.style.height = `${hgt}px`;
      host.style.height = `${hgt}px`;
      svg.setAttribute('width', w); svg.setAttribute('height', hgt); svg.setAttribute('viewBox', `0 0 ${w} ${hgt}`);
      this.last = {w, h: hgt};
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, hgt);

      const {xs, ys, idx, status} = spec;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let k = 0; k < idx.length; k++) {
        const i = idx[k], x = xs[i], y = ys[i];
        if (x === null || y === null) continue;
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
      if (!(x1 >= x0)) { x0 = 0; x1 = 1; y0 = 0; y1 = 1; }
      if (x1 === x0) { x0 -= 1; x1 += 1; }
      if (y1 === y0) { y0 -= 1; y1 += 1; }
      const px = (x1 - x0) * 0.03, py = (y1 - y0) * 0.04;
      x0 -= px; x1 += px; y0 -= py; y1 += py;
      const pw = w - m.l - m.r, ph = hgt - m.t - m.b;
      const sx = (v) => m.l + (v - x0) / (x1 - x0) * pw;
      const sy = (v) => m.t + ph - (v - y0) / (y1 - y0) * ph;
      this.sx = sx; this.sy = sy;

      // spatial grid (also holds pixel positions)
      const n = xs.length, cell = 12;
      const gcols = Math.ceil(w / cell), grows = Math.ceil(hgt / cell);
      const head = new Int32Array(gcols * grows).fill(-1), next = new Int32Array(n).fill(-1);
      const pxa = new Float32Array(n), pya = new Float32Array(n);
      const small = idx.length < 400;
      const sz = small ? 7 : 3;
      const drawLayer = (st, color, alpha) => {
        ctx.fillStyle = color; ctx.globalAlpha = alpha;
        for (let k = 0; k < idx.length; k++) {
          const i = idx[k];
          if (status[i] !== st) continue;
          const x = xs[i], y = ys[i];
          if (x === null || y === null) continue;
          ctx.fillRect(pxa[i] - sz / 2, pya[i] - sz / 2, sz, sz);
        }
      };
      for (let k = 0; k < idx.length; k++) {
        const i = idx[k], x = xs[i], y = ys[i];
        if (x === null || y === null) continue;
        const a = sx(x), b = sy(y);
        pxa[i] = a; pya[i] = b;
        const gx = Math.min(gcols - 1, Math.max(0, Math.floor(a / cell))), gy = Math.min(grows - 1, Math.max(0, Math.floor(b / cell)));
        next[i] = head[gy * gcols + gx]; head[gy * gcols + gx] = i;
      }
      this.grid = {cell, cols: gcols, rows: grows, head, next, px: pxa, py: pya};
      const P = this.o.pal;
      drawLayer(0, P.l0[0], small ? P.l0[2] : P.l0[1]);
      drawLayer(1, P.l1[0], small ? P.l1[2] : P.l1[1]);
      ctx.globalAlpha = 1;
      // Pareto points as circles
      ctx.fillStyle = P.par; ctx.strokeStyle = '#fff'; ctx.lineWidth = 1;
      if (spec.pareto) {
        for (const i of spec.pareto) {
          if (xs[i] === null || ys[i] === null) continue;
          ctx.beginPath(); ctx.arc(pxa[i], pya[i], small ? P.r[1] : P.r[0], 0, 6.2832); ctx.fill(); ctx.stroke();
        }
      }

      // SVG overlay
      svg.replaceChildren();
      const dec = (lo, hi, tgt) => niceTicks(lo, hi, tgt);
      const xt = dec(x0, x1, w < 460 ? 4 : 6), yt = dec(y0, y1, hgt < 340 ? 5 : 6);
      yt.ticks.forEach((v) => {
        el('line', {x1: m.l, x2: w - m.r, y1: sy(v), y2: sy(v), stroke: C.grid}, svg);
        svgText(svg, m.l - 7, sy(v) + 4, v.toFixed(yt.dec), {'text-anchor': 'end', class: 'fig-tick'});
      });
      xt.ticks.forEach((v) => {
        el('line', {x1: sx(v), x2: sx(v), y1: hgt - m.b, y2: hgt - m.b + 5, stroke: C.faint}, svg);
        svgText(svg, sx(v), hgt - m.b + 18, v.toFixed(xt.dec), {'text-anchor': 'middle', class: 'fig-tick'});
      });
      el('line', {x1: m.l, x2: w - m.r, y1: hgt - m.b, y2: hgt - m.b, stroke: C.faint}, svg);
      el('line', {x1: m.l, x2: m.l, y1: m.t, y2: hgt - m.b, stroke: C.faint}, svg);
      svgText(svg, m.l + pw / 2, hgt - 5, spec.xLabel, {'text-anchor': 'middle', class: 'fig-axis'});
      svgText(svg, 4, 12, spec.yLabel, {class: 'fig-axis'});
      if (spec.line !== false && spec.pareto && spec.pareto.length > 1) {
        let d = '', lastX = null, lastY = null;
        for (const i of spec.pareto) {
          const a = pxa[i], b = pya[i];
          if (lastX === null) d = `M${a.toFixed(1)} ${b.toFixed(1)}`;
          else if (a !== lastX || b !== lastY) d += `H${a.toFixed(1)}V${b.toFixed(1)}`;
          lastX = a; lastY = b;
        }
        el('path', {d, fill: 'none', stroke: '#16327f', 'stroke-width': 1.2, 'stroke-opacity': 0.75}, svg);
      }
      if (spec.sel >= 0 && grid_has(this, spec.sel)) {
        el('circle', {cx: sx(xs[spec.sel]), cy: sy(ys[spec.sel]), r: small ? 9 : 7, fill: 'none', stroke: C.accent, 'stroke-width': 2.2}, svg);
        el('circle', {cx: sx(xs[spec.sel]), cy: sy(ys[spec.sel]), r: 2, fill: C.accent}, svg);
      }
      host.setAttribute('aria-label', spec.aria);
    }
  }

  // A ring is drawn only for a point that is visible (not hidden) and has a value on both axes.
  function grid_has(sc, i) { const sp = sc.spec; return sp.vmask[i] === 1 && sp.xs[i] !== null && sp.ys[i] !== null; }

  const PAL_MAIN = {l0: [C.faint, 0.4, 0.8], l1: [C.blue, 0.3, 0.6], par: '#16327f', r: [3.6, 4.5]};
  // Comparison plot: the front is dark and larger, everything else is a light grey.
  const PAL_CMP = {l0: ['#dde1e6', 0.55, 0.7], l1: ['#a4adb9', 0.5, 0.8], par: '#16327f', r: [5.2, 6]};
  const plotH = (host, tall, short) => { const w = host.clientWidth; return w < 480 ? short : tall; };
  const main = new Scatter($('dashMain'), {
    height: () => plotH($('dashMain'), 480, 320),
    margin: {l: 48, r: 14, t: 22, b: 44},
    pal: PAL_MAIN,
    tip: (i) => tipHtml(i, 'main'),
    onPick: (i) => select(i, true),
    onStep: (d) => stepPareto(d),
    rerender: () => { if (viewLive()) renderMain(); },
  });
  const mini = new Scatter($('dashMini'), {
    height: () => plotH($('dashMini'), 320, 280),
    margin: {l: 48, r: 14, t: 22, b: 44},
    pal: PAL_CMP,
    tip: (i) => tipHtml(i, 'mini'),
    onPick: (i) => select(i, true),
    rerender: () => { if (viewLive()) renderMini(); },
  });

  /* ---------- computed view ---------- */
  let V = null; // {dsid, vis, feasVis, status, pareto, excl, cons, undrawn, cmp, ms}
  // True while V describes the dataset that is on screen (V goes stale for a moment on a tab switch).
  const viewLive = () => !!V && csvReady() && V.dsid === S.d;
  function visibleFor(D) {
    const key = D.id === 'hw' ? (S.hide ? 'conn' : 'all') : 'all';
    if (D.visCache[key]) return D.visCache[key];
    const mask = new Uint8Array(D.n);
    const idx = [];
    for (let i = 0; i < D.n; i++) {
      if (key === 'conn' && !D.connected[i]) continue;
      mask[i] = 1; idx.push(i);
    }
    const medians = {};
    if (D.id === 'hw') {
      for (const dv of D.devices) {
        const vals = [];
        for (const i of idx) { const v = D.cols[dv.latency][i]; if (v !== null) vals.push(v); }
        vals.sort((a, b) => a - b);
        medians[dv.key] = vals.length ? vals[vals.length >> 1] * 0.5 + vals[(vals.length - 1) >> 1] * 0.5 : null;
      }
    }
    return (D.visCache[key] = {mask, idx, medians});
  }

  // Device comparison: the front of device latency against the current y metric, and the same for the
  // second device, both over the same feasible set. A y axis that is itself one of the two latencies
  // would make the comparison degenerate, so accuracy is used then.
  function compareFronts(D, st, feasVis, par) {
    const dx = devByKey[S.dev], dy = devByKey[S.dev2];
    const yk = (st.y === dx.latency || st.y === dy.latency) ? 'acc' : st.y;
    const yb = D.byKey[yk].better;
    const frontA = (st.x === dx.latency && yk === st.y) ? par : CORE.pareto(feasVis, D.cols, dx.latency, D.byKey[dx.latency].better, yk, yb);
    const frontB = CORE.pareto(feasVis, D.cols, dy.latency, D.byKey[dy.latency].better, yk, yb);
    const onB = new Set(frontB);
    const status = new Uint8Array(D.n);
    for (const i of feasVis) status[i] = 1;
    for (const i of frontA) status[i] = 2;
    const both = frontA.reduce((c, i) => c + (onB.has(i) ? 1 : 0), 0);
    return {dx, dy, yk, frontA, frontB, status, both, sameAsMain: frontA === par};
  }

  // "Your CSV" comparison (three or more metrics): the front on the main x and y, drawn on the second metric
  // against the main x, and how many of those rows are also on the front of the second metric against y.
  function compareCsv(D, st, feasVis, par) {
    if (D.metrics.length < 3 || st.x === st.y) return null;
    if (!st.m2 || !D.byKey[st.m2] || st.m2 === st.x || st.m2 === st.y) {
      // First other metric that is not a near-copy of y (accuracy_drop next to accuracy), else the first other one.
      const others = D.metrics.filter((m) => m.key !== st.x && m.key !== st.y);
      st.m2 = (others.find((m) => Math.abs(window.DASH_UPLOAD.corr(D.cols[m.key], D.cols[st.y])) < 0.999) || others[0]).key;
    }
    const mm = D.byKey[st.m2], my = D.byKey[st.y];
    const frontB = CORE.pareto(feasVis, D.cols, st.m2, mm.better, st.y, my.better);
    const onB = new Set(frontB);
    const status = new Uint8Array(D.n);
    for (const i of feasVis) status[i] = 1;
    for (const i of par) status[i] = 2;
    const both = par.reduce((c, i) => c + (onB.has(i) ? 1 : 0), 0);
    return {m2: st.m2, frontA: par, frontB, status, both};
  }

  function compute() {
    const t0 = performance.now();
    const D = ds(), st = cur();
    const vis = visibleFor(D);
    const cons = constraintObject();
    const feasAll = CORE.feasible(D.cols, D.n, cons);
    const status = new Uint8Array(D.n);
    const feasVis = [];
    for (let k = 0; k < feasAll.length; k++) {
      const i = feasAll[k];
      if (vis.mask[i]) { status[i] = 1; feasVis.push(i); }
    }
    const mx = D.byKey[st.x], my = D.byKey[st.y];
    const par = CORE.pareto(feasVis, D.cols, st.x, mx.better, st.y, my.better);
    for (const i of par) status[i] = 2;
    const excl = CORE.excludedCounts(D.cols, D.n, cons, vis.mask);
    if (st.sel >= 0 && !vis.mask[st.sel]) st.sel = -1;
    let undrawn = 0;
    for (const i of feasVis) if (D.cols[st.x][i] === null || D.cols[st.y][i] === null) undrawn++;
    const cmp = D.id === 'hw' ? compareFronts(D, st, feasVis, par) : D.id === 'csv' ? compareCsv(D, st, feasVis, par) : null;
    V = {dsid: S.d, vis, feasVis, status, pareto: par, excl, cons, undrawn, cmp, ms: performance.now() - t0};
  }

  /* ---------- tooltips ---------- */
  const est = (kind) => (kind === 'estimated' ? ' (est.)' : '');
  const lab = (m) => m.label + est(m.kind);
  function metricLabel(m) { return m.unit ? `${lab(m)} (${m.unit})` : lab(m); }
  const fv = (v, unit) => (v === null || v === undefined || v !== v ? 'no value' : fmt(v) + (unit ? ' ' + unit : ''));
  function tipHtml(i, which) {
    const D = ds(), st = cur();
    let tag, a, b;
    if (which === 'mini' && D.id === 'csv') {
      const mx = D.byKey[st.x], mm = D.byKey[V.cmp.m2], s = V.cmp.status[i];
      tag = s === 2 ? 'on the Pareto front' : s === 1 ? 'meets constraints' : 'outside constraints';
      a = [lab(mx), D.cols[st.x][i], mx.unit]; b = [lab(mm), D.cols[mm.key][i], mm.unit];
    } else if (which === 'mini') {
      const dx = V.cmp.dx, dy = V.cmp.dy, s = V.cmp.status[i];
      tag = s === 2 ? `on the ${dx.label} front` : s === 1 ? 'meets constraints' : 'outside constraints';
      a = [dx.label + ' latency' + est(dx.kind), D.cols[dx.latency][i], 'ms']; b = [dy.label + ' latency' + est(dy.kind), D.cols[dy.latency][i], 'ms'];
    } else {
      const s = V.status[i];
      tag = s === 2 ? 'Pareto front' : s === 1 ? 'meets constraints' : 'outside constraints';
      const mx = D.byKey[st.x], my = D.byKey[st.y];
      a = [lab(mx), D.cols[st.x][i], mx.unit]; b = [lab(my), D.cols[st.y][i], my.unit];
    }
    const id = D.id === 'hw' ? `Cell #${i} (${HW.arch[i]})` : D.id === 'csv' ? esc(nameOf(i)) : `Sweep #${i} (pack ${D.rows[i].pack_ratio}, sparsity ${D.rows[i].global_sparsity})`;
    return `<b>${id}</b><br>${esc(a[0])}: ${esc(fv(a[1], a[2]))}<br>${esc(b[0])}: ${esc(fv(b[1], b[2]))}<br><span style="opacity:.8">${tag}</span>`;
  }

  /* ---------- rendering ---------- */
  function renderMain() {
    const D = ds(), st = cur();
    const mx = D.byKey[st.x], my = D.byKey[st.y];
    const hint = (m) => (m.better === 'min' ? 'lower is better' : 'higher is better');
    const narrow = $('dashMain').clientWidth < 480;
    const xl = narrow ? metricLabel(mx) : `${metricLabel(mx)}, ${hint(mx)}`;
    const yl = narrow ? metricLabel(my) : `${metricLabel(my)}, ${hint(my)}`;
    $('dashScatterTitle').textContent = S.d === 'hw' ? `Accuracy and cost across ${int(V.vis.idx.length)} cells`
      : S.d === 'csv' ? `${lab(my)} against ${lab(mx)} across ${int(V.vis.idx.length)} rows` : 'Accuracy and resources across LUT-network sweeps';
    const missing = V.vis.idx.reduce((c, i) => c + (D.cols[st.x][i] === null || D.cols[st.y][i] === null ? 1 : 0), 0);
    main.render({
      xs: D.cols[st.x], ys: D.cols[st.y], idx: V.vis.idx, vmask: V.vis.mask, status: V.status, pareto: V.pareto, sel: st.sel,
      xLabel: xl, yLabel: yl,
      aria: `Scatter plot of ${lab(my)} against ${lab(mx)} for ${int(V.vis.idx.length)} candidates. ${int(V.feasVis.length)} meet the constraints and ${int(V.pareto.length)} form the Pareto front.${missing ? ` ${int(missing)} candidates lack a value on one axis and are not drawn.` : ''} Use the left and right arrow keys to step along the Pareto front. The status line above the plot summarizes the result.`,
    });
    const un = $('dashUndrawn');
    un.hidden = !(V.undrawn > 0);
    if (V.undrawn > 0) un.textContent = `${int(V.undrawn)} of the candidates that meet the budget have no value on one of the axes and are not drawn.`;
  }
  function renderMiniCsv() {
    const D = ds(), st = cur();
    const {m2, frontA, frontB, status, both} = V.cmp;
    const mx = D.byKey[st.x], my = D.byKey[st.y], mm = D.byKey[m2];
    const nA = frontA.length, f = V.feasVis.length;
    $('dashCmpTitle').textContent = !f ? `Where do the front rows sit on ${lab(mm)}?` : `Where ${nA === 1 ? 'does the 1 row' : `do the ${int(nA)} rows`} on the front sit on ${lab(mm)}?`;
    mini.render({
      xs: D.cols[st.x], ys: D.cols[m2], idx: V.vis.idx, vmask: V.vis.mask, status, pareto: frontA, sel: st.sel, line: false,
      xLabel: metricLabel(mx), yLabel: metricLabel(mm),
      aria: `Scatter plot of ${lab(mm)} against ${lab(mx)}. Dark points are the ${int(nA)} rows on the front of ${lab(my)} against ${lab(mx)}.`,
    });
    const line = $('dashMiniNote');
    if (!f) line.textContent = 'No row meets the budget, so there are no fronts to compare.';
    else if (!nA) line.textContent = `No row has a value for both ${lab(mx)} and ${lab(my)}, so there is no front to compare.`;
    else line.innerHTML = `<b>${int(both)} of ${int(nA)}</b> ${nA === 1 ? 'is' : 'are'} also on the front of ${esc(lab(mm))} against ${esc(lab(my))} (over the ${int(f)} rows that meet the budget).`;
    $('dashMiniLegend').innerHTML = `<span><i class="sw sw-front"></i>Front of ${esc(lab(my))} against ${esc(lab(mx))} (${int(nA)})</span><span><i class="sw sw-grey"></i>Other rows that meet the budget</span><span><i class="sw sw-pale"></i>Outside constraints</span><span><i class="sw sw-sel"></i>Selected</span>`;
    const miss = frontA.filter((i) => D.cols[m2][i] === null).length;
    $('dashMiniFoot').textContent = (miss ? `${int(miss)} of the ${int(nA)} have no ${lab(mm)} value and are not drawn. ` : '') + 'The two fronts are computed separately; the second one is not shown on this plot.';
  }
  function syncCmpOptions() {
    const D = ds(), st = cur();
    if (D.id !== 'csv') return;
    $('dashCmpM').innerHTML = D.metrics.filter((m) => m.key !== st.x && m.key !== st.y).map((m) => `<option value="${m.key}">${esc(metricLabel(m))}</option>`).join('');
    if (st.m2) $('dashCmpM').value = st.m2;
  }
  function renderMini() {
    $('dashCmp').hidden = !V.cmp;
    if (!V.cmp) return;
    if (S.d === 'csv') { syncCmpOptions(); renderMiniCsv(); return; }
    const D = ds(), st = cur();
    const {dx, dy, yk, frontA, frontB, status, both, sameAsMain} = V.cmp;
    const my = D.byKey[yk];
    const nA = frontA.length, f = V.feasVis.length;
    const title = $('dashCmpTitle');
    if (!f) title.textContent = `Where do the ${dx.label} front cells sit on ${dy.label}?`;
    else title.textContent = `Where ${nA === 1 ? 'does the 1 cell' : `do the ${int(nA)} cells`} on the ${dx.label} front sit on ${dy.label}?`;
    mini.render({
      xs: D.cols[dx.latency], ys: D.cols[dy.latency], idx: V.vis.idx, vmask: V.vis.mask, status, pareto: frontA, sel: st.sel, line: false,
      xLabel: `${dx.label} latency${est(dx.kind)} (ms)`, yLabel: `${dy.label} latency${est(dy.kind)} (ms)`,
      aria: `Scatter plot of ${dy.label} latency against ${dx.label} latency. Dark points are the ${int(nA)} cells on the ${dx.label} front.`,
    });
    const line = $('dashMiniNote');
    if (!f) line.textContent = 'No cell meets the budget, so there are no fronts to compare.';
    else if (!nA) line.textContent = `No cell has a ${dx.label} latency and a ${my.label} value, so there is no front to compare.`;
    else line.innerHTML = `<b>${int(both)} of ${int(nA)}</b> ${nA === 1 ? 'is' : 'are'} also on the ${dy.label} front (latency against ${my.label}, over the ${int(f)} cells that meet the budget).`;
    $('dashMiniLegend').innerHTML = `<span><i class="sw sw-front"></i>${dx.label} front (${int(nA)})</span><span><i class="sw sw-grey"></i>Other cells that meet the budget</span><span><i class="sw sw-pale"></i>Outside constraints</span><span><i class="sw sw-sel"></i>Selected</span>`;
    const miss = frontA.filter((i) => D.cols[dy.latency][i] === null).length;
    let foot = `${dx.label} is ${dx.kind}, ${dy.label} is ${dy.kind}.`;
    if (miss) foot = `${int(miss)} of the ${int(nA)} have no ${dy.label} value and are not drawn. ${foot}`;
    if (!sameAsMain) foot += ` The main plot uses a different x axis, so these fronts are computed separately from it.`;
    if (yk !== st.y) foot += ` Accuracy is used because the y axis is itself a device latency.`;
    $('dashMiniFoot').textContent = foot;
  }

  /* ---------- constraint rows ---------- */
  function fmtRange(m, v) { return fmt(v); }
  let rowRefs = {}, groupRefs = [];
  function groupMetrics(D) {
    if (D.id !== 'hw') return {general: D.metrics, groups: []};
    const used = new Set();
    const groups = D.devices.map((dv) => {
      const items = [dv.latency, dv.energy].filter(Boolean).map((k) => { used.add(k); return D.byKey[k]; });
      return {dv, items};
    });
    return {general: D.metrics.filter((m) => !used.has(m.key)), groups};
  }
  function makeRow(m, name, tagKind) {
    const st = cur();
    const pos = st.c[m.key] || [0, STEPS];
    st.c[m.key] = pos;
    const row = h('div', {class: 'dash-crow'});
    const tag = tagKind ? `<span class="${(m.kind === 'estimated' || m.kind === 'model-computed') ? 'dash-kind is-est' : 'dash-kind'}" title="${m.source}">${m.kind}</span>` : '';
    row.innerHTML = `
      <div class="dash-chead"><span class="dash-cname" title="${esc(m.source)}">${esc(name)}${m.unit ? ` <span class="dash-unit">(${esc(m.unit)})</span>` : ''}</span>${tag}</div>
      <div class="dash-range">
        <output class="dash-lo"></output>
        <div class="dash-dual"><div class="dash-track"></div><div class="dash-fill"></div>
          <input type="range" min="0" max="${STEPS}" step="1" value="${pos[0]}" aria-label="${esc(m.label)} minimum">
          <input type="range" min="0" max="${STEPS}" step="1" value="${pos[1]}" aria-label="${esc(m.label)} maximum"></div>
        <output class="dash-hi"></output>
      </div>
      <div class="dash-cex"></div>`;
    const [lo, hi] = row.querySelectorAll('input');
    const ref = {row, lo, hi, outLo: row.querySelector('.dash-lo'), outHi: row.querySelector('.dash-hi'), fill: row.querySelector('.dash-fill'), ex: row.querySelector('.dash-cex'), m, group: null};
    rowRefs[m.key] = ref;
    const sync = (which) => {
      let a = +lo.value, b = +hi.value;
      if (a > b) { if (which === 'lo') { a = b; lo.value = a; } else { b = a; hi.value = b; } }
      st.c[m.key] = [a, b];
      paintRow(ref);
      schedule(true);
    };
    lo.addEventListener('input', () => sync('lo'));
    hi.addEventListener('input', () => sync('hi'));
    lo.addEventListener('focus', () => { lo.style.zIndex = 3; hi.style.zIndex = 2; });
    hi.addEventListener('focus', () => { hi.style.zIndex = 3; lo.style.zIndex = 2; });
    return ref;
  }
  function buildRows() {
    const host = $('dashRows');
    host.replaceChildren();
    rowRefs = {}; groupRefs = [];
    if (!csvReady()) return;
    const D = ds();
    const {general, groups} = groupMetrics(D);
    // Every metric of an uploaded file has the kind "your data", shown once in the badge above the plot.
    for (const m of general) { const ref = makeRow(m, m.label, D.id !== 'csv'); host.append(ref.row); paintRow(ref); }
    if (groups.length) host.append(h('p', {class: 'dash-gcap'}, 'Per device'));
    for (const g of groups) {
      const det = h('details', {class: 'dash-group'});
      det.innerHTML = `<summary><span class="dash-gname">${g.dv.label}</span><span class="${g.dv.kind === 'estimated' ? 'dash-kind is-est' : 'dash-kind'}">${g.dv.kind}</span><span class="dash-gnar"></span></summary>`;
      const refs = g.items.map((m) => {
        const ref = makeRow(m, m.key === g.dv.latency ? 'Latency' : 'Energy', m.kind !== g.dv.kind);
        ref.group = det; det.append(ref.row); paintRow(ref);
        return ref;
      });
      host.append(det);
      const gr = {dv: g.dv, det, refs, nar: det.querySelector('.dash-gnar')};
      groupRefs.push(gr);
      det.open = g.dv.key === S.dev || refs.some((r) => r.row.classList.contains('is-narrowed'));
    }
    paintGroups();
  }
  function paintRow(ref) {
    const st = cur();
    const [a, b] = st.c[ref.m.key];
    ref.outLo.textContent = fmtRange(ref.m, posToValue(ref.m, a));
    ref.outHi.textContent = fmtRange(ref.m, posToValue(ref.m, b));
    const u = ref.m.unit ? ' ' + ref.m.unit : '';
    ref.lo.setAttribute('aria-valuetext', fmt(posToValue(ref.m, a)) + u);
    ref.hi.setAttribute('aria-valuetext', fmt(posToValue(ref.m, b)) + u);
    ref.fill.style.left = `${a / STEPS * 100}%`;
    ref.fill.style.right = `${(1 - b / STEPS) * 100}%`;
    ref.row.classList.toggle('is-narrowed', a > 0 || b < STEPS);
    paintGroups();
  }
  function paintGroups() {
    for (const g of groupRefs) {
      const k = g.refs.filter((r) => r.row.classList.contains('is-narrowed')).length;
      g.nar.textContent = k ? `${k} narrowed` : '';
    }
  }
  function openDeviceGroup() {
    for (const g of groupRefs) if (g.dv.key === S.dev) g.det.open = true;
  }
  function renderRows() {
    for (const [key, ref] of Object.entries(rowRefs)) {
      const n = V.excl[key] || 0;
      const narrowed = ref.row.classList.contains('is-narrowed');
      ref.ex.textContent = narrowed ? `excludes ${int(n)}` : '';
      ref.ex.classList.toggle('is-on', narrowed && n > 0);
    }
    const total = V.vis.idx.length;
    const nk = narrowedKeys().length;
    $('dashCount').innerHTML = `<b>${int(V.feasVis.length)}</b> of ${int(total)} feasible`;
    $('dashNarrowed').textContent = nk ? ` (${nk} narrowed)` : '';
  }

  /* ---------- key numbers ---------- */
  function renderKeys() {
    const D = ds(), st = cur();
    const unit = D.id === 'hw' ? 'cells' : D.id === 'csv' ? 'rows' : 'sweep runs';
    const total = V.vis.idx.length, f = V.feasVis.length;
    $('dashK1').textContent = int(f);
    $('dashK1l').textContent = `meet the budget, of ${int(total)} ${unit}`;
    const degenerate = st.x === st.y;
    $('dashK2').textContent = f && !degenerate ? int(V.pareto.length) : '–';
    $('dashK2l').textContent = degenerate ? 'pick two different axes' : 'on the Pareto front';
    const sel = st.sel;
    $('dashK3').textContent = sel >= 0 ? (D.id === 'csv' ? `#${sel + 1}` : `#${sel}`) : '–';
    $('dashK3l').textContent = sel >= 0 ? `${D.id === 'csv' ? nameOf(sel) + ': ' : 'selected, '}${V.status[sel] === 2 ? 'on the front' : V.status[sel] === 1 ? 'meets the budget' : 'outside the budget'}` : 'nothing selected';
    $('dashKeys').classList.toggle('has-sel', sel >= 0);
  }

  /* ---------- detail ---------- */
  function cellSvg(code) {
    const nodes = [[26, 72], [110, 24], [110, 120], [194, 72]];
    const edges = HW.meta.edges;
    const lab = ['in', '1', '2', 'out'];
    const parts = [];
    edges.forEach(([a, b], k) => {
      const op = +code[k];
      const [x1, y1] = nodes[a], [x2, y2] = nodes[b];
      if (op === 0) {
        parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${C.faint}" stroke-width="1" stroke-dasharray="3 4" opacity=".7"/>`);
        return;
      }
      const w = op === 3 ? 3 : op === 2 ? 2 : 1.4;
      const col = op === 4 ? C.accent : op === 1 ? C.muted : C.blue;
      parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-width="${w}"${op === 1 ? ' stroke-dasharray="1 0"' : ''}/>`);
      const t = a === 0 && b === 3 ? 0.78 : 0.5;
      const mx = x1 + (x2 - x1) * t, my = y1 + (y2 - y1) * t;
      const text = OP_SHORT[op];
      const wd = text.length * 6.4 + 8;
      parts.push(`<rect x="${mx - wd / 2}" y="${my - 8}" width="${wd}" height="15" fill="#fff" stroke="${C.line}" stroke-width=".7"/><text x="${mx}" y="${my + 3.5}" text-anchor="middle" font-size="10.5" fill="${col}">${text}</text>`);
    });
    nodes.forEach(([x, y], k) => {
      parts.push(`<circle cx="${x}" cy="${y}" r="11" fill="#fff" stroke="${C.ink}" stroke-width="1.2"/><text x="${x}" y="${y + 3.5}" text-anchor="middle" font-size="10" fill="${C.ink}">${lab[k]}</text>`);
    });
    return `<svg class="dash-cell" viewBox="0 0 220 144" role="img" aria-label="Cell structure, edge operations ${edges.map(([a, b], k) => `${a} to ${b} ${OP_SHORT[+code[k]]}`).join(', ')}">${parts.join('')}</svg>`;
  }
  function sparkline(r) {
    const W = 260, H = 84, padX = 6, padT = 16, padB = 6;
    const ep = r.curve_epochs, ac = r.acc_curve;
    const e0 = ep[0], e1 = ep[ep.length - 1];
    let lo = Math.min(...ac), hi = Math.max(...ac);
    if (hi === lo) { lo -= 1; hi += 1; }
    const X = (e) => padX + (e - e0) / (e1 - e0 || 1) * (W - 2 * padX);
    const Y = (v) => H - padB - (v - lo) / (hi - lo) * (H - padT - padB);
    // Split into logged spans at every jump in epoch numbers.
    const spans = [];
    for (let k = 0; k < ep.length; k++) {
      if (k === 0 || ep[k] - ep[k - 1] > 1) spans.push([]);
      spans[spans.length - 1].push(k);
    }
    const paths = spans.map((sp) => `<path d="${sp.map((k, j) => `${j ? 'L' : 'M'}${X(ep[k]).toFixed(1)} ${Y(ac[k]).toFixed(1)}`).join('')}" fill="none" stroke="${C.blue}" stroke-width="1.4"/>`).join('');
    const later = spans[spans.length - 1];
    let bk = later[0];
    for (const k of later) if (ac[k] > ac[bk]) bk = k;
    const bx = X(ep[bk]), by = Y(ac[bk]);
    const anchor = bx > W - 80 ? 'end' : 'start', tx = anchor === 'end' ? bx - 6 : bx + 6;
    const mark = `<circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="3.4" fill="${C.accent}" stroke="#fff" stroke-width="1"/><text x="${tx.toFixed(1)}" y="${(by - 6).toFixed(1)}" text-anchor="${anchor}" font-size="10" fill="${C.accent}">best ${ac[bk]}%</text>`;
    const spanTxt = spans.map((sp) => `${ep[sp[0]]}\u2013${ep[sp[sp.length - 1]]}`).join(' and ');
    return `<svg class="dash-spark" viewBox="0 0 ${W} ${H}" role="img" aria-label="Logged test accuracy in ${spans.length} spans, epochs ${spanTxt}, whole percents, range ${lo} to ${hi} percent. Best of the later span ${ac[bk]} percent at epoch ${ep[bk]}.">${paths}${mark}</svg><div class="dash-spark-axis"><span>epoch ${e0}</span><span>${lo}\u2013${hi}% accuracy</span><span>epoch ${e1}</span></div><p class="dash-note">Logged test accuracy in two spans (epochs 80\u2013110 and 211 onward, whole percents). The headline value is the best of the later span.</p>`;
  }
  const kindTag = (m) => `<span class="${m.kind === 'estimated' || m.kind === 'model-computed' ? 'dash-kind is-est' : 'dash-kind'}">${m.kind}</span>`;

  function dominatorsOf(i) {
    const D = ds(), st = cur();
    const mx = D.byKey[st.x], my = D.byKey[st.y];
    const dom = CORE.dominators(i, V.feasVis, D.cols, st.x, mx.better, st.y, my.better);
    const xr = (mx.max - mx.min) || 1, yr = (my.max - my.min) || 1;
    const xi = D.cols[st.x][i], yi = D.cols[st.y][i];
    const gain = (j) => Math.abs(D.cols[st.x][j] - xi) / xr + Math.abs(D.cols[st.y][j] - yi) / yr;
    const top = dom.slice().sort((a, b) => gain(b) - gain(a) || a - b).slice(0, 3);
    return {dom, top};
  }

  function paretoList() {
    const D = ds(), st = cur();
    const mx = D.byKey[st.x], my = D.byKey[st.y];
    const csv = D.id === 'csv';
    if (!V.feasVis.length) return `<p class="dash-note">No ${csv ? 'row' : 'candidate'} meets the budget. Widen a range in the constraints.</p>`;
    if (st.x === st.y) return `<p class="dash-note">X and Y are the same metric, so there is no trade-off to compare. Pick two different axes.</p>`;
    if (!V.pareto.length) return `<p class="dash-note">No ${csv ? 'row' : 'candidate'} that meets the budget has a value on both axes.</p>`;
    const MAXROWS = 300;
    const rows = V.pareto.slice(0, MAXROWS).map((i) => `<button type="button" class="dash-prow" data-idx="${i}" aria-label="${esc(`Select ${idLabel(i)}: ${fv(D.cols[st.x][i], mx.unit)}, ${fv(D.cols[st.y][i], my.unit)}`)}"><span title="${esc(idLabel(i))}">${esc(idLabel(i))}</span><span>${fmt(D.cols[st.x][i])}</span><span>${fmt(D.cols[st.y][i])}</span></button>`).join('');
    const more = V.pareto.length > MAXROWS ? `<p class="dash-note">${int(V.pareto.length - MAXROWS)} more not listed.</p>` : '';
    return `<p class="dash-note">The ${csv ? 'rows' : 'cells'} nothing else beats on both axes. Click a row, or a point in a plot, to open it.</p>
      <div class="dash-phead${csv ? ' has-name' : ''}"><span>${csv ? 'Row' : 'Cell'}</span><span>${esc(metricLabel(mx))}</span><span>${esc(metricLabel(my))}</span></div>
      <div class="dash-plist${csv ? ' has-name' : ''}">${rows}</div>${more}`;
  }

  function renderDetail() {
    const D = ds(), st = cur();
    const i = st.sel;
    const body = $('dashDetail');
    const off = D.id === 'csv' ? 1 : 0;
    $('dashIdxName').textContent = D.id === 'csv' ? 'Row' : 'Index';
    $('dashIdx').min = off; $('dashIdx').max = D.n - 1 + off;
    $('dashIdx').value = i >= 0 ? i + off : '';
    $('dashClear').hidden = i < 0;
    if (i < 0) {
      $('dashDetTitle').textContent = `Pareto front${V.feasVis.length && st.x !== st.y ? ` (${int(V.pareto.length)})` : ''}`;
      body.innerHTML = paretoList();
      return;
    }
    $('dashDetTitle').textContent = D.id === 'hw' ? `Cell #${i}` : D.id === 'csv' ? nameOf(i) : `Sweep #${i}`;
    const failed = new Set(CORE.failedKeys(D.cols, i, V.cons));
    const mx = D.byKey[st.x], my = D.byKey[st.y];
    const onPareto = V.status[i] === 2;
    const {dom, top} = dominatorsOf(i);
    const missingAxis = D.cols[st.x][i] === null || D.cols[st.y][i] === null;
    let html = '';
    if (D.id === 'hw') {
      html += `<div class="dash-top-cell">${cellSvg(HW.arch[i])}<div><p class="dash-sub">arch code ${HW.arch[i]}${HW.connected[i] ? '' : '<br><span class="dash-warn">disconnected: output unreachable, accuracy at chance</span>'}</p></div></div>`;
    } else if (D.id === 'csv') {
      html += `<p class="dash-sub">Row ${int(i + 1)} of ${int(D.n)} in ${esc(CSV.fileName)}</p>`;
    } else {
      const r = D.rows[i];
      html += `<p class="dash-sub">pack ratio ${r.pack_ratio}, global sparsity ${r.global_sparsity}<br>${r.source_log}, lines ${r.lines[0]}–${r.lines[1]}</p>`;
      html += `<div class="dash-spark-wrap"><p class="dash-sub">Logged test accuracy</p>${sparkline(r)}</div>`;
    }
    html += `<p class="dash-verdict">${failed.size ? `Fails ${failed.size} constraint${failed.size > 1 ? 's' : ''}: ${[...failed].map((k) => esc(D.byKey[k].label)).join(', ')}.` : narrowedKeys().length ? 'Meets every constraint.' : 'No constraint is set.'}</p>`;
    if (missingAxis) html += `<p class="dash-verdict">Has no value on one of the current axes, so dominance is not defined.</p>`;
    else if (st.x === st.y) html += `<p class="dash-verdict">X and Y are the same metric, so there is no trade-off to compare. Pick two different axes to see dominance.</p>`;
    else html += `<p class="dash-verdict">${onPareto ? 'On the Pareto front. ' : ''}${int(dom.length)} feasible candidate${dom.length === 1 ? '' : 's'} dominate${dom.length === 1 ? 's' : ''} it on ${esc(lab(mx))} and ${esc(lab(my))}.</p>`;
    if (top.length && st.x !== st.y && !missingAxis) {
      html += `<ul class="dash-dom">${top.map((j) => `<li><button type="button" class="dash-link" data-idx="${j}">${esc(idLabel(j))}</button> ${esc(fv(D.cols[st.x][j], mx.unit))}, ${esc(fv(D.cols[st.y][j], my.unit))}</li>`).join('')}</ul><p class="dash-note">Largest gains first (sum of axis improvements over each axis range).</p>`;
    }
    if (D.id === 'hw') {
      html += `<p class="dash-sub dash-bars-title">Latency relative to each device's median (${S.hide ? 'connected cells' : 'all cells'}); tick = median</p><div class="dash-bars">`;
      for (const dv of D.devices) {
        const v = D.cols[dv.latency][i], med = V.vis.medians[dv.key];
        if (v === null) { html += `<div class="dash-bar"><span>${dv.label}</span><span class="dash-bar-track"></span><span>no value</span></div>`; continue; }
        const ratio = v / med;
        const wpc = Math.min(ratio / 3, 1) * 100;
        html += `<div class="dash-bar" title="${dv.label}: ${fmt(v)} ms, median ${fmt(med)} ms (${dv.kind})"><span>${dv.label}${dv.kind === 'estimated' ? ' <em>est.</em>' : ''}</span><span class="dash-bar-track"><span class="dash-bar-fill" style="width:${wpc}%"></span><span class="dash-bar-med"></span></span><span>${ratio >= 10 ? ratio.toFixed(0) : ratio.toFixed(2)}×${ratio > 3 ? ' ›' : ''}</span></div>`;
      }
      html += `</div>`;
    }
    if (D.id === 'csv') {
      // Every column of the file as it was written, so text columns and unused numbers stay visible.
      html += `<table class="dash-metrics"><caption class="sr-only">All columns of row ${i + 1}</caption><tbody>`;
      CSV.analysis.headers.forEach((hd, j) => {
        const raw = D.raw[i][j];
        const key = 'c' + j, isMetric = !!D.byKey[key];
        const shown = raw === undefined || raw.trim() === '' ? '<span class="dash-faint">no value</span>' : esc(raw);
        html += `<tr class="${failed.has(key) ? 'is-fail' : ''}"><th scope="row" title="${isMetric ? 'metric' : 'not used as a metric'}">${esc(hd)}</th><td class="dash-cell-raw">${shown}${isMetric && D.byKey[key].unit && raw ? ' ' + esc(D.byKey[key].unit) : ''}</td><td>${failed.has(key) ? 'outside' : ''}</td></tr>`;
      });
      html += `</tbody></table>`;
    } else {
      html += `<table class="dash-metrics"><caption class="sr-only">Metrics of cell ${i}</caption><tbody>`;
      for (const m of D.metrics) {
        const v = D.cols[m.key][i];
        html += `<tr class="${failed.has(m.key) ? 'is-fail' : ''}"><th scope="row" title="${m.kind}">${lab(m)}</th><td>${fv(v, m.unit)}</td><td>${failed.has(m.key) ? 'outside' : ''}</td></tr>`;
      }
      html += `</tbody></table><p class="dash-note">Kinds: ${[...new Set(D.metrics.map((m) => m.kind))].join(', ')}; hover a metric name for its kind.</p>`;
    }
    body.innerHTML = html;
  }

  function renderReadout() {
    const D = ds(), st = cur();
    const mx = D.byKey[st.x], my = D.byKey[st.y];
    const ax = (tag, m) => `${tag}: ${m.label}, ${m.kind}`;
    let head = `${ax('x', mx)}; ${ax('y', my)}.`;
    if (D.id === 'urop') head = `UROP1100 LUT sweep, resource metrics are model-computed, not synthesized. ${head}`;
    if (D.id === 'csv') head = `Your CSV, ${CSV.fileName}. ${head}`;
    const total = V.vis.idx.length, f = V.feasVis.length;
    const unit = D.id === 'hw' ? 'cells' : D.id === 'csv' ? 'rows' : 'sweep runs';
    let s = `${head} ${int(f)} of ${int(total)} ${unit} meet the budget${narrowedKeys().length ? '' : ' (no constraint set)'}. `;
    if (!f) s += 'No candidate meets the budget.';
    else if (st.x === st.y) s += 'X and Y are the same metric, so there is no trade-off to compare. Pick two different axes.';
    else s += `Pareto front on ${mx.label} (${mx.better === 'min' ? 'lower' : 'higher'} is better) and ${my.label} (${my.better === 'min' ? 'lower' : 'higher'} is better): ${int(V.pareto.length)} ${unit}.`;
    if (V.undrawn > 0) s += ` ${int(V.undrawn)} lack a value on an axis and are not drawn.`;
    if (st.sel >= 0) {
      const i = st.sel;
      const stt = V.status[i] === 2 ? 'on the Pareto front' : V.status[i] === 1 ? 'meets the budget' : 'outside the budget';
      s += ` Selected: ${idLabel(i)}, ${fv(D.cols[st.x][i], mx.unit)}, ${fv(D.cols[st.y][i], my.unit)}, ${stt}.`;
    }
    clearTimeout(readoutTimer);
    readoutTimer = setTimeout(() => { readout.textContent = s; }, 250);
    if (!readout.textContent) readout.textContent = s;
  }
  let readoutTimer = 0;

  // Which of the three areas is on screen: the dashboard grid, or (Your CSV tab, nothing built yet) the
  // upload prompt / column setup.
  function applyVisibility() {
    const ready = csvReady();
    $('dashGrid').hidden = !ready;
    if (!UPLOAD) return;
    const csv = S.d === 'csv';
    $('dashUp').hidden = !(csv && !ready);
    $('dashCsvBar').hidden = !(csv && ready);
    $('dashPrompt').hidden = CSV.phase !== 'prompt';
    $('dashSetup').hidden = CSV.phase !== 'setup';
    $('dashErr').textContent = CSV.err;
    $('dashErr').hidden = !(csv && CSV.err);
  }
  function syncControls() {
    for (const b of panel.querySelectorAll('[data-ds]')) b.setAttribute('aria-pressed', String(b.dataset.ds === S.d));
    for (const e of panel.querySelectorAll('.dash-hwonly')) e.hidden = S.d !== 'hw';
    for (const e of panel.querySelectorAll('.dash-csvonly')) e.hidden = S.d !== 'csv';
    applyVisibility();
    if (!csvReady()) return;
    const D = ds(), st = cur();
    $('dashConsNote').textContent = `A narrowed range also drops ${D.id === 'csv' ? 'rows' : 'cells'} that have no value for that metric; a range at its full extent drops nothing.`;
    $('dashHide').checked = S.hide;
    const opts = D.metrics.map((m) => `<option value="${m.key}">${esc(metricLabel(m))}</option>`).join('');
    $('dashX').innerHTML = opts; $('dashY').innerHTML = opts;
    $('dashX').value = st.x; $('dashY').value = st.y;
    $('dashDev').value = S.dev; $('dashDev2').value = S.dev2;
    updateBadge();
  }
  function updateBadge() {
    const bd = $('dashBadge'), D = ds(), st = cur();
    const kx = D.byKey[st.x].kind, ky = D.byKey[st.y].kind;
    const isEst = (k) => k === 'estimated' || k === 'model-computed';
    bd.textContent = kx === ky ? kx : `x: ${kx}, y: ${ky}`;
    bd.className = 'dash-kind' + (isEst(kx) || isEst(ky) ? ' is-est' : '');
    const why = (k) => (k === 'your data' ? 'from the file you loaded, with no claim about how it was measured' : k === 'estimated' ? 'estimated by a simulator or HLS model, not measured on hardware'
      : k === 'model-computed' ? 'computed by the training script packing model, not FPGA synthesis'
        : k === 'measured' ? 'measured on the physical device' : k === 'trained' ? 'from a training run' : 'computed from the architecture');
    bd.title = kx === ky ? `Both axes: ${why(kx)}.` : `X axis: ${why(kx)}. Y axis: ${why(ky)}.`;
  }

  /* ---------- actions ---------- */
  function select(i, scrollDetail) {
    cur().sel = i;
    schedule(false);
  }
  function stepPareto(dir) {
    const p = V.pareto;
    if (!p.length) return;
    const pos = p.indexOf(cur().sel);
    const next = pos < 0 ? (dir > 0 ? 0 : p.length - 1) : (pos + dir + p.length) % p.length;
    select(p[next]);
  }

  let raf = 0, saveTimer = 0, userTouched = false;
  function schedule(recomputeAll) {
    userTouched = true;
    if (raf) return;
    raf = requestAnimationFrame(() => { raf = 0; refresh(); });
  }
  function refresh() {
    const t0 = performance.now();
    if (csvReady()) {
      compute();
      updateBadge(); renderMain(); renderMini(); renderRows(); renderKeys(); renderDetail(); renderReadout();
      window.DASH_PERF = {computeMs: +V.ms.toFixed(1), totalMs: +(performance.now() - t0).toFixed(1)};
    } else {
      V = null;
      applyVisibility();
    }
    if (userTouched) { clearTimeout(saveTimer); saveTimer = setTimeout(saveHash, 200); }
  }

  /* ---------- URL state ---------- */
  let lastHash = '';
  function saveHash() {
    const st = cur();
    const p = new URLSearchParams();
    p.set('d', S.d);
    if (S.d === 'hw') { p.set('dev', S.dev); p.set('dev2', S.dev2); p.set('hide', S.hide ? '1' : '0'); }
    // The upload tab keeps only axis and constraint choices (never a row or a selection); with no data
    // loaded the hash only names the tab.
    if (S.d !== 'csv' || csvReady()) {
      p.set('x', st.x); p.set('y', st.y);
      if (S.d === 'csv' && st.m2) p.set('m2', st.m2);
      const cs = Object.entries(st.c).filter(([, [a, b]]) => a > 0 || b < STEPS).map(([k, [a, b]]) => `${k}:${a}-${b}`);
      if (cs.length) p.set('c', cs.join(','));
      if (st.sel >= 0 && S.d !== 'csv') p.set('s', String(st.sel));
    }
    lastHash = '#' + p.toString().replace(/%3A/g, ':').replace(/%2C/g, ',');
    try { history.replaceState(null, '', location.pathname + location.search + lastHash); } catch (e) { /* e.g. sandboxed frame */ }
  }
  function applyCsvHash(p) {
    const D = DS.csv, st = store.csv;
    const x = p.get('x'), y = p.get('y'), m2 = p.get('m2');
    if (x && D.byKey[x]) st.x = x;
    if (y && D.byKey[y]) st.y = y;
    if (m2 && D.byKey[m2]) st.m2 = m2;
    for (const part of (p.get('c') || '').split(',')) {
      const m = /^([a-z0-9_]+):(\d+)-(\d+)$/.exec(part);
      if (!m || !D.byKey[m[1]]) continue;
      const a = Math.min(STEPS, +m[2]), b = Math.min(STEPS, +m[3]);
      if (a <= b) st.c[m[1]] = [a, b];
    }
  }
  function loadHash() {
    const raw = location.hash.slice(1);
    if (!raw.includes('=')) return false;
    const p = new URLSearchParams(raw);
    const d = p.get('d');
    if (d === 'csv' && UPLOAD) {
      S.d = 'csv';
      // Axis and constraint choices can only be applied once a file has been loaded again.
      if (CSV.phase === 'result' && DS.csv) { store.csv = defaults('csv'); applyCsvHash(p); } else CSV.pendingHash = p;
      return true;
    }
    if (d !== 'hw' && d !== 'urop') return false;
    S.d = d;
    const D = ds();
    store[d] = defaults(d);
    const st = store[d];
    if (p.get('dev') && devByKey[p.get('dev')]) S.dev = p.get('dev');
    if (p.get('dev2') && devByKey[p.get('dev2')]) S.dev2 = p.get('dev2');
    if (S.dev2 === S.dev) S.dev2 = hwDs.devices.find((x) => x.key !== S.dev).key;
    if (p.get('hide') !== null) S.hide = p.get('hide') !== '0';
    const hx = p.get('x'), hy = p.get('y');
    if (hx !== null && D.byKey[hx]) st.x = hx;
    else if (d === 'hw' && p.get('dev') && devByKey[p.get('dev')]) st.x = devByKey[S.dev].latency;
    if (hy !== null && D.byKey[hy]) st.y = hy;
    for (const part of (p.get('c') || '').split(',')) {
      const m = /^([a-z0-9_]+):(\d+)-(\d+)$/.exec(part);
      if (!m || !D.byKey[m[1]]) continue;
      const a = Math.min(STEPS, +m[2]), b = Math.min(STEPS, +m[3]);
      if (a <= b) st.c[m[1]] = [a, b];
    }
    const s = p.get('s');
    if (s !== null && /^\d+$/.test(s) && +s < D.n && !(d === 'hw' && S.hide && !HW.connected[+s])) st.sel = +s;
    return true;
  }

  /* ---------- wiring ---------- */
  $('dashDev').innerHTML = hwDs.devices.map((d) => `<option value="${d.key}">${d.label}</option>`).join('');
  $('dashDev2').innerHTML = hwDs.devices.map((d) => `<option value="${d.key}">${d.label}</option>`).join('');

  panel.addEventListener('click', (e) => {
    const b = e.target.closest('[data-ds]');
    if (b && b.dataset.ds !== S.d) {
      S.d = b.dataset.ds;
      V = null;
      syncControls(); buildRows(); schedule();
      return;
    }
    const l = e.target.closest('[data-idx]');
    if (l) select(+l.dataset.idx);
  });
  function followDevice(prev) {
    const pd = devByKey[prev];
    if (pd && (store.hw.x === pd.latency || store.hw.x === pd.energy)) store.hw.x = devByKey[S.dev].latency;
  }
  $('dashDev').addEventListener('change', (e) => {
    const prev = S.dev;
    S.dev = e.target.value;
    if (S.dev2 === S.dev) S.dev2 = hwDs.devices.find((x) => x.key !== S.dev).key;
    followDevice(prev);
    syncControls(); openDeviceGroup(); schedule();
  });
  $('dashDev2').addEventListener('change', (e) => {
    S.dev2 = e.target.value;
    if (S.dev2 === S.dev) {
      const prev = S.dev;
      S.dev = hwDs.devices.find((x) => x.key !== S.dev2).key;
      followDevice(prev);
    }
    syncControls(); openDeviceGroup(); schedule();
  });
  $('dashHide').addEventListener('change', (e) => {
    S.hide = e.target.checked;
    const st = store.hw;
    if (S.hide && st.sel >= 0 && !HW.connected[st.sel]) st.sel = -1;
    schedule();
  });
  $('dashX').addEventListener('change', (e) => { cur().x = e.target.value; schedule(); });
  $('dashY').addEventListener('change', (e) => { cur().y = e.target.value; schedule(); });
  $('dashCmpM').addEventListener('change', (e) => { cur().m2 = e.target.value; schedule(); });
  $('dashPrev').addEventListener('click', () => stepPareto(-1));
  $('dashNext').addEventListener('click', () => stepPareto(1));
  $('dashClear').addEventListener('click', () => { cur().sel = -1; schedule(); });
  $('dashIdx').addEventListener('change', (e) => {
    const v = e.target.value;
    if (v === '') { cur().sel = -1; schedule(); return; }
    const off = S.d === 'csv' ? 1 : 0;
    const i = Math.round(+v) - off;
    if (i >= 0 && i < ds().n && (S.d !== 'hw' || !S.hide || HW.connected[i])) select(i);
    else e.target.value = cur().sel >= 0 ? cur().sel + off : '';
  });
  $('dashReset').addEventListener('click', () => {
    if (!csvReady()) return;
    store[S.d] = defaults(S.d);
    if (S.d === 'hw') { S.dev = 'fpga'; S.dev2 = 'edgegpu'; S.hide = true; }
    syncControls(); buildRows(); schedule();
  });
  window.addEventListener('hashchange', () => {
    if (location.hash === lastHash) return;
    if (loadHash()) { syncControls(); buildRows(); refresh(); }
  });

  // The constraint panel is always open next to the plot on a wide dashboard and a closed, collapsible
  // <details> on a narrow one. The threshold matches the 900px container query in dashboard.css.
  const consEl = $('dashCons');
  let wide = null;
  consEl.addEventListener('toggle', () => { if (wide && !consEl.open) consEl.open = true; });
  new ResizeObserver((entries) => {
    const box = entries[0].contentBoxSize;
    const w = box ? (box[0] || box).inlineSize : entries[0].contentRect.width;
    const isWide = w >= 900;
    if (isWide !== wide) { wide = isWide; consEl.open = isWide; }
  }).observe(panel);

  /* ---------- Your CSV: load, set up columns, build the dataset (standalone page only) ---------- */
  const U = window.DASH_UPLOAD;
  const EXAMPLE_URL = 'examples/sample_tradeoff.csv';
  function setErr(msg) {
    CSV.err = msg || '';
    $('dashErr').textContent = CSV.err;
    $('dashErr').hidden = !(S.d === 'csv' && CSV.err);
  }
  function setStatus(msg) {
    const e = $('dashUpStatus');
    e.textContent = msg || '';
    e.hidden = !msg;
  }
  function goCsvTab() {
    if (S.d === 'csv') return;
    S.d = 'csv'; V = null;
    syncControls(); buildRows();
  }
  function fail(msg) {
    goCsvTab();
    setStatus('');
    setErr(msg);
    userTouched = true;
    refresh();
    $('dashErr').scrollIntoView({block: 'nearest'});
  }
  function ingest(text, name) {
    let parsed, analysis;
    try {
      parsed = U.parseCSV(text, {maxRows: U.MAX_ROWS});
      if (parsed.tooManyRows) return fail(`${name} has more than ${int(U.MAX_ROWS)} rows. The dashboard handles up to ${int(U.MAX_ROWS)} rows and 20 MB; trim the file (for example to the rows you want to compare) and load it again.`);
      analysis = U.analyze(parsed);
    } catch (e) {
      return fail(`${name} could not be parsed (${e && e.message ? e.message : 'unknown error'}). Check that it is a delimited text file with a header row.`);
    }
    if (analysis.error) return fail(`${name}: ${analysis.error}`);
    CSV.fileName = name; CSV.analysis = analysis; CSV.cfg = U.defaultConfig(analysis);
    CSV.phase = 'setup';
    DS.csv = null; store.csv = defaults('csv');
    setStatus(''); setErr('');
    goCsvTab();
    renderSetup();
    userTouched = true;
    syncControls(); buildRows(); refresh();
    const t = $('dashSetupTitle');
    if (t) t.focus();
  }
  function loadFile(file) {
    if (!file) return;
    if (file.size > U.MAX_BYTES) return fail(`${file.name} is ${(file.size / 1048576).toFixed(1)} MB. The limit is 20 MB; trim the file and load it again.`);
    goCsvTab();
    setStatus(`Reading ${file.name}`);
    const fr = new FileReader();
    fr.onload = () => setTimeout(() => ingest(String(fr.result), file.name), 0);
    fr.onerror = () => fail(`${file.name} could not be read.`);
    fr.readAsText(file);
  }
  function loadExample() {
    goCsvTab();
    setStatus('Loading the example file');
    fetch(EXAMPLE_URL).then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.text(); })
      .then((t) => ingest(t, 'sample_tradeoff.csv'))
      .catch(() => fail('The example file could not be loaded here. A page opened straight from disk (file://) cannot fetch it; use the file picker and choose docs/examples/sample_tradeoff.csv instead.'));
  }

  function setupHtml() {
    const an = CSV.analysis, cfg = CSV.cfg;
    const dl = {',': 'comma', ';': 'semicolon', '\t': 'tab'}[an.delimiter];
    const numCols = an.columns.filter((c) => c.numeric), textCols = an.columns.filter((c) => !c.numeric);
    const rows = an.columns.map((c) => {
      const j = c.index;
      if (!c.numeric) {
        return `<div class="dash-colrow is-text"><span class="dash-colname" title="${esc(c.name)}">${esc(c.name)}</span><span class="dash-colmeta">text, not a metric</span></div>`;
      }
      const on = cfg.inc[j];
      const range = `${fmt(c.min)} to ${fmt(c.max)}${c.nBlank + c.nBad ? `, ${int(c.nBlank + c.nBad)} missing` : ''}`;
      return `<div class="dash-colrow${on ? '' : ' is-off'}">
        <label class="dash-colname dash-check" title="${esc(c.name)}"><input type="checkbox" data-col="${j}" data-f="inc"${on ? ' checked' : ''}><span>${esc(c.name)}</span></label>
        <span class="dash-colmeta">numeric, ${range}</span>
        <select data-col="${j}" data-f="better" aria-label="${esc(c.name)}: which direction is better"${on ? '' : ' disabled'}>
          <option value="min"${cfg.better[j] === 'min' ? ' selected' : ''}>Lower is better</option>
          <option value="max"${cfg.better[j] === 'max' ? ' selected' : ''}>Higher is better</option></select>
        <input type="text" data-col="${j}" data-f="unit" value="${esc(cfg.unit[j])}" placeholder="unit (optional)" aria-label="${esc(c.name)}: unit" maxlength="16"${on ? '' : ' disabled'}>
      </div>`;
    }).join('');
    const nameOpts = `<option value="-1">Row number</option>` + textCols.map((c) => `<option value="${c.index}"${cfg.nameCol === c.index ? ' selected' : ''}>${esc(c.name)}</option>`).join('');
    return `
      <h4 id="dashSetupTitle" tabindex="-1">Set up the columns</h4>
      <p class="dash-uptext"><b>${esc(CSV.fileName)}</b>: ${int(an.nRows)} rows, ${int(an.columns.length)} columns (${numCols.length} numeric), ${dl}-separated.</p>
      ${an.warnings.map((w) => `<p class="dash-note dash-warnline">${esc(w)}</p>`).join('')}
      <label class="dash-setname" for="dashNameCol">Name column <select id="dashNameCol">${nameOpts}</select></label>
      <p class="dash-note">Tick the numeric columns to use as metrics. Each gets a constraint slider and can be an axis. Say which direction is better, because the Pareto front depends on it.</p>
      <div class="dash-cols${an.columns.length > 40 ? ' is-long' : ''}"${an.columns.length > 40 ? ' tabindex="0" role="group" aria-label="Columns"' : ''}>${rows}</div>
      <p class="dash-err dash-seterr" id="dashSetErr" role="alert" hidden></p>
      <div class="dash-setfoot">
        <button type="button" class="fig-btn dash-primary" id="dashShow">Show</button>
        ${DS.csv ? '<button type="button" class="fig-btn" id="dashSetCancel">Back to the dashboard</button>' : ''}
        <button type="button" class="fig-btn" id="dashLoadOther">Load another file</button>
        <span class="dash-note dash-footnote">Read in your browser; nothing is uploaded or stored.</span>
      </div>`;
  }
  function renderSetup() { $('dashSetup').innerHTML = setupHtml(); }

  function renderCsvBar() {
    const D = DS.csv;
    $('dashCsvBar').innerHTML = `
      <div class="dash-csvinfo"><b>${esc(CSV.fileName)}</b><span>${int(D.n)} rows, ${int(D.metrics.length)} metrics${D.hasName ? ', names from ' + esc(CSV.analysis.headers[CSV.cfg.nameCol]) : ''}</span></div>
      <div class="dash-csvact"><button type="button" class="fig-btn" id="dashBarCols">Change columns</button><button type="button" class="fig-btn" id="dashBarOther">Load another file</button></div>
      <p class="dash-note dash-csvpriv">Read in your browser; nothing is uploaded or stored.</p>`;
  }

  function showCsv() {
    const res = U.buildDataset(CSV.analysis, CSV.cfg);
    if (res.error) { const e = $('dashSetErr'); e.textContent = res.error; e.hidden = false; return; }
    const D = {
      id: 'csv', n: res.n, cols: res.cols, metrics: withStats(res.metrics, res.cols, res.n), names: res.names, hasName: res.hasName,
      raw: CSV.analysis.rows, defX: res.defX, defY: res.defY, name: CSV.fileName,
    };
    indexMetrics(D);
    DS.csv = D;
    store.csv = defaults('csv');
    if (CSV.pendingHash) { applyCsvHash(CSV.pendingHash); CSV.pendingHash = null; }
    CSV.phase = 'result';
    setErr('');
    renderCsvBar();
    S.d = 'csv'; V = null;
    syncControls(); buildRows(); schedule();
  }

  const setupEl = $('dashSetup');
  if (UPLOAD) {
    $('dashFile').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; loadFile(f); });
    $('dashExample').addEventListener('click', loadExample);
    const pickFile = () => $('dashFile').click();
    setupEl.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      if (b.id === 'dashShow') showCsv();
      else if (b.id === 'dashLoadOther') pickFile();
      else if (b.id === 'dashSetCancel') { CSV.phase = 'result'; setErr(''); syncControls(); buildRows(); schedule(); }
    });
    const onSetupChange = (e) => {
      const t = e.target, cfg = CSV.cfg;
      if (t.id === 'dashNameCol') { cfg.nameCol = +t.value; return; }
      const j = t.dataset.col, f = t.dataset.f;
      if (j === undefined) return;
      if (f === 'inc') {
        cfg.inc[j] = t.checked;
        const row = t.closest('.dash-colrow');
        row.classList.toggle('is-off', !t.checked);
        for (const c of row.querySelectorAll('select,input[type=text]')) c.disabled = !t.checked;
        const e2 = $('dashSetErr'); e2.hidden = true;
      } else if (f === 'better') cfg.better[j] = t.value;
      else if (f === 'unit') cfg.unit[j] = t.value;
    };
    setupEl.addEventListener('change', onSetupChange);
    setupEl.addEventListener('input', (e) => { if (e.target.dataset.f === 'unit') CSV.cfg.unit[e.target.dataset.col] = e.target.value; });
    $('dashCsvBar').addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      if (b.id === 'dashBarOther') pickFile();
      else if (b.id === 'dashBarCols') { CSV.phase = 'setup'; renderSetup(); setErr(''); syncControls(); buildRows(); schedule(); const t = $('dashSetupTitle'); if (t) t.focus(); }
    });
    // Drop a file anywhere on the panel.
    let drag = 0;
    const hasFiles = (e) => !!e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
    panel.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; e.preventDefault(); drag++; panel.classList.add('is-drop'); });
    panel.addEventListener('dragover', (e) => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; });
    panel.addEventListener('dragleave', (e) => { if (!hasFiles(e)) return; drag = Math.max(0, drag - 1); if (!drag) panel.classList.remove('is-drop'); });
    panel.addEventListener('drop', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault(); drag = 0; panel.classList.remove('is-drop');
      loadFile(e.dataTransfer.files[0]);
    });
  }

  /* ---------- init ---------- */
  const fromHash = loadHash();
  if (!fromHash) store.hw.x = devByKey[S.dev].latency;
  syncControls();
  buildRows();
  refresh();
  userTouched = false;
  if (fromHash) requestAnimationFrame(() => root.scrollIntoView({block: 'start'}));
})();
