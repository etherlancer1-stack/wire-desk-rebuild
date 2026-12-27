// scripts/export_brain_data.mjs
// Exports WIRE Desk brain data into a single JSONL file for Kaggle training.
// Usage: node scripts/export_brain_data.mjs [output path]
//   default output: data/brain-export.jsonl
//
// Sources (real data only, no invented rows):
//   1. Optional input file data/brain-memory-input.json (memory items + lessons
//      exported from D1/Supabase by the owner). Shape: array of
//      { kind, text, ... } or { kind, content }.
//   2. FAQ Q&A extracted from site/src/worker.js.
//   3. Brain loop rounds extracted from docs/brain-loop.md.
//   4. Doc section headings from docs/*.md (title + first 400 chars).
//
// Output rows: { id, kind, text, source, meta } (one JSON object per line).

import fs from 'node:fs';
import path from 'node:path';

const root = process.cwd();
const outPath = process.argv[2] || path.join(root, 'data', 'brain-export.jsonl');

const rows = [];
let seq = 0;
function add(kind, text, source, meta) {
  const t = String(text || '').trim();
  if (!t) return;
  rows.push({ id: 'row_' + (++seq), kind, text: t.slice(0, 4000), source, meta: meta || {} });
}

// 1. Optional owner-exported memory/lessons
const inputPath = path.join(root, 'data', 'brain-memory-input.json');
if (fs.existsSync(inputPath)) {
  try {
    const raw = JSON.parse(fs.readFileSync(inputPath, 'utf8'));
    const arr = Array.isArray(raw) ? raw : (Array.isArray(raw.rows) ? raw.rows : []);
    for (const r of arr) {
      const kind = String((r && (r.kind || r.type)) || 'memory').toLowerCase();
      const txt = r && (r.text || r.content || r.note || r.lesson);
      add(kind, txt, 'owner-export', { owner: r && r.owner, created_at: r && (r.created_at || r.ts) });
    }
  } catch (e) {
    console.error('Failed to read input file:', e && e.message);
  }
}

// 2. FAQ Q&A from worker.js
const workerPath = path.join(root, 'site', 'src', 'worker.js');
if (fs.existsSync(workerPath)) {
  const src = fs.readFileSync(workerPath, 'utf8');
  const faqMatch = src.match(/const faq = \[([\s\S]*?)\];/);
  if (faqMatch) {
    // extract { q: '...', a: '...' } pairs
    const block = faqMatch[1];
    const pairRe = /\{\s*q:\s*['"`]([\s\S]*?)['"`],\s*a:\s*['"`]([\s\S]*?)['"`]\s*\}/g;
    let m;
    while ((m = pairRe.exec(block)) !== null) {
      const q = m[1].replace(/\\'/g, "'");
      const a = m[2].replace(/\\'/g, "'");
      add('qa', 'Q: ' + q + '\nA: ' + a, 'site-faq', { q, a });
    }
  }
}

// 3. Brain loop rounds from docs/brain-loop.md
const loopPath = path.join(root, 'docs', 'brain-loop.md');
if (fs.existsSync(loopPath)) {
  const md = fs.readFileSync(loopPath, 'utf8');
  const roundRe = /\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|/g;
  let m;
  while ((m = roundRe.exec(md)) !== null) {
    const num = m[1].trim();
    const focus = m[2].trim();
    const result = m[3].trim();
    if (/round/i.test(num)) continue;
    if (!/^\d+$/.test(num)) continue;
    add('rule', 'Brain loop round ' + num + ': ' + focus + ' -> ' + result, 'brain-loop', { round: Number(num), focus, result });
  }
  // waiting on ether line
  const waitMatch = md.match(/waiting on Ether[\s\S]*$/i);
  if (waitMatch) add('note', waitMatch[0].trim().slice(0, 500), 'brain-loop', {});
}

// 4. Doc sections from docs/*.md (title + first 400 chars per file)
const docsDir = path.join(root, 'docs');
if (fs.existsSync(docsDir)) {
  for (const f of fs.readdirSync(docsDir)) {
    if (!f.endsWith('.md')) continue;
    if (f === 'brain-loop.md') continue;
    const full = path.join(docsDir, f);
    let content = '';
    try { content = fs.readFileSync(full, 'utf8'); } catch (e) { continue; }
    const title = f.replace(/\.md$/, '');
    const snippet = content.replace(/\s+/g, ' ').trim().slice(0, 400);
    if (snippet) add('doc', title + ': ' + snippet, 'docs/' + f, { file: f });
  }
}

// Write JSONL
fs.mkdirSync(path.dirname(outPath), { recursive: true });
const lines = rows.map((r) => JSON.stringify(r));
fs.writeFileSync(outPath, lines.join('\n') + (lines.length ? '\n' : ''));

// Report counts by kind
const counts = {};
for (const r of rows) counts[r.kind] = (counts[r.kind] || 0) + 1;
console.log('Exported rows:', rows.length);
console.log('By kind:', JSON.stringify(counts));
console.log('Output:', outPath);
