import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { Code } from '../../components/Code';
import { useLanguage } from '../../lib/language';
import {
  KIND_LABEL,
  SCHEDULE_LABEL,
  active,
  firstFailure,
  iterations,
  kernelSource,
  nextRelease,
  rangeShort,
  rangeText,
  stateAt,
  windowCoef,
  type Coef,
  type Level,
  type Read,
  type Schedule,
  type Step,
  type Trace,
  type TreeNode,
  type ViolationKind,
} from '../../sim/ksblock';

// Chapter 11's drawing of a Kogge-Stone scan as rows of the shared buffer: the load on
// top, then what each iteration wrote, the way Figs. 11.2 and 11.4 draw it. Sections 11.2
// and 11.3 and the scene "Doubling strides" all draw with it. It only draws: rows, cells,
// adders and arrows come from src/sim/ksblock.ts through the two builders at the bottom.

export type CellState = 'plain' | 'final' | 'new' | 'bad' | 'stale' | 'empty' | 'carried';
export interface GridCell {
  value: number;
  coef: Coef;
  state: CellState;
}
export type Tone = 'plain' | 'hot' | 'bad' | 'tree' | 'faint';
export interface GridArrow {
  from: [number, number];
  to: [number, number];
  kind: 'add' | 'copy' | 'carry';
  tone: Tone;
}
export interface GridMark {
  row: number;
  pos: number;
  tone: 'read' | 'bad' | 'write' | 'tree';
}

const LW = 112; // label column
const TOP = 18; // position numbers
const CH = 34; // cell height
const GAP = 30; // between rows: room for the adders

const show = (v: number) => (Number.isNaN(v) ? '?' : String(v));
const STROKE: Record<Tone, string> = {
  plain: 'var(--ink-3)',
  hot: 'var(--ink)',
  bad: 'var(--fail)',
  tree: 'var(--ink)',
  faint: 'var(--rule)',
};
const WIDTH: Record<Tone, number> = { plain: 1, hot: 2, bad: 2.2, tree: 2.6, faint: 1 };

export function KsGrid({
  rows,
  labels,
  arrows = [],
  marks = [],
  cellW = 60,
  ranges = true,
  label,
  extra,
  extraHeight = 0,
}: {
  rows: (GridCell | null)[][];
  /** One or two lines per row, drawn left of it. */
  labels: [string, string?][];
  arrows?: GridArrow[];
  marks?: GridMark[];
  cellW?: number;
  /** Write under each value the inputs it counts. */
  ranges?: boolean;
  label: string;
  /** Drawn on top, in the same coordinates (for a scene's headline, say). */
  extra?: (geo: { x: (pos: number) => number; y: (row: number) => number; width: number; height: number }) => ReactNode;
  extraHeight?: number;
}) {
  const B = rows[0]?.length ?? 0;
  const width = LW + B * cellW + 8;
  const height = TOP + rows.length * (CH + GAP) - GAP + 8 + extraHeight;
  const x = (pos: number) => LW + pos * cellW;
  const y = (row: number) => TOP + row * (CH + GAP);
  const cx = (pos: number) => x(pos) + (cellW - 4) / 2;
  const adders = new Map<string, Tone>();
  for (const a of arrows)
    if (a.kind === 'add') {
      const key = `${a.to[0]}:${a.to[1]}`;
      const rank: Tone[] = ['faint', 'plain', 'hot', 'tree', 'bad'];
      const prev = adders.get(key);
      if (!prev || rank.indexOf(a.tone) > rank.indexOf(prev)) adders.set(key, a.tone);
    }
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={label}
      data-part="ks-grid"
      style={{ width: '100%', maxWidth: width, minWidth: Math.round(width * 0.78), display: 'block' }}
    >
      {Array.from({ length: B }, (_, pos) => (
        <text key={pos} x={cx(pos)} y={11} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink-3)' }}>
          {pos}
        </text>
      ))}
      {labels.map(([a, b], r) => (
        <g key={r}>
          <text x={4} y={y(r) + (b ? 14 : 21)} fontSize="11" fontWeight="600">{a}</text>
          {b ? <text x={4} y={y(r) + 28} fontSize="10" style={{ fill: 'var(--ink-2)' }}>{b}</text> : null}
        </g>
      ))}
      {arrows.map((a, i) => {
        const [r0, p0] = a.from;
        const [r1, p1] = a.to;
        const x1 = cx(p0);
        const y1 = y(r0) + CH;
        const x2 = cx(p1);
        const y2 = a.kind === 'add' ? y(r1) - 13 : y(r1);
        return (
          <line
            key={i}
            data-part="arrow"
            data-kind={a.kind}
            data-tone={a.tone}
            data-from={`${r0}:${p0}`}
            data-to={`${r1}:${p1}`}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={STROKE[a.tone]}
            strokeWidth={WIDTH[a.tone]}
            strokeDasharray={a.kind === 'copy' ? '4 3' : a.kind === 'carry' ? '1 3' : undefined}
          />
        );
      })}
      {[...adders].map(([key, tone]) => {
        const [r, p] = key.split(':').map(Number);
        return (
          <g key={key} data-part="adder" data-row={r} data-pos={p}>
            <line x1={cx(p)} y1={y(r) - 7} x2={cx(p)} y2={y(r)} stroke={STROKE[tone]} strokeWidth={WIDTH[tone]} />
            <circle cx={cx(p)} cy={y(r) - 13} r={6} fill="var(--page)" stroke={STROKE[tone]} strokeWidth={WIDTH[tone]} />
            <text x={cx(p)} y={y(r) - 9.5} fontSize="10" textAnchor="middle" style={{ fill: STROKE[tone] }}>+</text>
          </g>
        );
      })}
      {rows.map((row, r) =>
        row.map((c, pos) => {
          if (!c) return null;
          const st = c.state;
          const fill = st === 'final' ? 'var(--shared-wash)' : st === 'bad' ? 'var(--fail-wash)' : st === 'empty' ? 'transparent' : 'var(--cell)';
          const stroke = st === 'bad' ? 'var(--fail)' : st === 'empty' || st === 'stale' || st === 'carried' ? 'var(--ink-3)' : st === 'new' ? 'var(--ink)' : 'var(--shared)';
          const muted = st === 'carried' || st === 'stale';
          return (
            <g key={`${r}:${pos}`} data-part="cell" data-row={r} data-pos={pos} data-state={st} data-value={show(c.value)} data-range={rangeShort(c.coef)}>
              <rect
                x={x(pos)}
                y={y(r)}
                width={cellW - 4}
                height={CH}
                rx={2}
                fill={fill}
                stroke={stroke}
                strokeWidth={st === 'new' ? 2 : 1}
                strokeDasharray={st === 'empty' || st === 'stale' || st === 'carried' ? '3 2' : undefined}
              />
              {st === 'empty' ? null : (
                <>
                  <text x={cx(pos)} y={y(r) + (ranges ? 14 : 21)} fontSize="12" fontWeight={st === 'final' ? 650 : 500} textAnchor="middle"
                    style={{ fill: st === 'bad' ? 'var(--fail)' : muted ? 'var(--ink-3)' : 'var(--ink)' }}>
                    {show(c.value)}
                  </text>
                  {ranges ? (
                    <text x={cx(pos)} y={y(r) + 27} fontSize={rangeShort(c.coef).length > 9 ? 7.5 : 8.5} textAnchor="middle"
                      style={{ fill: st === 'bad' ? 'var(--fail)' : 'var(--ink-2)' }}>
                      {rangeShort(c.coef)}
                    </text>
                  ) : null}
                </>
              )}
            </g>
          );
        }),
      )}
      {marks.map((m, i) => (
        <rect
          key={i}
          data-part="mark"
          data-tone={m.tone}
          data-row={m.row}
          data-pos={m.pos}
          x={x(m.pos) - 3}
          y={y(m.row) - 3}
          width={cellW + 2}
          height={CH + 6}
          rx={4}
          fill="none"
          stroke={m.tone === 'bad' ? 'var(--fail)' : 'var(--ink)'}
          strokeWidth={m.tone === 'tree' ? 1.6 : 2.4}
          strokeDasharray={m.tone === 'write' ? '5 3' : undefined}
        />
      ))}
      {extra ? extra({ x: cx, y, width, height }) : null}
    </svg>
  );
}

// ---------------------------------------------------------------- builders
const isWindowFinal = (c: Coef, pos: number, B: number) => !!c && c.every((v, k) => v === (k <= pos ? 1 : 0)) && c.length === B;
const sameCoef = (a: Coef, b: Coef) => !!a && !!b && a.every((v, k) => v === b[k]);
type Translate = (english: string, vietnamese: string) => string;
const english: Translate = (text) => text;
const VI_SCHEDULE_LABEL: Record<Schedule, string> = {
  lockstep: 'mọi luồng chạy đồng nhịp',
  'in-order': 'mỗi luồng chạy hết mức có thể, bắt đầu từ luồng 0',
  reversed: 'mỗi luồng chạy hết mức có thể, bắt đầu từ luồng cuối',
  shuffled: 'xen kẽ ngẫu nhiên',
  'book-race': 'tranh chấp trong sách, luồng 4 chạy trước ở bước nhảy 2',
};
const VI_KIND_LABEL: Record<ViolationKind, string> = {
  'read-before-write': 'đọc trước khi ghi',
  'overwritten-before-read': 'bị ghi đè trước khi đọc',
  'missing-copy': 'thiếu lượt sao chép',
};
export const scheduleLabel = (s: Schedule, t: Translate) => t(SCHEDULE_LABEL[s], VI_SCHEDULE_LABEL[s]);
export const violationLabel = (kind: ViolationKind, t: Translate) => t(KIND_LABEL[kind], VI_KIND_LABEL[kind]);

/** Fig. 11.2 for the levels shown so far: every position in lockstep. */
export function fromLevels(
  lv: Level[],
  upto: number,
  opts: { tree?: { nodes: TreeNode[]; edges: [TreeNode, TreeNode][] }; hot?: number; carries?: boolean } = {},
  t: Translate = english,
): { rows: (GridCell | null)[][]; labels: [string, string?][]; arrows: GridArrow[]; marks: GridMark[] } {
  const B = lv[0].values.length;
  const rows = lv.slice(0, upto + 1).map((l, r) =>
    l.values.map((value, pos): GridCell => {
      const coef = l.coef[pos];
      const fin = isWindowFinal(coef, pos, B);
      return { value, coef, state: fin ? 'final' : r > 0 && r === opts.hot && l.added[pos] ? 'new' : 'plain' };
    }),
  );
  const inTree = (r: number, p: number) => !!opts.tree?.edges.some(([a, b]) => b.level === r && b.pos === p && a.level === r - 1);
  const treeEdge = (a: [number, number], b: [number, number]) => !!opts.tree?.edges.some(([u, v]) => u.level === a[0] && u.pos === a[1] && v.level === b[0] && v.pos === b[1]);
  const arrows: GridArrow[] = [];
  for (let r = 1; r <= upto; r++) {
    const l = lv[r];
    const stride = l.stride!;
    for (let pos = 0; pos < B; pos++) {
      const tone = (from: [number, number]): Tone => (treeEdge(from, [r, pos]) ? 'tree' : r === opts.hot ? 'hot' : 'plain');
      if (l.added[pos]) {
        arrows.push({ from: [r - 1, pos], to: [r, pos], kind: 'add', tone: tone([r - 1, pos]) });
        arrows.push({ from: [r - 1, pos - stride], to: [r, pos], kind: 'add', tone: tone([r - 1, pos - stride]) });
      } else if (opts.carries !== false) arrows.push({ from: [r - 1, pos], to: [r, pos], kind: 'carry', tone: inTree(r, pos) ? 'tree' : 'faint' });
    }
  }
  const marks: GridMark[] = (opts.tree?.nodes ?? []).filter((n) => n.level > 0 && n.level <= upto).map((n) => ({ row: n.level, pos: n.pos, tone: 'tree' as const }));
  const labels: [string, string?][] = lv.slice(0, upto + 1).map((l) => (
    l.stride === null ? [t('input', 'đầu vào')] : [
      t(`stride ${l.stride}`, `bước nhảy ${l.stride}`),
      t(`${B - l.stride} additions`, `${B - l.stride} phép cộng`),
    ]
  ));
  return { rows, labels, arrows, marks };
}

/**
 * What each iteration of a thread-level run has written so far, as rows (Fig. 11.4 for two
 * buffers), with the arrows of every finished addition or copy and the marks of the
 * current step. Reads that found the wrong write draw their arrow from where the value
 * really came from, in red.
 */
export function fromTrace(trace: Trace, n: number, t: Translate = english): { rows: (GridCell | null)[][]; labels: [string, string?][]; arrows: GridArrow[]; marks: GridMark[] } {
  const { cfg } = trace;
  const B = cfg.threads;
  const L = iterations(B);
  const st = stateAt(trace, n);
  const dbl = cfg.kind === 'double';
  const rows: (GridCell | null)[][] = [];
  for (let r = 0; r <= L; r++) {
    rows.push(
      Array.from({ length: B }, (_, pos): GridCell => {
        const s = st.rows[r][pos];
        if (s) {
          const right = sameCoef(s.coef, windowCoef(pos, r, B));
          return { value: s.value, coef: s.coef, state: !right ? 'bad' : isWindowFinal(s.coef, pos, B) ? 'final' : 'plain' };
        }
        if (r === 0) return { value: NaN, coef: null, state: 'empty' };
        const idle = !active(pos, r - 1);
        const th = st.threads[pos];
        const passed = th.done || th.iter > r - 1 || (th.iter === r - 1 && (th.last === 'swap' || th.last === 'barrier2'));
        if (!dbl && idle) {
          const above = rows[r - 1][pos];
          return above && above.state !== 'empty' ? { value: above.value, coef: above.coef, state: 'carried' } : { value: NaN, coef: null, state: 'empty' };
        }
        if (dbl && idle && !cfg.copy && passed) {
          const old = r >= 2 ? rows[r - 2][pos] : null;
          return old && old.state !== 'empty' ? { value: old.value, coef: old.coef, state: 'stale' } : { value: NaN, coef: null, state: 'stale' };
        }
        return { value: NaN, coef: null, state: 'empty' };
      }),
    );
  }
  const arrows: GridArrow[] = [];
  const steps = trace.steps.slice(0, Math.min(n, trace.steps.length));
  const lastRead = new Map<number, typeof steps[number]>();
  steps.forEach((s, i) => {
    if (s.thread < 0) return;
    if (s.op === 'read') lastRead.set(s.thread, s);
    const src = s.op === 'write' ? lastRead.get(s.thread) : s.op === 'add' || s.op === 'copy' ? s : undefined;
    if (!s.write || !src?.reads || s.op === 'load') return;
    const current = i === steps.length - 1;
    for (const rd of src.reads) {
      if (rd.found === null) continue;
      arrows.push({
        from: [rd.found + 1, rd.slot],
        to: [s.write.iter + 1, s.write.slot],
        kind: s.op === 'copy' ? 'copy' : 'add',
        tone: !rd.ok ? 'bad' : current ? 'hot' : 'plain',
      });
    }
  });
  const marks: GridMark[] = [];
  const cur = steps[steps.length - 1];
  if (cur && cur.thread >= 0) {
    for (const rd of cur.reads ?? []) {
      if (rd.found !== null) marks.push({ row: rd.found + 1, pos: rd.slot, tone: rd.ok ? 'read' : 'bad' });
      else marks.push({ row: rd.expected + 1, pos: rd.slot, tone: 'bad' });
    }
    if (cur.write) marks.push({ row: cur.write.iter + 1, pos: cur.write.slot, tone: 'write' });
  }
  const labels: [string, string?][] = Array.from({ length: L + 1 }, (_, r) => {
    if (!dbl) return r === 0 ? ['buffer_s', t('after the load', 'sau lượt nạp')]
      : ['buffer_s', t(`after stride ${2 ** (r - 1)}`, `sau bước nhảy ${2 ** (r - 1)}`)];
    if (r === 0) return ['buffer1_s', t('the load', 'lượt nạp')];
    return [`buffer${(r % 2) + 1}_s`, t(`iteration ${r - 1} wrote`, `lượt ${r - 1} đã ghi`)];
  });
  return { rows, labels, arrows, marks };
}

// ---------------------------------------------------------------- a thread-level stepper
const val = (v: number, t: Translate) => (Number.isNaN(v) ? t('garbage', 'giá trị rác') : String(v));
const carried = (r: Read, t: Translate) => `${val(r.value, t)} (${r.coef ? rangeText(r.coef, true) : t('garbage', 'giá trị rác')})`;
const bufferName = (trace: Trace, b: number) => (trace.cfg.kind === 'double' ? `buffer${b + 1}_s` : 'buffer_s');

/** One sentence saying what a step did. */
export function describeStep(s: Step, trace: Trace, t: Translate = english): string {
  const { cfg } = trace;
  const buf = (b: number) => bufferName(trace, b);
  const stride = 2 ** s.iter;
  if (s.thread < 0) {
    if (cfg.kind === 'double')
      return s.iter === 0
        ? t('The barrier opens: every thread has loaded its element into buffer1_s, so iteration 0 may read them.',
          'Qua hàng rào, mọi luồng đã nạp phần tử vào buffer1_s, nên vòng 0 có thể đọc.')
        : t(`The barrier opens: every thread has written its iteration-${s.iter - 1} value, so iteration ${s.iter} may read them.`,
          `Qua hàng rào, mọi luồng đã ghi giá trị của vòng ${s.iter - 1}, nên vòng ${s.iter} có thể đọc.`);
    return s.barrier === 1
      ? t(`Barrier 1 opens: every thread has arrived, so every write before it is done and iteration ${s.iter} (stride ${stride}) may read.`,
        `Mọi luồng đã tới hàng rào 1. Các lượt ghi trước đó đã xong và vòng ${s.iter} (bước nhảy ${stride}) có thể đọc.`)
      : t(`Barrier 2 opens: every read of iteration ${s.iter} is done, so it is now safe to overwrite buffer_s.`,
        `Qua hàng rào 2, mọi lượt đọc của vòng ${s.iter} đã xong, nên có thể ghi đè buffer_s.`);
  }
  const thread = t(`Thread ${s.thread}`, `Luồng ${s.thread}`);
  switch (s.op) {
    case 'load': {
      const value = s.write!.coef!.some(Boolean) ? `x${s.thread} = ${s.write!.value}` : t('the identity 0', 'phần tử trung hòa 0');
      return t(`${thread} loads ${value} into ${buf(0)}[${s.thread}].`, `${thread} nạp ${value} vào ${buf(0)}[${s.thread}].`);
    }
    case 'barrier1':
      return cfg.kind === 'double'
        ? t(`${thread} reaches the barrier of iteration ${s.iter} and waits for the whole block.`, `${thread} đến hàng rào ở vòng ${s.iter} và chờ cả khối.`)
        : t(`${thread} reaches barrier 1 of iteration ${s.iter} (stride ${stride}) and waits.`, `${thread} đến hàng rào 1 của vòng ${s.iter} (bước nhảy ${stride}) và chờ.`);
    case 'barrier2':
      return cfg.temp
        ? t(`${thread} reaches barrier 2 of iteration ${s.iter} and waits until every thread has read.`, `${thread} đến hàng rào 2 của vòng ${s.iter} và chờ mọi luồng đọc xong.`)
        : t(`${thread} reaches the barrier after its store, iteration ${s.iter}, and waits.`, `${thread} ghi xong ở vòng ${s.iter}, đến hàng rào rồi chờ.`);
    case 'read': {
      const [a, b] = s.reads!;
      const sum = val(a.value + b.value, t);
      const lhs = `buffer_s[${s.thread}]`;
      const rhs = `buffer_s[${s.thread - stride}]`;
      const x = carried(a, t);
      const y = carried(b, t);
      return cfg.temp
        ? t(`${thread}, stride ${stride}: temp = ${lhs} + ${rhs} = ${x} + ${y} = ${sum}.`, `${thread}, bước nhảy ${stride}: temp = ${lhs} + ${rhs} = ${x} + ${y} = ${sum}.`)
        : t(`${thread}, stride ${stride}: loads ${lhs} = ${x} and ${rhs} = ${y} for its +=.`, `${thread}, bước nhảy ${stride}: nạp ${lhs} = ${x} và ${rhs} = ${y} cho phép +=.`);
    }
    case 'write': {
      const value = `${val(s.write!.value, t)} (${rangeText(s.write!.coef, true)})`;
      const dest = `buffer_s[${s.thread}]`;
      return cfg.temp
        ? t(`${thread} stores temp = ${value} into ${dest}.`, `${thread} ghi temp = ${value} vào ${dest}.`)
        : t(`${thread} finishes its +=: ${dest} = ${value}.`, `${thread} hoàn tất phép +=: ${dest} = ${value}.`);
    }
    case 'add': {
      const [a, b] = s.reads!;
      const expr = `${buf(s.write!.buf)}[${s.thread}] = ${buf(a.buf)}[${s.thread}] + ${buf(b.buf)}[${s.thread - stride}] = ${carried(a, t)} + ${carried(b, t)} = ${val(s.write!.value, t)}.`;
      return t(`${thread}, stride ${stride}: ${expr}`, `${thread}, bước nhảy ${stride}: ${expr}`);
    }
    case 'copy':
      return t(`${thread} is idle at stride ${stride}, so it copies ${carried(s.reads![0], t)} from ${buf(s.reads![0].buf)} to ${buf(s.write!.buf)}.`,
        `${thread} không cộng ở bước nhảy ${stride}, nên sao chép ${carried(s.reads![0], t)} từ ${buf(s.reads![0].buf)} sang ${buf(s.write!.buf)}.`);
    case 'swap':
      return t(`${thread} swaps its pointers: inBuffer_s is now ${buf(s.pointers!.inBuf)}, outBuffer_s ${buf(s.pointers!.outBuf)}.`,
        `${thread} đổi con trỏ: inBuffer_s trỏ tới ${buf(s.pointers!.inBuf)}, outBuffer_s trỏ tới ${buf(s.pointers!.outBuf)}.`);
    case 'store': {
      const slot = `${buf(s.reads![0].buf)}[${s.thread}]`;
      const src = cfg.kind === 'double' ? t(`inBuffer_s[${s.thread}], that is ${slot}`, `inBuffer_s[${s.thread}], tức ${slot}`) : slot;
      return t(`${thread} writes ${src} = ${carried(s.reads![0], t)} to output[${s.thread}].`,
        `${thread} ghi ${src} = ${carried(s.reads![0], t)} vào output[${s.thread}].`);
    }
    default:
      return '';
  }
}

const OP_WORD: Record<string, string> = {
  load: 'loaded', barrier1: 'past barrier 1', barrier2: 'past barrier 2', read: 'has read', write: 'has stored',
  add: 'has added', copy: 'has copied', swap: 'has swapped', store: 'finished',
};
const VI_OP_WORD: Record<string, string> = {
  load: 'đã nạp', barrier1: 'đã qua hàng rào 1', barrier2: 'đã qua hàng rào 2', read: 'đã đọc', write: 'đã ghi',
  add: 'đã cộng', copy: 'đã sao chép', swap: 'đã đổi con trỏ', store: 'hoàn tất',
};

function describeViolation(s: Step, trace: Trace, t: Translate): string {
  const v = s.violation!;
  const read = s.reads?.find((read) => !read.ok && read.buf === v.buf && read.slot === v.slot);
  if (!read) return t(v.message, `Luồng ${v.thread} đọc sai giá trị ở ô ${v.slot} của ${bufferName(trace, v.buf)}`);
  const where = `ô ${v.slot} của ${bufferName(trace, v.buf)}`;
  const found = read.found === null ? 'một ô chưa từng được ghi' : rangeText(read.coef, true);
  switch (v.kind) {
    case 'overwritten-before-read': {
      const expected = rangeText(windowCoef(v.slot, read.expected + 1, trace.cfg.threads), true);
      return t(v.message, `luồng ${v.thread} cần ${expected} từ ${where}, nhưng luồng ${v.slot} đã ghi đè ô bằng ${found}`);
    }
    case 'missing-copy': {
      const old = read.found === null ? found : `${found}, còn lại từ vòng ${read.found}`;
      return t(v.message, `luồng ${v.thread} đọc ${where}. Luồng ${v.slot} không cộng ở vòng ${read.expected} và không sao chép giá trị sang, nên lượt đọc nhận ${old}`);
    }
    case 'read-before-write': {
      const expected = read.expected < 0 ? `x${v.slot} (lượt nạp)` : `giá trị của vòng ${read.expected}`;
      return t(v.message, `luồng ${v.thread} đọc ${where} trước khi luồng ${v.slot} ghi ${expected}, nên nhận ${found}`);
    }
  }
}

/**
 * Step through one run thread by thread: buttons, narration, the kernel with the current
 * line marked, the buffer drawn as rows, the threads, and the outcome. `trace` comes from
 * ksblock.run; a new trace starts again from step 0.
 */
export function TraceView({ trace, codeLabel = 'CUDA' }: { trace: Trace; codeLabel?: string }) {
  const { t } = useLanguage();
  const [n, setN] = useState(0);
  const [playing, setPlaying] = useState(false);
  const total = trace.steps.length;
  const at = Math.min(n, total);
  useEffect(() => {
    setN(0);
    setPlaying(false);
  }, [trace]);
  useEffect(() => {
    if (!playing) return;
    if (at >= total) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setN((x) => x + 1), 380);
    return () => window.clearTimeout(id);
  }, [playing, at, total]);
  const st = useMemo(() => stateAt(trace, at), [trace, at]);
  const grid = fromTrace(trace, at, t);
  const src = useMemo(() => kernelSource(trace.cfg), [trace.cfg]);
  const cur: Step | undefined = at > 0 ? trace.steps[at - 1] : undefined;
  const bad = firstFailure(trace);
  const dbl = trace.cfg.kind === 'double';
  const lines = cur && cur.thread >= 0 ? src.line[cur.op as keyof typeof src.line] ?? [] : cur ? (src.line.barrier1 ?? src.line.barrier2 ?? []) : [];
  const done = at >= total;
  const doing = (thread: number) => {
    const th = st.threads[thread];
    if (th.done) return t('finished', 'hoàn tất');
    if (th.waiting) return dbl ? t('waiting at the barrier', 'đang chờ ở hàng rào')
      : t(`waiting at barrier ${th.waiting}`, `đang chờ ở hàng rào ${th.waiting}`);
    if (!th.last) return t('not started', 'chưa bắt đầu');
    return th.iter < 0 ? t('loaded its element', 'đã nạp phần tử')
      : t(`iteration ${th.iter}: ${OP_WORD[th.last]}`, `vòng ${th.iter}: ${VI_OP_WORD[th.last]}`);
  };
  return (
    <div data-part="trace-view" data-schedule={trace.schedule}>
      <div className="row" style={{ marginBottom: '0.8rem' }}>
        <button onClick={() => { setPlaying(false); setN(0); }} disabled={at === 0}>{t('Restart', 'Làm lại')}</button>
        <button onClick={() => { setPlaying(false); setN(at - 1); }} disabled={at === 0}>{t('Back', 'Lùi')}</button>
        <button className="primary" onClick={() => { setPlaying(false); setN(at + 1); }} disabled={done}>{t('Step', 'Từng bước')}</button>
        <button onClick={() => { setPlaying(false); setN(nextRelease(trace, at)); }} disabled={done}>{t('Run to next barrier', 'Đến hàng rào tiếp theo')}</button>
        <button onClick={() => setPlaying(!playing)} disabled={done}>{playing ? t('Pause', 'Tạm dừng') : t('Play', 'Chạy')}</button>
        <button onClick={() => { setPlaying(false); setN(total); }} disabled={done}>{t('Run to the end', 'Chạy đến cuối')}</button>
        {bad ? <button onClick={() => { setPlaying(false); setN(bad); }}>{t('Go to the first failure', 'Đến lỗi đầu tiên')}</button> : null}
        <span className="muted" aria-live="polite" data-readout="step">{t(`step ${at} of ${total}`, `bước ${at} trên ${total}`)}</span>
      </div>
      <div className={'narrate' + (cur?.violation ? ' bad' : '')} role="status" style={{ marginBottom: '0.9rem' }} data-readout="narrate">
        {cur ? (
          <>
            {describeStep(cur, trace, t)}
            {cur.violation ? (
              <>
                <br />
                <b className="t-fail">{t('Failure', 'Lỗi')} ({violationLabel(cur.violation.kind, t)}): {describeViolation(cur, trace, t)}.</b>
              </>
            ) : null}
          </>
        ) : (
          t(`Nothing has run yet. ${trace.cfg.threads} threads, one per element, scan x0 to x${trace.cfg.threads - 1}. Press Step.`,
            `Chưa chạy bước nào. ${trace.cfg.threads} luồng quét từ x0 đến x${trace.cfg.threads - 1}, mỗi luồng một phần tử. Bấm Từng bước.`)
        )}
      </div>
      <div style={{ overflowX: 'auto' }}>
        <KsGrid rows={grid.rows} labels={grid.labels} arrows={grid.arrows} marks={grid.marks} cellW={72}
          label={dbl ? t('The two buffers, one row per iteration', 'Hai bộ đệm, mỗi vòng một hàng')
            : t('buffer_s, one row per iteration', 'buffer_s, mỗi vòng một hàng')} />
      </div>
      <p className="muted" style={{ margin: '0.4rem 0 0.9rem' }}>
        {t('Each row is what one iteration wrote; dashed cells were left as they were. Under every value: the inputs it counts. A heavy outline marks what the current step reads, a dashed one what it writes; red means not the value intended.',
          'Mỗi hàng cho thấy giá trị được ghi trong một vòng. Các ô nét đứt giữ giá trị cũ. Dưới mỗi giá trị là các đầu vào được tính vào nó. Viền đậm đánh dấu ô bước hiện tại đọc, viền đứt đánh dấu ô được ghi và màu đỏ báo giá trị sai.')}
      </p>
      {done ? (
        <p style={{ margin: '0 0 0.9rem' }} data-readout="outcome" data-correct={trace.correct ? '1' : '0'}>
          {trace.correct ? (
            <span className="chip ok">{t('output correct', 'đầu ra đúng')}</span>
          ) : (
            <span className="chip fail">{t(`${trace.wrong.length} of ${trace.cfg.threads} outputs wrong`, `${trace.wrong.length} trên ${trace.cfg.threads} đầu ra sai`)}</span>
          )}{' '}
          {trace.correct
            ? `output = ${trace.output.join(' ')}`
            : `${t(trace.wrong.length > 1 ? 'positions' : 'position', 'vị trí')} ${trace.wrong.join(', ')}: ` + trace.wrong.map((i) => {
              const actual = `${val(trace.output[i], t)}${trace.outputCoef[i] ? ` (${rangeText(trace.outputCoef[i])})` : ''}`;
              return t(`${actual} instead of ${trace.reference[i]}`, `${actual} (đúng là ${trace.reference[i]})`);
            }).join('; ')}
        </p>
      ) : null}
      <div className="cols" style={{ gridTemplateColumns: 'minmax(0, 7fr) minmax(0, 4fr)' }}>
        <div style={{ minWidth: 0 }}>
          <Code tabs={[{ label: codeLabel, code: src.code }]} highlight={lines} />
        </div>
        <div style={{ minWidth: 0 }}>
          <table className="threads" aria-label={t('Threads of the block', 'Các luồng của khối')}>
            <thead>
              <tr><th>{t('thread', 'luồng')}</th><th>{t('doing', 'thao tác')}</th>{dbl ? <th>{t('in / out buffer', 'bộ đệm vào / ra')}</th> : <th>temp</th>}</tr>
            </thead>
            <tbody>
              {st.threads.map((th, thread) => (
                <tr key={thread} className={cur?.thread === thread ? 'cur' : ''}>
                  <td>{thread}</td>
                  <td>{doing(thread)}</td>
                  {dbl ? (
                    <td>{th.inBuf + 1} / {th.outBuf + 1}</td>
                  ) : (
                    <td className="t-reg">{th.temp ? `${val(th.temp.value, t)} (${rangeShort(th.temp.coef)})` : ''}</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
