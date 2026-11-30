import { useLanguage } from '../../lib/language';
import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { SceneReadout, useNarrow } from './sceneText';
import {
  FIG49,
  STRAIGHT_LINE,
  fig410Trips,
  ifElse,
  loop,
  maskBelow,
  run,
  straightLine,
  type Issue,
  type Trace,
} from '../../sim/divergence';

// "A warp at a branch": one warp of the book's 32 lanes, one row per instruction
// issued, time running down the page. Every row is an Issue from src/sim/divergence.ts,
// the model the divergence simulator runs on. Seven beats, one narration clip each
// (content/ch04/narration/warp-branch-N.txt).
const W = FIG49.width;
const T = FIG49.threshold;
const COST = 3; // instructions in A and in B

const CELL = 14;
const X0 = 150; // left edge of lane 0
const Y0 = 56; // top of the first row
const ROW = 22;
const VIEW_W = 720;
const VIEW_H = 348;
/** On a narrow screen the counters and the headline move out of the drawing, which ends below the last row. */
const VIEW_H_NARROW = 248;

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
/** How many of n things have appeared when the reveal runs from a to b. */
const shown = (p: number, a: number, b: number, n: number) => Math.min(n, Math.floor(ramp(p, a, b) * n + 1e-9));

const STRAIGHT = run(straightLine(W));
const SPLIT = maskBelow(W, T);
const BRANCH = run(ifElse(W, SPLIT, COST, COST, 'threadIdx.x < 24'));
const MIXED = run(ifElse(W, SPLIT, COST, COST, 'threadIdx.x < 24'), 'interleaved');
const TRIPS = fig410Trips(W);
const LOOP = run(loop(W, TRIPS));

type Translate = ReturnType<typeof useLanguage>['t'];
const rowLabel = (x: Issue, t: Translate): string =>
  x.part === 'A' ? t(`A, instruction ${x.k + 1}`, `A, lệnh ${x.k + 1}`) : x.part === 'B' ? t(`B, instruction ${x.k + 1}`, `B, lệnh ${x.k + 1}`) : x.part === 'body' ? t(`iteration ${x.iter! + 1}`, `lượt lặp ${x.iter! + 1}`) : x.label;

interface Frame {
  /** Rows drawn, oldest first. */
  rows: Issue[];
  /** Labels to use instead of rowLabel, by row. */
  labels?: string[];
  /** Letters or numbers written above each lane: what each thread wants. */
  wants?: (string | number)[];
  wantsLabel?: string;
  /** Draw a mark between lanes T-1 and T. */
  threshold?: number;
  /** A warp barrier drawn before the row with this index. */
  barrierBefore?: number;
  headline?: ReactNode;
  /** Lines of plain text on the right of the footer. */
  side?: string[];
  counters?: { label: string; value: string }[];
}

const VI_COUNTERS: Record<string, string> = {
  'instructions fetched': 'lệnh đã nạp',
  'lane-operations done': 'phép tính trên lane',
  'warp-steps spent': 'bước của warp đã dùng',
  'a uniform warp needs': 'số bước của warp đồng nhất',
  'lanes left waiting': 'lane phải chờ',
  'iterations run': 'lượt lặp đã chạy',
  'warp-steps for A and B': 'số bước của warp cho A và B',
};

function Stage(f: Frame) {
  const { t } = useLanguage();
  const narrow = useNarrow();
  const laneX = (i: number) => X0 + i * CELL;
  let y = Y0;
  const rowY: number[] = [];
  f.rows.forEach((_, i) => {
    if (f.barrierBefore === i) y += 18;
    rowY.push(y);
    y += ROW;
  });
  const last = f.rows.length - 1;
  return (
    <>
      <svg viewBox={`0 0 ${VIEW_W} ${narrow ? VIEW_H_NARROW : VIEW_H}`} role="img" aria-label={t('Animation of one warp executing instructions, one row per instruction', 'Hoạt ảnh một warp thực thi các lệnh, mỗi lệnh một hàng')} style={{ width: '100%', maxWidth: VIEW_W, display: 'block' }}>
        <defs>
          <pattern id="wb-wait" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="5" stroke="var(--ink-3)" strokeWidth="1.2" />
          </pattern>
        </defs>
        <text x={X0} y={18} fontSize="12" fontWeight="600">{t(`one warp: ${W} lanes, each a thread with its own registers`, `một warp: ${W} lane, mỗi lane một luồng có thanh ghi riêng`)}</text>
        <text x={X0 - 8} y={34} fontSize="10.5" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>{t('instruction issued', 'lệnh đã phát')}</text>
        {[0, 8, 16, 24, 31].map((i) => (
          <text key={i} x={laneX(i) + CELL / 2 - 1} y={34} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{i}</text>
        ))}
        {f.wants ? (
          <g data-wants={f.wants.join(' ')}>
            <text x={X0 - 8} y={48} fontSize="10.5" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>{f.wantsLabel}</text>
            {f.wants.map((w, i) => (
              <text key={i} x={laneX(i) + CELL / 2 - 1} y={48} fontSize="10" textAnchor="middle" fontWeight="600">{w}</text>
            ))}
          </g>
        ) : null}
        {f.threshold != null && f.threshold > 0 && f.threshold < W ? (
          <line data-threshold={f.threshold} x1={laneX(f.threshold) - 1} x2={laneX(f.threshold) - 1} y1={38} y2={Math.max(Y0 + ROW, y) - 4} stroke="var(--ink)" strokeWidth="1.5" strokeDasharray="4 3" />
        ) : null}
        {f.rows.map((r, i) => (
          <g key={i} data-row={i} data-count={r.count} data-part={r.part}>
            <text x={X0 - 8} y={rowY[i] + 12} fontSize="11.5" textAnchor="end" fontWeight={i === last ? 650 : 400}
              style={{ fill: i === last ? 'var(--ink)' : 'var(--ink-2)' }}>
              {i === last ? '▸ ' : ''}{f.labels?.[i] ?? rowLabel(r, t)}
            </text>
            {r.active.map((on, l) => (
              <g key={l}>
                <rect x={laneX(l)} y={rowY[i]} width={CELL - 2} height={ROW - 6} rx="1.5"
                  fill={on ? (r.part === 'B' ? 'var(--ink-2)' : 'var(--ink)') : 'var(--cell)'} stroke={on ? 'none' : 'var(--rule)'} />
                {on ? null : <rect x={laneX(l)} y={rowY[i]} width={CELL - 2} height={ROW - 6} rx="1.5" fill="url(#wb-wait)" />}
              </g>
            ))}
            <text x={laneX(W) + 8} y={rowY[i] + 12} fontSize="11" style={{ fill: 'var(--ink-2)' }}>
              {r.count === W
                ? t(`all ${W}`, `cả ${W} lane`)
                : t(`${r.count} run, ${W - r.count} wait`, `${r.count} chạy, ${W - r.count} chờ`)}
            </text>
          </g>
        ))}
        {f.barrierBefore != null && f.barrierBefore <= last ? (
          <g data-barrier={f.barrierBefore}>
            <rect x={X0} y={rowY[f.barrierBefore] - 17} width={W * CELL - 2} height={13} rx="2" fill="var(--ink)" />
            <text x={X0 + (W * CELL) / 2} y={rowY[f.barrierBefore] - 7} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--page)' }}>
              {t('warp barrier: every lane arrives before any goes on', 'hàng rào warp: mọi lane phải tới trước khi bất kỳ lane nào tiếp tục')}
            </text>
          </g>
        ) : null}
        {narrow ? null : (
          <>
            {f.counters?.map((c, i) => (
              <g key={c.label} data-counter={c.label}>
                <text x={12} y={282 + i * 18} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{t(c.label, VI_COUNTERS[c.label])}</text>
                <text x={X0 + 60} y={282 + i * 18} fontSize="12.5" fontWeight="650" data-value="">{c.value}</text>
              </g>
            ))}
            {f.side?.map((s, i) => (
              <text key={i} x={X0 + 190} y={282 + i * 18} fontSize="12" data-side="">{s}</text>
            ))}
            {f.headline ? <text x={12} y={338} fontSize="13" fontWeight="600" data-headline="">{f.headline}</text> : null}
          </>
        )}
      </svg>
      {narrow ? <SceneReadout headline={f.headline} items={f.counters?.map((c) => ({ ...c, label: t(c.label, VI_COUNTERS[c.label]) }))} notes={f.side} /> : null}
    </>
  );
}

/** The usual counters of a trace cut after its first n rows. */
const counters = (rows: Issue[], t: Translate) => {
  const useful = rows.reduce((a, r) => a + r.count, 0);
  return [
    { label: 'warp-steps spent', value: String(rows.length) },
    { label: 'lanes left waiting', value: t(`${rows.length * W - useful} lane-steps`, `${rows.length * W - useful} bước-lane`) },
  ];
};

const WANTS = SPLIT.map((a) => (a ? 'A' : 'B'));
const condRow = BRANCH.issues.slice(0, 1);
const aRows = BRANCH.issues.filter((x) => x.part === 'A');
const bRows = BRANCH.issues.filter((x) => x.part === 'B');
const cRow = BRANCH.issues.slice(-1);

const beats = (translate: Translate): Beat[] => [
  {
    clip: 'warp-branch-1',
    label: 'In step',
    vietnamese: {
      label: 'Cùng nhịp',
      caption: 'Đây là một warp. Trong sách, nó có ba mươi hai luồng, được vẽ thành ba mươi hai lane. Phần cứng nạp một lệnh và mọi lane cùng thực thi, mỗi lane dùng dữ liệu riêng. Rồi đến lệnh tiếp theo. Mỗi lần nạp, mọi lane cùng thực thi.',
    },
    draw: (p) => {
      const n = Math.max(1, shown(p, 0.08, 0.8, STRAIGHT.issues.length));
      const rows = STRAIGHT.issues.slice(0, n);
      return (
        <Stage rows={rows} labels={STRAIGHT_LINE.map((x) => x.text)}
          counters={[{ label: 'instructions fetched', value: String(n) }, { label: 'lane-operations done', value: String(rows.reduce((a, r) => a + r.count, 0)) }]}
          headline={translate(`${n} ${n === 1 ? 'fetch' : 'fetches'}, each executed by all ${W} lanes`, `${n} lần nạp lệnh, mỗi lệnh được cả ${W} lane thực thi`)} />
      );
    },
  },
  {
    clip: 'warp-branch-2',
    label: 'The split',
    vietnamese: {
      label: 'Chia nhánh',
      caption: 'Warp gặp một nhánh. Mỗi luồng kiểm tra chỉ số của mình có nhỏ hơn hai mươi bốn không. Hai mươi bốn lane đầu chọn nhánh A. Tám lane cuối chọn nhánh B. Các luồng cần lệnh khác nhau, trong khi phần cứng chỉ có một luồng lệnh cho warp.',
    },
    draw: (p) => (
      <Stage rows={condRow} labels={[translate('test: threadIdx.x < 24', 'xét: threadIdx.x < 24')]} wants={p > 0.34 ? WANTS : undefined} wantsLabel={translate('wants', 'chọn')}
        threshold={p > 0.34 ? T : undefined}
        headline={p > 0.62 ? translate(`${T} lanes want A, ${W - T} want B, and there is one instruction stream`, `${T} lane chọn A, ${W - T} chọn B, nhưng chỉ có một luồng lệnh`) : translate('every lane evaluates the condition on its own index', 'mỗi lane kiểm tra điều kiện bằng chỉ số riêng')} />
    ),
  },
  {
    clip: 'warp-branch-3',
    label: 'Pass A',
    vietnamese: {
      label: 'Lượt A',
      caption: 'Vì vậy phần cứng thực thi từng nhánh. Nhánh A chạy trước. Hai mươi bốn lane chọn A thực thi ba lệnh của nhánh đó. Tám lane còn lại bị che bằng mặt nạ. Các thao tác của chúng không có hiệu lực trong lượt này. Chúng giữ vị trí trong warp và chờ đến lượt.',
    },
    draw: (p) => {
      const rows = [...condRow, ...aRows.slice(0, Math.max(1, shown(p, 0.12, 0.62, aRows.length)))];
      return (
        <Stage rows={rows} labels={[translate('test: threadIdx.x < 24', 'xét: threadIdx.x < 24')]} wants={WANTS} wantsLabel={translate('wants', 'chọn')} threshold={T} counters={counters(rows, translate)}
          headline={translate(`pass A: ${aRows[0].count} lanes execute, ${W - aRows[0].count} are masked and wait`, `lượt A: ${aRows[0].count} lane chạy, ${W - aRows[0].count} lane bị che và chờ`)} />
      );
    },
  },
  {
    clip: 'warp-branch-4',
    label: 'Pass B',
    vietnamese: {
      label: 'Lượt B',
      caption: 'Tiếp đến nhánh B. Tám lane thực thi, còn hai mươi bốn lane phải chờ. Sau đó, cả ba mươi hai lane tiếp tục cùng nhau. Mỗi luồng đã đi đúng nhánh mà mã chỉ định. Warp phải chạy thêm một lượt, trong đó phần lớn lane không có việc.',
    },
    draw: (p) => {
      const nb = Math.max(1, shown(p, 0.08, 0.5, bRows.length));
      const rows = [...condRow, ...aRows, ...bRows.slice(0, nb), ...(p > 0.6 ? cRow : [])];
      return (
        <Stage rows={rows} labels={[translate('test: threadIdx.x < 24', 'xét: threadIdx.x < 24')]} wants={WANTS} wantsLabel={translate('wants', 'chọn')} threshold={T} counters={counters(rows, translate)}
          headline={p > 0.6 ? translate(`then C, with all ${W} lanes again`, `sau đó cả ${W} lane cùng chạy C`) : translate(`pass B: ${bRows[0].count} lanes execute, ${W - bRows[0].count} wait`, `lượt B: ${bRows[0].count} lane chạy, ${W - bRows[0].count} lane chờ`)} />
      );
    },
  },
  {
    clip: 'warp-branch-5',
    label: 'The count',
    vietnamese: {
      label: 'Đếm số bước',
      caption: 'Hãy đếm số bước. Warp này dùng tám bước, còn warp đồng nhất cần năm. Tăng ngưỡng từ hai mươi bốn lên ba mươi hai. Điểm chia đến rìa warp và lượt thứ hai biến mất. Chi phí phụ thuộc số nhánh trong cùng warp. Điểm chia nằm giữa các warp không làm phát sinh thêm lượt.',
    },
    draw: (p) => {
      const t = T + Math.round(ramp(p, 0.36, 0.62) * (W - T));
      const tr: Trace = t === T ? BRANCH : run(ifElse(W, maskBelow(W, t), COST, COST, `threadIdx.x < ${t}`));
      return (
        <Stage rows={tr.issues} labels={[translate(`test: threadIdx.x < ${t}`, `xét: threadIdx.x < ${t}`)]} threshold={t}
          wants={maskBelow(W, t).map((a) => (a ? 'A' : 'B'))} wantsLabel={translate('wants', 'chọn')}
          counters={[
            { label: 'warp-steps spent', value: String(tr.spent) },
            { label: 'a uniform warp needs', value: String(tr.uniform) },
            { label: 'lanes left waiting', value: translate(`${tr.idle} lane-steps`, `${tr.idle} bước-lane`) },
          ]}
          headline={t === W ? translate('the split is on the edge of the warp: one path, no second pass', 'điểm chia nằm ở rìa warp: một nhánh, một lượt') : translate(`threshold ${t}: two paths inside one warp, two passes`, `ngưỡng ${t}: hai nhánh trong một warp, hai lượt`)} />
      );
    },
  },
  {
    clip: 'warp-branch-6',
    label: 'A loop',
    vietnamese: {
      label: 'Vòng lặp',
      caption: 'Vòng lặp cũng có thể phân kỳ. Ở đây mỗi luồng đọc số lượt lặp riêng, từ bốn đến tám. Bốn lượt đầu mọi lane đều làm việc. Sau đó các lane lần lượt hoàn tất, đến khi chỉ còn các luồng có vòng lặp dài nhất. Warp chạy lâu bằng lane dài nhất, còn các lane đã xong phải chờ.',
    },
    draw: (p) => {
      const body = LOOP.issues.filter((x) => x.part === 'body');
      const n = Math.max(1, shown(p, 0.2, 0.86, body.length));
      const rows = body.slice(0, n);
      const cur = rows[rows.length - 1];
      return (
        <Stage rows={rows} wants={TRIPS} wantsLabel={translate('trip count', 'số lượt lặp')}
          counters={[
            { label: 'iterations run', value: translate(`${n} of ${LOOP.stmts[1].passes}`, `${n}/${LOOP.stmts[1].passes}`) },
            { label: 'lanes left waiting', value: translate(`${rows.length * W - rows.reduce((a, r) => a + r.count, 0)} lane-steps`, `${rows.length * W - rows.reduce((a, r) => a + r.count, 0)} bước-lane`) },
          ]}
          headline={cur.count === W ? translate(`iteration ${n}: every lane still has work`, `lượt ${n}: mọi lane còn việc`) : translate(`iteration ${n}: ${cur.count} lanes work, ${W - cur.count} have finished and wait`, `lượt ${n}: ${cur.count} lane làm việc, ${W - cur.count} đã xong và chờ`)} />
      );
    },
  },
  {
    clip: 'warp-branch-7',
    label: 'Order',
    vietnamese: {
      label: 'Thứ tự thực thi',
      caption: 'GPU NVIDIA đời cũ chạy hết một nhánh rồi mới chạy nhánh kia. Các đời mới có thể xen kẽ hai nhánh như hình. Tài liệu AMD mô tả thực thi cùng nhịp. Tài liệu Apple không nêu. Khi bước tiếp theo cần mọi lane đã xong, hãy gọi hàng rào cấp warp trước.',
    },
    draw: (p) => {
      const mixed = MIXED.issues.slice(1, -1);
      const n = Math.max(1, shown(p, 0.1, 0.52, mixed.length));
      const done = p > 0.72;
      const rows = [...mixed.slice(0, n), ...(done ? MIXED.issues.slice(-1) : [])];
      return (
        <Stage rows={rows} wants={WANTS} wantsLabel={translate('wants', 'chọn')} threshold={T} barrierBefore={done ? mixed.length : undefined}
          counters={[{ label: 'warp-steps for A and B', value: translate(`${mixed.length}, in any order`, `${mixed.length}, bất kể thứ tự`) }]}
          side={[translate('NVIDIA: the two paths may be mixed', 'NVIDIA: hai nhánh có thể xen kẽ'), translate('AMD: lockstep is documented', 'AMD: thực thi cùng nhịp theo tài liệu'), translate('Apple: not documented', 'Apple: tài liệu không nêu')]}
          headline={done ? translate('a step that needs every lane comes after a warp barrier', 'bước cần mọi lane hoàn tất phải nằm sau hàng rào cấp warp') : translate('the same instructions, with the two paths taking turns', 'cùng các lệnh, nhưng hai nhánh chạy xen kẽ')} />
      );
    },
  },
];

export function WarpBranchScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch04" title={t('A warp at a branch', 'Một warp gặp nhánh rẽ')} beats={beats(t)} />;
}
