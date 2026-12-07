import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import {
  SCENE_K,
  SCENE_ROW,
  SELECT_PER_KEY,
  SORT_PER_KEY,
  hex,
  selectTrace,
  statusAfter,
  type Decided,
} from '../../sim/topkselect';

// "Narrowing in on the k-th key" (section X1.4): the radix select of src/sim/topkselect.ts on
// its scene row (64 logits, k = 12, one block of 16 threads, one 32-lane warp). Six beats, one
// narration clip each (content/x1/narration/radix-select-N.txt). Every key, bin, count,
// prefix and slot drawn comes from selectTrace, pinned in topkselect.test.ts.
const TR = selectTrace(SCENE_ROW, SCENE_K, 16, 32);
const P = TR.passes;
const T = TR.blockThreads;
const R = Math.ceil(TR.n / T);

const W = 720;
const H = 372;
const MONO = { fontVariationSettings: "'MONO' 1" } as const;
const GX = 14; // grid origin
const GY = 44;
const LW = 44; // thread label column
const CW = 80; // cell width
const RH = 18; // row height
const RX = 398; // right panel
const HY = 46; // right panel top
const BH = 15; // histogram row height
const HW = 110; // longest histogram bar

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const short = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
const bytesOf = (key: number) => hex(key).slice(2).match(/../g) as string[];
const binHex = (b: number) => b.toString(16).toUpperCase().padStart(2, '0');

type Translate = ReturnType<typeof useLanguage>['t'];
type CellMode = 'value' | 'key' | 'gather';
interface Cell {
  state: Decided | 'active' | 'idle' | 'kept' | 'dropped';
  slot?: number;
}
interface Frame {
  mode: CellMode;
  /** Byte of the key in bold (0 = top byte), or null. */
  byte: number | null;
  /** Round (column of the grid) being processed, or null. */
  round: number | null;
  cells: Cell[];
  hist?: number[];
  histLabel?: string;
  /** Crossing bin to mark in the histogram. */
  mark?: number;
  walk?: { bin: number; count: number; running: number; cross: boolean }[];
  lines?: ReactNode[];
  slots?: (number | null)[];
  bars?: number;
  headline: string;
}

const decided = (passes: number): Cell[] => Array.from({ length: TR.n }, (_, c) => ({ state: statusAfter(TR, passes, c) }));

function Grid({ f }: { f: Frame }) {
  const { t } = useLanguage();
  return (
    <g>
      <text x={GX} y={GY - 22} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--global)' }}>
        the row, as one block of 16 threads reads it
      </text>
      <text x={GX} y={GY - 7} fontSize="10" style={{ fill: 'var(--ink-2)' }}>thread</text>
      {Array.from({ length: R }, (_, r) => (
        <text key={r} x={GX + LW + r * CW + CW / 2} y={GY - 7} fontSize="10" textAnchor="middle"
          fontWeight={f.round === r ? 700 : 400} style={{ fill: f.round === r ? 'var(--ink)' : 'var(--ink-2)' }}>
          {r === 0 ? 'column t' : `t + ${r * T}`}
        </text>
      ))}
      {f.round != null ? (
        <rect x={GX + LW + f.round * CW - 2} y={GY - 3} width={CW} height={T * RH + 4} rx="3" fill="var(--rule-soft)" />
      ) : null}
      {Array.from({ length: T }, (_, t) => (
        <text key={t} x={GX + LW - 10} y={GY + t * RH + 12.5} fontSize="10" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>{t}</text>
      ))}
      {Array.from({ length: TR.n }, (_, c) => {
        const r = Math.floor(c / T);
        const thread = c % T;
        const cell = f.cells[c];
        const x = GX + LW + r * CW;
        const y = GY + thread * RH;
        const st = cell.state;
        const fill = st === 'active' ? 'var(--ink)' : st === 'in' || st === 'kept' ? 'var(--ok-wash)' : st === 'idle' ? 'var(--rule)' : 'var(--cell)';
        const stroke = st === 'in' || st === 'kept' ? 'var(--ok)' : st === 'active' ? 'var(--ink)' : 'var(--rule)';
        const ink = st === 'active' ? 'var(--page)' : 'var(--ink)';
        const dim = st === 'out' ? 0.32 : st === 'dropped' ? 0.6 : st === 'idle' ? 0.55 : 1;
        return (
          <g key={c} data-col={c} data-state={st} data-slot={cell.slot ?? ''} opacity={dim}>
            <rect x={x} y={y} width={CW - 4} height={RH - 3} rx="2" fill={fill} stroke={stroke} />
            {f.mode === 'value' ? (
              <text x={x + (CW - 4) / 2} y={y + 11.5} fontSize="10.5" textAnchor="middle" style={{ ...MONO, fill: ink }}>{t(short(TR.logits[c]), short(TR.logits[c]).replace('.', ','))}</text>
            ) : f.mode === 'gather' ? (
              <text x={x + 5} y={y + 11.5} fontSize="10" style={{ ...MONO, fill: ink }}>
                c{c}
                {cell.slot != null ? <tspan fontWeight="700" style={{ fill: 'var(--ok)' }} dx="5">→ {cell.slot}</tspan> : null}
                {st === 'dropped' ? <tspan dx="5">tie cut</tspan> : null}
              </text>
            ) : (
              <text x={x + 4} y={y + 11.5} fontSize="10" style={{ ...MONO, fill: ink }}>
                {bytesOf(TR.keys[c]).map((b, i) => (
                  <tspan key={i} fontWeight={f.byte === i ? 800 : 400} opacity={f.byte != null && i > f.byte ? 0.45 : 1}>
                    {b}{i < 3 ? ' ' : ''}
                  </tspan>
                ))}
              </text>
            )}

          </g>
        );
      })}
    </g>
  );
}

/** The nonempty bins of the 256, highest first, as bars; with the walk's running count beside them. */
function Hist({ f }: { f: Frame }) {
  const { t } = useLanguage();
  if (!f.hist) return null;
  const rows = f.hist.map((c, b) => [b, c]).filter(([, c]) => c > 0).reverse();
  const max = Math.max(1, ...f.hist);
  const crossAt = f.walk?.findIndex((w) => w.cross) ?? -1;
  const walkDone = crossAt >= 0;
  return (
    <g>
      <text x={RX} y={HY - 24} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--shared)' }}>{f.histLabel ?? t('histogram, 256 bins in shared memory', 'Histogram: 256 ô đếm trong bộ nhớ chia sẻ')}</text>
      <text x={RX} y={HY - 10} fontSize="9.5" style={{ fill: 'var(--ink-2)' }}>nonempty bins only, highest first</text>
      {rows.length === 0 ? <text x={RX} y={HY + 10} fontSize="10.5" style={{ fill: 'var(--ink-3)' }}>all 256 bins at 0</text> : null}
      {rows.map(([b, c], i) => {
        const y = HY + i * BH;
        const w = f.walk?.find((x) => x.bin === b);
        const below = walkDone && !w;
        return (
          <g key={b} data-bin={b} data-count={c} opacity={below ? 0.4 : 1}>
            <text x={RX} y={y + 10} fontSize="10" style={MONO}>bin {binHex(b)}</text>
            <rect x={RX + 52} y={y + 2} width={(c / max) * HW} height={BH - 5} fill={f.mark === b ? 'var(--ink)' : 'var(--shared)'} />
            <text x={RX + 56 + (c / max) * HW} y={y + 10} fontSize="10">{c}</text>
            {w ? (
              <text x={RX + 82 + HW} y={y + 10} fontSize="10" fontWeight={w.cross ? 700 : 400} data-walk={`${w.bin}:${w.count}:${w.running}`}>
                running {w.running}{w.cross ? t(' ← the k-th key is here', ' ← khóa thứ k') : t(': all in', ': giữ hết')}
              </text>
            ) : below ? (
              <text x={RX + 82 + HW} y={y + 10} fontSize="10">all out</text>
            ) : null}
          </g>
        );
      })}
    </g>
  );
}

function Right({ f }: { f: Frame }) {
  const { t } = useLanguage();
  const nRows = f.hist ? f.hist.filter((c) => c > 0).length : 0;
  const y0 = HY + Math.max(nRows, 1) * BH + 16;
  return (
    <g>
      <Hist f={f} />
      {f.lines ? (
        <g>
          {f.lines.map((l, i) => (
            <text key={i} x={RX} y={y0 + i * 17} fontSize="11" data-line={i}>{l}</text>
          ))}
        </g>
      ) : null}
      {f.slots ? (
        <g>
          <text x={RX} y={HY - 24} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--global)' }}>{t('output:', 'đầu ra:')} {SCENE_K} (column, logit) pairs, column order</text>
          {f.slots.map((c, i) => (
            <g key={i} data-out={i} data-out-col={c ?? ''}>
              <rect x={RX + i * 26} y={HY - 8} width={23} height={20} rx="2" fill={c == null ? 'none' : 'var(--ok-wash)'}
                stroke={c == null ? 'var(--rule)' : 'var(--ok)'} strokeDasharray={c == null ? '3 3' : undefined} />
              {c != null ? <text x={RX + i * 26 + 11.5} y={HY + 6} fontSize="10" textAnchor="middle">{c}</text> : null}
            </g>
          ))}
        </g>
      ) : null}
      {f.bars != null ? (
        <g data-bars="">
          <text x={RX} y={HY + 46} fontSize="11">radix select: {SELECT_PER_KEY} bytes per key (5 reads of the key)</text>
          <rect x={RX} y={HY + 52} width={(SELECT_PER_KEY / SORT_PER_KEY) * 300 * f.bars} height={12} fill="var(--global)" />
          <text x={RX} y={HY + 84} fontSize="11">LSD radix sort: {SORT_PER_KEY} bytes per key (4 passes)</text>
          <rect x={RX} y={HY + 90} width={300 * f.bars} height={12} fill="var(--global)" />
        </g>
      ) : null}
    </g>
  );
}

function Stage({ f, beat }: { f: Frame; beat: number }) {
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Radix select narrowing in on the k-th key"
      data-beat={beat} style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <Grid f={f} />
      <Right f={f} />
      <text x={GX} y={H - 8} fontSize="12.5" fontWeight="650" data-headline="">{f.headline}</text>
    </svg>
  );
}

/** A counting pass, round by round: the current round's lanes are active or idle. */
function counting(pass: number, p: number, t: Translate): Frame {
  const ps = P[pass];
  const r = Math.min(R - 1, Math.floor(ramp(p, 0, 0.88) * R));
  const done = p >= 0.88;
  const cells = decided(pass).map((c, col) => {
    const round = Math.floor(col / T);
    if (!done && round === r) return { state: ps.rounds[r].lanes[col % T].match ? ('active' as const) : ('idle' as const) };
    return c;
  });
  const hist = done ? ps.hist : r > 0 ? ps.rounds[r - 1].histAfter : new Array(256).fill(0);
  const active = ps.rounds[r].lanes.filter((l) => l.match).length;
  return {
    mode: 'key', byte: pass, round: done ? null : r, cells, hist,
    histLabel: t(`pass ${pass + 1}: histogram of byte ${pass + 1}, 256 bins in shared memory`, `Lượt ${pass + 1}: histogram byte ${pass + 1}, 256 ô trong bộ nhớ chia sẻ`),
    headline: done
      ? t(`pass ${pass + 1} done: ${ps.candidates} keys counted in one read of the row`, `Xong lượt ${pass + 1}: đếm ${ps.candidates} khóa trong một lượt đọc hàng`)
      : t(`round ${r + 1}: thread t reads column t + ${r * T}; ${active} of ${T} lanes do the atomic`, `Vòng ${r + 1}: thread t đọc cột t + ${r * T}, ${active} trong ${T} lane chạy atomic`),
  };
}

function walked(pass: number, p: number, t: Translate): Frame {
  const ps = P[pass];
  const shown = ps.walk.steps.filter((_, i) => p > 0.1 + i * 0.22);
  const show = p > 0.72;
  return {
    mode: 'key', byte: pass, round: null, cells: decided(show ? pass + 1 : pass), hist: ps.hist,
    histLabel: t(`pass ${pass + 1}: histogram of byte ${pass + 1}`, `Lượt ${pass + 1}: histogram của byte ${pass + 1}`), mark: shown.length === ps.walk.steps.length ? ps.bin : undefined,
    walk: shown.map((w) => ({ bin: w.bin, count: w.count, running: w.running, cross: w.bin === ps.bin })),
    lines: show ? [
      t(`in: ${ps.above}, out: ${ps.below}, undecided: ${ps.inBin}`, `Giữ: ${ps.above}, loại: ${ps.below}, chưa quyết: ${ps.inBin}`),
      t(`still needed from bin ${binHex(ps.bin)}: ${ps.needOut}`, `Còn cần ${ps.needOut} khóa từ ô ${binHex(ps.bin)}`),
    ] : undefined,
    headline: show
      ? t(`${ps.above} in, ${ps.below} out, ${ps.inBin} undecided in bin ${binHex(ps.bin)}: ${ps.needOut} still needed`, `Giữ ${ps.above}, loại ${ps.below}, chưa quyết ${ps.inBin} trong ô ${binHex(ps.bin)}, còn cần ${ps.needOut}`)
      : t('walk the bins from the top until the running count reaches k', 'Duyệt các ô từ cao xuống thấp đến khi tổng đếm đạt k'),
  };
}

function gathered(p: number, t: Translate): Frame {
  const r = Math.min(R - 1, Math.floor(ramp(p, 0, 0.6) * R));
  const done = p >= 0.6;
  const upto = done ? R - 1 : r;
  const cells: Cell[] = decided(P.length).map((c) => c);
  const slots: (number | null)[] = new Array(SCENE_K).fill(null);
  for (const g of TR.gather.slice(0, upto + 1))
    for (const l of g.lanes) {
      if (l.col == null) continue;
      if (l.keep) {
        cells[l.col] = { state: 'kept', slot: l.slot as number };
        slots[l.slot as number] = l.col;
      } else if (l.cls === 'tie') cells[l.col] = { state: 'dropped' };
    }
  return {
    mode: 'gather', byte: null, round: done ? null : r, cells, slots, bars: done ? ramp(p, 0.62, 0.9) : undefined,
    headline: done
      ? t(`${SCENE_K} pairs in column order; the select read ${SELECT_PER_KEY} bytes per key, a sort moves ${SORT_PER_KEY}`, `${SCENE_K} cặp theo thứ tự cột. Chọn đọc ${SELECT_PER_KEY} byte mỗi khóa, sắp xếp di chuyển ${SORT_PER_KEY}`)
      : t(`gather, round ${r + 1}: keys above K* kept, ties kept lowest column first`, `Gom, vòng ${r + 1}: giữ khóa trên K*, nếu hòa thì giữ cột nhỏ trước`),
  };
}

const localizedBeats = (t: Translate): Beat[] => [
  {
    clip: 'radix-select-1',
    label: 'Keys',
    vietnamese: {
      label: 'Khóa',
      caption: 'Ta có một hàng gồm sáu mươi tư logit và cần mười hai giá trị lớn nhất. Theo phép biến đổi ở lab mười bốn chấm ba, mỗi logit trở thành khóa ba mươi hai bit. Khóa càng lớn thì logit càng lớn. Byte cao nhất được in đậm. Ta chỉ cần tìm khóa lớn thứ mười hai, nên có thể bỏ qua thứ tự của các khóa khác.',
    },
    draw: (p) => {
      const keys = p >= 0.45;
      return (
        <Stage beat={1} f={{
          mode: keys ? 'key' : 'value', byte: keys ? 0 : null, round: null, cells: decided(0),
          hist: keys ? new Array(256).fill(0) : undefined,
          headline: keys
            ? t('each logit becomes a 32-bit key; the top byte is in bold', 'Mỗi logit thành khóa 32 bit. Byte cao nhất được in đậm.')
            : t(`${TR.n} logits; we want the ${SCENE_K} largest`, `${TR.n} logit. Ta cần ${SCENE_K} giá trị lớn nhất.`),
        }} />
      );
    },
  },
  {
    clip: 'radix-select-2',
    label: 'Top-byte histogram',
    vietnamese: {
      label: 'Histogram byte cao nhất',
      caption: 'Lượt đầu đếm theo byte cao nhất. Block có mười sáu thread, nên thread không đọc các cột không, mười sáu, ba mươi hai và bốn mươi tám. Các thread khác đọc theo cùng bước nhảy. Mỗi thread dùng phép cộng atomic trong bộ nhớ chia sẻ để tăng ô đếm của khóa thêm một. Sau vòng cuối, một lượt đọc hàng đã cho histogram gồm hai trăm năm mươi sáu ô.',
    },
    draw: (p) => <Stage beat={2} f={counting(0, p, t)} />,
  },
  {
    clip: 'radix-select-3',
    label: 'Walk the bins',
    vietnamese: {
      label: 'Duyệt các ô đếm',
      caption: 'Duyệt các ô từ cao xuống thấp và cộng dồn số đếm. Ô cao nhất có sáu khóa, chưa đủ. Ô kế tiếp có mười ba khóa và tổng vượt mười hai trong ô đó. Sáu khóa ở trên được giữ và tất cả khóa bên dưới bị loại. Chỉ còn ô này chưa quyết định. Ta cần thêm sáu trong số mười ba khóa của nó.',
    },
    draw: (p) => <Stage beat={3} f={walked(0, p, t)} />,
  },
  {
    clip: 'radix-select-4',
    label: 'Only the prefix works',
    vietnamese: {
      label: 'Chỉ đếm khóa khớp tiền tố',
      caption: 'Lượt hai đếm theo byte thứ hai, chỉ xét các khóa nằm trong ô chưa quyết định. Thread kiểm tra khóa có bắt đầu bằng tiền tố vừa tìm được hay không. Chỉ mười ba lượt kiểm tra đạt và chạy phép cộng atomic. Các lane màu xám bỏ qua phép cộng nên warp phân nhánh ở bước đó. Ta xác định thêm hai khóa lớn hơn ngưỡng.',
    },
    draw: (p) => {
      const f = p < 0.8 ? counting(1, p / 0.8 * 0.95, t) : walked(1, 1, t);
      if (p < 0.8)
        f.headline = p / 0.8 * 0.95 >= 0.88
          ? t(`pass 2: only ${P[1].candidates} keys match prefix ${binHex(P[0].bin)}; every round split the warp`, `Lượt 2: ${P[1].candidates} khóa khớp tiền tố ${binHex(P[0].bin)}. Warp phân nhánh ở mọi vòng.`)
          : f.headline + t('; grey lanes skip the branch', '. Lane xám bỏ qua nhánh.');
      return <Stage beat={4} f={f} />;
    },
  },
  {
    clip: 'radix-select-5',
    label: 'The k-th key',
    vietnamese: {
      label: 'Khóa lớn thứ k',
      caption: 'Lượt ba và bốn lặp lại với byte thứ ba và thứ tư, mỗi lượt xét ít khóa hơn. Sau byte thứ tư, tiền tố đã thành một khóa đầy đủ. Đó là khóa lớn thứ mười hai. Có mười khóa lớn hơn hẳn và ba khóa bằng nó. Ta chỉ cần thêm hai trong ba khóa bằng ngưỡng.',
    },
    draw: (p) => {
      const n = p < 0.5 ? 3 : 4;
      const last = P[n - 1];
      const lines = P.slice(0, n).map((ps) => t(`pass ${ps.index + 1}: bin ${binHex(ps.bin)}, ${ps.above} more in, ${ps.needOut} still needed`, `Lượt ${ps.index + 1}: ô ${binHex(ps.bin)}, giữ thêm ${ps.above}, còn cần ${ps.needOut}`));
      return (
        <Stage beat={5} f={{
          mode: 'key', byte: n - 1, round: null, cells: decided(n), hist: last.hist, mark: last.bin,
          histLabel: t(`pass ${n}: histogram of byte ${n}`, `Lượt ${n}: histogram của byte ${n}`), lines,
          headline: n === 4
            ? t(`K* = ${hex(TR.prefix)}: ${TR.greater} keys above it, ${TR.need} of its ${TR.equal} ties needed`, `K* = ${hex(TR.prefix)}: ${TR.greater} khóa lớn hơn, cần ${TR.need}/${TR.equal} khóa bằng K*`)
            : t(`pass 3: ${last.inBin} keys left in bin ${binHex(last.bin)}, ${last.needOut} still needed`, `Lượt 3: ô ${binHex(last.bin)} còn ${last.inBin} khóa, cần ${last.needOut} khóa`),
        }} />
      );
    },
  },
  {
    clip: 'radix-select-6',
    label: 'The gather',
    vietnamese: {
      label: 'Gom kết quả',
      caption: 'Lượt cuối ghi kết quả. Các khóa trên ngưỡng được giữ. Nếu bằng ngưỡng, ta lấy theo thứ tự cột đến khi đủ hai khóa. Mỗi lane tìm vị trí ghi từ mặt nạ ballot và số lane đứng trước nó. Phép chọn đọc mỗi khóa năm lần. Sắp xếp cả hàng di chuyển số byte trên mỗi khóa gấp bốn lần.',
    },
    draw: (p) => <Stage beat={6} f={gathered(p, t)} />,
  },
];

export function RadixSelectScene() {
  const { t } = useLanguage();
  return <Scene chapter="x1" title="Narrowing in on the k-th key" beats={localizedBeats(t)} />;
}
