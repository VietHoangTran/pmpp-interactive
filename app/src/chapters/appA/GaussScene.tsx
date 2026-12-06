import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { system, trace, type Phase, type ThreadState, type Trace } from '../../sim/gauss';

// "One thread per row": the book's parallel elimination as a timeline of thread states,
// every frame taken from src/sim/gauss.ts (trace) with exact fractions and IEEE specials.
// Scripts: content/appA/narration/gauss-threads-N.txt.

// ---------------------------------------------------------------- shared drawing (also used by the stepper in SA7)
export const STATE_LABEL: Record<ThreadState, string> = {
  ready: 'ready',
  working: 'working',
  skipping: 'skips: no such variable',
  idle: 'idle',
  waiting: 'at the barrier',
  searching: 'pivot search',
  finished: 'finished',
};

export const STATE_VI: Record<ThreadState, string> = {
  ready: 'sẵn sàng',
  working: 'đang làm',
  skipping: 'bỏ qua: hệ số bằng 0',
  idle: 'nhàn rỗi',
  waiting: 'chờ tại rào',
  searching: 'tìm phần tử trụ',
  finished: 'đã xong',
};
type Translate = ReturnType<typeof useLanguage>['t'];

const BAR = 6;
const CELL = 14;
export const timelineWidth = (phases: Phase[]) => phases.reduce((w, p) => w + (p.kind === 'barrier' ? BAR : CELL), 0);

/** Thread lanes over time: one cell per phase, a dark bar per barrier. */
export function Timeline({ phases, n, x, y, lane = 34 }: { phases: Phase[]; n: number; x: number; y: number; lane?: number }) {
  let cx = x;
  const cols = phases.map((p, i) => {
    const at = cx;
    cx += p.kind === 'barrier' ? BAR : CELL;
    if (p.kind === 'barrier')
      return <rect key={i} x={at + 1.5} y={y - 4} width={BAR - 3} height={n * lane + 2} rx="1" fill="var(--ink)" data-kind="barrier" />;
    return (
      <g key={i} data-kind={p.kind}>
        {p.threads.map((s, t) => (
          <rect key={t} x={at + 1} y={y + t * lane} width={CELL - 3} height={lane - 10} rx="2" data-state={s}
            fill={s === 'working' ? 'var(--ink)' : s === 'finished' ? 'var(--ok-wash)' : s === 'searching' ? 'var(--shared-wash)' : s === 'idle' ? 'var(--rule-soft)' : 'none'}
            stroke={s === 'finished' ? 'var(--ok)' : s === 'searching' ? 'var(--shared)' : s === 'skipping' ? 'var(--ink)' : 'var(--rule)'}
            strokeDasharray={s === 'skipping' ? '3 2' : undefined} />
        ))}
      </g>
    );
  });
  return <g>{cols}</g>;
}

const isBad = (v: number) => !Number.isFinite(v);
const MW = 58; // matrix cell pitch
const cellText = (t: string) => (t === '0' ? '·' : t.replace(/-/g, '−'));

/** The augmented matrix after a phase, one row per thread. */
function Matrix({ phase, x, y, vars, lane = 34 }: { phase: Phase; x: number; y: number; vars: string[]; lane?: number }) {
  const n = phase.m.length;
  const w = MW;
  return (
    <g>
      {[...vars, '='].map((v, c) => (
        <text key={c} x={x + c * w + w / 2} y={y - 8} fontSize="11" textAnchor="middle" style={{ fill: 'var(--ink-3)' }}>{v}</text>
      ))}
      {phase.m.map((row, t) =>
        row.map((cell, c) => {
          const bad = isBad(cell.v);
          return (
            <g key={`${t}-${c}`}>
              <rect x={x + c * w} y={y + t * lane} width={w - 4} height={lane - 10} rx="2"
                fill={bad ? 'var(--fail-wash)' : 'var(--cell)'} stroke={bad ? 'var(--fail)' : c === n ? 'var(--ink-3)' : 'var(--rule)'} />
              <text x={x + c * w + (w - 4) / 2} y={y + t * lane + (lane - 10) / 2 + 4.5} fontSize="12.5" textAnchor="middle"
                style={{ fill: bad ? 'var(--fail)' : 'var(--ink)' }}>{cellText(cell.text)}</text>
            </g>
          );
        }),
      )}
    </g>
  );
}

function opText(p: Phase, i: number, t: Translate): string {
  const s = p.threads[i];
  if (p.kind === 'divide' && p.divisors?.[i]) return '÷ ' + cellText(p.divisors[i]!.text).replace('·', '0');
  if (p.kind === 'subtract' && s === 'working') return t(`− row ${p.col + 1}`, `− hàng ${p.col + 1}`);
  if (s === 'skipping') return t('skips', 'bỏ qua');
  if (p.kind === 'pivot' && s === 'searching') {
    const j = p.pivot!.rows.indexOf(i);
    return `|${cellText(p.pivot!.abs[j].text).replace('·', '0')}|${p.pivot!.winner === i ? ' max' : ''}`;
  }
  if (p.kind === 'swap' && s === 'working') return t('swap', 'đổi hàng');
  if (p.kind === 'backsub' && s === 'working') return t('substitute', 'thế ngược');
  return '';
}

function phaseTitle(p: Phase, vars: string[], t: Translate): string {
  switch (p.kind) {
    case 'start':
      return t('one thread per row, all rows in one block\'s shared memory', 'Mỗi luồng giữ một hàng, mọi hàng nằm trong bộ nhớ chia sẻ của một khối');
    case 'pivot':
      return t(`pivot search for ${vars[p.col]}: max |coefficient| is in row ${p.pivot!.winner + 1}`, `Tìm phần tử trụ cho ${vars[p.col]}: hệ số lớn nhất về độ lớn ở hàng ${p.pivot!.winner + 1}`);
    case 'swap':
      return t(`swap: row ${p.swap![1] + 1} moves to the top`, `Đổi hàng: đưa hàng ${p.swap![1] + 1} lên đầu`);
    case 'divide':
      return t(`divide: every remaining row by its own coefficient of ${vars[p.col]}`, `Chia mỗi hàng còn lại cho hệ số của ${vars[p.col]} ở hàng đó`);
    case 'subtract':
      return t(`subtract row ${p.col + 1}: ${vars[p.col]} leaves the rows below`, `Trừ hàng ${p.col + 1} để khử ${vars[p.col]} ở các hàng bên dưới`);
    case 'barrier':
      return t('barrier: every thread waits', 'Rào đồng bộ: mọi luồng đều chờ');
    case 'backsub':
      return t(`back substitution: row ${p.col + 1} gives ${vars[p.col]} = ${cellText(p.m[p.col][p.m.length].text)}`, `Thế ngược: hàng ${p.col + 1} cho ${vars[p.col]} = ${cellText(p.m[p.col][p.m.length].text)}`);
    case 'done':
      return t('solution: ', 'Nghiệm: ') + vars.map((v, i) => `${v} = ${cellText(p.m[i][p.m.length].text)}`).join(', ');
  }
}

// ---------------------------------------------------------------- the scene
const T1 = trace(system('book1'), { pivot: false, arith: 'exact' });
const T2 = trace(system('book2'), { pivot: false, arith: 'exact' });
const T3 = trace(system('book2'), { pivot: true, arith: 'exact' });
const VARS = ['X', 'Y', 'Z'];
const W = 720;
const H = 320;
const LANE = 40;
const TY = 74; // top of the lanes and the matrix rows
const TX = 96; // timeline start
const MX = 430; // matrix start
const at = (from: number, to: number, p: number) => Math.min(to, from + Math.floor(p * (to - from + 1)));

function Stage({ t, idx, beat, intro = 1 }: { t: Trace; idx: number; beat: number; intro?: number }) {
  const { t: tr } = useLanguage();
  const ph = t.phases[idx];
  const n = t.n;
  const flat = ph.m.flat();
  const nan = flat.filter((c) => Number.isNaN(c.v)).length;
  const inf = flat.filter((c) => Math.abs(c.v) === Infinity).length;
  const nanRows = ph.m.filter((r) => r.some((c) => Number.isNaN(c.v))).length;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Threads eliminating one row each" style={{ width: '100%', maxWidth: W, display: 'block' }}
      data-beat={beat} data-system={t.sys.id} data-pivot={t.opts.pivot ? 1 : 0} data-index={idx} data-phase={ph.kind} data-nan={nan} data-inf={inf}
      data-rhs={ph.m.map((r) => r[n].text).join(',')}>
      <text x={20} y={24} fontSize="12" style={{ fill: 'var(--ink-2)' }}>
        {t.sys.id === 'book1' ? "the book's first system" : "the book's second system"}{t.opts.pivot ? ', with pivoting' : ', no pivoting'}
      </text>
      <text x={TX} y={TY - 12} fontSize="11" style={{ fill: 'var(--ink-3)' }}>{tr('time →', 'thời gian →')}</text>
      {Array.from({ length: n }, (_, k) => (
        <g key={k} opacity={intro}>
          <text x={20} y={TY + k * LANE + 18} fontSize="12.5" fontWeight="600">thread {k}</text>
          <text x={MX - 8} y={TY + k * LANE + 19} fontSize="11.5" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>{opText(ph, k, tr)}</text>
        </g>
      ))}
      <Timeline phases={t.phases.slice(0, idx + 1)} n={n} x={TX} y={TY} lane={LANE} />
      <Matrix phase={ph} x={MX} y={TY} vars={VARS} lane={LANE} />
      {ph.kind === 'barrier' ? (
        <g>
          <rect x={MX - 4} y={TY + n * LANE - 2} width={4 * MW} height={22} rx="3" fill="var(--ink)" />
          <text x={MX + 2 * MW - 4} y={TY + n * LANE + 13} fontSize="12" textAnchor="middle" style={{ fill: 'var(--page)' }}>barrier: all {n} threads wait</text>
        </g>
      ) : null}
      <g transform={`translate(20 ${H - 70})`}>
        {(
          [
            ['working', 'đang làm', 'var(--ink)', 'var(--rule)'],
            ['skips', 'bỏ qua', 'none', 'var(--ink)'],
            ['idle', 'nhàn rỗi', 'var(--rule-soft)', 'var(--rule)'],
            ['pivot search', 'tìm trụ', 'var(--shared-wash)', 'var(--shared)'],
            ['finished', 'đã xong', 'var(--ok-wash)', 'var(--ok)'],
          ] as const
        ).map(([l, vi, f, s], i) => (
          <g key={l} transform={`translate(${i * 112} 0)`}>
            <rect width={12} height={12} rx="2" fill={f} stroke={s} strokeDasharray={l === 'skips' ? '3 2' : undefined} />
            <text x={17} y={10} fontSize="11">{tr(l, vi)}</text>
          </g>
        ))}
        <rect x={5 * 112} width={4} height={14} fill="var(--ink)" />
        <text x={5 * 112 + 9} y={10} fontSize="11">barrier</text>
      </g>
      <text x={20} y={H - 18} fontSize="13.5" fontWeight="600" style={{ fill: nan || inf ? 'var(--fail)' : 'var(--ink)' }}>
        {nanRows === n
          ? `NaN in all ${n} rows: the answer is lost, though the system has one`
          : nan || inf
            ? 'row 1 divided by 0: infinity, and 0 / 0 is NaN'
            : phaseTitle(ph, VARS, tr)}
      </text>
    </svg>
  );
}

const end1 = T1.phases.length - 1;
const end3 = T3.phases.length - 1;
const beats: Beat[] = [
  { clip: 'gauss-threads-1', label: 'One row each', vietnamese: { label: 'Mỗi luồng một hàng', caption: 'Sách viết hệ ba phương trình thành một ma trận mở rộng. Mỗi hàng có ba hệ số và một vế phải. Mỗi luồng giữ một hàng. Cả ba hàng nằm trong bộ nhớ chia sẻ của một khối. Luồng không giữ hàng có ba, năm, hai và mười chín. Hai luồng còn lại giữ hai hàng kia.' }, draw: (p) => <Stage t={T1} idx={0} beat={1} intro={Math.min(1, 0.2 + p * 2)} /> },
  { clip: 'gauss-threads-2', label: 'Divide, barrier', vietnamese: { label: 'Chia rồi đồng bộ', caption: 'Bước một. Mỗi luồng chia hàng cho hệ số đầu của hàng đó. Luồng không chia cho ba, luồng một chia cho hai và luồng hai chia cho một. Giờ mỗi hàng bắt đầu bằng một. Đến rào đồng bộ, mọi luồng phải chờ cả ba phép chia xong vì bước tiếp theo đọc hàng của luồng khác.' }, draw: (p) => <Stage t={T1} idx={at(1, 2, p)} beat={2} /> },
  { clip: 'gauss-threads-3', label: 'Subtract, barrier', vietnamese: { label: 'Trừ rồi đồng bộ', caption: 'Bước hai. Luồng một và luồng hai lấy hàng của mình trừ hàng của luồng không. Hệ số đầu của cả hai hàng trở thành không. Luồng không hết việc cho đến bước thế ngược. Sau một rào đồng bộ nữa, các luồng tiếp tục. Từ đây mỗi lần trừ làm thêm một luồng nhàn rỗi.' }, draw: (p) => <Stage t={T1} idx={at(3, 4, p)} beat={3} /> },
  { clip: 'gauss-threads-4', label: 'The rest', vietnamese: { label: 'Các bước còn lại', caption: 'Ở cột hai, quy trình lặp lại với hai luồng. Cột ba chỉ còn một luồng. Sau đó thế ngược từ dưới lên. Zét bằng ba, nên luồng một tìm được Y bằng hai. Luồng không tìm được Ích bằng một. Hãy đếm các ô nhàn rỗi. Khi hệ lớn, gần một nửa số ô luồng không làm gì.' }, draw: (p) => <Stage t={T1} idx={at(5, end1, p)} beat={4} /> },
  { clip: 'gauss-threads-5', label: 'A zero pivot', vietnamese: { label: 'Phần tử trụ bằng 0', caption: 'Trong hệ thứ hai, hàng đầu là không, năm, hai và mười sáu. Hàng không chứa Ích, nên luồng không chia cho số không. Một số kết quả là vô cực, và không chia không cho NaN, tức giá trị không phải số. Phép trừ tiếp theo làm NaN lan ra cả ba hàng, dù hệ vẫn có nghiệm một, hai và ba.' }, draw: (p) => <Stage t={T2} idx={at(0, 4, p)} beat={5} /> },
  { clip: 'gauss-threads-6', label: 'Pivoting', vietnamese: { label: 'Chọn phần tử trụ', caption: 'Trước khi chia, các luồng giảm tìm hệ số có độ lớn lớn nhất trong cột. Hàng của luồng một có hệ số hai, nên đổi lên đầu. Phép khử sau đó tìm được nghiệm một, hai và ba. Khi các hàng trải qua nhiều khối, mọi khối trong lưới phải thống nhất phần tử trụ ở mỗi cột.' }, draw: (p) => <Stage t={T3} idx={at(1, end3, p)} beat={6} /> },
];

export function GaussScene() {
  return <Scene chapter="appA" title="One thread per row" beats={beats} />;
}
