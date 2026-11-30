import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { firstFailure, isDouble, run, stateAt, tileBytes, type Trace, type Variant } from '../../sim/doublebuf';
import { failureKind, failureMessage, type Translate } from './exchangeText';

// "Two buffers, one barrier": four threads running the book's exchange loop
// (section 6.7) under the in-order schedule. Every frame of beats 1 to 5 is a state
// of src/sim/doublebuf.ts; beat 6 draws chapter 5's tiled loop with the shared
// memory figures from the same file. Six beats, one narration clip each
// (content/ch06/narration/double-buffer-N.txt).
const P = 4;
const N = 2;
const traces: Record<string, Trace> = {};
const traceOf = (v: Variant) => (traces[v] ??= run({ threads: P, iterations: N, variant: v }, 'in-order'));

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

const SX = 96; // first slot
const SW = 104; // slot pitch
const BW = 88; // slot and thread box width
const AY = 50; // buffer A row
const BY = 126; // buffer B row
const TY = 228; // thread row

/** Splits a sentence into lines of at most `n` characters. */
function wrap(text: string, n: number): string[] {
  const out: string[] = [];
  let line = '';
  for (const w of text.split(' ')) {
    if (line && (line + ' ' + w).length > n) {
      out.push(line);
      line = w;
    } else line = line ? line + ' ' + w : w;
  }
  if (line) out.push(line);
  return out;
}

const VERB: Record<string, string> = {
  read: 'read', write: 'wrote', swap: 'swapped', barrierRead: 'past barrier', barrierWrite: 'past barrier',
};
const VI_VERB: Record<string, string> = {
  read: 'đã đọc', wrote: 'đã ghi', swapped: 'đã đổi đệm', 'past barrier': 'đã qua rào',
  finished: 'đã xong', waits: 'đang chờ', 'not started': 'chưa bắt đầu',
};

interface FrameProps {
  variant: Variant;
  n: number;
  showB?: number;
  headline?: ReactNode;
  sub?: ReactNode;
}

function Frame({ variant, n, showB, headline, sub }: FrameProps) {
  const { t } = useLanguage();
  const tr = traceOf(variant);
  const st = stateAt(tr, n);
  const cur = n > 0 ? tr.steps[n - 1] : undefined;
  const dbl = isDouble(variant);
  const b = showB ?? (dbl ? 1 : 0);
  const waiting = st.threads.filter((t) => t.waiting).length;
  const bad = cur?.violation;
  const slotX = (s: number) => SX + s * SW;
  const rowY = (buf: number) => (buf === 0 ? AY : BY);

  const slot = (buf: 0 | 1, s: number) => {
    const sl = st.buffers[buf][s];
    const reading = cur?.read && cur.read.buf === buf && cur.read.slot === s;
    const writing = cur?.write && cur.write.buf === buf && cur.write.slot === s;
    const isBad = reading && bad;
    return (
      <g key={`${buf}-${s}`} data-slot={`${buf}-${s}`} data-value={isNaN(sl.value) ? '' : sl.value} data-version={sl.version}>
        <rect x={slotX(s)} y={rowY(buf)} width={BW} height={46} rx="3"
          fill={writing || (reading && !isBad) ? 'var(--shared)' : 'var(--shared-wash)'}
          stroke={isBad ? 'var(--fail)' : 'var(--shared)'} strokeWidth={isBad ? 3 : 1.2} />
        <text x={slotX(s) + BW / 2} y={rowY(buf) + 24} fontSize="17" textAnchor="middle" fontWeight="600"
          style={{ fill: writing || (reading && !isBad) ? 'var(--page)' : 'var(--ink)' }}>
          {isNaN(sl.value) ? '·' : sl.value}
        </text>
        <text x={slotX(s) + BW / 2} y={rowY(buf) + 39} fontSize="9.5" textAnchor="middle"
          style={{ fill: writing || (reading && !isBad) ? 'var(--page)' : 'var(--ink-2)' }}>
          {sl.version < 0 ? t('empty', 'trống') : sl.version === 0 ? t('start', 'ban đầu') : t(`iteration ${sl.version - 1}`, `lượt ${sl.version - 1}`)}
        </text>
      </g>
    );
  };

  // The current step's arrow, from the thread to the slot it touches.
  let arrow: ReactNode = null;
  if (cur && cur.thread >= 0 && (cur.read || cur.write)) {
    const tgt = cur.read ?? cur.write!;
    const x1 = slotX(cur.thread) + BW / 2;
    const x2 = slotX(tgt.slot) + BW / 2;
    const y2 = rowY(tgt.buf) + 46;
    arrow = (
      <g>
        <line x1={x1} y1={TY} x2={x2} y2={y2 + 4} stroke={bad ? 'var(--fail)' : 'var(--ink)'} strokeWidth="2" />
        <circle cx={x2} cy={y2 + 4} r="3.5" fill={bad ? 'var(--fail)' : 'var(--ink)'} />
      </g>
    );
  }

  return (
    <svg data-variant={variant} data-step={n} viewBox="0 0 600 350" role="img" aria-label={t('Four threads exchanging values through shared memory', 'Bốn luồng trao đổi giá trị qua bộ nhớ chia sẻ')} style={{ width: '100%', maxWidth: 600, display: 'block' }}>
      <text x={24} y={26} fontSize="13" fontWeight="600" style={{ fill: 'var(--ink)' }}>{headline}</text>
      <text x={24} y={AY + 28} fontSize="12" fontWeight="600" style={{ fill: 'var(--shared)' }}>{dbl || b > 0 ? t('buffer A', 'đệm A') : t('buffer', 'bộ đệm')}</text>
      {[0, 1, 2, 3].map((s) => slot(0, s))}
      {b > 0 ? (
        <g opacity={b}>
          <text x={24} y={BY + 28} fontSize="12" fontWeight="600" style={{ fill: 'var(--shared)' }}>{t('buffer B', 'đệm B')}</text>
          {[0, 1, 2, 3].map((s) => slot(1, s))}
        </g>
      ) : null}
      {waiting > 0 ? (
        <g>
          <line x1={SX - 10} x2={SX + 3 * SW + BW + 10} y1={TY - 20} y2={TY - 20} stroke="var(--ink)" strokeWidth="2.5" strokeDasharray="7 4" />
          <text x={24} y={TY - 22} fontSize="12" fontWeight="600" style={{ fill: 'var(--ink)' }}>{t('barrier', 'hàng rào')}</text>
          <text x={24} y={TY - 8} fontSize="10" style={{ fill: 'var(--ink-2)' }}>{t(`${waiting} of ${P} here`, `${waiting}/${P} đang chờ`)}</text>
        </g>
      ) : null}
      {arrow}
      {st.threads.map((th, thread) => {
        const isCur = cur?.thread === thread;
        const doing = th.done ? 'finished' : th.waiting ? 'waits' : th.last == null ? 'not started' : VERB[th.last];
        const ink = { fill: isCur ? 'var(--page)' : 'var(--ink-2)' };
        return (
          <g key={thread} data-thread={thread} data-doing={doing} data-pointers={dbl ? `${th.inBuf}${th.outBuf}` : ''}>
            <rect x={slotX(thread)} y={TY} width={BW} height={52} rx="3" fill={isCur ? 'var(--ink)' : 'var(--cell)'} stroke="var(--ink)" />
            <text x={slotX(thread) + BW / 2} y={TY + 16} fontSize="12" textAnchor="middle" fontWeight="600" style={{ fill: isCur ? 'var(--page)' : 'var(--ink)' }}>{t(`thread ${thread}`, `luồng ${thread}`)}</text>
            <text x={slotX(thread) + BW / 2} y={TY + 30} fontSize="10" textAnchor="middle" style={ink}>{th.last == null ? '' : t(`iteration ${th.iter}`, `lượt ${th.iter}`)}</text>
            <text x={slotX(thread) + BW / 2} y={TY + 44} fontSize="10" textAnchor="middle" style={ink}>{t(doing, VI_VERB[doing])}</text>
            {dbl ? (
              <text x={slotX(thread) + BW / 2} y={TY + 66} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>
                {t('reads', 'đọc')} {th.inBuf ? 'B' : 'A'}, {t('writes', 'ghi')} {th.outBuf ? 'B' : 'A'}
              </text>
            ) : null}
          </g>
        );
      })}
      {bad ? (
        <text x={24} y={314} fontSize="12" style={{ fill: 'var(--fail)' }}>
          {wrap(`${failureKind(bad.kind, t)}: ${failureMessage(cur, variant, t)}.`, 86).map((l, k) => (
            <tspan key={k} x={24} dy={k ? 16 : 0} fontWeight={k ? 400 : 600}>{l}</tspan>
          ))}
        </text>
      ) : sub ? (
        <text x={24} y={320} fontSize="12.5" style={{ fill: 'var(--ink-2)' }}>{sub}</text>
      ) : null}
    </svg>
  );
}

/** Step index for position p, running through `upTo` steps by p = `end`, then holding. */
const stepAt = (p: number, upTo: number, end = 0.85) => Math.round(ramp(p, 0.04, end) * upTo);

const stages = (t: Translate) => [
  { label: t("load this phase's tiles", 'nạp ô của pha này'), detail: t('write Mds, Nds', 'ghi Mds, Nds'), tag: null },
  { label: t('__syncthreads()  barrier 1', '__syncthreads()  hàng rào 1'), detail: t('read-after-write: true', 'đọc sau ghi: phụ thuộc thật'), tag: 'true' },
  { label: t('dot product from the tiles', 'tính tích vô hướng từ các ô'), detail: t('read Mds, Nds', 'đọc Mds, Nds'), tag: null },
  { label: t('__syncthreads()  barrier 2', '__syncthreads()  hàng rào 2'), detail: t('write-after-read: false', 'ghi sau đọc: phụ thuộc giả'), tag: 'false' },
];

function Tiled({ p }: { p: number }) {
  const { t } = useLanguage();
  const gone = ramp(p, 0.3, 0.5);
  const bars = ramp(p, 0.55, 0.8);
  const one = tileBytes(32, 1);
  const two = tileBytes(32, 2);
  return (
    <svg viewBox="0 0 600 340" role="img" aria-label={t("The tiled kernel's loop with its two barriers", 'Vòng lặp của kernel chia ô có hai hàng rào')} style={{ width: '100%', maxWidth: 600, display: 'block' }}>
      <text x={24} y={26} fontSize="13" fontWeight="600" style={{ fill: 'var(--ink)' }}>{t("chapter 5's tiled kernel, one phase of its loop", 'một pha trong vòng lặp của kernel chia ô ở Chương 5')}</text>
      {stages(t).map((s, k) => {
        const fade = s.tag === 'false' ? 1 - gone * 0.8 : 1;
        return (
          <g key={k} opacity={fade}>
            <rect x={24} y={46 + k * 50} width={300} height={38} rx="3" fill={s.tag ? 'var(--ink)' : 'var(--shared-wash)'} stroke={s.tag ? 'var(--ink)' : 'var(--shared)'} />
            <text x={36} y={70 + k * 50} fontSize="12.5" style={{ fill: s.tag ? 'var(--page)' : 'var(--ink)' }}>{s.label}</text>
            <text x={336} y={70 + k * 50} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{s.detail}</text>
            {s.tag === 'false' && gone > 0.5 ? (
              <line x1={20} x2={328} y1={65 + k * 50} y2={65 + k * 50} stroke="var(--fail)" strokeWidth="2.5" />
            ) : null}
          </g>
        );
      })}
      <g opacity={bars}>
        <text x={24} y={268} fontSize="12" style={{ fill: 'var(--ink)' }}>{t('tile memory at T = 32: one pair', 'bộ nhớ ô, T = 32: một cặp')}</text>
        <rect x={250} y={256} width={120 * bars} height={16} fill="var(--shared)" />
        <text x={256 + 120 * bars} y={268} fontSize="12" style={{ fill: 'var(--ink)' }}>{one.toLocaleString('en-US')} {t('bytes', 'byte')}</text>
        <text x={24} y={298} fontSize="12" style={{ fill: 'var(--ink)' }}>{t('two pairs, one barrier', 'hai cặp, một hàng rào')}</text>
        <rect x={250} y={286} width={240 * bars} height={16} fill="var(--shared)" />
        <text x={256 + 240 * bars} y={298} fontSize="12" style={{ fill: 'var(--ink)' }}>{two.toLocaleString('en-US')} {t('bytes', 'byte')}</text>
      </g>
      {p > 0.82 ? (
        <text x={24} y={330} fontSize="12.5" fontWeight="600" style={{ fill: 'var(--ink)' }}>{t('lab 6.5: remove barrier 2, keep it correct, and let the race detector watch', 'Lab 6.5: bỏ hàng rào 2, kiểm tra kết quả và chạy bộ phát hiện tranh chấp')}</text>
      ) : null}
    </svg>
  );
}

const fail2 = firstFailure(traceOf('single-no-read-barrier'))!;
const fail3 = firstFailure(traceOf('single-no-write-barrier'))!;

const beats = (t: Translate): Beat[] => [
  {
    clip: 'double-buffer-1',
    label: 'One buffer',
    vietnamese: {
      label: 'Một bộ đệm',
      caption: 'Bốn luồng dùng chung một bộ đệm trong bộ nhớ chia sẻ. Mỗi lượt, một luồng đọc ô của luồng bên cạnh, chờ tại hàng rào, ghi ô của mình rồi chờ lần nữa. Hãy theo dõi các giá trị đi quanh vòng. Hàng chục cho biết số bước, còn chữ số cuối là số hiệu của luồng chứa giá trị ban đầu.',
    },
    draw: (p) => (
      <Frame variant="single-both" n={stepAt(p, traceOf('single-both').steps.length, 0.95)}
        headline={t("read the neighbour's slot, barrier, write your own slot, barrier", 'đọc ô bên cạnh, qua hàng rào, ghi ô của mình, qua hàng rào')}
        sub={t("each thread passes its right-hand neighbour's value on, plus 10", 'mỗi luồng lấy giá trị bên phải, cộng 10 rồi truyền tiếp')} />
    ),
  },
  {
    clip: 'double-buffer-2',
    label: 'No read barrier',
    vietnamese: {
      label: 'Bỏ hàng rào sau đọc',
      caption: 'Bây giờ bỏ hàng rào sau lượt đọc. Luồng số không chạy trước. Nó đọc rồi ghi ngay vào ô của mình. Luồng ba đến sau, đọc ô không và cần giá trị ban đầu. Nhưng giá trị của lượt tiếp theo đã nằm ở đó. Đây là lỗi ghi sau đọc. Lệnh ghi xảy ra trước lượt đọc vẫn cần giá trị cũ.',
    },
    draw: (p) => (
      <Frame variant="single-no-read-barrier" n={stepAt(p, fail2, 0.7)} headline={t('the barrier after the read removed', 'đã bỏ hàng rào sau lượt đọc')} />
    ),
  },
  {
    clip: 'double-buffer-3',
    label: 'No write barrier',
    vietnamese: {
      label: 'Bỏ hàng rào sau ghi',
      caption: 'Đặt lại hàng rào đó và bỏ hàng rào sau lượt ghi. Giờ luồng số không ghi xong, đi thẳng vào lượt tiếp theo và đọc ô một trước khi luồng một kịp ghi. Đây là lỗi đọc sau ghi. Luồng đọc cần một giá trị chưa tồn tại, nên thêm bộ nhớ cũng không giải quyết được.',
    },
    draw: (p) => (
      <Frame variant="single-no-write-barrier" n={stepAt(p, fail3, 0.7)} headline={t('the barrier after the read restored, the one after the write removed', 'đặt lại hàng rào sau đọc, bỏ hàng rào sau ghi')} />
    ),
  },
  {
    clip: 'double-buffer-4',
    label: 'Same slot',
    vietnamese: {
      label: 'Dùng chung một ô',
      caption: 'Xem lại lỗi đầu tiên. Luồng ba và luồng số không cần hai giá trị khác nhau. Chúng đụng nhau vì lượt đọc lấy giá trị cũ, còn lượt ghi đặt giá trị mới vào cùng một ô. Đây là phụ thuộc giả. Hãy dành riêng một bộ đệm thứ hai cho các lượt ghi.',
    },
    draw: (p) => (
      <Frame variant="single-no-read-barrier" n={fail2} showB={ramp(p, 0.45, 0.75)}
        headline={p < 0.45 ? t('iteration 0 reads slot 0, iteration 0 writes slot 0: the same place', 'lượt 0 đọc ô 0 và ghi vào chính ô đó') : t('a second buffer for the writes', 'thêm bộ đệm riêng cho lượt ghi')} />
    ),
  },
  {
    clip: 'double-buffer-5',
    label: 'Two buffers',
    vietnamese: {
      label: 'Hai bộ đệm',
      caption: 'Với hai bộ đệm, mỗi luồng đọc từ bộ đệm này và ghi vào bộ đệm kia. Luồng số không có thể ghi trước, còn luồng bên cạnh chạy chậm vẫn đọc được giá trị cũ. Giữ lại hàng rào sau lượt ghi để bảo vệ phụ thuộc thật. Sau đó, mỗi luồng đổi chỗ hai con trỏ của mình, để lượt sau đọc những giá trị vừa ghi.',
    },
    draw: (p) => (
      <Frame variant="double" n={stepAt(p, traceOf('double').steps.length, 0.95)}
        headline={t('two buffers: read one, write the other, one barrier, swap', 'đọc một đệm, ghi đệm kia, qua hàng rào rồi đổi con trỏ')}
        sub={t('a thread that runs ahead writes into the other buffer', 'luồng chạy trước ghi vào bộ đệm khác')} />
    ),
  },
  {
    clip: 'double-buffer-6',
    label: 'Back to tiling',
    vietnamese: {
      label: 'Áp dụng cho chia ô',
      caption: 'Kernel chia ô ở Chương năm cũng có hai hàng rào. Hàng rào thứ nhất bảo vệ một phụ thuộc thật. Hàng rào thứ hai chỉ ngăn pha kế tiếp ghi đè những ô vẫn đang được đọc. Đó là phụ thuộc giả. Dùng hai cặp ô giúp bỏ hàng rào thứ hai, đổi lại tốn gấp đôi bộ nhớ chia sẻ. Lab sáu chấm năm yêu cầu bạn làm chính việc này và kiểm tra bằng bộ phát hiện tranh chấp.',
    },
    draw: (p) => <Tiled p={p} />,
  },
];

export function DoubleBufferScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch06" title={t('Two buffers, one barrier', 'Hai bộ đệm, một hàng rào')} beats={beats(t)} />;
}
