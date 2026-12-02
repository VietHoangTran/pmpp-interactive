import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { SCENE, sceneRuns, type ChainFrame, type ChainPhase, type ChainRun } from '../../sim/inplace';

// "The scan chain orders the blocks" (section 12.7). Twelve keys of Fig. 12.10's pattern,
// three blocks of four, two resident slots, the hardware starting blockIdx 2, 1, 0. Six
// beats, one narration clip each (content/ch12/narration/scan-chain-N.txt). Every arrow,
// number, phase and outcome drawn comes from sim/inplace.ts (sceneRuns), pinned in
// inplace.test.ts ("chainTimeline: the scene's runs").
const RUNS = sceneRuns();
const VI_RUNS = sceneRuns((_, vietnamese) => vietnamese);
const OV = RUNS.overlap;
const N = SCENE.keep.length; // 12
const K = SCENE.perBlock; // 4
const NB = OV.blocks; // 3

const W = 720;
const H = 372;
const AX = 40; // array origin
const CW = 34; // array cell width
const ROW_BEFORE = 46;
const ROW_AFTER = 136;
const GX = 150; // Gantt origin
const GY = 196;
const GC = 30; // Gantt column width
const GR = 34; // Gantt row height

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const cx = (slot: number) => AX + slot * CW + CW / 2;

const PHASE_SHORT: Record<ChainPhase, string> = {
  queued: '',
  index: 'take',
  read: 'read',
  scan: 'count',
  wait: 'wait',
  publish: 'flag',
  write: 'write',
  done: '',
};
const PHASE_VI: Record<ChainPhase, string> = {
  queued: '',
  index: 'nhận',
  read: 'đọc',
  scan: 'đếm',
  wait: 'chờ',
  publish: 'cờ',
  write: 'ghi',
  done: '',
};

/** A row of the array: labels in each slot, with block ranges above. */
function ArrayRow({ y, values, label, keepMarks, read, brackets, numbered, labelBelow, dimFrom }: {
  y: number; values: (number | null)[]; label: string; keepMarks?: boolean; read?: boolean[]; brackets?: boolean; numbered?: boolean;
  labelBelow?: boolean; dimFrom?: number;
}) {
  const { t } = useLanguage();
  return (
    <g>
      <text x={AX} y={labelBelow ? y + 44 : y - (brackets ? 24 : 6)} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--global)' }}>{label}</text>
      {brackets
        ? Array.from({ length: NB }, (_, b) => (
            <g key={b}>
              <line x1={AX + b * K * CW + 2} x2={AX + (b + 1) * K * CW - 4} y1={y - 6} y2={y - 6} stroke="var(--ink-2)" />
              <text x={AX + b * K * CW + (K * CW) / 2} y={y - 10} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>
                {numbered ? t(`number ${b}'s range`, `vùng của khối số ${b}`) : t(`block ${b}`, `khối ${b}`)}
              </text>
            </g>
          ))
        : null}
      {values.map((v, s) => {
        const kept = keepMarks && v != null && SCENE.keep[v];
        return (
          <g key={s} data-slot={s} data-value={v == null ? '' : v} opacity={dimFrom != null && s >= dimFrom ? 0.4 : 1}>
            <rect x={AX + s * CW} y={y} width={CW - 3} height={26} rx="2"
              fill={kept ? 'var(--global-wash)' : 'var(--cell)'} stroke={kept ? 'var(--global)' : 'var(--rule)'} />
            <text x={cx(s) - 1} y={y + 17} fontSize="11" textAnchor="middle" style={{ fill: v == null ? 'var(--ink-3)' : 'var(--ink)' }}>
              {v == null ? '·' : `k${v}`}
            </text>
            {read?.[s] ? <circle cx={cx(s) - 1} cy={y + 32} r="2.6" style={{ fill: 'var(--ink-2)' }} /> : null}
          </g>
        );
      })}
    </g>
  );
}

/** Beat 1: every write of the in-place filter, red where it lands in an earlier block's range. */
function Arrows({ show }: { show: number }) {
  return (
    <g>
      <defs>
        <marker id="sc-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" style={{ fill: 'var(--ink-2)' }} />
        </marker>
        <marker id="sc-arrow-bad" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" style={{ fill: 'var(--fail)' }} />
        </marker>
      </defs>
      {OV.writes.map((w, k) => {
        const on = clamp(show * OV.writes.length - k);
        if (on <= 0) return null;
        const bad = w.kind === 'earlier';
        return (
          <line key={w.key} data-arrow={w.key} data-kind={w.kind} opacity={on}
            x1={cx(w.from) - 1} y1={ROW_BEFORE + 28} x2={cx(w.to) - 1} y2={ROW_AFTER - 4}
            stroke={bad ? 'var(--fail)' : 'var(--ink-2)'} strokeWidth={bad ? 2.2 : 1.4}
            markerEnd={bad ? 'url(#sc-arrow-bad)' : 'url(#sc-arrow)'} />
        );
      })}
    </g>
  );
}

/** The blocks over time: one row per blockIdx, one column per step, up to frame `upto`. */
function Gantt({ run, upto, x0 = GX, y0 = GY, col = GC, title, showFlags = true, stuckNote = true, labels = true, compact = false }: {
  run: ChainRun; upto: number; x0?: number; y0?: number; col?: number; title: string; showFlags?: boolean; stuckNote?: boolean; labels?: boolean; compact?: boolean;
}) {
  const { t } = useLanguage();
  const frames = run.frames.slice(1, upto + 1);
  const cur: ChainFrame = run.frames[upto];
  const last = run.frames[run.frames.length - 1];
  const stuck = run.outcome === 'starved' && upto === run.frames.length - 1;
  return (
    <g data-gantt={title}>
      <text x={x0 - 110} y={y0 - 12} fontSize="11.5" fontWeight="600">
        {t(title, run === RUNS.dynamic ? 'Lấy số từ bộ đếm' : 'Lấy số từ blockIdx')}
      </text>
      {Array.from({ length: NB }, (_, hw) => {
        const b = cur.blocks[hw];
        const y = y0 + hw * GR;
        return (
          <g key={hw} data-hw={hw} data-num={b.num ?? ''} data-phase={b.phase}>
            <text x={x0 - 110} y={y + 17} fontSize="11">blockIdx {hw}</text>
            <text x={x0 - 44} y={y + 17} fontSize="11" fontWeight="600" style={{ fill: b.num == null ? 'var(--ink-3)' : 'var(--reg)' }}>
              {b.num == null ? '·' : `#${b.num}`}
            </text>
            {frames.map((f, k) => {
              const ph = f.blocks[hw].phase;
              if (ph === 'queued' || ph === 'done') return null;
              const isWait = ph === 'wait';
              const isWrite = ph === 'write';
              return (
                <g key={k}>
                  <rect x={x0 + k * col} y={y + 2} width={col - 3} height={GR - 8} rx="2"
                    fill={isWait ? 'var(--fail-wash)' : isWrite ? 'var(--global-wash)' : 'var(--reg-wash)'}
                    stroke={isWait ? 'var(--fail)' : isWrite ? 'var(--global)' : 'var(--reg)'} strokeWidth="0.8" />
                  {labels ? <text x={x0 + k * col + (col - 3) / 2} y={y + 18} fontSize="9.5" textAnchor="middle">{t(PHASE_SHORT[ph], PHASE_VI[ph])}</text> : null}
                </g>
              );
            })}
            {stuck && stuckNote && b.phase === 'wait' ? (
              <text x={x0 + frames.length * col + 4} y={y + 18} fontSize="10.5" style={{ fill: 'var(--fail)' }}>{t(`spins on #${b.waitsOn}`, `chờ cờ #${b.waitsOn}`)}</text>
            ) : null}
            {stuck && stuckNote && b.phase === 'queued' ? (
              <text x={x0 + frames.length * col + 4} y={y + 18} fontSize="10.5" style={{ fill: 'var(--fail)' }}>{t('no slot: never starts', 'thiếu chỗ chạy')}</text>
            ) : null}
          </g>
        );
      })}
      {showFlags
        ? cur.flagAt.map((t, num) => {
            if (t == null || num + 1 >= NB) return null;
            const t2 = cur.flagAt[num + 1];
            const from = last.blocks.findIndex((b) => b.num === num);
            const to = last.blocks.findIndex((b) => b.num === num + 1);
            if (t2 == null || from < 0 || to < 0) return null;
            return (
              <line key={num} x1={x0 + (t - 1) * col + col / 2} y1={y0 + from * GR + (from < to ? GR - 6 : 2)}
                x2={x0 + (t2 - 1) * col + col / 2 - 2} y2={y0 + to * GR + (from < to ? 4 : GR - 6)}
                stroke="var(--ink)" strokeWidth="1.6" markerEnd="url(#sc-flag)" />
            );
          })
        : null}
      <text x={x0} y={y0 + NB * GR + 12} fontSize="10" style={{ fill: 'var(--ink-2)' }}>
        {t(`step ${cur.step}`, `bước ${cur.step}`)}
        {run === RUNS.dynamic ? t(` · counter ${cur.counter}`, ` · bộ đếm ${cur.counter}`) : ''}
        {upto === run.frames.length - 1 ? (run.outcome === 'finished' ? t(' · finished', ' · hoàn tất')
          : compact ? t(' · starved', ' · kẹt') : t(' · starved: nothing can change any more', ' · kẹt: không khối nào đi tiếp')) : ''}
      </text>
    </g>
  );
}

function Slots({ frame, x = 520, y = 196 }: { frame: ChainFrame; x?: number; y?: number }) {
  const { t } = useLanguage();
  return (
    <g data-part="slots">
      <text x={x} y={y - 12} fontSize="11.5" fontWeight="600">{t(`resident slots (${SCENE.slots})`, `chỗ cho khối đang chạy (${SCENE.slots})`)}</text>
      {Array.from({ length: SCENE.slots }, (_, s) => {
        const b = frame.blocks.find((x) => x.slot === s);
        return (
          <g key={s} data-slot-holder={b ? b.hw : ''}>
            <rect x={x} y={y + s * 34} width={170} height={26} rx="3" fill="var(--cell)" stroke="var(--ink-2)" />
            <text x={x + 8} y={y + s * 34 + 17} fontSize="11">
              {b ? t(`blockIdx ${b.hw} as #${b.num}`, `blockIdx ${b.hw} nhận #${b.num}`) : t('free', 'trống')}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function Stage({ children, headline }: { children: ReactNode; headline?: ReactNode }) {
  const { t } = useLanguage();
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t('Animation of three blocks filtering one array in place', 'Hoạt ảnh ba khối lọc tại chỗ trên một mảng')} style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <defs>
        <marker id="sc-flag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" style={{ fill: 'var(--ink)' }} />
        </marker>
      </defs>
      {children}
      {headline ? <text x={AX} y={H - 8} fontSize="13" fontWeight="600" data-headline="">{headline}</text> : null}
    </svg>
  );
}

const frameAt = (run: ChainRun, a: number, b: number, p: number) => Math.min(b, a + Math.floor(p * (b - a + 1)));
const readBy = (f: ChainFrame) => {
  const out = Array(N).fill(false);
  for (const b of f.blocks)
    if (b.num != null && b.phase !== 'index' && b.phase !== 'queued')
      for (let s = b.num * K; s < (b.num + 1) * K; s++) out[s] = true;
  return out;
};

function Running({ run, a, b, p, headline }: { run: ChainRun; a: number; b: number; p: number; headline: (f: ChainFrame, k: number) => ReactNode }) {
  const { t, language } = useLanguage();
  const k = frameAt(run, a, b, p);
  const f = run.frames[k];
  const viFrame = (run === RUNS.dynamic ? VI_RUNS.dynamic : VI_RUNS.blockIdx).frames[k];
  return (
    <Stage headline={headline(f, k)}>
      <ArrayRow y={ROW_BEFORE} values={f.array} label={t('the array, as it is now (a dot: its key has been read)', 'mảng hiện tại (dấu chấm: đã đọc khóa)')} keepMarks brackets numbered read={readBy(f)}
        dimFrom={k === run.frames.length - 1 && run.outcome === 'finished' ? OV.count : undefined} />
      {k === run.frames.length - 1 && run.outcome === 'finished' ? (
        <text x={AX + OV.count * CW + 2} y={ROW_BEFORE + 46} fontSize="10.5" style={{ fill: 'var(--ink-2)' }}>{t('left over: past the output', 'dữ liệu dư ngoài đầu ra')}</text>
      ) : null}
      <Gantt run={run} upto={k} title={run === RUNS.dynamic ? 'numbers from a counter' : 'numbers from blockIdx'} />
      <Slots frame={f} />
      <text x={AX} y={118} fontSize="11" data-events="" style={{ fill: 'var(--ink-2)' }}>
        {language === 'vi' ? viFrame.events.map((event, i) => <tspan key={event} x={AX} y={118 + i * 14}>{event}</tspan>) : f.events.join('; ')}
      </text>
    </Stage>
  );
}

const D = RUNS.dynamic;
const B = RUNS.blockIdx;
const lastD = D.frames.length - 1;
const lastB = B.frames.length - 1;
const badWrites = OV.writes.filter((w) => w.kind === 'earlier').length;

const beats = (t: ReturnType<typeof useLanguage>['t']): Beat[] => [
  {
    clip: 'scan-chain-1',
    label: 'Who overwrites whom',
    vietnamese: {
      label: 'Khối nào ghi đè lên dữ liệu của khối nào?',
      caption: 'Một mảng mười hai khóa được lọc tại chỗ bởi ba khối, mỗi khối xử lý bốn khóa. Mỗi mũi tên chỉ nơi một khóa được giữ sẽ được ghi. Mũi tên đỏ đi vào vị trí mà một khối đứng trước vẫn phải đọc. Năm trong bảy mũi tên có màu đỏ, nên ta phải bảo đảm các lượt đọc ấy diễn ra trước.',
    },
    draw: (p) => (
      <Stage headline={p > 0.75 ? t(`${badWrites} of ${OV.writes.length} writes land where an earlier block still has to read`,
        `${badWrites} trong ${OV.writes.length} lượt ghi rơi vào vị trí khối trước cần đọc`) : t('one array, three blocks, filtered in place', 'ba khối lọc tại chỗ trên một mảng')}>
        <ArrayRow y={ROW_BEFORE} values={OV.before} label={t('the array before', 'mảng trước khi lọc')} keepMarks brackets />
        <ArrayRow y={ROW_AFTER} values={OV.after.map((v, s) => (p > 0.6 && s < OV.count ? v : null))} label={t('the same array after', 'cùng mảng sau khi lọc')} labelBelow />
        <Arrows show={ramp(p, 0.08, 0.6)} />
        <g opacity={ramp(p, 0.7, 0.9)} data-part="red-list">
          {OV.writes.filter((w) => w.kind === 'earlier').map((w, k) => (
            <text key={w.key} x={AX} y={212 + k * 20} fontSize="11.5">
              {t(`k${w.key} (block ${w.writer}) → slot ${w.to}, over k${w.victim}: block ${w.reader} must read k${w.victim} first`,
                `k${w.key} (khối ${w.writer}) → ô ${w.to}, đè lên k${w.victim}. Khối ${w.reader} phải đọc k${w.victim} trước.`)}
            </text>
          ))}
        </g>
        <g opacity={ramp(p, 0.62, 0.8)}>
          <text x={AX + N * CW + 14} y={ROW_BEFORE + 60} fontSize="11.5" style={{ fill: 'var(--fail)' }} data-bad={badWrites}>{t('red: lands in an', 'đỏ: ghi vào vùng')}</text>
          <text x={AX + N * CW + 14} y={ROW_BEFORE + 75} fontSize="11.5" style={{ fill: 'var(--fail)' }}>{t("earlier block's range", 'của khối trước')}</text>
        </g>
      </Stage>
    ),
  },
  {
    clip: 'scan-chain-2',
    label: 'Numbers from a counter',
    vietnamese: {
      label: 'Lấy số từ bộ đếm',
      caption: 'Phần cứng tự chọn thứ tự bắt đầu các khối. Ở đây, chỉ hai khối chạy cùng lúc. Khối có block index hai bắt đầu trước, rồi đến khối có block index một. Mỗi khối lấy số tiếp theo từ bộ đếm ngay khi bắt đầu. Khối có block index hai nhận số không. Khối mang số nhỏ hơn luôn là khối đã bắt đầu.',
    },
    draw: (p) => (
      <Running run={D} a={0} b={1} p={p}
        headline={(f) => (f.step === 0 ? t('nothing has started', 'Chưa khối nào bắt đầu') : t('the first block to start gets number 0, whatever its blockIdx', 'Khối bắt đầu đầu tiên lấy số 0, bất kể blockIdx'))} />
    ),
  },
  {
    clip: 'scan-chain-3',
    label: 'Publish and wait',
    vietnamese: {
      label: 'Công bố rồi chờ',
      caption: 'Khối số không đọc khóa, đếm số khóa được giữ và công bố tổng bằng lệnh release. Khối số một cũng đã đọc và đếm. Các khóa của nó sẽ được ghi vào vùng của khối số không. Trước khi ghi, nó chờ cờ của khối số không bằng cách đọc lặp lại với lệnh acquire.',
    },
    draw: (p) => (
      <Running run={D} a={2} b={4} p={p}
        headline={(f) => (f.step < 4 ? t('both read their keys and count the kept ones', 'Cả hai khối đọc khóa và đếm số khóa giữ lại')
          : t('#0 publishes with a release; #1 waits with an acquire', 'Khối #0 công bố bằng release, khối #1 chờ bằng acquire'))} />
    ),
  },
  {
    clip: 'scan-chain-4',
    label: 'Write after the flag',
    vietnamese: {
      label: 'Đợi cờ rồi ghi',
      caption: 'Một bước sau, khối số một thấy cờ, công bố cờ của mình, rồi ghi. Đến lúc này khối số không đã đọc xong. Khi khối số không kết thúc và nhường chỗ, khối có block index không bắt đầu và nhận số hai. Nó thấy cờ của khối số một đã bật. Đầu ra giữ đúng thứ tự, và mỗi khóa đều được đọc trước khi vị trí của nó bị ghi đè.',
    },
    draw: (p) => (
      <Running run={D} a={5} b={lastD} p={p}
        headline={(_, k) => (k < lastD ? t('each block writes only after the flag of the block before it', 'Mỗi khối chỉ ghi sau khi thấy cờ của khối đứng trước')
          : D.correct && D.hazards === 0 ? t('finished: the stable filter, and no key overwritten before it was read', 'Lọc xong, đúng thứ tự và không khóa nào bị ghi đè trước khi đọc') : t('finished', 'Hoàn tất'))} />
    ),
  },
  {
    clip: 'scan-chain-5',
    label: 'Numbers from blockIdx',
    vietnamese: {
      label: 'Lấy số từ blockIdx',
      caption: 'Giờ dùng block index làm số thứ tự và giữ nguyên thứ tự bắt đầu. Hai khối số hai và một chiếm cả hai chỗ. Khối hai chờ cờ của khối một, khối một chờ cờ của khối không, còn khối không chẳng bao giờ có chỗ chạy. CUDA chỉ bảo đảm các khối đã bắt đầu có thể tiếp tục. AMD và Apple không công bố bảo đảm này.',
    },
    draw: (p) => (
      <Running run={B} a={0} b={lastB} p={p}
        headline={(_, k) => (k < lastB ? t('same start order, numbers from blockIdx', 'Cùng thứ tự bắt đầu, dùng blockIdx làm số')
          : t('starved: every resident block waits on one that cannot start', 'Các khối đang chạy chờ khối chưa có chỗ bắt đầu'))} />
    ),
  },
  {
    clip: 'scan-chain-6',
    label: 'Each backend',
    vietnamese: {
      label: 'Theo nền tảng',
      caption: 'Trên CUDA, lấy số từ bộ đếm giúp các khối chờ nhau an toàn. HIP chạy cùng mã, nhưng ta xem cách này là chưa được xác minh vì AMD không công bố bảo đảm tương ứng. Trên Metal, hãy tránh chờ giữa các khối. Một nhóm luồng xử lý lần lượt vùng của mình và dùng rào đồng bộ nội bộ, như cách lab mười hai chấm bốn xử lý mỗi hàng.',
    },
    draw: (p) => (
      <Stage headline={t('the wait is safe only where a started block is promised to finish', 'Chỉ an toàn chờ khi khối đã bắt đầu được bảo đảm có thể chạy đến khi xong')}>
        <Gantt run={D} upto={lastD} x0={150} y0={40} col={20} title="numbers from a counter" labels={false} compact />
        <Gantt run={B} upto={lastB} x0={500} y0={40} col={20} title="numbers from blockIdx" labels={false} showFlags={false} compact />
        <g opacity={ramp(p, 0.1, 0.3)} data-backend="cuda">
          <text x={AX} y={196} fontSize="12" fontWeight="600">CUDA</text>
          <text x={AX + 70} y={196} fontSize="11.5">{t('the counter makes the wait legal: started blocks are promised progress', 'Bộ đếm giúp chờ an toàn. Các khối đã bắt đầu được bảo đảm có thể đi tiếp.')}</text>
        </g>
        <g opacity={ramp(p, 0.35, 0.55)} data-backend="hip">
          <text x={AX} y={236} fontSize="12" fontWeight="600">HIP</text>
          <text x={AX + 70} y={236} fontSize="11.5">{t('the same code; unverified, because AMD documents no such promise', 'Cùng mã, chưa xác minh vì AMD không công bố bảo đảm này.')}</text>
        </g>
        <g opacity={ramp(p, 0.6, 0.8)} data-backend="metal">
          <text x={AX} y={276} fontSize="12" fontWeight="600">Metal</text>
          <text x={AX + 70} y={276} fontSize="11.5">{t('one threadgroup walks its range in order, with threadgroup barriers only', 'Một nhóm luồng đi qua vùng của mình theo thứ tự, chỉ dùng rào nội bộ.')}</text>
        </g>
      </Stage>
    ),
  },
];

export function ScanChainScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch12" title={t('The scan chain orders the blocks', 'Chuỗi quét xác lập thứ tự giữa các khối')} beats={beats(t)} />;
}
