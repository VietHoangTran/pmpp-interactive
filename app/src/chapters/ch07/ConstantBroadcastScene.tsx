import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { DEMO_SEED, amdScalarEligible, distinctCount, filterTrace, replaySchedule, warpAddresses } from '../../sim/constcache';

// "One address, one warp" (section 7.4): six beats, one narration clip each
// (content/ch07/narration/constant-broadcast-N.txt). Every drawing is computed from
// sim/constcache.ts: the filter taps from filterTrace, the codebook's addresses and
// rounds from warpAddresses and replaySchedule with the fixed DEMO_SEED, so the
// count the narration says is the count drawn (pinned in constcache.test.ts).

// ---------------------------------------------------------------- the shared drawing
export type LaneState = 'idle' | 'asking' | 'served' | 'waiting';
export type EntryState = 'idle' | 'asked' | 'hot' | 'done';

/**
 * One warp above one table: a box per lane, a box per entry, a line from each lane to
 * the entry it reads. Used by the scene and by the section 7.4 explorer.
 */
export function WarpTable({
  addresses, tableSize, x = 20, y = 28, width = 680, gap = 120, lane = () => 'asking', entry = () => 'idle',
  lines = 1, hotLines, laneLabel, tableLabel, entryLabel, rounds,
}: {
  addresses: readonly number[];
  tableSize: number;
  x?: number;
  y?: number;
  width?: number;
  gap?: number;
  lane?: (i: number) => LaneState;
  entry?: (e: number) => EntryState;
  /** Opacity of the lane-to-entry lines. */
  lines?: number;
  /** Entries whose lines are drawn heavy (the one being answered). */
  hotLines?: Set<number>;
  laneLabel?: ReactNode;
  tableLabel?: ReactNode;
  entryLabel?: (e: number) => string | null;
  /** Round number shown over each asked entry. */
  rounds?: Map<number, number>;
}) {
  const lw = width / addresses.length;
  const ew = width / tableSize;
  const laneH = 18;
  const ty = y + laneH + gap;
  const laneFill: Record<LaneState, string> = { idle: 'var(--cell)', asking: 'var(--cell)', served: 'var(--const)', waiting: 'var(--cell)' };
  const entryFill: Record<EntryState, string> = { idle: 'var(--cell)', asked: 'var(--cell)', hot: 'var(--const)', done: 'var(--const-wash)' };
  return (
    <g>
      {laneLabel ? <text x={x} y={y - 7} fontSize="12" fontWeight="600">{laneLabel}</text> : null}
      {tableLabel ? <text x={x} y={ty + 24 + 16} fontSize="12" fontWeight="600" style={{ fill: 'var(--const)' }}>{tableLabel}</text> : null}
      {lines > 0
        ? addresses.map((a, i) => {
            const heavy = hotLines?.has(a);
            return (
              <line key={'l' + i} x1={x + i * lw + lw / 2} y1={y + laneH} x2={x + a * ew + ew / 2} y2={ty}
                stroke={heavy ? 'var(--const)' : 'var(--ink-3)'} strokeWidth={heavy ? 1.6 : 0.7}
                opacity={lines * (heavy || !hotLines ? 1 : 0.35)} />
            );
          })
        : null}
      {addresses.map((_, i) => {
        const s = lane(i);
        return (
          <rect key={'n' + i} data-lane={i} data-state={s} x={x + i * lw + Math.min(1, lw * 0.1)} y={y} width={Math.max(1, lw - Math.min(2, lw * 0.2))} height={laneH} rx="1.5"
            fill={laneFill[s]} stroke={s === 'idle' ? 'var(--rule)' : s === 'served' ? 'var(--const)' : 'var(--ink-2)'} strokeWidth={s === 'asking' ? 1.3 : 0.8}
            strokeDasharray={s === 'waiting' ? '2 2' : undefined} opacity={s === 'waiting' ? 0.55 : 1} />
        );
      })}
      {Array.from({ length: tableSize }, (_, e) => {
        const s = entry(e);
        const label = entryLabel?.(e);
        return (
          <g key={'e' + e} data-entry={e} data-state={s}>
            <rect x={x + e * ew + Math.min(0.5, ew * 0.1)} y={ty} width={Math.max(0.8, ew - Math.min(1, ew * 0.2))} height={24} rx="1.5"
              fill={entryFill[s]} stroke={s === 'idle' ? 'var(--rule)' : 'var(--const)'} strokeWidth={s === 'asked' ? 1.4 : 0.8} />
            {label && ew >= 16 ? (
              <text x={x + e * ew + ew / 2} y={ty + 16} fontSize={ew >= 30 ? 11 : 9.5} textAnchor="middle"
                style={{ fill: s === 'hot' ? 'var(--page)' : 'var(--ink-2)' }}>{label}</text>
            ) : null}
            {rounds?.has(e) && ew >= 12 ? (
              <text x={x + e * ew + ew / 2} y={ty - 4} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{rounds.get(e)}</text>
            ) : null}
          </g>
        );
      })}
    </g>
  );
}

// ---------------------------------------------------------------- the scene's data, all from the model
const WARP = 32; // the book's warp; AMD's 64-wide wavefronts are in the explorer
const R = 2; // the 5x5 filter of the book's examples
const TAPS = filterTrace(R);
const M = 2 * R + 1;
const CODEBOOK = 16;
const CODES = warpAddresses('codebook', { warpSize: WARP, tableSize: CODEBOOK, seed: DEMO_SEED });
const ROUNDS = replaySchedule(CODES);
const DISTINCT = distinctCount(CODES);
const UNIFORM = warpAddresses('uniform', { warpSize: WARP, entry: 0 });

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const tapName = (t: number) => `F[${TAPS[t].fRow}][${TAPS[t].fCol}]`;

function Stage({ children, data, headline }: { children: ReactNode; data: Record<string, string | number>; headline?: ReactNode }) {
  const { t } = useLanguage();
  const attrs = Object.fromEntries(Object.entries(data).map(([k, v]) => ['data-' + k, String(v)]));
  return (
    <svg viewBox="0 0 720 380" role="img" aria-label={t('One warp reading a table in constant memory', 'Một warp đọc bảng trong bộ nhớ hằng')} style={{ width: '100%', maxWidth: 900, minWidth: 520, display: 'block' }} {...attrs}>
      {children}
      {headline ? <text x={20} y={368} fontSize="13" fontWeight="600" data-headline>{headline}</text> : null}
    </svg>
  );
}

const VI_COUNTER_LABEL = {
  'answers fetched': 'số lượt trả dữ liệu',
  'distinct addresses': 'số địa chỉ khác nhau',
  'distinct addresses this tap': 'số địa chỉ khác nhau trong lượt này',
  'rounds answered': 'số lượt phục vụ đã xong',
};

function Counter({ x, y, label, value, of }: { x: number; y: number; label: keyof typeof VI_COUNTER_LABEL; value: number; of?: number }) {
  const { t } = useLanguage();
  return (
    <g data-counter={label}>
      <text x={x} y={y} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>{t(label, VI_COUNTER_LABEL[label])}</text>
      <text x={x} y={y + 24} fontSize="20" fontWeight="650" data-value>{value}</text>
      {of != null ? <text x={x + 14 + String(value).length * 11} y={y + 24} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{t('of', '/')} {of}</text> : null}
    </g>
  );
}

/** The rounds as a row of boxes, filled as they are answered. */
function RoundStrip({ x, y, total, done, width = 420 }: { x: number; y: number; total: number; done: number; width?: number }) {
  const w = Math.min(28, width / total);
  return (
    <g data-strip={total}>
      {Array.from({ length: total }, (_, i) => (
        <rect key={i} x={x + i * w} y={y} width={w - 3} height={16} rx="2"
          fill={i < done ? 'var(--const)' : 'var(--cell)'} stroke="var(--const)" strokeWidth="0.8" />
      ))}
    </g>
  );
}

// A small warp-and-table picture for the vendor panels.
function Mini({ x, y, addresses, tableSize, title, verdict, ok }: {
  x: number; y: number; addresses: readonly number[]; tableSize: number; title: string; verdict: string; ok: boolean | null;
}) {
  return (
    <g>
      <text x={x} y={y} fontSize="12" fontWeight="600">{title}</text>
      <WarpTable addresses={addresses} tableSize={tableSize} x={x} y={y + 22} width={300} gap={70}
        lane={() => 'asking'} entry={(e) => (addresses.includes(e) ? 'asked' : 'idle')} lines={0.9} />
      <text x={x} y={y + 160} fontSize="12" data-verdict={ok == null ? 'none' : ok ? 'yes' : 'no'}
        style={{ fill: ok == null ? 'var(--ink-2)' : ok ? 'var(--ok)' : 'var(--fail)' }}>{verdict}</text>
    </g>
  );
}

const beats = (t: ReturnType<typeof useLanguage>['t']): Beat[] => [
  {
    clip: 'constant-broadcast-1',
    label: 'One address',
    vietnamese: {
      label: 'Một địa chỉ',
      caption: 'Đây là một warp ba mươi hai lane và một bộ lọc nhỏ nằm trong bộ nhớ hằng. Mọi lane sắp đọc cùng một trọng số ở góc trên trái của bộ lọc. Chỉ một địa chỉ sáng lên. Cache trả dữ liệu một lần rồi chuyển cùng giá trị cho cả ba mươi hai lane.',
    },
    draw: (p) => {
      const lit = p >= 0.3;
      const served = p >= 0.55;
      return (
        <Stage data={{ beat: 1, distinct: distinctCount(UNIFORM), answers: served ? 1 : 0 }}
          headline={served ? t('one address, one answer, all 32 lanes served', 'một địa chỉ, một lượt trả dữ liệu cho cả 32 lane') : t('every lane asks for F[0][0]', 'mọi lane yêu cầu F[0][0]')}>
          <WarpTable addresses={UNIFORM} tableSize={M * M} lines={ramp(p, 0.05, 0.25)} hotLines={served ? new Set([0]) : undefined}
            lane={() => (served ? 'served' : 'asking')} entry={(e) => (e === 0 && lit ? 'hot' : 'idle')}
            laneLabel={t('one warp: 32 lanes', 'một warp, 32 lane')} tableLabel={t('F: the 5 × 5 filter in constant memory, row by row', 'F: bộ lọc 5 × 5 trong bộ nhớ hằng, xếp theo hàng')} entryLabel={(e) => String(e)} />
          <Counter x={20} y={250} label="answers fetched" value={served ? 1 : 0} />
          <Counter x={200} y={250} label="distinct addresses" value={lit ? 1 : 0} />
        </Stage>
      );
    },
  },
  {
    clip: 'constant-broadcast-2',
    label: 'Every tap',
    vietnamese: {
      label: 'Duyệt từng hệ số',
      caption: 'Vòng lặp duyệt từng hệ số của bộ lọc năm nhân năm. Ở mỗi lượt, các lane vẫn yêu cầu cùng địa chỉ vì chỉ số bộ lọc không phụ thuộc vào luồng. Mỗi hệ số chỉ cần trả dữ liệu một lần. Cả bộ lọc cần hai mươi lăm lượt cho một warp, bất kể warp rộng bao nhiêu.',
    },
    draw: (p) => {
      const k = Math.min(TAPS.length - 1, Math.floor(ramp(p, 0.04, 0.9) * TAPS.length));
      const addr = UNIFORM.map(() => TAPS[k].address);
      return (
        <Stage data={{ beat: 2, tap: k, distinct: distinctCount(addr), answers: k + 1 }}
          headline={k < TAPS.length - 1
            ? t(`tap ${k + 1} of ${TAPS.length}: ${tapName(k)}, still one address`, `hệ số ${k + 1}/${TAPS.length}: ${tapName(k)}, vẫn chỉ một địa chỉ`)
            : t(`${TAPS.length} taps, ${TAPS.length} answers, whatever the warp's width`, `${TAPS.length} hệ số cần ${TAPS.length} lượt trả dữ liệu, bất kể độ rộng warp`)}>
          <WarpTable addresses={addr} tableSize={M * M} hotLines={new Set([TAPS[k].address])}
            lane={() => 'served'} entry={(e) => (e === TAPS[k].address ? 'hot' : e < TAPS[k].address ? 'done' : 'idle')}
            laneLabel={t('one warp: 32 lanes', 'một warp, 32 lane')} tableLabel={t('F: the 5 × 5 filter in constant memory, row by row', 'F: bộ lọc 5 × 5 trong bộ nhớ hằng, xếp theo hàng')} entryLabel={(e) => String(e)} />
          <Counter x={20} y={250} label="answers fetched" value={k + 1} of={TAPS.length} />
          <Counter x={200} y={250} label="distinct addresses this tap" value={1} />
          <RoundStrip x={20} y={310} total={TAPS.length} done={k + 1} width={640} />
        </Stage>
      );
    },
  },
  {
    clip: 'constant-broadcast-3',
    label: 'A codebook',
    vietnamese: {
      label: 'Bảng mã',
      caption: 'Thay bộ lọc bằng bảng mã mười sáu mục, như trong mô hình lượng tử hóa giải mã trọng số bốn bit. Mỗi lane yêu cầu mục tương ứng với mã của mình. Với các mã trong hình, warp cần mười bốn mục khác nhau. Theo quy tắc NVIDIA, cache phục vụ tuần tự mười bốn lượt, các lane còn lại phải chờ.',
    },
    draw: (p) => {
      const asked = true; // the codes are there from the start; the rounds are what unfolds
      const done = Math.floor(ramp(p, 0.25, 0.95) * ROUNDS.length + 1e-9);
      const current = done < ROUNDS.length && p >= 0.25 ? ROUNDS[done] : null;
      const servedLanes = new Set(ROUNDS.slice(0, done).flatMap((r) => r.lanes));
      const doneEntries = new Set(ROUNDS.slice(0, done).map((r) => r.address));
      const order = new Map(ROUNDS.map((r, i) => [r.address, i + 1]));
      return (
        <Stage data={{ beat: 3, distinct: DISTINCT, rounds: done }}
          headline={
            done >= ROUNDS.length
              ? t(`${DISTINCT} different entries: ${DISTINCT} rounds, one after another`, `${DISTINCT} mục khác nhau cần ${DISTINCT} lượt phục vụ tuần tự`)
              : current
                ? t(`round ${done + 1}: entry ${current.address} for lane${current.lanes.length > 1 ? 's' : ''} ${current.lanes.join(', ')}`,
                  `lượt ${done + 1}: mục ${current.address} cho lane ${current.lanes.join(', ')}`)
                : t('each lane asks for the entry its own code names', 'mỗi lane yêu cầu mục tương ứng với mã của mình')
          }>
          <WarpTable addresses={CODES} tableSize={CODEBOOK} lines={1} hotLines={current ? new Set([current.address]) : undefined}
            lane={(i) => (servedLanes.has(i) ? 'served' : current?.lanes.includes(i) ? 'asking' : p >= 0.25 ? 'waiting' : 'asking')}
            entry={(e) => (current?.address === e ? 'hot' : doneEntries.has(e) ? 'done' : order.has(e) && asked ? 'asked' : 'idle')}
            rounds={asked ? order : undefined}
            laneLabel={t('one warp: 32 lanes, each with its own 4-bit weight code', 'một warp, 32 lane, mỗi lane có mã trọng số 4 bit riêng')}
            tableLabel={t('a 16-entry codebook in constant memory', 'bảng mã 16 mục trong bộ nhớ hằng')} entryLabel={(e) => String(e)} />
          <Counter x={20} y={250} label="rounds answered" value={done} of={DISTINCT} />
          <Counter x={200} y={250} label="distinct addresses" value={asked ? DISTINCT : 0} />
          <RoundStrip x={20} y={310} total={DISTINCT} done={done} />
        </Stage>
      );
    },
  },
  {
    clip: 'constant-broadcast-4',
    label: 'AMD',
    vietnamese: {
      label: 'AMD',
      caption: 'Trên GPU AMD, dữ liệu hằng đi qua cache vô hướng khi mọi lane trong wavefront đọc cùng địa chỉ. Lượt đọc hệ số bộ lọc thỏa điều kiện nên được cache đó phục vụ. Tra bảng mã đọc nhiều địa chỉ nên các lượt phải thực hiện tuần tự. AMD chưa công bố kích thước bộ nhớ hằng.',
    },
    draw: (p) => (
      <Stage data={{ beat: 4, 'amd-filter': amdScalarEligible(UNIFORM) ? 'yes' : 'no', 'amd-codebook': amdScalarEligible(CODES) ? 'yes' : 'no' }}
        headline={t('AMD: the scalar cache serves uniform reads only, and AMD gives no size', 'AMD: cache vô hướng phục vụ lượt đọc cùng địa chỉ')}>
        <g>
          <Mini x={20} y={30} addresses={UNIFORM} tableSize={M * M} title={t('filter tap: 1 address', 'hệ số bộ lọc: 1 địa chỉ')}
            verdict={amdScalarEligible(UNIFORM) ? t('uniform: served by the scalar cache (sL1D)', 'cùng địa chỉ: cache vô hướng (sL1D) phục vụ') : t('not uniform', 'khác địa chỉ')} ok={amdScalarEligible(UNIFORM)} />
        </g>
        <g opacity={ramp(p, 0.5, 0.62)}>
          <Mini x={380} y={30} addresses={CODES} tableSize={CODEBOOK} title={t(`codebook lookup: ${DISTINCT} addresses`, `tra bảng mã: ${DISTINCT} địa chỉ`)}
            verdict={amdScalarEligible(CODES) ? t('uniform', 'cùng địa chỉ') : t('not uniform: the accesses are serialised', 'khác địa chỉ: các lượt đọc thực hiện tuần tự')} ok={amdScalarEligible(CODES)} />
        </g>
        <g opacity={ramp(p, 0.8, 0.9)}>
          <text x={20} y={250} fontSize="12">{t('Size of __constant__ memory on AMD: not documented.', 'AMD chưa công bố kích thước bộ nhớ __constant__.')}</text>
          <text x={20} y={270} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{t('totalConstMem reports the largest allocation instead (CLR source).', 'totalConstMem báo kích thước cấp phát tối đa (mã nguồn CLR).')}</text>
        </g>
      </Stage>
    ),
  },
  {
    clip: 'constant-broadcast-5',
    label: 'Apple',
    vietnamese: {
      label: 'Apple',
      caption: 'Apple không công bố có cache hằng riêng hay không. Trong bài nói ở hội nghị, Apple mô tả vùng địa chỉ hằng dành cho dữ liệu chỉ đọc được tái sử dụng nhiều. Dữ liệu nhỏ có kích thước biết trước có thể được nạp vào thanh ghi. Vì không có quy tắc truy cập cụ thể để mô phỏng, bài lab sẽ đo trực tiếp trên Mac.',
    },
    draw: (p) => (
      <Stage data={{ beat: 5 }} headline={t('Apple: no documented rule to model, so the lab measures', 'Apple: dùng số đo trong lab để đánh giá cách truy cập')}>
        <g>
          <rect x={20} y={24} width={680} height={196} rx="4" fill="var(--page)" stroke="var(--rule)" />
          <text x={36} y={50} fontSize="12.5" fontWeight="600">{t('What Apple documents about the constant address space', 'Apple mô tả vùng địa chỉ hằng như thế nào?')}</text>
          <text x={36} y={78} fontSize="12">{t('MSL specification: read-only buffer memory from the device memory pool.', 'Đặc tả MSL: bộ đệm chỉ đọc cấp từ vùng nhớ thiết bị.')}</text>
          <text x={36} y={102} fontSize="12" opacity={ramp(p, 0.15, 0.3)}>{t('WWDC 2016 talk: “optimized for cases with a lot of data reuse”;', 'WWDC 2016: tối ưu cho dữ liệu dùng lại nhiều lần.')}</text>
          <text x={36} y={120} fontSize="12" opacity={ramp(p, 0.15, 0.3)}>{t('statically bounded data passed by reference can be preloaded into registers.', 'Dữ liệu có kích thước biết trước, truyền qua tham chiếu, có thể nạp sẵn vào thanh ghi.')}</text>
          <text x={36} y={150} fontSize="12" opacity={ramp(p, 0.4, 0.55)} style={{ fill: 'var(--ink-2)' }}>{t('Not documented: a constant cache, its size, a rule about lanes reading one address.', 'Tài liệu chưa nêu cache hằng, kích thước cache hay quy tắc khi nhiều lane đọc cùng địa chỉ.')}</text>
          <text x={36} y={190} fontSize="12" opacity={ramp(p, 0.7, 0.85)}>{t('Lab 7.1 times constant float* against a setBytes struct on your Mac.', 'Lab 7.1 đo constant float* và struct truyền qua setBytes trên Mac của bạn.')}</text>
        </g>
      </Stage>
    ),
  },
  {
    clip: 'constant-broadcast-6',
    label: 'Side by side',
    vietnamese: {
      label: 'So sánh hai cách đọc',
      caption: 'Đọc bộ lọc là trường hợp thuận lợi nhất cho cache hằng. Mỗi lượt chỉ có một địa chỉ và cache trả một giá trị cho cả warp. Tra bảng mã gần với trường hợp bất lợi nhất. Nhiều mục được yêu cầu cùng lúc nhưng được trả lần lượt. Đó có thể là lý do mã CUDA của llama chấm C P P giữ bảng lượng tử hóa trong bộ nhớ thiết bị thông thường.',
    },
    draw: (p) => {
      const g = ramp(p, 0.1, 0.5);
      return (
        <Stage data={{ beat: 6, 'filter-rounds': distinctCount(UNIFORM), 'codebook-rounds': DISTINCT }}
          headline={t('best case and near-worst case for the same cache', 'hai kiểu truy cập trên cùng cache: thuận lợi nhất và gần bất lợi nhất')}>
          <Mini x={20} y={30} addresses={UNIFORM} tableSize={M * M} title={t('filter tap (every lane, one address)', 'hệ số bộ lọc (các lane đọc cùng địa chỉ)')} verdict={t('1 round per read', '1 lượt phục vụ mỗi lệnh đọc')} ok={null} />
          <Mini x={380} y={30} addresses={CODES} tableSize={CODEBOOK} title={t('codebook lookup (one code per lane)', 'tra bảng mã (mỗi lane có mã riêng)')} verdict={t(`${DISTINCT} rounds per read`, `${DISTINCT} lượt phục vụ mỗi lệnh đọc`)} ok={null} />
          <text x={20} y={232} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>{t("serialised reads, NVIDIA's documented rule", 'số lượt phục vụ tuần tự theo quy tắc NVIDIA')}</text>
          <rect x={20} y={242} width={Math.max(2, 20 * g)} height={16} fill="var(--const)" />
          <text x={28 + 20 * g} y={255} fontSize="11.5">{t('filter: 1', 'bộ lọc: 1')}</text>
          <rect x={20} y={266} width={Math.max(2, 20 * DISTINCT * g)} height={16} fill="var(--const)" />
          <text x={28 + 20 * DISTINCT * g} y={279} fontSize="11.5">{t('codebook:', 'bảng mã:')} {DISTINCT}</text>
          <text x={20} y={320} fontSize="12" opacity={ramp(p, 0.6, 0.8)}>{t('llama.cpp on CUDA and HIP: quantisation tables as static const __device__ arrays.', 'llama.cpp trên CUDA và HIP dùng mảng static const __device__ cho bảng lượng tử hóa.')}</text>
        </Stage>
      );
    },
  },
];

export function ConstantBroadcastScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch07" title={t('One address, one warp', 'Một địa chỉ cho cả warp')} beats={beats(t)} />;
}
