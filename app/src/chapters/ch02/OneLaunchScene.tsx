import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import {
  SCENE,
  blockCount,
  blockWork,
  distinctResults,
  globalIndex,
  launch,
  launchWith,
  makeData,
  runKernel,
  schedule,
  showValue,
} from '../../sim/launch';

// "One launch, start to finish": the launch statement of section 2.6 as a sequence
// of events. 22 elements, blocks of 8, a device that runs 2 blocks at once. Every
// number drawn comes from src/sim/launch.ts, the model behind the section's three
// interactives. Seven beats, one narration clip each
// (content/ch02/narration/one-launch-N.txt).
const { n, B, S, seed } = SCENE;
const count = blockCount('int-ceil', n, B);
const good = launch(n, B, count.blocks);
const sched = schedule(count.blocks, S, 'shuffled', seed);
const data = makeData(n, B, NaN); // NaN: C holds whatever the allocation held
const run = runKernel('independent', sched, data);
const sums = run.expected;
const every = distinctResults('independent', count.blocks, makeData(n, B));
const badCount = blockCount('trunc', n, B);
const bad = launchWith('trunc', n, B);
const FIRST = sched.waves[0];
const SECOND = sched.waves[1];

// Geometry: thread box i and array cell i share an x, so the grid sits over the data.
const VW = 760;
const CW = 27;
const GAP = 14;
const X0 = 46;
const xOf = (i: number) => X0 + i * CW + Math.floor(i / B) * GAP;
const GY = 162; // thread boxes
const TH = 36;
const AY = 252; // first array row
const RH = 26;
const MONO = { fontVariationSettings: "'MONO' 1, 'CASL' 0" } as const;

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

type BlockState = 'hidden' | 'queued' | 'running' | 'done' | 'ghost';

interface Frame {
  /** The launch statement on the host's first line. */
  statement: string;
  /** Which of the three host lines the host thread is on. */
  hostLine: 0 | 1 | 2;
  hostNote?: string;
  /** Lines of the strip between the host and the grid. */
  strip?: ReactNode[];
  /** Runtime panel: one status line, the queue and the two device slots. */
  runtime?: string;
  queue?: number[];
  slots?: (number | null)[];
  blocks: BlockState[];
  gridOpacity?: number;
  /** Per block: how many of its threads have computed i. */
  indexed?: number[];
  /** Threads the guard has stopped, by global index. */
  stopped?: Set<number>;
  /** Elements being loaded from A and B right now. */
  hot?: Set<number>;
  /** Elements of C that have been stored. */
  stored?: Set<number>;
  /** Elements of C to mark as never written. */
  missing?: Set<number>;
  headline?: ReactNode;
}

const HOST_LINES = ['', 'CHECK(cudaGetLastError());', 'CHECK(cudaDeviceSynchronize());'];
const STATE_WORD: Record<BlockState, string> = {
  hidden: '',
  queued: 'in the queue',
  running: 'running',
  done: 'finished',
  ghost: 'never created',
};
const VI_STATE_WORD: Record<BlockState, string> = {
  hidden: '',
  queued: 'đang xếp hàng',
  running: 'đang chạy',
  done: 'đã xong',
  ghost: 'không được tạo',
};

function Stage(f: Frame) {
  const { t } = useLanguage();
  const lines = [f.statement, HOST_LINES[1], HOST_LINES[2]];
  const shownBlocks = f.blocks.map((s, b) => ({ s, b })).filter((x) => x.s !== 'hidden');
  // On a phone the drawing keeps a legible size and scrolls sideways inside its frame.
  return (
    <div style={{ overflowX: 'auto' }}>
    <svg viewBox={`0 0 ${VW} 392`} role="img" aria-label={t('Animation of one kernel launch', 'Hoạt ảnh minh họa một lần khởi chạy kernel')} style={{ width: '100%', minWidth: 600, maxWidth: VW, display: 'block' }}>
      {/* host thread */}
      <rect x={10} y={8} width={476} height={86} rx="3" fill="var(--cell)" stroke="var(--rule)" />
      <text x={20} y={24} fontSize="11" fontWeight="600" style={{ fill: 'var(--ink-2)' }}>{t('host thread', 'luồng host')}</text>
      {lines.map((ln, k) => (
        <g key={k}>
          {k === f.hostLine ? <rect x={14} y={31 + k * 19} width={468} height={18} rx="2" fill="var(--rule-soft)" /> : null}
          {k === f.hostLine ? <text x={20} y={44 + k * 19} fontSize="11">▶</text> : null}
          <text x={36} y={44 + k * 19} fontSize="11.5" style={{ ...MONO, fill: k === f.hostLine ? 'var(--ink)' : 'var(--ink-3)' }}>{ln}</text>
        </g>
      ))}
      {f.hostNote ? (
        <text x={300} y={24} fontSize="11" textAnchor="start" style={{ fill: 'var(--ink-2)' }}>{f.hostNote}</text>
      ) : null}

      {/* runtime and device */}
      <rect x={498} y={8} width={252} height={86} rx="3" fill="var(--cell)" stroke="var(--rule)" />
      <text x={508} y={24} fontSize="11" fontWeight="600" style={{ fill: 'var(--ink-2)' }}>{t('runtime and device', 'runtime và thiết bị')}</text>
      <text x={508} y={42} fontSize="11.5">{f.runtime ?? t('nothing queued', 'hàng đợi trống')}</text>
      <text x={508} y={63} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t('queue', 'đợi')}</text>
      {(f.queue ?? []).map((b, k) => (
        <g key={b}>
          <rect x={548 + k * 30} y={51} width={26} height={17} rx="2" fill="var(--page)" stroke="var(--ink-2)" />
          <text x={561 + k * 30} y={63.5} fontSize="10.5" textAnchor="middle">b{b}</text>
        </g>
      ))}
      <text x={508} y={85} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t(`runs ${S} at once`, `chạy ${S} khối/lượt`)}</text>
      {Array.from({ length: S }, (_, k) => {
        const b = f.slots?.[k] ?? null;
        return (
          <g key={k}>
            <rect x={596 + k * 34} y={73} width={30} height={17} rx="2" fill={b == null ? 'var(--page)' : 'var(--ink)'} stroke="var(--ink-2)" strokeDasharray={b == null ? '3 2' : undefined} />
            {b != null ? <text x={611 + k * 34} y={85.5} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--page)' }}>b{b}</text> : null}
          </g>
        );
      })}

      {/* strip: what is being worked out */}
      {(f.strip ?? []).map((s, k) => (
        <text key={k} x={X0} y={114 + k * 17} fontSize="12" style={MONO}>{s}</text>
      ))}

      {/* the grid */}
      <g opacity={f.gridOpacity ?? 1}>
        {shownBlocks.map(({ s, b }) => {
          const x = xOf(b * B) - 4;
          const w = B * CW + 6;
          const ghost = s === 'ghost';
          return (
            <g key={b}>
              <rect x={x} y={GY - 20} width={w} height={TH + 26} rx="3" fill="none"
                stroke={ghost ? 'var(--fail)' : s === 'running' ? 'var(--ink)' : 'var(--rule)'}
                strokeWidth={s === 'running' ? 2 : 1} strokeDasharray={ghost ? '5 4' : undefined} />
              <text x={x + 5} y={GY - 7} fontSize="11" fontWeight="600" style={{ fill: ghost ? 'var(--fail)' : 'var(--ink)' }}>
                {t('block', 'khối')} {b}
                <tspan fontWeight="400" style={{ fill: ghost ? 'var(--fail)' : 'var(--ink-2)' }}> · {t(STATE_WORD[s], VI_STATE_WORD[s])}</tspan>
              </text>
              {ghost
                ? null
                : Array.from({ length: B }, (_, t) => {
                    const i = globalIndex(b, B, t);
                    const hasI = (f.indexed?.[b] ?? 0) > t;
                    const stop = f.stopped?.has(i);
                    return (
                      <g key={t}>
                        <rect x={xOf(i)} y={GY} width={CW - 3} height={TH} rx="2"
                          fill={stop ? 'var(--cell)' : hasI ? 'var(--reg-wash)' : 'var(--cell)'}
                          stroke={stop ? 'var(--ink-3)' : hasI ? 'var(--reg)' : 'var(--rule)'} strokeDasharray={stop ? '3 2' : undefined} />
                        <text x={xOf(i) + (CW - 3) / 2} y={GY + 13} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{b},{t}</text>
                        {hasI ? (
                          <text x={xOf(i) + (CW - 3) / 2} y={GY + 29} fontSize="11.5" textAnchor="middle" fontWeight="600"
                            style={{ fill: stop ? 'var(--ink-3)' : 'var(--reg)', textDecoration: stop ? 'line-through' : undefined }}>{i}</text>
                        ) : null}
                      </g>
                    );
                  })}
            </g>
          );
        })}
      </g>

      {/* device global memory */}
      {(['A', 'B', 'C'] as const).map((name, r) => (
        <g key={name}>
          <text x={14} y={AY + r * RH + 16} fontSize="12" fontWeight="600" style={{ fill: 'var(--global)' }}>{name}_d</text>
          {Array.from({ length: n }, (_, i) => {
            const hot = name !== 'C' && f.hot?.has(i);
            const stored = name === 'C' && f.stored?.has(i);
            const miss = name === 'C' && f.missing?.has(i);
            const v = name === 'A' ? data.A[i] : name === 'B' ? data.Bv[i] : stored ? sums[i] : null;
            return (
              <g key={i}>
                <rect x={xOf(i)} y={AY + r * RH} width={CW - 3} height={RH - 4} rx="2"
                  fill={miss ? 'var(--fail-wash)' : hot ? 'var(--global)' : stored ? 'var(--global-wash)' : 'var(--cell)'}
                  stroke={miss ? 'var(--fail)' : hot || stored ? 'var(--global)' : 'var(--rule)'} />
                <text x={xOf(i) + (CW - 3) / 2} y={AY + r * RH + 15.5} fontSize="11" textAnchor="middle"
                  style={{ fill: miss ? 'var(--fail)' : hot ? 'var(--page)' : v == null ? 'var(--ink-3)' : 'var(--ink)' }}>{v == null ? '?' : v}</text>
              </g>
            );
          })}
        </g>
      ))}
      <text x={X0} y={AY + 3 * RH + 12} fontSize="10.5" style={{ fill: 'var(--ink-2)' }}>
        {t(
          `device global memory, elements 0 to ${n - 1}. A question mark is memory nothing has written yet.`,
          `Bộ nhớ toàn cục của thiết bị, phần tử 0 đến ${n - 1}. Dấu hỏi là vị trí chưa được ghi.`,
        )}
      </text>
      {f.headline ? <text x={X0} y={382} fontSize="13" fontWeight="600">{f.headline}</text> : null}
    </svg>
    </div>
  );
}

const GOOD_STATEMENT = `vecAddKernel<<<(n + ${B} - 1) / ${B}, ${B}>>>(A_d, B_d, C_d, n);`;
const BAD_STATEMENT = `vecAddKernel<<<n / ${B}, ${B}>>>(A_d, B_d, C_d, n);`;
const QUEUED: BlockState[] = Array.from({ length: count.blocks }, () => 'queued');
const range = (a: number, b: number) => Array.from({ length: Math.max(0, b - a) }, (_, k) => a + k);
/** Elements the first `t` threads of the given blocks have reached, guard applied. */
const reached = (blocks: number[], t: number) =>
  new Set(blocks.flatMap((b) => range(0, Math.min(t, blockWork(n, B, b).working)).map((k) => globalIndex(b, B, k))));
const STOPPED = new Set(range(n, good.threads));
const [s0, s1] = count.steps;
const KERNEL_LINE = 'int i = blockIdx.x * blockDim.x + threadIdx.x;  if (i < n) C[i] = A[i] + B[i];';

type Translate = ReturnType<typeof useLanguage>['t'];
const beats: (Omit<Beat, 'draw'> & { draw: (p: number, t: Translate) => ReactNode })[] = [
  {
    clip: 'one-launch-1',
    label: 'The statement',
    vietnamese: { label: 'Câu lệnh', caption: 'Xem một câu lệnh khởi chạy. Host tính cấu hình trước. Hai mươi hai cộng bảy bằng hai mươi chín. Chia nguyên cho tám được ba. Vậy cần ba khối, tám luồng mỗi khối. Tiếp theo là các đối số: ba địa chỉ trên thiết bị và n bằng hai mươi hai, truyền theo giá trị.' },
    draw: (p, t) => (
      <Stage
        statement={GOOD_STATEMENT}
        hostLine={0}
        blocks={QUEUED.map(() => 'hidden')}
        strip={[
          p > 0.08 ? `${t('1. the configuration:', '1. cấu hình:')}  ${s0.text} = ${s0.value}` + (p > 0.26 ? t(
            `,  ${s1.text} = ${s1.value}  (whole numbers: ${showValue(s0.value / B, 'double')} becomes ${s1.value})`,
            `,  ${s1.text} = ${s1.value}  (chia nguyên: ${showValue(s0.value / B, 'double')} thành ${s1.value})`,
          ) : '') : '',
          p > 0.62 ? t(
            `2. the arguments:  A_d, B_d, C_d are three device addresses;  n = ${n}, passed by value`,
            `2. đối số: A_d, B_d, C_d là ba địa chỉ thiết bị, còn n = ${n} truyền theo giá trị`,
          ) : '',
        ]}
        headline={p > 0.42 ? t(`${count.blocks} blocks of ${B} threads`, `${count.blocks} khối, mỗi khối ${B} luồng`) : undefined}
      />
    ),
  },
  {
    clip: 'one-launch-2',
    label: 'It returns',
    vietnamese: { label: 'Câu lệnh trả về', caption: 'Runtime kiểm tra cấu hình rồi đưa lưới vào hàng đợi. Câu lệnh trả về. Host đã sang dòng tiếp theo mà chưa luồng nào trong lưới chạy. Kiểm tra trạng thái lỗi ngay ở đây sẽ phát hiện cấu hình mà thiết bị không thể đáp ứng.' },
    draw: (p, t) => (
      <Stage
        statement={GOOD_STATEMENT}
        hostLine={p > 0.45 ? 1 : 0}
        hostNote={p > 0.45 ? t('the statement has returned', 'câu lệnh đã trả về') : undefined}
        runtime={p > 0.12 ? t('configuration accepted', 'đã chấp nhận cấu hình') : t('checking the configuration', 'đang kiểm tra cấu hình')}
        queue={p > 0.28 ? range(0, count.blocks) : []}
        blocks={QUEUED.map(() => 'hidden')}
        strip={[
          p > 0.55 ? t('No thread has run yet.', 'Chưa luồng nào chạy.') : '',
          p > 0.72 ? t('A configuration the device cannot satisfy is reported here, on the next line.', 'Dòng tiếp theo báo lỗi nếu thiết bị không đáp ứng được cấu hình.') : '',
        ]}
      />
    ),
  },
  {
    clip: 'one-launch-3',
    label: 'The grid',
    vietnamese: { label: 'Lưới luồng', caption: 'Đây là lưới: ba khối, tám luồng mỗi khối. Mọi luồng chạy cùng ba dòng mã. Mỗi luồng mang cặp chỉ số của riêng mình: chỉ số của khối và chỉ số của luồng bên trong khối đó.' },
    draw: (p, t) => (
      <Stage
        statement={GOOD_STATEMENT}
        hostLine={1}
        runtime={t('configuration accepted', 'đã chấp nhận cấu hình')}
        queue={range(0, count.blocks)}
        blocks={QUEUED}
        gridOpacity={ramp(p, 0.02, 0.22)}
        strip={[p > 0.35 ? KERNEL_LINE : '', p > 0.6 ? t('Each box: block index, thread index.', 'Mỗi ô ghi chỉ số khối và chỉ số luồng.') : '']}
        headline={t(
          `${good.blocks} blocks × ${B} threads = ${good.threads} threads, one kernel`,
          `${good.blocks} khối × ${B} luồng = ${good.threads} luồng chạy cùng kernel`,
        )}
      />
    ),
  },
  {
    clip: 'one-launch-4',
    label: 'Two at a time',
    vietnamese: { label: 'Hai khối cùng lúc', caption: 'Thiết bị này tự chọn hai khối để chạy cùng lúc. Ở đây nó lấy khối hai và khối không trước. Khối một vẫn đợi. Mỗi luồng trong hai khối đang chạy tính chỉ số i rồi giữ nó trong thanh ghi riêng.' },
    draw: (p, t) => {
      const taken = p > 0.14;
      const done = Math.floor(ramp(p, 0.5, 0.92) * B + 0.001);
      return (
        <Stage
          statement={GOOD_STATEMENT}
          hostLine={1}
          runtime={taken
            ? t(`took block ${FIRST[0]} and block ${FIRST[1]}`, `đã lấy khối ${FIRST[0]} và ${FIRST[1]}`)
            : t('choosing blocks', 'đang chọn khối')}
          queue={taken ? SECOND : range(0, count.blocks)}
          slots={taken ? FIRST : []}
          blocks={QUEUED.map((_, b) => (taken && FIRST.includes(b) ? 'running' : 'queued'))}
          indexed={QUEUED.map((_, b) => (FIRST.includes(b) ? done : 0))}
          strip={[p > 0.45 ? t(
            `i = blockIdx.x * ${B} + threadIdx.x, in a register of its own for every thread`,
            `i = blockIdx.x * ${B} + threadIdx.x, lưu trong thanh ghi riêng của từng luồng`,
          ) : '']}
        />
      );
    },
  },
  {
    clip: 'one-launch-5',
    label: 'The guard',
    vietnamese: { label: 'Kiểm tra biên', caption: 'Giờ kiểm tra biên. Trong khối hai, hai luồng có i bằng hai mươi hai và hai mươi ba dừng lại. Các luồng khác đọc A và B rồi ghi tổng vào C. C được điền theo từng khối, ở đây khối hai và khối không chạy trước. Sau đó đến khối một.' },
    draw: (p, t) => {
      const second = p > 0.66;
      const t1 = Math.floor(ramp(p, 0.26, 0.58) * B + 0.001); // threads of the first wave that have stored
      const t2 = Math.floor(ramp(p, 0.78, 0.96) * B + 0.001);
      const stored = new Set([...reached(FIRST, t1), ...(second ? reached(SECOND, t2) : [])]);
      const hot = second
        ? new Set(t2 < B ? SECOND.map((b) => globalIndex(b, B, t2)) : [])
        : new Set(p > 0.22 && t1 < B ? FIRST.map((b) => globalIndex(b, B, t1)).filter((i) => i < n) : []);
      return (
        <Stage
          statement={GOOD_STATEMENT}
          hostLine={1}
          runtime={second
            ? t(`took block ${SECOND[0]}`, `đã lấy khối ${SECOND[0]}`)
            : t(`running block ${FIRST[0]} and block ${FIRST[1]}`, `đang chạy khối ${FIRST[0]} và ${FIRST[1]}`)}
          queue={second ? [] : SECOND}
          slots={second ? SECOND : FIRST}
          blocks={QUEUED.map((_, b) => (FIRST.includes(b) ? (second ? 'done' : 'running') : second ? 'running' : 'queued'))}
          indexed={QUEUED.map((_, b) => (FIRST.includes(b) || second ? B : 0))}
          stopped={p > 0.1 ? STOPPED : undefined}
          hot={hot}
          stored={stored}
          strip={[
            p > 0.1 ? t(
              `if (i < n): threads with i = ${[...STOPPED].join(' and ')} fail the test and stop`,
              `if (i < n): luồng có i = ${[...STOPPED].join(' và ')} không thỏa điều kiện và dừng`,
            ) : '',
            p > 0.26 ? t('C[i] = A[i] + B[i] for every other thread', 'các luồng còn lại tính C[i] = A[i] + B[i]') : '',
          ]}
        />
      );
    },
  },
  {
    clip: 'one-launch-6',
    label: 'Only now',
    vietnamese: { label: 'Chờ chạy xong', caption: 'Cả lưới đã chạy xong. Lời gọi đang chặn host bây giờ mới trả về. Đó là lời gọi chép kết quả về hoặc lời gọi đồng bộ. Mảng C đã hoàn chỉnh và vẫn sẽ giống như vậy nếu các khối chạy theo thứ tự khác.' },
    draw: (p, t) => (
      <Stage
        statement={GOOD_STATEMENT}
        hostLine={p > 0.3 ? 2 : 1}
        hostNote={p > 0.3 ? t('the blocking call returns now', 'lời gọi chặn đã trả về') : undefined}
        runtime={t('the grid has finished', 'lưới đã chạy xong')}
        blocks={QUEUED.map(() => 'done')}
        indexed={QUEUED.map(() => B)}
        stopped={STOPPED}
        stored={new Set(range(0, n))}
        strip={[p > 0.55 ? t(
          `Every order of ${count.blocks} blocks, 1 to ${count.blocks} at a time: ${every.runs} runs of the model.`,
          `Mọi thứ tự của ${count.blocks} khối, chạy 1 đến ${count.blocks} khối mỗi đợt: ${every.runs} lượt mô phỏng.`,
        ) : '']}
        headline={p > 0.62 ? t(`different results: ${every.distinct}`, `số kết quả phân biệt: ${every.distinct}`) : t('C is complete', 'C đã hoàn chỉnh')}
      />
    ),
  },
  {
    clip: 'one-launch-7',
    label: 'The bug',
    vietnamese: { label: 'Lỗi chia nguyên', caption: 'Giờ thử chia hai mươi hai cho tám mà không làm tròn lên. Chia nguyên chỉ được hai, nên khối số hai không được tạo. Không lời gọi nào báo lỗi. Các phần tử từ mười sáu đến hai mươi mốt của C giữ nguyên nội dung cũ trong vùng nhớ.' },
    draw: (p, t) => {
      const writtenThreads = Math.floor(ramp(p, 0.42, 0.62) * B + 0.001);
      const missing = new Set(bad.unprocessed.flatMap((r) => range(r.first, r.last + 1)));
      const ran = range(0, bad.blocks);
      return (
        <Stage
          statement={BAD_STATEMENT}
          hostLine={p > 0.36 ? 2 : 0}
          runtime={p > 0.3 ? t('configuration accepted', 'đã chấp nhận cấu hình') : t('nothing queued', 'hàng đợi trống')}
          blocks={QUEUED.map((_, b) => (b < bad.blocks ? (p > 0.62 ? 'done' : p > 0.36 ? 'running' : p > 0.24 ? 'queued' : 'hidden') : p > 0.24 ? 'ghost' : 'hidden'))}
          indexed={QUEUED.map((_, b) => (b < bad.blocks && p > 0.4 ? B : 0))}
          stored={reached(ran, p > 0.36 ? writtenThreads : 0)}
          missing={p > 0.66 ? missing : undefined}
          strip={[
            p > 0.08 ? `${badCount.steps[0].text} = ${badCount.steps[0].value}  ${t(
              `(whole numbers: ${showValue(n / B, 'double')} becomes ${badCount.blocks})`,
              `(chia nguyên: ${showValue(n / B, 'double')} thành ${badCount.blocks})`,
            )}` : '',
            p > 0.66 ? t(
              `elements ${bad.unprocessed[0].first} to ${bad.unprocessed[0].last}: no thread exists for them`,
              `phần tử ${bad.unprocessed[0].first} đến ${bad.unprocessed[0].last}: không có luồng xử lý`,
            ) : '',
          ]}
          headline={p > 0.24 ? t(
            `${bad.blocks} blocks, ${bad.threads} threads, ${bad.unprocessedCount} elements never written`,
            `${bad.blocks} khối, ${bad.threads} luồng, ${bad.unprocessedCount} phần tử bị bỏ sót`,
          ) : undefined}
        />
      );
    },
  },
];

export function OneLaunchScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch02" title={t('One launch, start to finish', 'Một lần khởi chạy từ đầu đến cuối')} beats={beats.map((beat) => ({
    ...beat,
    draw: (p) => beat.draw(p, t),
  }))} />;
}
