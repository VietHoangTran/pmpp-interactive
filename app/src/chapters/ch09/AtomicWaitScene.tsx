import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import {
  SCENE,
  SKEWED4,
  UNIFORM4,
  longestChain,
  sceneBins,
  sceneLoads,
  sceneLockstep,
  sceneOneBin,
  scenePrivatised,
  type Bar,
  type Timeline,
} from '../../sim/atomicrate';

// "Why one busy bin sets the pace" (section 9.3). Six beats, one narration clip each
// (content/ch09/narration/atomic-wait-N.txt). Every bar's start and end comes from
// sim/atomicrate.ts timeline(): DRAM at the book's 200-cycle example, the cache,
// shared-memory and issue figures illustrative (SCENE).
type Translate = ReturnType<typeof useLanguage>['t'];
const rowLabel = (row: string, t: Translate) => t(row, row.replace('thread', 'luồng').replace(/block (\d+) commit/, 'khối $1 gộp'));

const W = 720;
const H = 360;
const X0 = 128; // start of the time axis
const X1 = 704;
const TMAX = 3400;
const Y0 = 44;
const ROW = 23;
const x = (t: number) => X0 + (Math.min(t, TMAX) / TMAX) * (X1 - X0);
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const fmtInt = (n: number) => n.toLocaleString('en-US');

const LOADS = sceneLoads();
const ONE = sceneOneBin();
const LOCK = sceneLockstep();
const UNI = sceneBins(UNIFORM4);
const SKEW = sceneBins(SKEWED4);
const SKEW_CACHE = sceneBins(SKEWED4, SCENE.cache);
const PRIV = scenePrivatised();

type Tone = 'global' | 'shared';

function Bars({ tl, now, tone = (_b: Bar) => 'global' as Tone, label, valuesAt }: {
  tl: Timeline;
  now: number;
  tone?: (b: Bar) => Tone;
  label?: (b: Bar, i: number) => string;
  /** Put every value label at this time instead of after its own bar. */
  valuesAt?: number;
}) {
  const { t } = useLanguage();
  return (
    <g>
      {tl.bars.map((b, i) => {
        const y = Y0 + i * ROW;
        const rowTone = tone(b);
        const shown = now >= b.issue;
        const readTo = Math.min(now, b.readEnd);
        const storeFrom = b.storeStart ?? b.readEnd;
        const storeTo = Math.min(now, b.end);
        const done = now >= b.end;
        return (
          <g key={i} data-row={i} data-start={b.start} data-end={b.end}>
            <text x={X0 - 8} y={y + 14} fontSize="11" textAnchor="end">{label ? label(b, i) : rowLabel(b.row, t)}</text>
            <line x1={X0} x2={X1} y1={y + ROW - 2} y2={y + ROW - 2} stroke="var(--rule-soft)" />
            {shown && b.start > b.issue ? (
              <line x1={x(b.issue)} x2={x(Math.min(now, b.start))} y1={y + 10} y2={y + 10} stroke="var(--ink-3)" strokeDasharray="3 3" />
            ) : null}
            {shown && now > b.start ? (
              <rect x={x(b.start)} y={y + 3} width={Math.max(0.8, x(readTo) - x(b.start))} height={14} fill={`var(--${rowTone})`} />
            ) : null}
            {b.kind !== 'load' && now > storeFrom ? (
              <rect x={x(storeFrom)} y={y + 3} width={Math.max(0.8, x(storeTo) - x(storeFrom))} height={14}
                fill={`var(--${rowTone}-wash)`} stroke={`var(--${rowTone})`} strokeWidth="1" />
            ) : null}
            {done && b.kind !== 'load' ? (
              <text x={x(valuesAt ?? b.end) + 7} y={y + 14} fontSize="10" style={{ fill: b.kind === 'plain' ? 'var(--fail)' : 'var(--ink-2)' }}>
                {b.read}→{b.wrote}
              </text>
            ) : null}
          </g>
        );
      })}
    </g>
  );
}

function Axis({ rows }: { rows: number }) {
  const { t } = useLanguage();
  const y = Y0 + rows * ROW + 6;
  return (
    <g>
      <line x1={X0} x2={X1} y1={y} y2={y} stroke="var(--ink-2)" />
      {[0, 400, 800, 1200, 1600, 2000, 2400, 2800, 3200].map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={y} y2={y + 4} stroke="var(--ink-2)" />
          <text x={x(t)} y={y + 16} fontSize="10" textAnchor="middle">{t}</text>
        </g>
      ))}
      <text x={X1} y={y + 30} fontSize="10.5" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>{t('clock cycles', 'chu kỳ xung nhịp')}</text>
    </g>
  );
}

function Finish({ t, rows, show, label, ghost = false }: { t: number; rows: number; show: number; label: string; ghost?: boolean }) {
  return (
    <g opacity={show} data-finish={ghost ? undefined : t} data-ghost={ghost ? t : undefined}>
      <line x1={x(t)} x2={x(t)} y1={Y0 - 6} y2={Y0 + rows * ROW + 6} stroke={ghost ? 'var(--ink-3)' : 'var(--ink)'} strokeWidth={ghost ? 1 : 1.6} strokeDasharray={ghost ? '2 4' : '5 3'} />
      <text x={Math.min(x(t) + 4, X1 - 4)} y={Y0 - 10} fontSize="10.5" textAnchor={x(t) > X1 - 140 ? 'end' : 'start'} style={{ fill: ghost ? 'var(--ink-3)' : 'var(--ink)' }}>
        {label}
      </text>
    </g>
  );
}

/** The current time; hidden once the finish line `end` has been reached. */
function Now({ t, rows, end }: { t: number; rows: number; end: number }) {
  if (t <= 0 || t > TMAX || t >= end) return null;
  return <line x1={x(t)} x2={x(t)} y1={Y0 - 4} y2={Y0 + rows * ROW + 4} stroke="var(--ink-2)" strokeWidth="0.8" />;
}

function Value({ v, lost, total }: { v: number; lost?: number; total?: number }) {
  const { t } = useLanguage();
  return (
    <g data-bin-value={v} data-lost={lost ?? 0}>
      <rect x={X1 - 150} y={H - 46} width={150} height={38} rx="3" fill="var(--global-wash)" stroke="var(--global)" />
      <text x={X1 - 140} y={H - 31} fontSize="10.5" style={{ fill: 'var(--global)' }}>{t('the bin, global memory', 'ô đếm trong bộ nhớ toàn cục')}</text>
      <text x={X1 - 140} y={H - 14} fontSize="14" fontWeight="600">
        {v}
        {total != null ? <tspan fontSize="11" fontWeight="400">{t(` of ${total} updates`, ` / ${total} lượt cập nhật`)}</tspan> : null}
      </text>
      {lost ? (
        <text x={X1 - 156} y={H - 14} fontSize="12" fontWeight="600" textAnchor="end" style={{ fill: 'var(--fail)' }}>
          {t(`${lost} updates lost`, `mất ${lost} lượt cập nhật`)}
        </text>
      ) : null}
    </g>
  );
}

function Stage({ title, children, foot }: { title: ReactNode; children: ReactNode; foot?: ReactNode }) {
  const { t } = useLanguage();
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t('Timeline of memory requests', 'Dòng thời gian truy cập bộ nhớ')} style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <text x={10} y={18} fontSize="12.5" fontWeight="600">{title}</text>
      {children}
      <text x={10} y={H - 6} fontSize="9.5" style={{ fill: 'var(--ink-2)' }}>
        {foot ?? t(`memory access ${SCENE.dram} cycles (the book's example); one issue slot ${SCENE.issue} cycles (illustrative)`,
          `Truy cập bộ nhớ: ${SCENE.dram} chu kỳ theo sách. Khoảng cách phát yêu cầu: ${SCENE.issue} chu kỳ minh họa.`)}
      </text>
    </svg>
  );
}

/** Bin values reached by `now`: completed atomics only. */
const valueAt = (tl: Timeline, address: string, now: number) =>
  tl.bars.filter((b) => b.address === address && b.kind === 'atomic' && b.end <= now).reduce((m, b) => Math.max(m, b.wrote ?? 0), 0);

const beats = (t: Translate): Beat[] => [
  {
    clip: 'atomic-wait-1',
    label: 'Loads overlap',
    vietnamese: {
      label: 'Lượt nạp chồng lấp',
      caption: 'Tám luồng nạp từ tám địa chỉ khác nhau. Các yêu cầu được phát lần lượt, cách nhau vài chu kỳ, rồi cùng chờ dữ liệu. Cả tám lượt nạp hoàn tất chỉ sau hơn một độ trễ truy cập. Bộ nhớ giữ được thông lượng vì có nhiều yêu cầu đang chờ cùng lúc.',
    },
    draw: (p) => {
      const now = ramp(p, 0.05, 0.75) * LOADS.end * 1.08;
      return (
        <Stage title={t('8 threads load from 8 different addresses', '8 luồng nạp dữ liệu từ 8 địa chỉ khác nhau')}>
          <Axis rows={8} />
          <Bars tl={LOADS} now={now} />
          <Now t={now} rows={8} end={LOADS.end} />
          <Finish t={LOADS.end} rows={8} show={now >= LOADS.end ? 1 : 0} label={t(`all done at ${fmtInt(LOADS.end)} cycles`, `xong ở chu kỳ ${fmtInt(LOADS.end)}`)} />
          <text x={X0} y={H - 22} fontSize="12" opacity={ramp(p, 0.78, 0.9)}>
            {t('many requests in flight at once: the latencies overlap', 'nhiều yêu cầu đang chờ cùng lúc, nên các độ trễ chồng lên nhau')}
          </text>
        </Stage>
      );
    },
  },
  {
    clip: 'atomic-wait-2',
    label: 'One address',
    vietnamese: {
      label: 'Cùng một địa chỉ',
      caption: 'Giờ cũng tám luồng đó cộng một vào cùng ô đếm bằng phép nguyên tử. Mỗi phép giữ địa chỉ qua một lượt đọc rồi ghi, mất bốn trăm chu kỳ theo ví dụ trong sách. Lượt sau chỉ bắt đầu khi lượt trước kết thúc, nên tổng thời gian lên đến tám lần bốn trăm chu kỳ.',
    },
    draw: (p) => {
      const now = ramp(p, 0.05, 0.92) * ONE.end * 1.01;
      return (
        <Stage title={t('the same 8 threads: an atomic add on one bin', 'vẫn 8 luồng, mỗi luồng cộng nguyên tử vào cùng một ô đếm')}>
          <Axis rows={8} />
          <Finish t={LOADS.end} rows={8} show={1} label={t('loads', 'nạp dữ liệu')} ghost />
          <Bars tl={ONE} now={now} />
          <Now t={now} rows={8} end={ONE.end} />
          <Finish t={ONE.end} rows={8} show={now >= ONE.end ? 1 : 0} label={t(`done at ${fmtInt(ONE.end)} = 8 × ${2 * SCENE.dram} cycles`, `xong ở ${fmtInt(ONE.end)} = 8 × ${2 * SCENE.dram} chu kỳ`)} />
          <Value v={valueAt(ONE, 'bin', now)} />
          <text x={X0} y={H - 22} fontSize="11" opacity={ramp(p, 0.1, 0.2)}>
            {t(`each bar: load (${SCENE.dram}), then store (${SCENE.dram}); dashes: waiting for the bin`,
              `mỗi thanh: nạp (${SCENE.dram}) rồi ghi (${SCENE.dram}). Nét đứt: chờ ô đếm.`)}
          </text>
        </Stage>
      );
    },
  },
  {
    clip: 'atomic-wait-3',
    label: 'Without the atomic',
    vietnamese: {
      label: 'Bỏ phép nguyên tử',
      caption: 'Bỏ phép nguyên tử và cho warp tám lane lần lượt đọc, cộng rồi ghi đồng nhịp. Mọi lane cùng đọc số không và cùng ghi số một. Các luồng kết thúc nhanh, nhưng ô đếm chỉ bằng một. Bảy trong tám lượt cập nhật đã mất mà không có báo lỗi.',
    },
    draw: (p) => {
      const now = ramp(p, 0.05, 0.7) * LOCK.end * 1.08;
      const done = now >= LOCK.end;
      return (
        <Stage title={t('no atomic: a warp of 8 lanes reads, adds and writes in step', 'không nguyên tử: warp 8 lane đọc, cộng và ghi đồng nhịp')}>
          <Axis rows={8} />
          <Bars tl={LOCK} now={now} valuesAt={LOCK.end} />
          <Now t={now} rows={8} end={LOCK.end} />
          <Finish t={LOCK.end} rows={8} show={done ? 1 : 0} label={t(`done at ${fmtInt(LOCK.end)} cycles: fast`, `xong sớm ở chu kỳ ${fmtInt(LOCK.end)}`)} />
          <Value v={done ? LOCK.memory.bin : 0} lost={done ? LOCK.lost : 0} total={done ? LOCK.increments : undefined} />
          <text x={X0} y={H - 22} fontSize="11" opacity={ramp(p, 0.1, 0.2)}>
            {t('every lane reads 0 and writes 1', 'mọi lane đọc 0 và ghi 1')}
          </text>
        </Stage>
      );
    },
  },
  {
    clip: 'atomic-wait-4',
    label: 'Many bins',
    vietnamese: {
      label: 'Nhiều ô đếm',
      caption: 'Với nhiều ô đếm, nhiều chuỗi cập nhật chạy song song. Chia đều tám lượt cho bốn ô thì mỗi chuỗi dài hai lượt. Nếu phân bố lệch làm năm lượt dồn vào một ô, chuỗi đó quyết định thời gian hoàn thành. Ba ô còn lại xong sớm rồi rảnh.',
    },
    draw: (p) => {
      const skewed = p >= 0.45;
      const tl = skewed ? SKEW : UNI;
      const bins = skewed ? SKEWED4 : UNIFORM4;
      const now = (skewed ? ramp(p, 0.47, 0.9) : ramp(p, 0.04, 0.38)) * tl.end * 1.03;
      return (
        <Stage title={skewed ? t(`skewed: ${longestChain(SKEWED4)} of the 8 updates go to bin 0`, `phân bố lệch: ${longestChain(SKEWED4)}/8 lượt vào ô 0`)
          : t('uniform: 8 updates spread over 4 bins', 'phân bố đều: 8 lượt cập nhật chia cho 4 ô')}>
          <Axis rows={8} />
          {skewed ? <Finish t={UNI.end} rows={8} show={1} label={t('uniform', 'phân bố đều')} ghost /> : null}
          <Finish t={ONE.end} rows={8} show={1} label={t('one bin', 'một ô đếm')} ghost />
          <Bars tl={tl} now={now} label={(_b, i) => t(`thread ${i} → bin ${bins[i]}`, `luồng ${i} → ô ${bins[i]}`)} />
          <Now t={now} rows={8} end={tl.end} />
          <Finish t={tl.end} rows={8} show={now >= tl.end ? 1 : 0}
            label={t(`done at ${fmtInt(tl.end)}`, `xong ở chu kỳ ${fmtInt(tl.end)}`)} />
          <text x={X0} y={H - 22} fontSize="11.5" opacity={skewed ? ramp(p, 0.88, 0.95) : ramp(p, 0.3, 0.38)}>
            {skewed
              ? t("the busiest bin's chain sets the finish; bins 1 to 3 finish early and sit idle", 'ô bận nhất quyết định lúc hoàn thành. Các ô 1 đến 3 xong sớm rồi rảnh.')
              : t(`four chains of ${longestChain(UNIFORM4)}, side by side`, `bốn chuỗi song song, mỗi chuỗi ${longestChain(UNIFORM4)} lượt`)}
          </text>
        </Stage>
      );
    },
  },
  {
    clip: 'atomic-wait-5',
    label: 'Shorter links',
    vietnamese: {
      label: 'Rút ngắn mỗi lượt',
      caption: 'Các GPU được mô tả trong bài xử lý phép nguyên tử trong cache cấp cuối mà các bộ đa xử lý dùng chung. Sách nêu độ trễ cỡ vài chục chu kỳ thay vì hàng trăm. Từng lượt trong chuỗi ngắn lại, nhưng vẫn phải chạy lần lượt. Theo sách, thông lượng phép nguyên tử cải thiện ít nhất khoảng mười lần.',
    },
    draw: (p) => {
      const now = ramp(p, 0.08, 0.6) * SKEW_CACHE.end * 1.1;
      return (
        <Stage
          title={t('the same skewed chains, with the atomics done in the last-level cache', 'vẫn phân bố lệch, nhưng thực hiện phép nguyên tử trong cache cấp cuối')}
          foot={t(`cache access ${SCENE.cache} cycles and issue slot ${SCENE.issue} cycles: illustrative; the book says only "tens of cycles"`,
            `Minh họa: vào cache mất ${SCENE.cache} chu kỳ, khoảng phát ${SCENE.issue} chu kỳ. Sách chỉ nêu vài chục chu kỳ.`)}
        >
          <Axis rows={8} />
          <Finish t={SKEW.end} rows={8} show={1} label={t('in DRAM', 'qua DRAM')} ghost />
          <Bars tl={SKEW_CACHE} now={now} label={(_b, i) => t(`thread ${i} → bin ${SKEWED4[i]}`, `luồng ${i} → ô ${SKEWED4[i]}`)} />
          <Now t={now} rows={8} end={SKEW_CACHE.end} />
          <Finish t={SKEW_CACHE.end} rows={8} show={now >= SKEW_CACHE.end ? 1 : 0} label={t(`done at ${fmtInt(SKEW_CACHE.end)}`, `xong ở chu kỳ ${fmtInt(SKEW_CACHE.end)}`)} />
          <text x={X0} y={H - 22} fontSize="11.5" opacity={ramp(p, 0.62, 0.75)}>
            {t(`every link ${SCENE.dram / SCENE.cache} times shorter; the busiest bin still sets the pace`,
              `mỗi lượt ngắn hơn ${SCENE.dram / SCENE.cache} lần. Ô bận nhất vẫn quyết định thời gian.`)}
          </text>
        </Stage>
      );
    },
  },
  {
    clip: 'atomic-wait-6',
    label: 'Next: privatise',
    vietnamese: {
      label: 'Đếm riêng theo khối',
      caption: 'Mỗi khối có thể đếm trước vào ô riêng nằm trong bộ nhớ trên chip, nơi một phép nguyên tử chỉ tốn vài chu kỳ. Sau đó một luồng của mỗi khối cộng số đếm của khối vào ô chung. Chuỗi dài trong bộ nhớ toàn cục giảm còn một lượt gộp cho mỗi khối. Mục tiếp theo sẽ dùng kỹ thuật này.',
    },
    draw: (p) => {
      const now = ramp(p, 0.05, 0.75) * PRIV.end * 1.06;
      const rows = PRIV.bars.length;
      return (
        <Stage
          title={t('2 blocks of 4: count in a private copy, then commit once per block', '2 khối, mỗi khối 4 luồng: đếm riêng rồi gộp một lần mỗi khối')}
          foot={t(`shared memory ${SCENE.shared} cycles per access (illustrative; the book: "a few cycles"); commits ${SCENE.dram} cycles (the book's DRAM)`,
            `Mỗi lượt truy cập chia sẻ: ${SCENE.shared} chu kỳ minh họa. Gộp: ${SCENE.dram} chu kỳ theo DRAM trong sách.`)}
        >
          <Axis rows={rows} />
          <Finish t={ONE.end} rows={rows} show={1} label={t('all 8 on the global bin', 'cả 8 lượt vào ô chung')} ghost />
          <Bars tl={PRIV} now={now} tone={(b) => (b.address.startsWith('private') ? 'shared' : 'global')}
            label={(b) => (b.address.startsWith('private') ? `${rowLabel(b.row, t)} → ${t('copy', 'bản riêng')} ${b.address.slice(-1)}` : rowLabel(b.row, t))} />
          <Now t={now} rows={rows} end={PRIV.end} />
          <Finish t={PRIV.end} rows={rows} show={now >= PRIV.end ? 1 : 0} label={t(`done at ${fmtInt(PRIV.end)}`, `xong ở chu kỳ ${fmtInt(PRIV.end)}`)} />
          <Value v={valueAt(PRIV, 'bin', now)} />
          <text x={X0} y={H - 22} fontSize="11.5" opacity={ramp(p, 0.78, 0.9)}>
            {t('one short commit per block replaces the long global chain', 'mỗi khối gộp một lần để rút ngắn chuỗi vào ô chung')}
          </text>
        </Stage>
      );
    },
  },
];

export function AtomicWaitScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch09" title={t('Why one busy bin sets the pace', 'Vì sao ô đếm bận nhất quyết định tốc độ?')} beats={beats(t)} />;
}
