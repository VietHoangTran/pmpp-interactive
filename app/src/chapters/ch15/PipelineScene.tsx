import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { roles, speedup, timeline, type Timeline } from '../../sim/gemmpipe';

// "Loading the next tile while computing this one": the two-lane timelines of
// Figs. 15.12 and 15.13 for four tile pairs, rearranging themselves. Every box and
// barrier is drawn from src/sim/gemmpipe.ts (timeline); nothing is placed by hand.
// Six beats, one narration clip each (content/ch15/narration/pipeline-N.txt).
// Lanes is also the drawing of section 15.8's Gantt explorer.

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
type Translate = ReturnType<typeof useLanguage>['t'];
const units = (v: number, t: Translate) =>
  `${Number(v.toFixed(2))} ${t(v === 1 ? 'unit' : 'units', 'đơn vị')}`;

export interface LanesProps {
  tl: Timeline;
  /** Where time 0 is, and the top of the drawing. */
  x: number;
  y: number;
  /** Pixels per time unit. */
  scale: number;
  title?: ReactNode;
  /** Draw only what has happened by this time. */
  upTo?: number;
  /** Barrier labels: none, only the true ones, or all. */
  deps?: 'none' | 'true' | 'all';
  /** Opacity of the barriers that guard only reuse (the false dependences). */
  falseOpacity?: number;
  /** Write the buffer under each box. */
  bufs?: boolean;
  dim?: boolean;
  /** Index of a barrier to draw heavier. */
  hiBarrier?: number;
}

/** Height of one Lanes drawing, with room for barrier labels. */
export const LANES_H = 92;

/** One schedule as two lanes, memory hardware above compute hardware. */
export function Lanes({ tl, x, y, scale, title, upTo = Infinity, deps = 'none', falseOpacity = 1, bufs = false, dim = false, hiBarrier }: LanesProps) {
  const { t } = useLanguage();
  const X = (t: number) => x + t * scale;
  const memY = y + 10;
  const compY = y + 42;
  const H = 28;
  const done = Math.min(upTo, tl.total);
  return (
    <g data-scheme={tl.scheme} data-total={tl.total} data-n={tl.n} opacity={dim ? 0.45 : 1}>
      {title ? (
        <text x={x} y={y} fontSize="12.5" fontWeight="600" style={{ fill: 'var(--ink)' }}>{title}</text>
      ) : null}
      <text x={x - 8} y={memY + 18} fontSize="11" textAnchor="end" style={{ fill: 'var(--global)' }}>{t('memory', 'bộ nhớ')}</text>
      <text x={x - 8} y={compY + 18} fontSize="11" textAnchor="end" style={{ fill: 'var(--reg)' }}>{t('compute', 'tính toán')}</text>
      <line x1={x} x2={X(tl.total)} y1={memY + H + 2} y2={memY + H + 2} stroke="var(--rule)" />
      <line x1={x} x2={X(tl.total)} y1={compY + H + 2} y2={compY + H + 2} stroke="var(--rule)" />
      {tl.boxes.map((b, i) => {
        if (b.start >= upTo) return null;
        const full = (b.end - b.start) * scale;
        const w = Math.max(0, Math.min(upTo, b.end) - b.start) * scale;
        const top = b.lane === 'mem' ? memY : compY;
        const mem = b.lane === 'mem';
        const label = mem
          ? full >= 84 ? t(`Load A${b.tile} B${b.tile}`, `Nạp A${b.tile} B${b.tile}`) : full >= 40 ? `A${b.tile} B${b.tile}` : `${b.tile}`
          : full >= 84 ? t(`Compute C${b.tile}`, `Tính C${b.tile}`) : full >= 22 ? `C${b.tile}` : `${b.tile}`;
        const show = w >= full - 0.5;
        return (
          <g key={i}>
            <rect data-lane={b.lane} data-tile={b.tile} data-start={b.start} data-end={b.end} data-buf={b.buf}
              x={X(b.start) + 0.5} y={top} width={Math.max(0, w - 1)} height={H} rx="2"
              fill={mem ? 'var(--global-wash)' : 'var(--reg-wash)'} stroke={mem ? 'var(--global)' : 'var(--reg)'} />
            {show ? (
              <text x={X(b.start) + full / 2} y={top + (bufs ? 12 : 18)} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--ink)' }}>
                {label}
              </text>
            ) : null}
            {show && bufs ? (
              <text x={X(b.start) + full / 2} y={top + 24} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--shared)' }}>
                {full >= 60 ? t(`buffer ${b.buf}`, `đệm ${b.buf}`) : `b${b.buf}`}
              </text>
            ) : null}
          </g>
        );
      })}
      {tl.barriers.map((bar, i) => {
        if (bar.start > upTo) return null;
        const onlyReuse = bar.reuse && !bar.arrival;
        const op = onlyReuse ? falseOpacity : 1;
        if (op <= 0.01) return null;
        const hi = hiBarrier === i;
        const label = deps === 'all' || (deps === 'true' && bar.arrival) ? (bar.arrival ? t('true', 'thật') : t('false', 'giả')) : null;
        return (
          <g key={'b' + i} opacity={op} data-barrier={i} data-arrival={bar.arrival} data-reuse={bar.reuse}>
            {bar.end > bar.start ? (
              <rect x={X(bar.start)} y={memY - 4} width={(bar.end - bar.start) * scale} height={compY + H + 8 - memY} fill="var(--rule)" />
            ) : null}
            <line x1={X(bar.start)} x2={X(bar.start)} y1={memY - 4} y2={compY + H + 4}
              stroke="var(--ink)" strokeWidth={hi ? 3 : 1.6} strokeDasharray={hi ? undefined : '4 3'} />
            {label ? (
              <text x={X(bar.start)} y={compY + H + 18} fontSize="10" textAnchor="middle" fontWeight={hi ? 700 : 400} style={{ fill: 'var(--ink-2)' }}>
                {label}
              </text>
            ) : null}
          </g>
        );
      })}
      {done >= tl.total ? (
        <text x={X(tl.total) + 8} y={compY + 2} fontSize="12" fontWeight="600" style={{ fill: 'var(--ink)' }}>{units(tl.total, t)}</text>
      ) : null}
    </g>
  );
}

// ---------------------------------------------------------------- the scene
const N = 4;
const X0 = 92;
const W = 560; // pixels for the longest timeline of a beat
const base = timeline('two-barriers', N, 1, 1);
const dbl = timeline('double-buffered', N, 1, 1);
const pipe = timeline('pipelined', N, 1, 1);
const slowBase = timeline('two-barriers', N, 3, 1);
const slowPipe = timeline('pipelined', N, 3, 1);
const S1 = W / base.total;
const S5 = W / pipe.total; // one timeline in part 5: drawn larger so each iteration has room for its labels
const S6 = W / slowBase.total;
const pct = (v: number) => `${Math.round(v * 100)}%`;

function Stage({ beat, children, headline, sub }: { beat: number; children: ReactNode; headline: ReactNode; sub?: ReactNode }) {
  const { t } = useLanguage();
  return (
    <svg data-beat={beat} viewBox="0 0 720 330" role="img" aria-label={t('Memory and compute lanes of one block over time', 'Hoạt động bộ nhớ và tính toán của một khối theo thời gian')} style={{ width: '100%', maxWidth: 720, display: 'block' }}>
      <text x={20} y={24} fontSize="13.5" fontWeight="600" style={{ fill: 'var(--ink)' }}>{headline}</text>
      {children}
      {sub ? <text x={20} y={318} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{sub}</text> : null}
    </svg>
  );
}

function rolesRow(tl: Timeline, y: number, scale: number, upTo: number, t: Translate) {
  return tl.spans
    .filter((s) => s.label.startsWith('iteration') && s.start <= upTo)
    .map((s) => {
      const i = Number(s.label.split(' ')[1]);
      const r = roles(i);
      const cx = X0 + ((s.start + s.end) / 2) * scale;
      return (
        <g key={s.label} data-iter={i} data-curr={r.curr} data-next={r.next}>
          <text x={cx} y={y} fontSize="11" textAnchor="middle" style={{ fill: 'var(--ink)' }}>{t(s.label, `vòng lặp ${i}`)}</text>
          <text x={cx} y={y + 15} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--shared)' }}>curr {r.curr}, next {r.next}</text>
        </g>
      );
    });
}

const beats = (t: Translate): Beat[] => [
  {
    clip: 'pipeline-1',
    label: 'One block alone',
    vietnamese: {
      label: 'Chỉ một khối',
      caption: 'Ở mục trước, mỗi SM chỉ chạy một khối. Hãy quan sát phần cứng nạp dữ liệu và phần cứng tính toán. Bộ nhớ nạp ô A không và B không trong khi đơn vị tính toán chờ. Khi đơn vị tính toán làm việc, bộ nhớ lại rảnh. Vì không có khối thứ hai trên SM nên không có việc xen vào các khoảng chờ đó. Mỗi bên chỉ hoạt động một nửa thời gian.',
    },
    draw: (p) => (
      <Stage beat={1} headline={t('one block per SM: load, wait, compute, wait', 'Một khối mỗi SM: nạp, chờ, tính, chờ')}
        sub={p > 0.9 ? t(`memory busy ${pct(base.memUtil)} of the time, compute busy ${pct(base.compUtil)}`, `Bộ nhớ hoạt động ${pct(base.memUtil)} thời gian, đơn vị tính toán ${pct(base.compUtil)}`) : undefined}>
        <Lanes tl={base} x={X0} y={70} scale={S1} upTo={ramp(p, 0.04, 0.88) * base.total} title={t('one buffer, two barriers per iteration', 'Một bộ đệm, hai điểm đồng bộ mỗi vòng')} />
      </Stage>
    ),
  },
  {
    clip: 'pipeline-2',
    label: 'Two kinds of barrier',
    vietnamese: {
      label: 'Hai loại điểm đồng bộ',
      caption: 'Mỗi vòng lặp có hai điểm đồng bộ. Điểm sau khi nạp xử lý phụ thuộc thật. Các luồng phải chờ mọi phần tử vào đủ mới được tính. Điểm sau khi tính xử lý phụ thuộc giả. Lượt nạp tiếp theo không cần kết quả của phép tính này. Nó chỉ chờ để tránh ghi đè các ô mà luồng khác vẫn đang đọc.',
    },
    draw: (p) => (
      <Stage beat={2} headline={p < 0.45 ? t('after the loads: a true dependence', 'Sau khi nạp: phụ thuộc thật') : t('after the compute: a false dependence', 'Sau khi tính: phụ thuộc giả')}
        sub={p < 0.45 ? t('the data has to arrive before anyone computes with it', 'Mọi dữ liệu phải được nạp trước khi bất kỳ luồng nào tính') : t('the next load only waits so as not to overwrite tiles still being read', 'Lượt nạp kế tiếp chờ để tránh ghi đè ô đang được đọc')}>
        <Lanes tl={base} x={X0} y={70} scale={S1} deps={p < 0.45 ? 'true' : 'all'} title={t('one buffer, two barriers per iteration', 'Một bộ đệm, hai điểm đồng bộ mỗi vòng')} />
      </Stage>
    ),
  },
  {
    clip: 'pipeline-3',
    label: 'Two buffers',
    vietnamese: {
      label: 'Hai bộ đệm',
      caption: 'Thêm một bộ đệm cho cặp ô tiếp theo loại bỏ phụ thuộc giả, nên có thể bỏ điểm đồng bộ tương ứng. Hãy nhìn hai hàng thời gian. Cặp ô tiếp theo vẫn được nạp ở vòng sau, khi phần tính toán hiện tại đã xong. Nạp và tính vẫn thay phiên nhau. Bốn cặp ô vẫn tốn tám đơn vị thời gian.',
    },
    draw: (p) =>
      p < 0.4 ? (
        <Stage beat={3} headline={t('a second buffer for the next pair', 'Thêm bộ đệm cho cặp ô tiếp theo')} sub={t('the barriers that guarded only the reuse of one buffer go', 'Bỏ các điểm đồng bộ chỉ dùng để bảo vệ bộ đệm đang đọc')}>
          <Lanes tl={base} x={X0} y={70} scale={S1} deps="all" falseOpacity={1 - ramp(p, 0.08, 0.36)} title={t('one buffer, two barriers per iteration', 'Một bộ đệm, hai điểm đồng bộ mỗi vòng')} />
        </Stage>
      ) : (
        <Stage beat={3} headline={t('two buffers: one barrier per iteration, still taking turns', 'Hai bộ đệm, một điểm đồng bộ mỗi vòng. Nạp và tính vẫn nối tiếp')}
          sub={t(`still ${units(dbl.total, t)}: the load of pair i + 1 sits in the next iteration, after compute i`, `Vẫn mất ${units(dbl.total, t)}. Cặp i + 1 được nạp sau khi tính cặp i`)}>
          <Lanes tl={dbl} x={X0} y={70} scale={S1} deps="true" bufs title={t('two buffers, not rotated', 'Hai bộ đệm, vòng lặp cũ')} />
        </Stage>
      ),
  },
  {
    clip: 'pipeline-4',
    label: 'Rotate the loop',
    vietnamese: {
      label: 'Đổi lịch vòng lặp',
      caption: 'Bây giờ đổi lịch vòng lặp. Bước mở đầu nạp ô số không. Sau đó mỗi vòng tính trên ô đã có, đồng thời nạp ô tiếp theo vào bộ đệm kia. Trình biên dịch có thể xen kẽ hai loại lệnh, để bộ nhớ và đơn vị tính toán chạy song song. Sau vòng lặp còn một lần tính cuối. Bốn ô mất năm đơn vị thời gian thay vì tám.',
    },
    draw: (p) => {
      const time = ramp(p, 0.08, 0.85) * pipe.total;
      return (
        <Stage beat={4} headline={t('iteration i computes pair i and loads pair i + 1', 'Vòng i tính cặp ô i và nạp cặp i + 1')}
          sub={p > 0.86 ? t(`${units(pipe.total, t)} instead of ${units(base.total, t)}: a speed-up of ${speedup(N, 1, 1)}`, `${units(pipe.total, t)} so với ${units(base.total, t)}, nhanh gấp ${speedup(N, 1, 1)} lần`) : undefined}>
          <Lanes tl={base} x={X0} y={70} scale={S1} dim title={t('before: one buffer, two barriers', 'Ban đầu: một bộ đệm, hai điểm đồng bộ')} />
          <Lanes tl={pipe} x={X0} y={190} scale={S1} upTo={time} bufs title={t('two buffers, pipelined (prologue, three iterations, one compute after the loop)', 'Đường ống hai bộ đệm: nạp trước, ba vòng lặp, tính cặp cuối')} />
        </Stage>
      );
    },
  },
  {
    clip: 'pipeline-5',
    label: 'curr and next',
    vietnamese: {
      label: 'Bộ đệm hiện tại và kế tiếp',
      caption: 'Hãy theo dõi hai bộ đệm. Ở vòng số không, bộ đệm số không giữ ô hiện tại và bộ đệm số một nhận ô tiếp theo. Ở vòng số một, hai bộ đệm đổi vai trò. Điểm đồng bộ cuối mỗi vòng làm hai việc. Nó bảo đảm ô tiếp theo đã nạp đủ trước khi có luồng sử dụng, và ngăn luồng nạp ghi vào bộ đệm mà luồng chậm hơn vẫn đang đọc.',
    },
    draw: (p) => {
      const hi = Math.min(pipe.barriers.length - 1, Math.floor(ramp(p, 0.15, 0.95) * pipe.barriers.length));
      const bar = pipe.barriers[hi];
      const text =
        hi === 0
          ? t('barrier after the prologue: tile 0 has arrived in buffer 0', 'Điểm đồng bộ sau bước mở đầu: ô 0 đã vào bộ đệm 0')
          : bar.reuse
            ? t(`barrier ${hi}: tile ${hi} has arrived, and buffer ${(hi - 1) & 1} is free for tile ${hi + 1}`, `Đồng bộ ${hi}: ô ${hi} đã nạp xong. Bộ đệm ${(hi - 1) & 1} sẵn sàng cho ô ${hi + 1}`)
            : t(`barrier ${hi}: tile ${hi} has arrived; no tile is left to load`, `Đồng bộ ${hi}: ô ${hi} đã nạp xong. Không còn ô nào cần nạp`);
      return (
        <Stage beat={5} headline={t('the buffers swap roles every iteration', 'Hai bộ đệm đổi vai trò sau mỗi vòng lặp')} sub={text}>
          <Lanes tl={pipe} x={X0} y={70} scale={S5} bufs deps="true" hiBarrier={hi} title={t('two buffers, pipelined', 'Đường ống hai bộ đệm')} />
          {rolesRow(pipe, 200, S5, pipe.total, t)}
        </Stage>
      );
    },
  },
  {
    clip: 'pipeline-6',
    label: 'Slow loads',
    vietnamese: {
      label: 'Nạp chậm',
      caption: 'Giờ mỗi lần nạp lâu gấp ba lần tính. Chạy chồng lấp chỉ có thể che giai đoạn ngắn hơn, nên bộ nhớ quyết định tốc độ. Bốn ô tốn mười ba đơn vị thời gian thay vì mười sáu. Mỗi lúc mô hình chỉ có một lần nạp. Phần cứng thực tế có thể chờ nhiều lượt nạp cùng lúc, nên các thư viện duy trì nhiều giai đoạn nạp đang thực hiện.',
    },
    draw: (p) => (
      <Stage beat={6} headline={t('loads three times longer than the compute', 'Nạp mất thời gian gấp ba lần tính')}
        sub={p > 0.5 ? t(`${units(slowPipe.total, t)} instead of ${units(slowBase.total, t)}: a speed-up of ${speedup(N, 3, 1).toFixed(2)}; the memory lane sets the pace`, `${units(slowPipe.total, t)} so với ${units(slowBase.total, t)}, nhanh gấp ${speedup(N, 3, 1).toFixed(2)} lần. Bộ nhớ quyết định tốc độ`) : undefined}>
        <Lanes tl={slowBase} x={X0} y={70} scale={S6} title={t('one buffer, two barriers', 'Một bộ đệm, hai điểm đồng bộ')} />
        <Lanes tl={slowPipe} x={X0} y={190} scale={S6} upTo={ramp(p, 0.1, 0.5) * slowPipe.total} title={t('two buffers, pipelined', 'Đường ống hai bộ đệm')} />
      </Stage>
    ),
  },
];

export function PipelineScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch15" title={t('Loading the next tile while computing this one', 'Nạp ô tiếp theo trong khi tính ô hiện tại')} beats={beats(t)} />;
}
