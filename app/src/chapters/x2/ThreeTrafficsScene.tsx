import type { ReactNode } from 'react';
import { useLanguage } from '../../lib/language';
import { Scene, type Beat } from '../../components/Scene';
import { byteRatio, bytesPerWeight, layer, passBytes, pipelinePasses, pipelineRelative, type Pass, type PipelineId } from '../../sim/qtraffic';

// "Three ways to feed one GEMV": the same 4096 → 4096 layer at batch 1 with float32
// activations, fed by float32 weights, by Q4_0 weights dequantised in a separate kernel, and
// by Q4_0 weights unpacked inside the GEMV. At a fixed bandwidth, bytes are time: every
// stream's length and every finishing time is computed by qtraffic.ts (pipelinePasses), on a
// clock whose unit is the float32 GEMV's time. Five beats, one narration clip each
// (content/x2/narration/three-traffics-N.txt).

const L = layer('4096x4096');
const B = 1;
const ACT = 4;
const F: 'q4_0' = 'q4_0';
const ROWS: { id: PipelineId; label: string }[] = [
  { id: 'f32', label: 'float32 weights' },
  { id: 'unfused-f32', label: 'Q4_0, dequantised first' },
  { id: 'fused', label: 'Q4_0, fused' },
];
const passes = (id: PipelineId) => pipelinePasses(id, F, L, B, ACT);
const F32_BYTES = passBytes(passes('f32'));
/** Finishing time of a pipeline, in units of the float32 GEMV. */
const finish = (id: PipelineId) => pipelineRelative(id, F, L, B, ACT);
const T_MAX = finish('unfused-f32');

const W = 720;
const H = 350;
const X0 = 150; // where time 0 sits on the tracks
const SCALE = (W - X0 - 100) / T_MAX; // pixels per float32-GEMV time
const tx = (t: number) => X0 + t * SCALE;
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const f2 = (v: number) => v.toFixed(2);

type Translate = ReturnType<typeof useLanguage>['t'];
const SHORT: Partial<Record<Pass['kind'], { label: string }>> = {
  'read-weights': { label: 'read weights' },
  'write-copy': { label: 'write the copy' },
  'read-copy': { label: 'read it back' },
};
const passLabel = (p: Pass, t: Translate) => t(p.label, {
  'read-weights': p.label.includes('Q4_0') ? 'đọc trọng số Q4_0' : 'đọc trọng số float32',
  'read-x': 'đọc giá trị kích hoạt X',
  'write-y': 'ghi đầu ra Y',
  'write-copy': 'ghi bản sao float32',
  'read-copy': 'đọc lại bản sao float32',
}[p.kind]);
const decimal = (v: string | number, t: Translate) => t(String(v), String(v).replace('.', ','));
const fillOf = (k: Pass['kind']) => (k === 'write-copy' || k === 'read-copy' ? 'var(--global-wash)' : 'var(--global)');

/** The pipe between memory and the kernel, with what is crossing it now. */
function Pipe({ label, toMemory, flow, unpack }: { label: string; toMemory?: boolean; flow: number; unpack?: number }) {
  const y = 44;
  const dash = (flow * 120) % 24;
  return (
    <g>
      <rect x={12} y={y - 26} width={104} height={52} rx="4" fill="var(--global-wash)" stroke="var(--global)" />
      <text x={64} y={y + 4} fontSize="12" textAnchor="middle" style={{ fill: 'var(--global)' }}>global memory</text>
      <rect x={W - 150} y={y - 26} width={138} height={52} rx="4" fill="var(--page)" stroke="var(--ink-2)" />
      <text x={W - 81} y={y - 6} fontSize="12" textAnchor="middle">the kernel</text>
      {unpack ? (
        <g opacity={unpack} data-unpack>
          <rect x={W - 142} y={y + 2} width={56} height={18} rx="3" fill="var(--reg-wash)" stroke="var(--reg)" />
          <text x={W - 114} y={y + 15} fontSize="10" textAnchor="middle" style={{ fill: 'var(--reg)' }}>unpack</text>
          <text x={W - 80} y={y + 15} fontSize="11" textAnchor="middle">→</text>
          <rect x={W - 72} y={y + 2} width={54} height={18} rx="3" fill="var(--reg-wash)" stroke="var(--reg)" />
          <text x={W - 45} y={y + 15} fontSize="10" textAnchor="middle" style={{ fill: 'var(--reg)' }}>multiply</text>
        </g>
      ) : null}
      <rect x={116} y={y - 9} width={W - 266} height={18} fill="var(--page)" stroke="var(--rule)" />
      <line x1={118} x2={W - 152} y1={y} y2={y} stroke="var(--global)" strokeWidth="6" strokeDasharray="12 12"
        strokeDashoffset={toMemory ? dash : -dash} opacity={flow > 0 ? 0.7 : 0.15} />
      <text x={W / 2 - 10} y={y + 26} fontSize="11.5" textAnchor="middle" data-crossing={label}>
        {label ? (toMemory ? '← ' : '') + label + (toMemory ? '' : ' →') : 'nothing crossing'}
      </text>
    </g>
  );
}

/** One pipeline as segments on the time axis, filled up to the clock. */
function Track({ id, y, clock, show = 1, finishLabel }: { id: PipelineId; y: number; clock: number; show?: number; finishLabel?: ReactNode }) {
  const ps = passes(id);
  let t = 0;
  const end = finish(id);
  return (
    <g opacity={show} data-pipeline={id} data-finish={f2(end)}>
      <text x={X0 - 8} y={y + 13} fontSize="11.5" textAnchor="end">{ROWS.find((r) => r.id === id)!.label}</text>
      <rect x={tx(0)} y={y} width={end * SCALE} height={18} fill="none" stroke="var(--rule)" />
      {ps.map((p, i) => {
        const d = p.bytes / F32_BYTES;
        const x = tx(t);
        const filled = clamp((clock - t) / Math.max(d, 1e-9));
        t += d;
        return (
          <g key={i} data-pass={p.kind} data-bytes={p.bytes}>
            <rect x={x} y={y} width={Math.max(d * SCALE * filled, filled > 0 ? 0.8 : 0)} height={18}
              fill={fillOf(p.kind)} stroke={p.kind === 'write-copy' || p.kind === 'read-copy' ? 'var(--global)' : 'none'} />
            {d * SCALE > 70 && filled > 0.5 && SHORT[p.kind] ? (
              <text x={x + (d * SCALE) / 2} y={y + 13} fontSize="10.5" textAnchor="middle"
                style={{ fill: p.kind === 'read-weights' ? 'var(--page)' : 'var(--ink)' }}>{SHORT[p.kind]?.label}</text>
            ) : null}
          </g>
        );
      })}
      {finishLabel && clock >= end ? (
        <text x={tx(end) + 6} y={y + 13} fontSize="11.5" fontWeight="600" data-finish-label>{finishLabel}</text>
      ) : null}
    </g>
  );
}

function Stage({ crossing, toMemory, flow, unpack, tracks, clock, headline, legend = true }: {
  crossing: string; toMemory?: boolean; flow: number; unpack?: number;
  tracks: { id: PipelineId; show?: number; label?: ReactNode }[];
  clock: number; headline: ReactNode; legend?: boolean;
}) {
  const { t: translate } = useLanguage();
  const top = 112;
  const gap = 46;
  const bottom = top + gap * 3 - 10;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Byte streams through one memory pipe" style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <Pipe label={crossing} toMemory={toMemory} flow={flow} unpack={unpack} />
      {[0, 0.5, 1, 1.5, 2].map((v) => (
        <g key={v}>
          <line x1={tx(v)} x2={tx(v)} y1={top - 8} y2={bottom} stroke="var(--rule-soft)" />
          <text x={tx(v)} y={bottom + 14} fontSize="10.5" textAnchor="middle">{decimal(v, translate)}</text>
        </g>
      ))}
      <text x={tx(T_MAX / 2)} y={bottom + 30} fontSize="11" textAnchor="middle">time, in units of the float32 GEMV (fixed bandwidth)</text>
      <line x1={tx(1)} x2={tx(1)} y1={top - 14} y2={bottom} stroke="var(--ink)" strokeDasharray="4 3" />
      <text x={tx(1) + 4} y={top - 16} fontSize="10.5">float32 finish line</text>
      {tracks.map((t, i) => (
        <Track key={t.id} id={t.id} y={top + i * gap} clock={clock} show={t.show} finishLabel={t.label} />
      ))}
      <line x1={tx(Math.min(clock, T_MAX))} x2={tx(Math.min(clock, T_MAX))} y1={top - 6} y2={bottom} stroke="var(--reg)" strokeWidth="2" data-clock={f2(clock)} />
      <text x={tx(Math.min(clock, T_MAX))} y={top - 4} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--reg)' }}>{decimal(f2(clock), translate)}</text>
      {legend ? (
        <g>
          <rect x={14} y={H - 46} width={12} height={10} fill="var(--global)" />
          <text x={30} y={H - 37} fontSize="10.5">weights, activations, outputs</text>
          <rect x={196} y={H - 46} width={12} height={10} fill="var(--global-wash)" stroke="var(--global)" />
          <text x={212} y={H - 37} fontSize="10.5">a dequantised copy, written and read back</text>
        </g>
      ) : null}
      <text x={14} y={H - 12} fontSize="12.5" fontWeight="600" data-headline>{headline}</text>
    </svg>
  );
}

/** Which pass of a pipeline is crossing the pipe at time t (in float32 units). */
function crossingAt(id: PipelineId, t: number): Pass | null {
  let s = 0;
  for (const p of passes(id)) {
    const d = p.bytes / F32_BYTES;
    if (t < s + d) return p;
    s += d;
  }
  return null;
}
const unfused = passes('unfused-f32');
const ioShare = (passes('fused').filter((p) => p.kind === 'read-x' || p.kind === 'write-y').reduce((s, p) => s + p.bytes, 0) / passBytes(passes('fused'))) * 100;

const localizedBeats = (t: Translate): Beat[] => [
  {
    clip: 'three-traffics-1',
    vietnamese: { label: 'Chuẩn float32', caption: 'Đây là một phép nhân ma trận với vector, như ở mỗi bước giải mã. Trọng số nằm trong bộ nhớ toàn cục dưới dạng float32, mỗi trọng số bốn byte. Để tới kernel, chúng đi qua cùng một kênh có băng thông cố định. Đồng hồ chạy trong khi dữ liệu đi qua. Khi byte cuối cùng tới nơi, phép nhân hoàn tất. Ta lấy thời gian đó làm đơn vị.' },
    label: 'Float32',
    draw: (p) => {
      const clock = ramp(p, 0.05, 0.9) * finish('f32');
      const c = crossingAt('f32', clock);
      return (
        <Stage crossing={c && clock < finish('f32') ? passLabel(c, t) : ''} flow={c ? clock : 0} clock={clock}
          tracks={[{ id: 'f32', label: t(`done at ${f2(finish('f32'))}`, `Xong ở ${decimal(f2(finish('f32')), t)}`) }]}
          headline={t(`4 bytes per weight, ${(L.in * L.out / 1e6).toFixed(1)} million weights`, `4 byte mỗi trọng số, ${decimal((L.in * L.out / 1e6).toFixed(1), t)} triệu trọng số`)} />
      );
    },
  },
  {
    clip: 'three-traffics-2',
    vietnamese: { label: 'Q4_0 ít byte', caption: 'Giờ lưu cùng các trọng số dưới dạng Q4_0. Mỗi trọng số dùng một mã bốn bit, và cứ ba mươi hai trọng số dùng chung một hệ số tỉ lệ hai byte. Bình quân là bốn phẩy năm bit mỗi trọng số, nên luồng dữ liệu chỉ dài khoảng một phần bảy. Giá trị kích hoạt và đầu ra chiếm một phần rất nhỏ trong tổng số byte.' },
    label: 'Q4_0 is short',
    draw: (p) => {
      const clock = ramp(p, 0.15, 0.55) * finish('fused');
      return (
        <Stage crossing={clock < finish('fused') && clock > 0 ? t(`read Q4_0 weights, ${bytesPerWeight(F)} bytes each`, `đọc trọng số Q4_0, ${decimal(bytesPerWeight(F), t)} byte mỗi trọng số`) : ''} flow={clock} clock={clock}
          tracks={[{ id: 'f32', show: 0.35 }, { id: 'fused', show: 1, label: t(`${f2(finish('fused'))}: about 1/${Math.round(byteRatio(F))}`, `${decimal(f2(finish('fused')), t)} ≈ 1/${Math.round(byteRatio(F))}`) }]}
          headline={p < 0.6 ? t('the same weights, 4.5 bits each', 'cùng số trọng số, 4,5 bit mỗi trọng số') : t(`activations and outputs: ${ioShare.toFixed(2)} % of the bytes`, `kích hoạt và đầu ra chiếm ${decimal(ioShare.toFixed(2), t)}% tổng số byte`)} legend={false} />
      );
    },
  },
  {
    clip: 'three-traffics-3',
    vietnamese: { label: 'Hai kernel', caption: 'Ở cách chạy hai kernel, kernel đầu đọc luồng ngắn, đổi từng mã về float32 và ghi cả bản sao ra bộ nhớ. Kernel thứ hai đọc lại bản sao để nhân ma trận với vector. Bản sao đi qua kênh hai lần nên thời gian vượt mốc float32 và dài hơn gấp đôi một chút.' },
    label: 'Unfused',
    draw: (p) => {
      const clock = ramp(p, 0.04, 0.92) * finish('unfused-f32');
      const c = crossingAt('unfused-f32', clock);
      return (
        <Stage crossing={c && clock < finish('unfused-f32') ? `kernel ${c.kernel}: ${passLabel(c, t)}` : ''} toMemory={c?.kind === 'write-copy' || c?.kind === 'write-y'}
          flow={c ? clock : 0} clock={clock}
          tracks={[{ id: 'f32', show: 0.35 }, { id: 'unfused-f32', label: decimal(f2(finish('unfused-f32')), t) }]}
          headline={clock > 1 ? t('past the float32 finish line', 'đã qua mốc hoàn thành của float32') : t(`${unfused[0].label}, then ${unfused[1].label}, then ${unfused[2].label}`, 'đọc mã, ghi bản sao float32, rồi đọc lại bản sao')} />
      );
    },
  },
  {
    clip: 'three-traffics-4',
    vietnamese: { label: 'Hợp nhất', caption: 'Cách hợp nhất chỉ đọc luồng ngắn một lần. Kernel tách mã trong thanh ghi sau khi nạp và trước khi nhân. Các phép dùng mặt nạ và dịch bit tốn lệnh tính. Chúng không truyền thêm byte qua kênh, nên thời gian chỉ vào khoảng một phần bảy mốc float32.' },
    label: 'Fused',
    draw: (p) => {
      const clock = ramp(p, 0.1, 0.6) * finish('fused');
      return (
        <Stage crossing={clock > 0 && clock < finish('fused') ? t('read Q4_0 weights once', 'đọc trọng số Q4_0 một lần') : ''} flow={clock} clock={clock} unpack={ramp(p, 0.05, 0.3)}
          tracks={[{ id: 'f32', show: 0.35 }, { id: 'unfused-f32', show: 0.35 }, { id: 'fused', label: decimal(f2(finish('fused')), t) }]}
          headline={t('unpacked between load and multiply: nothing extra crosses the pipe', 'tách mã giữa lượt nạp và phép nhân, không truyền thêm byte')} />
      );
    },
  },
  {
    clip: 'three-traffics-5',
    vietnamese: { label: 'Đặt cạnh nhau', caption: 'Đặt cạnh nhau, cách chạy hai kernel mất khoảng hai phẩy một lần thời gian của float32. Cách hợp nhất nhanh hơn khoảng bảy lần. Hai tỉ số này mới tính số byte. Trên thiết bị thật còn có chi phí tách mã, áp hệ số tỉ lệ và phần băng thông chưa dùng hết. Các bài thực hành đo mức tăng tốc thực tế.' },
    label: 'Side by side',
    draw: (p) => {
      const clock = ramp(p, 0.02, 0.5) * T_MAX;
      return (
        <Stage crossing="" flow={0} clock={clock}
          tracks={[
            { id: 'f32', label: decimal('1.00', t) },
            { id: 'unfused-f32', label: `${decimal(f2(finish('unfused-f32')), t)} × float32` },
            { id: 'fused', label: t(`${f2(1 / finish('fused'))} × faster`, `nhanh gấp ${decimal(f2(1 / finish('fused')), t)} lần`) },
          ]}
          headline={p > 0.6 ? t('bytes model only: your device decides how much of the lead survives', 'mô hình chỉ tính byte, mức tăng tốc thực tế tùy thiết bị') : t('three finishing times, from the bytes alone', 'ba thời điểm hoàn tất, tính từ số byte')} />
      );
    },
  },
];

export function ThreeTrafficsScene() {
  const { t } = useLanguage();
  return <Scene chapter="x2" title="Three ways to feed one GEMV" beats={localizedBeats(t)} />;
}
