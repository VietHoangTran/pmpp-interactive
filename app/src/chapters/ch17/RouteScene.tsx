import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { countsAfter, gather, route } from '../../sim/sparseroute';

// "Routing tokens to experts": exercise 3's COO-to-CSR conversion (count, scan, scatter)
// as mixture-of-experts routing runs it, then the expert GEMMs on padded slices and the
// inverse permutation back to token order. Every number drawn comes from
// src/sim/sparseroute.ts (8 tokens, top-2, 4 experts, expert 2 unused, tiles of 4).
// Six beats, one narration clip each (content/ch17/narration/route-N.txt). Ours, not the
// book's: ch17-facts D5 to D7.
type Translate = ReturnType<typeof useLanguage>['t'];

const R = route();
const N = R.pairs.length; // 16
const SORTED = gather(R.pairs, R.scatter.order);

const W = 720;
const H = 450;
// the matrix of router picks
const MX = 64;
const MY = 46;
const MC = 24;
// counters and offsets
const CX = 300;
const OX = 500;
const OW = 40;
// strips
const SX = 40; // token-order strip and the compact expert-order strip: 16 slots of 40
const SW = 40;
const TOP = 176; // token-order strip
const MID = 266; // expert-order strip
const BOT = 352; // back in token order
const PX = 48; // the padded layout: 24 slots of 26
const PW = 26;
const BH = 34; // box height

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const ease = (t: number) => t * t * (3 - 2 * t);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const list = (xs: readonly number[]) => '[' + xs.join(', ') + ']';

/** Where pair i sits in each layout. */
const topX = (i: number) => SX + i * SW;
const compactX = (i: number) => SX + R.scatter.pos[i] * SW;
const paddedX = (i: number) => PX + R.paddedPos[i] * PW;

interface Box {
  i: number; // pair index
  x: number;
  y: number;
  w: number;
  hot?: boolean;
  dim?: boolean;
  note?: string; // small text under the box
}

function PairBox({ b }: { b: Box }) {
  const p = R.pairs[b.i];
  const narrow = b.w < 32;
  return (
    <g data-pair={b.i} opacity={b.dim ? 0.35 : 1}>
      <rect x={b.x + 1} y={b.y} width={b.w - 2} height={BH} rx="3"
        fill={b.hot ? 'var(--global)' : 'var(--global-wash)'} stroke="var(--global)" />
      <text x={b.x + b.w / 2} y={b.y + 14} fontSize={narrow ? 10 : 12} textAnchor="middle" fontWeight="600"
        style={{ fill: b.hot ? 'var(--page)' : 'var(--ink)' }}>t{p.token}</text>
      <text x={b.x + b.w / 2} y={b.y + 28} fontSize={narrow ? 9 : 10} textAnchor="middle"
        style={{ fill: b.hot ? 'var(--page)' : 'var(--ink-2)' }}>E{p.expert}</text>
      {b.note ? (
        <text x={b.x + b.w / 2} y={b.y + BH + 12} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{b.note}</text>
      ) : null}
    </g>
  );
}

function StripLabel({ y, text }: { y: number; text: string }) {
  return <text x={SX} y={y - 8} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--global)' }}>{text}</text>;
}

/** The experts × tokens matrix, with the first `shown` pairs marked and pair `hot` highlighted. */
function Matrix({ shown, hot }: { shown: number; hot?: number }) {
  const { t } = useLanguage();
  const on = new Map<string, number>();
  R.pairs.slice(0, shown).forEach((p, i) => on.set(`${p.expert},${p.token}`, i));
  return (
    <g data-matrix={shown}>
      <text x={MX} y={MY - 26} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--global)' }}>{t('router picks: experts × tokens', 'Kết quả định tuyến: chuyên gia × token')}</text>
      {Array.from({ length: R.tokens }, (_, t) => (
        <text key={t} x={MX + t * MC + MC / 2} y={MY - 6} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>t{t}</text>
      ))}
      {Array.from({ length: R.experts }, (_, e) => (
        <g key={e}>
          <text x={MX - 8} y={MY + e * MC + 16} fontSize="10.5" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>E{e}</text>
          {Array.from({ length: R.tokens }, (_, t) => {
            const i = on.get(`${e},${t}`);
            const isOn = i != null;
            const isHot = isOn && i === hot;
            return (
              <rect key={t} x={MX + t * MC} y={MY + e * MC} width={MC - 2} height={MC - 2} rx="2"
                fill={isHot ? 'var(--global)' : isOn ? 'var(--global-wash)' : 'var(--cell)'}
                stroke={isOn ? 'var(--global)' : 'var(--rule)'} />
            );
          })}
        </g>
      ))}
    </g>
  );
}

function Counters({ counts, show = 1, final = false }: { counts: number[]; show?: number; final?: boolean }) {
  const { t } = useLanguage();
  return (
    <g opacity={show} data-counts={counts.join(',')}>
      <text x={CX} y={MY - 26} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--global)' }}>{t('count (histogram)', 'Đếm theo chuyên gia')}</text>
      {counts.map((c, e) => (
        <g key={e}>
          <text x={CX} y={MY + e * MC + 16} fontSize="10.5" style={{ fill: 'var(--ink-2)' }}>E{e}</text>
          {Array.from({ length: c }, (_, k) => (
            <rect key={k} x={CX + 22 + k * 14} y={MY + e * MC + 5} width="11" height="12" rx="1.5" fill="var(--global)" />
          ))}
          <text x={CX + 22 + Math.max(c, 0) * 14 + 4} y={MY + e * MC + 16} fontSize="11" fontWeight="600">{c}</text>
          {final && c === 0 ? (
            <text x={CX + 40} y={MY + e * MC + 16} fontSize="10.5" style={{ fill: 'var(--ink-2)' }}>{t('no tokens: skip its GEMM', 'không có token, bỏ qua GEMM')}</text>
          ) : null}
        </g>
      ))}
    </g>
  );
}

function Offsets({ shown, show = 1 }: { shown: number; show?: number }) {
  const { t } = useLanguage();
  const labels = [...Array.from({ length: R.experts }, (_, e) => `E${e}`), t('end', 'cuối')];
  return (
    <g opacity={show} data-offsets={R.offsets.slice(0, shown).join(',')}>
      <text x={OX} y={MY - 26} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--global)' }}>{t('offsets = rowPtrs', 'độ lệch = rowPtrs')}</text>
      {R.offsets.map((v, k) => (
        <g key={k}>
          <text x={OX + k * OW + OW / 2} y={MY - 6} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{labels[k]}</text>
          <rect x={OX + k * OW} y={MY} width={OW - 3} height={28} rx="2"
            fill={k < shown ? 'var(--global-wash)' : 'var(--cell)'} stroke={k < shown ? 'var(--global)' : 'var(--rule)'}
            strokeDasharray={k === R.experts ? '4 3' : undefined} />
          {k < shown ? (
            <text x={OX + k * OW + (OW - 3) / 2} y={MY + 19} fontSize="12.5" textAnchor="middle" fontWeight="600">{v}</text>
          ) : null}
        </g>
      ))}
    </g>
  );
}

/** Brackets under the expert-order strip, compact (16 slots) or padded (24 slots), blended by t. */
function Slices({ t, y, hot, show = 1 }: { t: number; y: number; hot?: number; show?: number }) {
  const { t: tr } = useLanguage();
  return (
    <g opacity={show}>
      {Array.from({ length: R.experts }, (_, e) => {
        const a = lerp(SX + R.offsets[e] * SW, PX + R.slices.starts[e] * PW, t);
        const b = lerp(SX + R.offsets[e + 1] * SW, PX + R.slices.starts[e + 1] * PW, t);
        const empty = R.counts[e] === 0;
        const yb = y + BH + 6;
        return (
          <g key={e} data-slice={e}>
            {empty ? (
              <>
                <line x1={a} x2={a} y1={y - 4} y2={yb + 8} stroke="var(--ink-3)" strokeDasharray="3 3" />
                <text x={a} y={yb + 32} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{tr(`E${e}: empty`, `E${e}: trống`)}</text>
              </>
            ) : (
              <>
                <path d={`M${a + 2},${yb} v6 H${b - 2} v-6`} fill="none" stroke={hot === e ? 'var(--ink)' : 'var(--ink-2)'} strokeWidth={hot === e ? 2 : 1.2} />
                <text x={(a + b) / 2} y={yb + 20} fontSize="10.5" textAnchor="middle" fontWeight={hot === e ? 700 : 500}>
                  {tr(`E${e}: ${R.counts[e]} tokens`, `E${e}: ${R.counts[e]} token`)}{t > 0.5 ? tr(`, padded to ${R.slices.padded[e]}`, `, đệm tới ${R.slices.padded[e]}`) : ''}
                </text>
              </>
            )}
          </g>
        );
      })}
    </g>
  );
}

function PadBoxes({ show }: { show: number }) {
  const used = new Set(R.paddedPos);
  return (
    <g opacity={show} data-pads={R.slices.pads}>
      {Array.from({ length: R.slices.total }, (_, k) =>
        used.has(k) ? null : (
          <rect key={k} x={PX + k * PW + 1} y={MID} width={PW - 2} height={BH} rx="3" fill="none" stroke="var(--ink-3)" strokeDasharray="3 3" />
        ),
      )}
    </g>
  );
}

function Stage({ beat, children, headline, data }: { beat: number; children: ReactNode; headline: string; data?: Record<string, string> }) {
  const { t } = useLanguage();
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t('Routing tokens to experts: count, scan, scatter, run, put back', 'Định tuyến token đến chuyên gia: đếm, quét, ghi phân tán, tính, khôi phục thứ tự')}
      style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <g data-beat={beat} {...Object.fromEntries(Object.entries(data ?? {}).map(([k, v]) => [`data-${k}`, v]))}>
        {children}
        <text x={SX} y={H - 8} fontSize="13" fontWeight="600">{headline}</text>
      </g>
    </svg>
  );
}

const allTop = (dim = false, hot?: number) => R.pairs.map((_, i) => <PairBox key={i} b={{ i, x: topX(i), y: TOP, w: SW, dim, hot: hot === i }} />);
const ghosts = () =>
  R.pairs.map((_, i) => (
    <rect key={'g' + i} x={topX(i) + 1} y={TOP} width={SW - 2} height={BH} rx="3" fill="none" stroke="var(--rule)" strokeDasharray="3 3" />
  ));

const beats = (t: Translate): Beat[] => [
  {
    clip: 'route-1',
    label: 'Pairs',
    vietnamese: {
      label: 'Các cặp',
      caption: 'Lớp hỗn hợp chuyên gia đã định tuyến xong. Mỗi token trong tám token chọn hai trong bốn chuyên gia. Ta có mười sáu cặp token và chuyên gia. Đặt chuyên gia theo hàng và token theo cột thì được một ma trận thưa. Liệt kê theo thứ tự token cho danh sách tọa độ, tức định dạng COO của sách.',
    },
    draw: (p) => {
      // the first token's two picks are there from the start, so the opening frame is not empty
      const shown = Math.max(R.topk, Math.min(N, Math.ceil(ramp(p, 0.05, 0.7) * N)));
      return (
        <Stage beat={1} headline={t(`${N} token–expert pairs in token order: a COO list (row = expert, column = token)`, `${N} cặp token và chuyên gia theo thứ tự token, dưới dạng COO`)} data={{ shown: String(shown) }}>
          <Matrix shown={shown} hot={shown - 1} />
          <StripLabel y={TOP} text={t('pairs in token order (slot = 2 × token + choice)', 'Cặp theo thứ tự token (vị trí = 2 × token + lượt chọn)')} />
          {ghosts()}
          {R.pairs.slice(0, shown).map((_, i) => <PairBox key={i} b={{ i, x: topX(i), y: TOP, w: SW, hot: i === shown - 1 && p < 0.75 }} />)}
        </Stage>
      );
    },
  },
  {
    clip: 'route-2',
    label: 'Count',
    vietnamese: {
      label: 'Đếm',
      caption: 'Trước hết, đếm. Mỗi cặp cộng một vào bộ đếm của chuyên gia tương ứng, giống biểu đồ tần suất ở Chương chín. Có sáu token tới chuyên gia số không, năm token tới mỗi chuyên gia số một và số ba. Chuyên gia số hai không nhận token nào. Ta có thể bỏ toàn bộ phép nhân ma trận của chuyên gia hai.',
    },
    draw: (p) => {
      const k = Math.min(N, Math.floor(ramp(p, 0.08, 0.72) * (N + 0.999)));
      const counts = countsAfter(R, k);
      const hot = k < N ? k : undefined;
      return (
        <Stage beat={2} headline={k < N ? t(`counting pair ${k}: one atomic add on its expert's counter`, `Đếm cặp ${k}: cộng nguyên tử vào bộ đếm của chuyên gia`) : t(`counts ${list(R.counts)}: expert ${R.empty.join(', ')} has no tokens`, `Số đếm ${list(R.counts)}. Chuyên gia ${R.empty.join(', ')} không có token.`)}>
          <Matrix shown={N} hot={hot} />
          <Counters counts={counts} final={k >= N} />
          <StripLabel y={TOP} text={t('pairs in token order', 'Cặp theo thứ tự token')} />
          {allTop(false, hot)}
        </Stage>
      );
    },
  },
  {
    clip: 'route-3',
    label: 'Scan',
    vietnamese: {
      label: 'Quét',
      caption: 'Tiếp theo là quét tiền tố loại trừ các số đếm, như Chương mười một. Vị trí bắt đầu của các chuyên gia lần lượt là không, sáu, mười một, và lại mười một vì chuyên gia hai không nhận token. Thêm tổng mười sáu vào cuối, ta được mảng con trỏ hàng của CSR.',
    },
    draw: (p) => {
      const shown = Math.min(R.offsets.length, Math.floor(ramp(p, 0.08, 0.7) * (R.offsets.length + 0.999)));
      return (
        <Stage beat={3} headline={shown >= R.offsets.length ? t(`exclusive scan + total = ${list(R.offsets)}: CSR's rowPtrs`, `Quét loại trừ rồi thêm tổng được ${list(R.offsets)}, tức rowPtrs của CSR`) : t('exclusive scan: each expert starts where the previous ones end', 'Quét loại trừ cho vị trí bắt đầu của từng chuyên gia')}>
          <Matrix shown={N} />
          <Counters counts={R.counts} final />
          <Offsets shown={shown} />
          <StripLabel y={TOP} text={t('pairs in token order', 'Cặp theo thứ tự token')} />
          {allTop()}
        </Stage>
      );
    },
  },
  {
    clip: 'route-4',
    label: 'Scatter',
    vietnamese: {
      label: 'Ghi phân tán',
      caption: 'Bây giờ ghi phân tán. Mỗi cặp đi đến vị trí bắt đầu của chuyên gia cộng thứ hạng trong nhóm của chuyên gia đó. Nếu lấy thứ hạng từ bộ đếm nguyên tử, thứ tự tùy vào luồng đến trước. llama.cpp tính thứ hạng bằng phép biểu quyết trong warp và đếm bit bật, nên giữ được thứ tự token. Nhóm của mỗi chuyên gia giờ nằm liền nhau.',
    },
    draw: (p) => {
      const ts = R.pairs.map((_, i) => {
        const start = (i / N) * 0.55 + 0.05;
        return ease(ramp(p, start, start + 0.3));
      });
      const done = ts.filter((t) => t >= 1).length;
      // while pairs land, each shows its start + rank; once all have, the slice brackets take over
      const boxes = ts.map((t, i) => ({
        i, x: lerp(topX(i), compactX(i), t), y: lerp(TOP, MID, t), w: SW, hot: t > 0 && t < 1,
        note: t >= 1 && done < N ? `${R.offsets[R.pairs[i].expert]}+${R.scatter.rank[i]}` : undefined,
      }));
      return (
        <Stage beat={4} headline={done < N ? t('position = offsets[expert] + rank (earlier pairs of the same expert)', 'Vị trí = offsets[expert] + thứ hạng trong nhóm chuyên gia') : t('each expert\'s tokens are contiguous, still in token order', 'Token của mỗi chuyên gia nằm liền nhau và giữ thứ tự')}
          data={{ order: SORTED.map((x) => x.slot).join(',') }}>
          <Matrix shown={N} />
          <Counters counts={R.counts} final />
          <Offsets shown={R.offsets.length} />
          <StripLabel y={TOP} text={t('pairs in token order', 'Cặp theo thứ tự token')} />
          {ghosts()}
          <StripLabel y={MID} text={t('pairs in expert order (stable scatter)', 'Cặp theo chuyên gia, giữ thứ tự token trong nhóm')} />
          {done === N ? <Slices t={0} y={MID + 10} /> : null}
          {boxes.map((b) => <PairBox key={b.i} b={b} />)}
        </Stage>
      );
    },
  },
  {
    clip: 'route-5',
    label: 'Run',
    vietnamese: {
      label: 'Tính cho từng chuyên gia',
      caption: 'Mỗi chuyên gia lấy một đoạn kích hoạt liền nhau để nhân với trọng số riêng. Ở đây mỗi đoạn được đệm tới bội của bốn, để mọi luồng có thể ghi kết quả mà không cần kiểm tra hàng. llama.cpp đệm danh sách chỉ số vì cùng lý do. Kernel Metal của dự án đó thêm một mục đệm cho mỗi đoạn.',
    },
    draw: (p) => {
      const m = ease(ramp(p, 0.05, 0.3));
      // the GEMMs run one expert after another; the empty one is skipped
      const run = R.counts.map((c, e) => (c === 0 ? null : e)).filter((e): e is number => e != null);
      const at = ramp(p, 0.38, 0.98) * run.length;
      const hot = p >= 0.38 ? run[Math.min(run.length - 1, Math.floor(at))] : undefined;
      const boxes = R.pairs.map((pr, i) => ({ i, x: lerp(compactX(i), paddedX(i), m), y: MID, w: lerp(SW, PW, m), hot: hot === pr.expert }));
      return (
        <Stage beat={5} headline={hot == null ? t(`slices padded to multiples of ${R.tile}: ${R.slices.pads} pad slots, every store unconditional`, `Đệm mỗi đoạn tới bội của ${R.tile}: ${R.slices.pads} ô đệm, mọi lệnh ghi đều thực hiện`) : t(`GEMM: the ${R.counts[hot]} tokens of E${hot} × E${hot}'s weights; E${R.empty.join(', E')} skipped`, `GEMM: ${R.counts[hot]} token của E${hot} nhân với trọng số E${hot}, bỏ qua E${R.empty.join(', E')}`)}
          data={{ starts: R.slices.starts.join(','), pads: String(R.slices.pads), skip: R.empty.join(',') }}>
          <Matrix shown={N} />
          <Counters counts={R.counts} final />
          <Offsets shown={R.offsets.length} />
          <StripLabel y={TOP} text={t('pairs in token order', 'Cặp theo thứ tự token')} />
          {ghosts()}
          <StripLabel y={MID} text={t(`pairs in expert order, slices padded to tiles of ${R.tile}`, `Cặp theo chuyên gia, đệm mỗi đoạn theo bội của ${R.tile}`)} />
          <PadBoxes show={m} />
          <Slices t={m} y={MID + 10} hot={hot} />
          {boxes.map((b) => <PairBox key={b.i} b={b} />)}
        </Stage>
      );
    },
  },
  {
    clip: 'route-6',
    label: 'Put back',
    vietnamese: {
      label: 'Khôi phục thứ tự',
      caption: 'Cuối cùng, hoán vị ngược đưa đầu ra của mỗi chuyên gia về vị trí token tương ứng. Mỗi token kết hợp hai đầu ra. Ánh xạ ngược này tương ứng mảng hàng trong JDS. MLX LM làm tương tự với phép lấy chỉ số sau sắp xếp và hoán vị ngược khi có từ sáu mươi bốn mục trở lên.',
    },
    draw: (p) => {
      const boxes = R.pairs.map((_, i) => {
        const start = (R.paddedPos[i] / R.slices.total) * 0.35;
        const t = ease(ramp(p, start, start + 0.25));
        return { i, x: lerp(paddedX(i), topX(i), t), y: lerp(MID, BOT, t), w: lerp(PW, SW, t), hot: t > 0 && t < 1 };
      });
      const combine = ramp(p, 0.68, 0.85);
      return (
        <Stage beat={6} headline={combine < 1 ? t('the inverse permutation (JDS\'s row array) sends each output to its token\'s slot', 'Hoán vị ngược (mảng row của JDS) đưa đầu ra về vị trí token') : t('each token combines its two experts\' outputs', 'Mỗi token kết hợp hai đầu ra từ hai chuyên gia')}
          data={{ back: R.pairs.map((x) => x.slot).join(',') }}>
          <Matrix shown={N} />
          <Counters counts={R.counts} final />
          <Offsets shown={R.offsets.length} />
          <StripLabel y={TOP} text={t('pairs in token order', 'Cặp theo thứ tự token')} />
          {ghosts()}
          <StripLabel y={MID} text={t('expert outputs, in expert order', 'Đầu ra theo thứ tự chuyên gia')} />
          <PadBoxes show={1 - ramp(p, 0, 0.3)} />
          <StripLabel y={BOT} text={t('expert outputs back in token order', 'Đầu ra đã về thứ tự token')} />
          {boxes.map((b) => <PairBox key={b.i} b={b} />)}
          <g opacity={combine} data-combine={combine >= 1 ? 1 : 0}>
            {Array.from({ length: R.tokens }, (_, t) => {
              const a = topX(t * R.topk) + 3;
              const b = topX(t * R.topk + R.topk - 1) + SW - 3;
              const [e1, e2] = R.pairs.slice(t * R.topk, t * R.topk + R.topk).map((x) => x.expert);
              return (
                <g key={t}>
                  <path d={`M${a},${BOT + BH + 4} v6 H${b} v-6`} fill="none" stroke="var(--ink)" strokeWidth="1.3" />
                  <text x={(a + b) / 2} y={BOT + BH + 22} fontSize="10" textAnchor="middle">t{t} = E{e1} + E{e2}</text>
                </g>
              );
            })}
          </g>
        </Stage>
      );
    },
  },
];

export function RouteScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch17" title={t('Routing tokens to experts', 'Định tuyến token đến chuyên gia')} beats={beats(t)} />;
}
