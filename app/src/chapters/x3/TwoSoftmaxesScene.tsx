import { useLanguage } from '../../lib/language';
import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { KERNELS, ROW16, maxUlps, online, twoPass, type RowStep, type RowTrace } from '../../sim/rowreduce';

// "One framework, two softmaxes": section X3.3's row through lab 10.3's three loops (the
// order of reductions MLX uses on Metal) and through MLX CUDA's online kernel. Every number
// drawn is a step of src/sim/rowreduce.ts; nothing is typed in by hand.
// Clips: content/x3/narration/two-softmaxes-N.txt.
export const TP = twoPass(ROW16);
export const ON = online(ROW16);
export const SCENE_ULPS = maxUlps(TP.out, ON.out);
const N = ROW16.length;

const W = 720;
const H = 300;
const X0 = 40;
const CW = 36; // cell width
const GAP = 12; // gap between chunks of 4
const ROW_Y = 78;
const OUT_Y = 218;
const cellX = (i: number) => X0 + i * CW + Math.floor(i / 4) * GAP;

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const show = (v: number) => (v === -Infinity ? '−∞' : f2(v));

/** The step of `steps[from..to)` that part p of a beat shows. */
const pick = (t: RowTrace, from: number, to: number, p: number) => t.steps[Math.min(to - 1, from + Math.floor(clamp(p) * (to - from)))];
const firstOf = (t: RowTrace, pass: number) => t.steps.findIndex((s) => s.pass === pass);
const lastOf = (t: RowTrace, pass: number) => t.steps.map((s) => s.pass).lastIndexOf(pass) + 1;

function Frame({ headline, sub, children }: { headline: string; sub?: string; children: ReactNode }) {
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="One softmax row, two ways" style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <text x={X0 - 4} y={22} fontSize="14" fontWeight="650" data-headline>{headline}</text>
      {sub ? <text x={X0 - 4} y={40} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>{sub}</text> : null}
      {children}
    </svg>
  );
}

/** The row in global memory; the step's chunk highlighted. */
function Row({ step, label }: { step?: RowStep; label: string }) {
  const hot = new Set(step?.cols ?? []);
  return (
    <g data-part="row">
      <text x={X0} y={ROW_Y - 8} fontSize="11" fontWeight="600" style={{ fill: 'var(--global)' }}>{label}</text>
      {ROW16.map((v, i) => (
        <g key={i} data-col={i} data-hot={hot.has(i) ? 1 : 0}>
          <rect x={cellX(i)} y={ROW_Y} width={CW - 3} height={28} rx="2"
            fill={hot.has(i) ? 'var(--global)' : 'var(--global-wash)'} stroke="var(--global)" />
          <text x={cellX(i) + (CW - 3) / 2} y={ROW_Y + 18} fontSize="11" textAnchor="middle"
            style={{ fill: hot.has(i) ? 'var(--page)' : 'var(--ink)' }}>{v.toFixed(1)}</text>
        </g>
      ))}
    </g>
  );
}

/** What the threads keep in registers, and the traffic so far. */
function State({ step, sumName, factor }: { step: RowStep; sumName: string; factor?: boolean }) {
  const { t } = useLanguage();
  const y = 140;
  return (
    <g data-part="state" data-max={step.max} data-sum={step.sum} data-reads={step.counters.reads / N} data-writes={step.counters.writes / N}>
      <text x={X0} y={y} fontSize="11" fontWeight="600" style={{ fill: 'var(--reg)' }}>in registers</text>
      <text x={X0} y={y + 20} fontSize="13" style={{ fill: 'var(--reg)' }}>max = {show(step.max)}</text>
      <text x={X0 + 130} y={y + 20} fontSize="13" style={{ fill: 'var(--reg)' }}>{sumName} = {f3(step.sum)}</text>
      {factor && step.factor != null ? (
        <text x={X0 + 300} y={y + 20} fontSize="13" data-factor={step.factor} style={{ fill: 'var(--reg)' }}>
          rescale × exp({show(step.prevMax!)} − {show(step.max)}) = {f2(step.factor)}
        </text>
      ) : null}
      <text x={X0} y={y + 44} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>
        reads of the row so far: {(step.counters.reads / N).toFixed(2).replace(/\.00$/, '')} · {t('writes', 'số lượt ghi')}: {(step.counters.writes / N).toFixed(2).replace(/\.00$/, '')} · {t('exponentials', 'số lần tính hàm mũ')}: {step.counters.exps}
      </text>
    </g>
  );
}

function Outputs({ out, label }: { out: (number | null)[]; label?: string }) {
  const { t } = useLanguage();
  return (
    <g data-part="out">
      <text x={X0} y={OUT_Y - 8} fontSize="11" fontWeight="600" style={{ fill: 'var(--global)' }}>{label ?? t('output (global memory)', 'Đầu ra (bộ nhớ toàn cục)')}</text>
      {out.map((v, i) => (
        <g key={i} data-out={v == null ? '' : v.toFixed(4)}>
          <rect x={cellX(i)} y={OUT_Y} width={CW - 3} height={28} rx="2" fill={v == null ? 'transparent' : 'var(--cell)'}
            stroke="var(--global)" strokeDasharray={v == null ? '3 2' : undefined} />
          {v != null ? <text x={cellX(i) + (CW - 3) / 2} y={OUT_Y + 18} fontSize="9.5" textAnchor="middle">{v.toFixed(3)}</text> : null}
        </g>
      ))}
    </g>
  );
}

const describe = (s: RowStep, t: Translate) =>
  s.op === 'max' ? t(`pass 1: max over chunk ${s.chunk}`, `Lượt 1: tìm cực đại của nhóm ${s.chunk}`)
    : s.op === 'sum' ? t(`pass 2: add exp(x − max) for chunk ${s.chunk}`, `Lượt 2: cộng exp(x − max) của nhóm ${s.chunk}`)
      : s.op === 'inv' ? t('one reciprocal: 1 / sum', 'Lấy nghịch đảo một lần: 1 / tổng')
        : s.op === 'write' ? t(`pass ${s.pass}: write exp(x − max) × (1 / sum), chunk ${s.chunk}`, `Lượt ${s.pass}: ghi exp(x − max) × (1 / tổng), nhóm ${s.chunk}`)
          : s.op === 'chunk-max' ? t(`chunk ${s.chunk}: new max ${show(s.max)}`, `Nhóm ${s.chunk}: cực đại mới là ${show(s.max)}`)
            : s.op === 'rescale' ? t(`chunk ${s.chunk}: rescale the sum by exp(${show(s.prevMax!)} − ${show(s.max)})`, `Nhóm ${s.chunk}: nhân tổng với exp(${show(s.prevMax!)} − ${show(s.max)})`)
              : t(`chunk ${s.chunk}: add its 4 terms`, `Nhóm ${s.chunk}: cộng 4 số hạng`);

const mlxMetal = KERNELS.find((k) => k.id === 'mlx-metal-softmax')!;
const mlxCuda = KERNELS.find((k) => k.id === 'mlx-cuda-softmax')!;

type Translate = ReturnType<typeof useLanguage>['t'];
function makeBeats(t: Translate): Beat[] {
  return [
    {
      clip: 'two-softmaxes-1',
      vietnamese: { label: 'Tìm cực đại', caption: 'Đây là một hàng mười sáu logits, do một khối luồng xử lý. Softmax thường, như trong lab mười chấm ba và MLX trên Metal, bắt đầu bằng một lượt chỉ để tìm giá trị lớn nhất. Hàng này có cực đại bằng bốn.' },
      label: 'Find the max',
      draw: (p) => {
        const s = pick(TP, firstOf(TP, 1), lastOf(TP, 1), p);
        return (
          <Frame headline={t("max, then sum: sweep 1 looks only for the maximum", "Lượt 1 chỉ tìm cực đại của hàng")} sub={describe(s, t)}>
            <Row step={s} label="one row of 16 logits (global memory), one block" />
            <State step={s} sumName={t("sum", "tổng")} />
            <Outputs out={s.out} />
          </Frame>
        );
      },
    },
    {
      clip: 'two-softmaxes-2',
      vietnamese: { label: 'Tính tổng rồi ghi', caption: 'Lượt thứ hai trừ cực đại khỏi từng logit, tính hàm mũ rồi cộng các kết quả. Tổng xấp xỉ hai phẩy ba ba. Lượt thứ ba tính lại từng hàm mũ và nhân với nghịch đảo tổng. Nếu viết thành ba vòng lặp, cách này đọc hàng ba lần và ghi một lần.' },
      label: 'Sum, then write',
      draw: (p) => {
        const s = pick(TP, firstOf(TP, 2), TP.steps.length, p);
        return (
          <Frame headline={s.pass === 2 ? t('sweep 2: the sum of exponentials', 'Lượt 2: tính tổng các giá trị hàm mũ') : t('sweep 3: compute each exponential again and write', 'Lượt 3: tính lại từng giá trị hàm mũ và ghi kết quả')} sub={describe(s, t)}>
            <Row step={s} label="the same row, read again" />
            <State step={s} sumName={t("sum", "tổng")} />
            <Outputs out={s.out} />
          </Frame>
        );
      },
    },
    {
      clip: 'two-softmaxes-3',
      vietnamese: { label: 'Softmax trực tuyến', caption: 'Trên CUDA, MLX đọc hàng theo nhóm bốn giá trị và theo dõi cực đại cùng tổng hiện tại. Khi một nhóm làm cực đại tăng, tổng đã tích lũy được nhân với hàm mũ của cực đại cũ trừ cực đại mới. Việc đó xảy ra hai lần ở đây. Khi cực đại đạt ba phẩy một, hệ số khoảng không phẩy ba ba. Khi đạt bốn, hệ số khoảng không phẩy bốn một.' },
      label: 'Online',
      draw: (p) => {
        const s = pick(ON, 0, lastOf(ON, 1), p);
        return (
          <Frame headline={t("MLX on CUDA: chunks of 4, a running max and a running sum", "MLX trên CUDA cập nhật cực đại và tổng theo nhóm 4 phần tử")} sub={describe(s, t)}>
            <Row step={s} label="the row, one chunk of 4 at a time" />
            <State step={s} sumName={t("normaliser", "hệ số chuẩn hóa")} factor={s.op === 'rescale' || s.op === 'add'} />
            <Outputs out={s.out} />
          </Frame>
        );
      },
    },
    {
      clip: 'two-softmaxes-4',
      vietnamese: { label: 'Ghi đầu ra', caption: 'Lượt thứ hai ghi từng hàm mũ nhân nghịch đảo tổng. Hai lượt đọc và một lượt ghi giảm một phần tư số byte so với ba lượt đọc và một lượt ghi. Kết quả của hai phương pháp lệch tối đa hai đơn vị ở chữ số cuối của float do cách làm tròn.' },
      label: 'Write',
      draw: (p) => {
        const s = pick(ON, lastOf(ON, 1) - 1, ON.steps.length, p);
        const done = s.out.every((v) => v != null);
        return (
          <Frame headline={done ? t(`two reads and one write; the outputs agree to within ${SCENE_ULPS} units in the last place`, `Hai lượt đọc, một lượt ghi. Hai kết quả lệch tối đa ${SCENE_ULPS} ULP`) : t('the second sweep writes each exponential times 1 / normaliser', 'Lượt 2: ghi từng giá trị hàm mũ nhân với nghịch đảo tổng')}
            sub={describe(s, t)}>
            <Row step={s} label="the row, read a second time" />
            <State step={s} sumName={t("normaliser", "hệ số chuẩn hóa")} />
            <Outputs out={s.out} label="output (online)" />
            {done ? (
              <g data-part="compare" data-ulps={SCENE_ULPS}>
                <text x={X0} y={OUT_Y + 50} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>
                  largest difference from max-then-sum: {SCENE_ULPS} units in the last place of a float32 (sums {TP.sum.toPrecision(8)} and {ON.sum.toPrecision(8)})
                </text>
              </g>
            ) : null}
          </Frame>
        );
      },
    },
    {
      clip: 'two-softmaxes-5',
      vietnamese: { label: 'So sánh', caption: 'Đây là softmax trực tuyến ở chương hai mươi áp dụng cho một hàng thay cho điểm attention. Cách này tiết kiệm một lượt đọc và thêm một phép tính hàm mũ mỗi nhóm, kể cả khi cực đại không tăng. Hai backend của MLX chọn hàm mũ khác nhau. Metal dùng bản nhanh, còn CUDA dùng hàm nội tại độ chính xác thấp hơn.' },
      label: 'Compared',
      draw: (p) => {
        const rows: [string, string, string][] = [
          ['reads of the row', String(TP.rowReads), String(ON.rowReads)],
          ['writes', '1', '1'],
          ['exponentials', String(TP.counters.exps), String(ON.counters.exps)],
          ['max rises after the first chunk', '–', String(ON.rises)],
          ['MLX uses it on', 'Metal', 'CUDA'],
          ['its exponential', mlxMetal.exp, mlxCuda.exp],
        ];
        const labels = ['Lượt đọc hàng', 'Lượt ghi', 'Số lần tính hàm mũ', 'Lần tăng cực đại sau nhóm đầu', 'Backend MLX', 'Hàm mũ'];
        const shown = Math.max(1, Math.ceil(clamp(p / 0.7) * rows.length));
        return (
          <Frame headline={t("chapter 20's online softmax, applied to one row", "Áp dụng softmax trực tuyến của chương 20 cho một hàng")} sub={t("one read saved, one extra exponential per chunk", "Giảm một lượt đọc, thêm một lần tính hàm mũ mỗi nhóm")}>
            <g data-part="table">
              <text x={X0 + 250} y={80} fontSize="12" fontWeight="650">max, then sum</text>
              <text x={X0 + 440} y={80} fontSize="12" fontWeight="650">online</text>
              {rows.slice(0, shown).map(([name, a, b], k) => (
                <g key={name} data-row={name} data-a={a} data-b={b}>
                  <text x={X0} y={110 + k * 28} fontSize="12.5" style={{ fill: 'var(--ink-2)' }}>{t(name, labels[k])}</text>
                  <text x={X0 + 250} y={110 + k * 28} fontSize="13">{a}</text>
                  <text x={X0 + 440} y={110 + k * 28} fontSize="13">{b}</text>
                </g>
              ))}
            </g>
          </Frame>
        );
      },
    },
  ];
}

export function TwoSoftmaxesScene() {
  const { t } = useLanguage();
  const beats = makeBeats(t);
  return <Scene chapter="x3" title="One framework, two softmaxes" beats={beats} />;
}
