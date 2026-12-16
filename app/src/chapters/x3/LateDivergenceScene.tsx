import { useLanguage } from '../../lib/language';
import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { SCENE_S, STEPS, V, compare, type StepRow } from '../../sim/tokencompare';

// "A test that fails late" (section X3.9): the toy model of src/sim/tokencompare.ts at
// perturbation size SCENE_S, where exactly one step (19) flips. Five beats, one narration
// clip each (content/x3/narration/late-divergence-N.txt). Every logit, token and margin drawn
// comes from compare(SCENE_S), pinned in tokencompare.test.ts.
const C = compare(SCENE_S);
const FLIP = C.tfDiffers[0];

const W = 720;
const H = 402;
const PANEL_W = 300;
const PX = [30, 390]; // left edges of the reference and GPU panels
const PY = 34; // top of the bar area
const PH = 130; // bar area height
const LO = -2.5;
const HI = 7.5;
const MONO = { fontVariationSettings: "'MONO' 1" } as const;
const TX = 128; // token rows
const TW = 24;
const ROWS_Y = [268, 300, 332];

const by = (v: number) => PY + PH - ((v - LO) / (HI - LO)) * PH;
const clampStep = (x: number, a: number, b: number) => Math.max(a, Math.min(b, Math.floor(x)));
const f7 = (v: number) => v.toFixed(7);

function Bars({ x, logits, label, pick, other }: { x: number; logits: number[]; label: string; pick: number; other?: number }) {
  const bw = PANEL_W / V;
  return (
    <g>
      <text x={x} y={PY - 12} fontSize="12" fontWeight="600" style={{ fill: 'var(--ink)' }}>{label}</text>
      <line x1={x} y1={by(0)} x2={x + PANEL_W} y2={by(0)} stroke="var(--rule)" />
      {logits.map((v, i) => {
        const y0 = by(0);
        const y1 = by(v);
        const top = Math.min(y0, y1);
        const fill = i === pick ? (other != null && other !== pick ? 'var(--fail)' : 'var(--ink)') : 'var(--ink-3)';
        return (
          <rect key={i} x={x + i * bw + 1.5} y={top} width={bw - 3} height={Math.max(1, Math.abs(y1 - y0))} rx="1.5"
            fill={fill} opacity={i === pick ? 1 : 0.45} data-token={i} />
        );
      })}
      {logits.map((_, i) => (
        <text key={'n' + i} x={x + i * bw + bw / 2} y={PY + PH + 13} fontSize="9" textAnchor="middle" style={{ fill: 'var(--ink-3)', ...MONO }}>{i}</text>
      ))}
    </g>
  );
}

interface Frame {
  t: number;
  /** Which GPU run the right-hand panel shows. */
  gpu: 'fr' | 'tf';
  /** Tokens shown up to and including this step, per row (-1: none). */
  upto: [number, number, number];
  /** Show the teacher-forced row at all. */
  tfRow: boolean;
  zoom?: boolean;
  note?: ReactNode;
  headline: ReactNode;
}

function Tokens({ f }: { f: Frame }) {
  const rows: { label: string; tok: (r: StepRow) => number; upto: number; show: boolean }[] = [
    { label: 'reference', tok: (r) => r.refTok, upto: f.upto[0], show: true },
    { label: 'GPU, free running', tok: (r) => r.frTok, upto: f.upto[1], show: true },
    { label: 'GPU, teacher forced', tok: (r) => r.tfTok, upto: f.upto[2], show: f.tfRow },
  ];
  return (
    <g>
      {C.steps.map((r) => (
        <text key={'s' + r.t} x={TX + r.t * TW + TW / 2} y={ROWS_Y[0] - 14} fontSize="9" textAnchor="middle"
          style={{ fill: r.t === f.t ? 'var(--ink)' : 'var(--ink-3)', fontWeight: r.t === f.t ? 700 : 400, ...MONO }}>{r.t}</text>
      ))}
      {rows.map((row, k) =>
        row.show ? (
          <g key={row.label}>
            <text x={TX - 8} y={ROWS_Y[k] + 15} fontSize="11" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>{row.label}</text>
            {C.steps.map((r) => {
              const shown = r.t <= row.upto;
              const bad = shown && k > 0 && row.tok(r) !== r.refTok;
              return (
                <g key={r.t}>
                  <rect x={TX + r.t * TW + 1} y={ROWS_Y[k]} width={TW - 2} height={22} rx="2" data-row={k} data-t={r.t} data-shown={shown ? 'yes' : 'no'} data-bad={bad ? 'yes' : 'no'}
                    fill={bad ? 'var(--fail-wash)' : 'var(--cell)'} stroke={bad ? 'var(--fail)' : 'var(--rule)'} />
                  {shown ? (
                    <text x={TX + r.t * TW + TW / 2} y={ROWS_Y[k] + 15} fontSize="11" textAnchor="middle"
                      style={{ fill: bad ? 'var(--fail)' : 'var(--ink)', ...MONO }}>{row.tok(r)}</text>
                  ) : null}
                </g>
              );
            })}
          </g>
        ) : null,
      )}
      {f.tfRow && f.upto[2] >= FLIP ? (
        <text x={TX + FLIP * TW + TW / 2} y={ROWS_Y[2] + 36} fontSize="10" textAnchor="middle" style={{ fill: 'var(--fail)' }}>
          flagged: margin below 2 × error
        </text>
      ) : null}
    </g>
  );
}

function Stage(f: Frame) {
  const { t: tr } = useLanguage();
  const r = C.steps[f.t];
  const gpu = f.gpu === 'fr' ? r.fr : r.tf;
  const gpuTok = f.gpu === 'fr' ? r.frTok : r.tfTok;
  const runnerRef = [...r.ref.keys()].sort((a, b) => r.ref[b] - r.ref[a])[1];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Two runs of a toy model compared step by step"
      data-step={f.t} data-ref-tok={r.refTok} data-gpu-tok={gpuTok} data-gpu={f.gpu} style={{ display: 'block' }}>
      <Bars x={PX[0]} logits={r.ref} label={`reference, step ${f.t}: input ${r.refIn}`} pick={r.refTok} />
      <Bars x={PX[1]} logits={gpu} label={`GPU, ${f.gpu === 'fr' ? tr('free running', 'tự sinh') : tr('teacher forced', 'cùng đầu vào')}, step ${f.t}: input ${f.gpu === 'fr' ? r.frIn : r.refIn}`}
        pick={gpuTok} other={r.refTok} />
      {f.zoom ? (
        <g style={MONO}>
          {[0, 1].map((side) => {
            const l = side === 0 ? r.ref : gpu;
            const pick = side === 0 ? r.refTok : gpuTok;
            return [r.refTok, runnerRef].map((tok, j) => (
              <text key={side + '-' + tok} x={PX[side]} y={PY + PH + 50 + j * 15} fontSize="11.5"
                style={{ fill: tok === pick ? (side === 1 && pick !== r.refTok ? 'var(--fail)' : 'var(--ink)') : 'var(--ink-2)', fontWeight: tok === pick ? 700 : 400 }}>
                token {tok}: {f7(l[tok])}
              </text>
            ));
          })}
        </g>
      ) : null}
      <text x={PX[0]} y={PY + PH + 32} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>
        picks <tspan style={{ fill: 'var(--ink)', fontWeight: 700 }}>{r.refTok}</tspan>{tr('; margin ', ', cách biệt ')}{r.margin < 1e-3 ? r.margin.toExponential(1) : r.margin.toFixed(3)}
      </text>
      <text x={PX[1]} y={PY + PH + 32} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>
        picks <tspan style={{ fill: gpuTok === r.refTok ? 'var(--ink)' : 'var(--fail)', fontWeight: 700 }}>{gpuTok}</tspan>
        {f.note ? <>; {f.note}</> : null}
      </text>
      <Tokens f={f} />
      <text x={20} y={H - 8} fontSize="13" fontWeight="600" style={{ fill: 'var(--ink)' }}>{f.headline}</text>
    </svg>
  );
}

const err = (r: StepRow, which: 'fr' | 'tf') => Math.max(...r.ref.map((v, i) => Math.abs(v - (which === 'fr' ? r.fr : r.tf)[i])));

export function LateDivergenceScene() {
  const { t: tr } = useLanguage();
  const beats: Beat[] = [
    {
      clip: 'late-divergence-1',
      vietnamese: { label: 'Hai lần chạy', caption: 'Hãy đặt hai lần chạy của cùng một mô hình cạnh nhau. Bên trái là bản tham chiếu. Bên phải là kết quả chạy trên GPU. Ở mỗi bước, mô hình nhận token trước đó và tính ra mười sáu logit. Giải mã tham lam chọn token có logit lớn nhất. Hai biểu đồ cột trông giống hệt nhau vì mức chênh lệch do làm tròn quá nhỏ để nhìn thấy.' },
      label: 'Two runs',
      draw: (p) => {
        const t = clampStep(p * 4, 0, 3);
        return <Stage t={t} gpu="fr" upto={[t, t, -1]} tfRow={false} headline={tr(`same model, two runs: the bars differ only by rounding`, `Cùng mô hình, hai lần chạy. Các cột chỉ khác nhau do làm tròn.`)} />;
      },
    },
    {
      clip: 'late-divergence-2',
      vietnamese: { label: 'Khoảng cách lớn', caption: 'Ở hầu hết các bước, logit cao nhất cách logit đứng thứ hai ít nhất bốn phần mười, thường là hơn một đơn vị. Trong khi đó, chênh lệch do làm tròn giữa hai lần chạy chỉ khoảng một phần mười nghìn. Mức chênh lệch nhỏ như vậy không thể đảo thứ tự hai vị trí đầu, nên hai bên liên tục chọn cùng token.' },
      label: 'Wide margins',
      draw: (p) => {
        const t = clampStep(4 + p * 15, 4, FLIP - 1);
        const r = C.steps[t];
        return (
          <Stage t={t} gpu="fr" upto={[t, t, -1]} tfRow={false} note={<>largest difference {err(r, 'fr').toExponential(1)}</>}
            headline={tr(`margin ${r.margin.toFixed(2)} against a difference of about ${SCENE_S.toExponential(0)}: the tokens match`, `Khoảng cách ${r.margin.toFixed(2)} so với sai lệch khoảng ${SCENE_S.toExponential(0)} nên token khớp nhau.`)} />
        );
      },
    },
    {
      clip: 'late-divergence-3',
      vietnamese: { label: 'Hai giá trị sát nhau', caption: 'Bước mười chín thì khác. Hai logit cao nhất chỉ cách nhau sáu phần triệu, nhỏ hơn nhiều so với chênh lệch do làm tròn. Trên GPU, token đứng thứ hai vươn lên đầu và được chọn khi giải mã tham lam. Không có kernel nào tính sai. Chỉ là ở bước này, hai giá trị quá sát nhau để phân định chắc chắn.' },
      label: 'One close step',
      draw: () => {
        const r = C.steps[FLIP];
        return (
          <Stage t={FLIP} gpu="fr" upto={[FLIP, FLIP, -1]} tfRow={false} zoom note={<>largest difference {err(r, 'fr').toExponential(1)}</>}
            headline={tr(`step ${FLIP}: top two ${r.margin.toExponential(0)} apart, the GPU picks the runner-up`, `Bước ${FLIP}, hai logit đầu cách nhau ${r.margin.toExponential(0)} nên GPU có thể chọn token thứ hai.`)} />
        );
      },
    },
    {
      clip: 'late-divergence-4',
      vietnamese: { label: 'Tự sinh', caption: 'Khi tự sinh, mỗi bên đưa token vừa chọn của mình vào bước tiếp theo. Từ bước hai mươi, GPU nhận token khác với bản tham chiếu. Các logit lúc này mô tả một đoạn văn bản khác nên mọi token về sau đều lệch. Nếu yêu cầu khớp tuyệt đối, phép kiểm tra sẽ báo lỗi ở bước mười chín và ở mọi bước sau đó.' },
      label: 'Free running',
      draw: (p) => {
        const t = clampStep(FLIP + 1 + p * (STEPS - FLIP - 1), FLIP + 1, STEPS - 1);
        const r = C.steps[t];
        return (
          <Stage t={t} gpu="fr" upto={[t, t, -1]} tfRow={false} note={<>different input, NMSE {r.frNmse.toFixed(1)}</>}
            headline={tr(`free running: ${C.frDiffers.filter((x) => x <= t).length} tokens differ from step ${FLIP} on; no kernel is wrong`, `Tự sinh làm lệch ${C.frDiffers.filter((x) => x <= t).length} token từ bước ${FLIP} dù mọi kernel đều đúng.`)} />
        );
      },
    },
    {
      clip: 'late-divergence-5',
      vietnamese: { label: 'Cùng đầu vào', caption: 'Giờ ta đưa cùng token của bản tham chiếu vào cả hai bên ở từng bước. Chỉ còn bước mười chín cho kết quả khác nhau. Vì khoảng cách giữa hai vị trí đầu nhỏ hơn hai lần sai số logit, bước này được đánh dấu là quá sát để kết luận. Mốc M mười kiểm tra cả hai điều kiện. Sai số logit phải nằm trong ngưỡng đã định. Kết quả giải mã tham lam phải khớp ở mọi bước có khoảng cách đủ lớn.' },
      label: 'Teacher forced',
      draw: (p) => {
        const t = clampStep(p * STEPS * 1.15, 0, STEPS - 1);
        return (
          <Stage t={t} gpu="tf" upto={[STEPS - 1, STEPS - 1, t]} tfRow
            note={<>NMSE {C.steps[t].tfNmse.toExponential(1)}</>}
            headline={tr(`teacher forced: only step ${FLIP} differs, and it is flagged`, `Khi dùng cùng đầu vào, chỉ bước ${FLIP} lệch và đã được đánh dấu.`)} />
        );
      },
    },
  ];

  return <Scene chapter="x3" title="A test that fails late" beats={beats} />;
}
