import { useMemo, useState } from 'react';
import { Ask, Predict, type Question } from '../../components/Ask';
import { Bench, Beyond, Simplification, Source, Today } from '../../components/notes';
import { useLanguage } from '../../lib/language';
import { fmt, useReports } from '../../lib/reports';
import { href } from '../../lib/router';
import { gpuBackends, measuredDevices, thresholdOf, type Device, type ReportsLike, type StepShape } from '../../sim/batching';
import { MAT_FORMAT_LABEL, type MatFormat } from '../../sim/quant';
import {
  BOOK_DEVICE,
  M8_DEFAULT,
  STEP_FORMATS,
  STEP_FORMAT_LABEL,
  TOY,
  bandwidthUtilisation,
  greedyRun,
  matrixWeightBytes,
  measuredSpeedup,
  measuredSteps,
  predictedSpeedup,
  stepBytes,
  toyModel,
  toyWeightBytes,
  type StepFormat,
  type StepFormats,
  type StepBytes,
} from '../../sim/qstep';

const FACTS = 'notes/today/x2-facts.md';
const checkedOn = (items: string, t: Translate) =>
  t(`2026-11-20 in the facts pass (${FACTS}, ${items})`, `Đối chiếu ngày 2026-11-20 (${FACTS}, ${items})`);
const MB = (b: number) => `${(b / 1e6).toFixed(1)} MB`;
type Translate = ReturnType<typeof useLanguage>['t'];
const numeric = (v: string, t: Translate) => t(v, v.replace(/[,.]/g, (mark) => mark === '.' ? ',' : '.'));
const integer = (v: number, t: Translate) => t(v.toLocaleString('en-US'), v.toLocaleString('vi-VN'));
const fmtTime = (s: number, t: Translate) =>
  s < 1e-3 ? `${numeric(fmt(s * 1e6), t)} µs` : `${numeric(fmt(s * 1e3), t)} ms`;
const pieceVi: Record<string, string> = {
  embed: 'Gather embedding',
  linear: 'Các lớp tuyến tính',
  bias: 'Cộng bias',
  residual: 'Cộng residual',
  head: 'Đầu ra LM',
  softmax: 'Softmax',
  argmax: 'Argmax',
};
const F32F: StepFormats = { layers: 'f32', embed: 'f32' };
const ALLQ4: StepFormats = { layers: 'q4_0', embed: 'q4_0' };
const LAYERSQ4: StepFormats = { layers: 'q4_0', embed: 'f32' };

// ---------------------------------------------------------------- questions
const ratio = (f: StepFormats) => matrixWeightBytes(M8_DEFAULT, F32F) / matrixWeightBytes(M8_DEFAULT, f);
function RatioExplanation() {
  const { t } = useLanguage();
  const f32 = MB(matrixWeightBytes(M8_DEFAULT, F32F));
  const layers = MB(matrixWeightBytes(M8_DEFAULT, LAYERSQ4));
  return <p>{t(
    `Float32: 4 × (2 × 4096² + 32,000 × 4096) = ${f32}. Layers in Q4_0 at 0.5625 bytes per weight: 18.9 MB, plus the head's 524.3 MB = ${layers}. Ratio ${ratio(LAYERSQ4).toFixed(2)}. Quantise the head too and it is ${ratio(ALLQ4).toFixed(2)}: the head is 131 million of the 165 million weights.`,
    `Với float32, 4 × (2 × 4096² + 32.000 × 4096) = ${numeric(f32, t)}. Hai lớp Q4_0 dùng 0,5625 byte mỗi trọng số, tổng 18,9 MB. Cộng 524,3 MB của đầu ra LM được ${numeric(layers, t)}. Số byte giảm ${numeric(ratio(LAYERSQ4).toFixed(2), t)} lần. Nếu lượng tử hóa cả đầu ra LM, số byte giảm ${numeric(ratio(ALLQ4).toFixed(2), t)} lần vì phần này chiếm 131 triệu trong tổng 165 triệu trọng số.`,
  )}</p>;
}

export const questionsSX27: Record<string, Question> = {
  'x2/X2.7/q-step-ratio': {
    kind: 'numeric',
    id: 'x2/X2.7/q-step-ratio',
    prompt: (
      <>
        Lab 22.2's default step: 2 layers of 4096 × 4096 and an LM head of 32,000 × 4096, all float32. Quantise only the
        two layers to Q4_0 and keep the head in float32. By how many times do the weight bytes per step shrink? (Two
        decimals.)
      </>
    ),
    answer: Number(ratio(LAYERSQ4).toFixed(2)),
    tol: 0.01,
    unit: '×',
    explain: <RatioExplanation />,
    source: `ours: ${FACTS} E1 bytes per weight; lab 22.2's default shape (labs/ch22/lab2_batching)`,
  },
  'x2/X2.7/q-embed': {
    kind: 'choice',
    id: 'x2/X2.7/q-embed',
    prompt: <>Once the embedding table E is quantised, why does the step need a gather that dequantises?</>,
    options: [
      { label: 'E is tied to the head, and a separate float copy would cost the bytes just saved.', correct: true },
      { label: 'The gather is the slowest piece of the step, so it must read fewer bytes.', why: 'At batch 1 it reads one row of E: about 16 KB in float32, nothing next to the head.' },
      { label: 'Embeddings must stay float32 for the softmax, so the gather converts them.', why: 'The gather feeds the first layer, not the softmax; and its output is float32 either way.' },
    ],
    explain: (
      <p>
        In lab 22.2 the LM head multiplies by E itself. Quantise E for the head and the same bytes are what the gather must
        read: one row of blocks per sequence, dequantised into H. A second, float copy of E would be 524 MB at the
        default shape, which is most of what quantising saved.
      </p>
    ),
    source: 'ours; lab 22.2’s tied LM head (labs/ch22/lab2_batching/decode.h)',
  },
  'x2/X2.7/q-margin': {
    kind: 'choice',
    id: 'x2/X2.7/q-margin',
    prompt: <>Which greedy steps are at risk when the weights are quantised?</>,
    options: [
      { label: 'Steps whose float32 top-2 margin is below the logits\' change.', correct: true },
      { label: 'The first steps of the sequence, where the quantisation error is largest.', why: 'Each step here starts from a token, not from accumulated state; the risk is per step.' },
      { label: 'The steps whose winning token has the largest logit of the sequence.', why: 'A large winning logit is fine if the runner-up is far behind.' },
      { label: 'All of them equally, since every logit moves by about the same amount.', why: 'In the toy model a step whose margin is several times the logits error never flips.' },
    ],
    explain: (
      <p>
        Greedy decoding keeps the argmax. Quantisation moves every logit a little; if the winner's lead over some rival
        is smaller than how far the two move relative to each other, the rival wins. Steps with a wide margin are safe
        whatever the error. In the toy model, look at which bars are red.
      </p>
    ),
    source: 'ours (toy model in app/src/sim/qstep.ts)',
  },
  'x2/X2.7/q-weights-vs-output': {
    kind: 'choice',
    id: 'x2/X2.7/q-weights-vs-output',
    prompt: <>Q4_0 has about 9% relative RMS error on normal weights. Can you predict the error in the logits from that?</>,
    options: [
      { label: 'No: the error mixes through every layer and the residual.', correct: true },
      { label: 'Yes: also about 9%, because the logits are linear in the weights.', why: 'They are not linear in the weights: each layer feeds the next, and E appears twice, at the gather and at the head.' },
      { label: 'Yes: about 9% times the number of layers the error passes through.', why: 'Errors do not add like that; some cancel, and the residual carries the unquantised part forward.' },
    ],
    explain: (
      <p>
        In the toy model the weights' error is about 9% and the logits' error per step comes out larger, and it differs
        from step to step. A real model's sensitivity differs again. That is why PyTorch's and llama.cpp's own claims are
        about outputs (accuracy, perplexity), and why lab X2.4 checks logits and tokens, not weights.
      </p>
    ),
    source: `ours; ${FACTS} E2 for the 9%`,
  },
  'x2/X2.7/q-batch8': {
    kind: 'choice',
    id: 'x2/X2.7/q-batch8',
    prompt: (
      <>
        At batch 8 every weight read serves 8 rows. In the bytes model, does Q4_0's predicted speed-up over float32 grow
        or shrink from batch 1 to batch 8, and why measure it anyway?
      </>
    ),
    options: [
      {
        label: 'It shrinks: other bytes grow with the batch, and the head can turn compute-bound.',
        correct: true,
      },
      { label: 'It grows: the dequantise work is shared by 8 rows, so each row costs less.', why: 'The model has no dequantise work at all; and sharing it would only cut a cost, not raise the byte ratio.' },
      { label: 'It stays at the byte ratio, 7.11, because weight bytes still dominate.', why: 'Only the weight bytes shrink 7.11 times; the rest of the step does not shrink at all, and at batch 8 it is no longer small.' },
      { label: 'It shrinks, because Q4_0\'s scales are read again for each row of the batch.', why: 'Each weight read, scales included, serves all 8 rows: the scales are read once per step, not once per row.' },
    ],
    explain: (
      <p>
        At batch 1 the step is nearly all weight bytes, so the ratio is near 7.1. At batch 8 the logits, softmax and
        argmax move 8 times as many bytes, and on the book's example device a Q4_0 GEMV at batch 8 does 2 × 8 / 0.5625 ≈
        28 operations per byte of weights, above its threshold of 20: the head becomes compute-bound in the model. Real
        kernels also spend arithmetic unpacking and scaling, which the model leaves out, and that decides the rest. Only a
        measurement says how much of the ratio survives.
      </p>
    ),
    source: `ours; ${FACTS} E1, A1; the book's example device from ch. 5 p. 94`,
  },
};

// ---------------------------------------------------------------- explorer: where the step's bytes go
interface DevOption { key: string; label: string; dev: Device; backend?: string; name?: string }
const BOOK_OPTION: DevOption = { key: 'book', label: "The book's example (H100)", dev: BOOK_DEVICE };

function useDevices() {
  const { reports } = useReports();
  const rep = reports as unknown as ReportsLike;
  const options: DevOption[] = useMemo(
    () => [BOOK_OPTION, ...measuredDevices(rep).map((m) => ({ key: m.backend, backend: m.backend, label: `Yours: ${m.name} (${m.backend}, lab 5.1)`, name: m.name, dev: { peak: m.peak, bw: m.bw } }))],
    [rep],
  );
  return { rep, options };
}

function StackedBar({ s, max, label }: { s: StepBytes; max: number; label: string }) {
  const { t } = useLanguage();
  const Wd = 600;
  let x = 0;
  return (
    <div style={{ marginBottom: '0.5rem' }}>
      <div className="muted" style={{ marginBottom: '0.15rem' }}>{label}: {numeric(MB(s.bytes), t)}, {numeric(MB(s.weightBytes), t)} of it weights</div>
      <svg viewBox={`0 0 ${Wd} 22`} role="img" aria-label={`Bytes per piece, ${label}`} style={{ width: '100%', display: 'block' }} data-bar={label} data-bytes={s.bytes}>
        {s.pieces.map((p) => {
          const w = (p.weightBytes / max) * Wd;
          const o = ((p.bytes - p.weightBytes) / max) * Wd;
          const g = (
            <g key={p.key} data-piece={p.key}>
              <rect x={x} y={2} width={w} height={18} fill="var(--global)" />
              <rect x={x + w} y={2} width={o} height={18} fill="var(--global-wash)" stroke={o > 1 ? 'var(--global)' : 'none'} strokeWidth={0.5} />
              {w + o > 50 ? <text x={x + 4} y={15} fontSize="10" style={{ fill: w > 40 ? 'var(--page)' : 'var(--ink)' }}>{t(p.label, pieceVi[p.key])}</text> : null}
            </g>
          );
          x += w + o;
          return g;
        })}
      </svg>
    </div>
  );
}

function StepExplorer() {
  const { t } = useLanguage();
  const { rep, options } = useDevices();
  const [devKey, setDevKey] = useState('book');
  const [custom, setCustom] = useState<Device>({ peak: 10000, bw: 400 });
  const [shapeKey, setShapeKey] = useState<'m8' | 'custom'>('m8');
  const [cshape, setCshape] = useState<StepShape>({ kind: 'step', d: 2048, layers: 8, vocab: 32000 });
  const [layers, setLayers] = useState<StepFormat>('q4_0');
  const [embed, setEmbed] = useState<StepFormat>('f32');
  const [B, setB] = useState(1);
  const opt = devKey === 'custom' ? { key: 'custom', label: 'Custom', dev: custom } : (options.find((o) => o.key === devKey) ?? BOOK_OPTION);
  const shape = shapeKey === 'm8' ? M8_DEFAULT : cshape;
  const fm: StepFormats = { layers, embed };
  const base = stepBytes(shape, F32F, B, opt.dev);
  const q = stepBytes(shape, fm, B, opt.dev);
  const speed = base.seconds / q.seconds;
  const wratio = matrixWeightBytes(shape, F32F) / matrixWeightBytes(shape, fm);
  const meas = opt.backend ? measuredSteps(rep, opt.backend) : [];
  const fmtName = `${layers}/${embed}`;
  const m = opt.backend ? measuredSpeedup(meas, fmtName, B) : null;
  const seg = (v: StepFormat, set: (f: StepFormat) => void, aria: string) => (
    <span className="seg" role="group" aria-label={aria}>
      {STEP_FORMATS.map((f) => <button key={f} aria-pressed={v === f} onClick={() => set(f)}>{STEP_FORMAT_LABEL[f]}</button>)}
    </span>
  );
  const numIn = (label: string, val: number, set: (v: number) => void) => (
    <label className="field">
      {label}
      <input type="number" aria-label={label} min="1" value={val} onChange={(e) => set(Math.max(1, Math.round(+e.target.value || 1)))} />
    </label>
  );
  return (
    <Bench
      title="Where the step's bytes go"
      task="Quantise only the layers, then only the head. Then raise the batch to 8."
      foot={
        <>
          Every piece of lab 22.2's step at its roofline bound, max(bytes / bandwidth, operations / peak), one after
          another. Solid: weight bytes; light: activations, bias, logits and token ids, all float32. Not modelled: the
          dequantise arithmetic, launches, caches. Embedding rows are read in E's format, whole blocks. Device:{' '}
          {opt.label}{t(', threshold ', ', ngưỡng ')}{numeric(fmt(thresholdOf(opt.dev)), t)} FLOP/B.
        </>
      }
    >
      <div className="row" style={{ marginBottom: '0.8rem' }}>
        <label className="field">
          Step shape
          <span className="seg" role="group" aria-label="shape">
            <button aria-pressed={shapeKey === 'm8'} onClick={() => setShapeKey('m8')}>lab 22.2 default</button>
            <button aria-pressed={shapeKey === 'custom'} onClick={() => setShapeKey('custom')}>custom</button>
          </span>
        </label>
        {shapeKey === 'custom' ? (
          <>
            {numIn('d', cshape.d, (v) => setCshape({ ...cshape, d: Math.max(32, Math.round(v / 32) * 32) }))}
            {numIn(t('layers', 'Số lớp'), cshape.layers, (v) => setCshape({ ...cshape, layers: v }))}
            {numIn(t('vocabulary', 'Kích thước từ vựng'), cshape.vocab, (v) => setCshape({ ...cshape, vocab: v }))}
          </>
        ) : (
          <span className="muted">d {M8_DEFAULT.d}, {M8_DEFAULT.layers} layers, vocabulary {integer(M8_DEFAULT.vocab, t)}</span>
        )}
      </div>
      <div className="row" style={{ marginBottom: '0.8rem' }}>
        <label className="field">Layers' weights{seg(layers, setLayers, t('layer format', 'Định dạng lớp'))}</label>
        <label className="field">Embedding and LM head{seg(embed, setEmbed, t('embedding format', 'Định dạng embedding'))}</label>
        <label className="field">
          Batch {B}
          <input type="range" aria-label="batch" min="1" max="8" value={B} onChange={(e) => setB(+e.target.value)} />
        </label>
        <label className="field">
          Device
          <select aria-label="device" value={devKey} onChange={(e) => setDevKey(e.target.value)}>
            {options.map((o) => <option key={o.key} value={o.key}>{o.label}</option>)}
            <option value="custom">Custom numbers</option>
          </select>
        </label>
        {devKey === 'custom' ? (
          <>
            {numIn(t('peak GFLOP/s', 'Đỉnh tính toán, GFLOP/s'), custom.peak, (v) => setCustom({ ...custom, peak: v }))}
            {numIn(t('bandwidth GB/s', 'Băng thông, GB/s'), custom.bw, (v) => setCustom({ ...custom, bw: v }))}
          </>
        ) : null}
      </div>
      <StackedBar s={base} max={base.bytes} label="F32" />
      <StackedBar s={q} max={base.bytes} label={`layers ${STEP_FORMAT_LABEL[layers]}, head ${STEP_FORMAT_LABEL[embed]}`} />
      <div className="narrate" role="status" data-part="step" data-speedup={speed} data-wratio={wratio} style={{ margin: '0.7rem 0' }}>
        Weight bytes shrink {numeric(wratio.toFixed(2), t)} times. The model's step: {fmtTime(base.seconds, t)} in F32, {fmtTime(q.seconds, t)} here:{' '}
        <b>{t(`${speed.toFixed(2)} times faster`, `nhanh gấp ${numeric(speed.toFixed(2), t)} lần`)}</b> at batch {B}.{' '}
        {m != null ? <>Lab X2.4 measured {numeric(m.toFixed(2), t)} times on this device.</> : opt.backend ? <>No lab X2.4 measurement of this format at batch {B} on this device yet.</> : null}
      </div>
      <div style={{ overflowX: 'auto' }}>
        <table className="data" data-part="pieces" style={{ margin: 0, maxWidth: '44rem' }}>
          <thead><tr><th>piece</th><th className="num">bytes, F32</th><th className="num">bytes, here</th><th className="num">model time, here</th><th>bound</th></tr></thead>
          <tbody>
            {q.pieces.map((p, i) => {
              const bw = p.bytes / (opt.dev.bw * 1e9);
              return (
                <tr key={p.key} data-piece={p.key}>
                  <td>{t(p.label, pieceVi[p.key])}</td>
                  <td className="num">{integer(base.pieces[i].bytes, t)}</td>
                  <td className="num">{integer(p.bytes, t)}</td>
                  <td className="num">{fmtTime(p.seconds, t)}</td>
                  <td>{p.seconds > bw * 1.0001 ? 'arithmetic' : 'bytes'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Bench>
  );
}

function StepReveal({ predicted }: { predicted: number }) {
  const { t } = useLanguage();
  const { rep, options } = useDevices();
  const book = predictedSpeedup(M8_DEFAULT, ALLQ4, 1, BOOK_DEVICE);
  const mine = options.filter((o) => o.backend);
  const meas = gpuBackends(rep).flatMap((b) => {
    const s = measuredSpeedup(measuredSteps(rep, b), 'q4_0/q4_0', 1);
    return s != null ? [{ b, s, name: String(rep[b].device?.name ?? b) }] : [];
  });
  return (
    <>
      <p data-part="reveal" data-ceiling={book}>
        The bytes model's ceiling at lab 22.2's shape, everything in Q4_0, batch 1: <b>{numeric(book.toFixed(2), t)} times</b> on the
        book's example device{mine.length ? <>{t(', and ', ', và ')}{mine.map((o) => {
          const ceiling = predictedSpeedup(M8_DEFAULT, ALLQ4, 1, o.dev).toFixed(2);
          return t(`${ceiling} on ${o.name} (${o.backend}, lab 5.1)`, `${numeric(ceiling, t)} lần trên ${o.name} (${o.backend}, lab 5.1)`);
        }).join(t('; ', ', '))}</> : null}.
        It is a ceiling: it counts bytes, not the unpacking.
      </p>
      {meas.length ? (
        meas.map((x) => (
          <p key={x.b}>
            Lab X2.4 on <b>{x.name}</b> ({x.b}){t(' measured ', ' đo được ')}<b>{numeric(x.s.toFixed(2), t)} times</b>; you predicted {numeric(String(predicted), t)}.
          </p>
        ))
      ) : (
        <p className="muted">
          No lab X2.4 measurement on this machine yet. Run it from the <a href={href('x2', 'labs')}>labs page</a>; this box
          will then put the measurement beside your prediction.
        </p>
      )}
    </>
  );
}

// ---------------------------------------------------------------- explorer: a toy model, quantised
const TOY_FORMATS: MatFormat[] = ['f32', 'q8_0', 'q4_0', 'affine3', 'affine2'];

function ToyExplorer() {
  const { t } = useLanguage();
  const model = useMemo(() => toyModel(), []);
  const [wf, setWf] = useState<MatFormat[]>(['q8_0', 'q8_0']);
  const [ef, setEf] = useState<MatFormat>('q8_0');
  const f = { W: wf, E: ef };
  const run = useMemo(() => greedyRun(model, f), [model, wf, ef]); // eslint-disable-line react-hooks/exhaustive-deps
  const flips = run.steps.filter((s) => s.flipped);
  const Wd = 640;
  const H = 170;
  const maxM = Math.max(...run.steps.map((s) => s.margin), 1);
  const maxE = Math.max(...run.steps.map((s) => s.errRms));
  const top = Math.max(maxM, 2 * maxE) * 1.05;
  const Y = (v: number) => 140 - (v / top) * 125;
  const cw = Wd / TOY.steps;
  const sel = (label: string, v: MatFormat, set: (x: MatFormat) => void) => (
    <label className="field">
      {label}
      <select aria-label={label} value={v} onChange={(e) => set(e.target.value as MatFormat)}>
        {TOY_FORMATS.map((x) => <option key={x} value={x}>{t(MAT_FORMAT_LABEL[x], MAT_FORMAT_LABEL[x].replace(/affine ([23])-bit, group 64/i, 'Affine $1 bit, nhóm 64'))}</option>)}
      </select>
    </label>
  );
  return (
    <Bench
      title="A toy model, quantised"
      task="Start with Q8_0 everywhere, then Q4_0, then affine 3-bit. Where do the red bars fall?"
      foot={
        <>
          A seeded random decoder with lab 22.2's structure: d {TOY.d}{t(', vocabulary ', ', từ vựng ')}{TOY.vocab}, {TOY.layers} layers, tied
          embedding, {TOY.steps} greedy steps from token {TOY.start}. Bars: the float32 top-2 margin per step; dots: twice
          the RMS change in the logits. Each step is scored from the float32 run's token (teacher-forced); the token rows
          below run freely. Weights {integer(toyWeightBytes(model, f), t)} bytes here against{' '}
          {integer(toyWeightBytes(model, { W: ['f32', 'f32'], E: 'f32' }), t)} in F32.
        </>
      }
    >
      <div className="row" style={{ marginBottom: '0.8rem' }}>
        {sel(t('W0 (layer 0)', 'W0 (lớp 0)'), wf[0], (x) => setWf([x, wf[1]]))}
        {sel(t('W1 (layer 1)', 'W1 (lớp 1)'), wf[1], (x) => setWf([wf[0], x]))}
        {sel(t('E (embedding and head)', 'E (embedding và đầu ra LM)'), ef, setEf)}
      </div>
      <p className="muted" style={{ margin: '0 0 0.3rem', fontSize: '0.85rem' }} data-legend="">
        Per step: the bar is the float32 top-2 margin, the dot twice the RMS change in the logits. A red bar is a step where
        the quantised model picks a different token.
      </p>
      <div style={{ overflowX: 'auto' }}>
      <svg viewBox={`0 0 ${Wd} ${H}`} role="img" aria-label="Top-2 margin and logits error per step" style={{ width: '100%', display: 'block', minWidth: 520 }}>
        <line x1={0} x2={Wd} y1={140} y2={140} stroke="var(--rule)" />
        {run.steps.map((s) => (
          <g key={s.step} data-step={s.step} data-flipped={s.flipped ? 'yes' : 'no'}>
            <rect x={s.step * cw + 3} y={Y(s.margin)} width={cw - 6} height={140 - Y(s.margin)} fill={s.flipped ? 'var(--fail)' : 'var(--ink-3)'} />
            <circle cx={s.step * cw + cw / 2} cy={Y(2 * s.errRms)} r={3} fill="var(--reg)" />
            {s.step % 4 === 0 ? <text x={s.step * cw + cw / 2} y={158} fontSize="12" textAnchor="middle">{s.step}</text> : null}
          </g>
        ))}
      </svg>
      </div>
      <div className="narrate" role="status" data-part="toy" data-flips={flips.length} data-div={run.firstDivergence ?? ''} style={{ margin: '0.6rem 0' }}>
        Weights' error: E {numeric((100 * run.weightRel.E).toFixed(1), t)}%, W0 {numeric((100 * run.weightRel.W[0]).toFixed(1), t)}%, W1{' '}
        {numeric((100 * run.weightRel.W[1]).toFixed(1), t)}%. Logits' error, mean over steps: {numeric((100 * run.meanRel).toFixed(1), t)}%.{' '}
        {flips.length} of {TOY.steps} steps pick a different token
        {flips.length ? `, at margins ${flips.map((s) => numeric(s.margin.toFixed(1), t)).join(t(', ', '; '))}` : ''}.{' '}
        {run.firstDivergence == null ? 'The free-running sequences never diverge.' : `The free-running sequences part at position ${run.firstDivergence}.`}
      </div>
      <div style={{ overflowX: 'auto' }}>
        <table className="data" data-part="tokens" style={{ margin: 0, fontVariantNumeric: 'tabular-nums' }}>
          <tbody>
            {(['F32', 'quantised'] as const).map((who) => {
              const toks = who === 'F32' ? run.f32Tokens : run.qTokens;
              return (
                <tr key={who}>
                  <th style={{ whiteSpace: 'nowrap' }}>{who === 'F32' ? who : t(who, 'Lượng tử hóa')}</th>
                  {toks.map((t, i) => (
                    <td key={i} className={who === 'quantised' && t !== run.f32Tokens[i] ? 't-fail' : ''} style={{ paddingRight: '0.35rem' }}>{t}</td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Bench>
  );
}

// ---------------------------------------------------------------- the page
export function SX27() {
  const { t } = useLanguage();
  const q = questionsSX27;
  const headShare = (M8_DEFAULT.vocab * M8_DEFAULT.d) / (M8_DEFAULT.layers * M8_DEFAULT.d ** 2 + M8_DEFAULT.vocab * M8_DEFAULT.d);
  return (
    <>
      <p>
        Everything so far was one matrix. Milestone M8, lab 22.2's decode step, is several: an embedding gather, a linear
        layer with bias and residual per block, an LM head tied to the embedding table, a softmax and an argmax, all in
        float32 with the batch first. Decode is vector-matrix work, bound by the bytes of the weights. This section puts
        quantised matrices into that step, predicts what the whole step gains, and judges the damage where it matters: in
        the logits and the tokens.
      </p>
      <Beyond title="Ours, not the book's">
        <p>
          That batching turns decode's vector-matrix products into matrix products is the book's (chapter 22, §22.5).
          Lab 22.2's step is the project's, built on it; quantising the step is ours.
        </p>
      </Beyond>
      <Source section="22.5" pages="539–540" />
      <p>
        Where are the step's bytes? At lab 22.2's default shape (d 4096, 2 layers, vocabulary 32,000) the LM head alone is
        131 million of the 165 million weights, {(100 * headShare).toFixed(0)}%. The two layers together are the rest. The
        non-weight bytes (activations, the bias, the logits, the probabilities) are well under a megabyte at batch 1.
      </p>
      <Source section="20.6" pages="504–506" />

      <h2>What changes in milestone M9</h2>
      <p>
        Lab X2.4 makes the swap at the kernel level: every linear reads quantised weights through lab X2.1's int8 kernel
        or lab X2.2's Q4_0 kernel, and because E is shared by the gather and the head, the gather must dequantise one row
        of blocks per sequence. The bias, the residual and the sampler stay float32, as the project's convention says.
        Batches stay at 8 or below: that is where llama.cpp itself uses matrix-vector kernels for quantised weights.
      </p>
      <Today checked={`${checkedOn('D5', t)}${t('; ch15 D1 for the batch limit', '. Giới hạn batch được đối chiếu ở ch15 D1')}`}>
        <p>
          <code>mlx.nn.QuantizedLinear</code> is, in MLX's words, "the quantized equivalent of mlx.nn.Linear", with
          groups of 64 and 4 bits by default. llama.cpp's <code>MMVQ_MAX_BATCH_SIZE</code> is 8.
        </p>
      </Today>
      <Ask q={q['x2/X2.7/q-embed']} />

      <h2>Predict from the bytes of the whole step</h2>
      <p>
        Section X2.1 predicted one GEMV's speed-up as its byte ratio. For a step, use the step's bytes. Quantise only the
        layers and the step barely moves, because the head dominates; quantise everything and the weight bytes fall by
        7.11 times, but the non-weight pieces and the launches do not shrink at all. Try both in the explorer before you
        answer.
      </p>
      <Simplification>
        <p>
          Each piece is timed at its roofline bound with the lab's float32 activations. No dequantise arithmetic, no
          launch cost, no caches, no attention (lab 22.2's step has none). The book's device numbers are its example
          only; your own come from lab 5.1.
        </p>
      </Simplification>
      <StepExplorer />
      <Ask q={q['x2/X2.7/q-step-ratio']} label="Work it out" />
      <Ask q={q['x2/X2.7/q-batch8']} />
      <Predict
        id="x2/X2.7/p-step-speedup"
        prompt={
          <>
            Before you run lab X2.4: how many times faster than the float32 step do you expect the all-Q4_0 step to be at
            batch 1 on <em>your</em>{t(' device?', '?')}
          </>
        }
        unit={t('× faster', 'lần tăng tốc')}
      >
        {(v) => <StepReveal predicted={v} />}
      </Predict>

      <h2>The error that matters</h2>
      <p>
        Section X2.2 measured error on the weights. A model is judged by its outputs. So measure two things against the
        float32 step: the relative RMS error of the logits, and whether greedy decoding picks the same token. The toy
        model below has lab X2.4's emulator structure at a size the browser can run. Start each matrix at Q8_0, then lower
        one at a time and watch which steps flip.
      </p>
      <Simplification>
        <p>
          The toy model is random, not trained. Its tokens agreeing or not says nothing about a real model's perplexity or
          accuracy; it shows the mechanism: a flip needs a small margin.
        </p>
      </Simplification>
      <ToyExplorer />
      <Ask q={q['x2/X2.7/q-margin']} />
      <Ask q={q['x2/X2.7/q-weights-vs-output']} />
      <p>
        For real models, the projects say it themselves. PyTorch's team reports no perceptible accuracy loss from int8
        weight-only quantisation and some from int4, for which one scale per 32 weights is a common choice. Those are
        their statements about their models, not something this page measured.
      </p>
      <Today checked={checkedOn('A1', t)}>
        <p>
          PyTorch, "Accelerating Generative AI with PyTorch II: GPT, Fast": "using int8 weight-only quantization has no
          perceptible accuracy degradation, using int4 weight-only quantization does"; for int4, "one scaling factor per 32
          elements ... is also a common choice among the community".
        </p>
      </Today>
      <p>M9 quantises the weights and nothing else.</p>
      <Beyond title="The KV cache">
        <p>
          M9 leaves the KV cache in float32. llama.cpp can store it as <code>q8_0</code>{t(' or ', ' hoặc ')}<code>q4_0</code> too (34 and 18
          bytes per 32 values; notes/today/ch20-facts.md D3), which attacks the attention traffic that batching does not
          help.
        </p>
      </Beyond>

      <h2>Hand-off to lab X2.4</h2>
      <p>
        Lab X2.4 builds this step on your GPU and reports time per step for each format and batch. The labs page puts the
        measurement beside the prediction you committed here, and turns it into bandwidth utilisation: the weight bytes
        per step divided by the time per step, as a fraction of your peak bandwidth from lab 5.1. With made-up numbers:
        100 MB of weights in 1 ms against a measured 200 GB/s is {(100 * bandwidthUtilisation(100e6, 1e-3, 200)).toFixed(0)}%. Go to the{' '}
        <a href={href('x2', 'labs')}>labs page</a> when you are ready.
      </p>
    </>
  );
}
