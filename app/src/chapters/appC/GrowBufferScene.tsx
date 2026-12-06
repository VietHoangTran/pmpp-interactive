import type { ReactNode } from 'react';
import { useLanguage } from '../../lib/language';
import { Scene, type Beat } from '../../components/Scene';
import { apply, grow, run, type Block, type GrowStep } from '../../sim/vmmgrow';

// "Growing a buffer without copying it" (§C.9). One token sequence, 32 tokens with 4
// to a chunk, run through two strategies of src/sim/vmmgrow.ts: allocate twice as
// much and copy, and reserve once and map chunks. Every number and box drawn here
// comes from that model. Five beats, one narration clip each
// (content/appC/narration/grow-buffer-N.txt).
const TOKENS = 32;
const PER_CHUNK = 4;
const DOUBLE = grow('double', { tokens: TOKENS, bytesPerToken: 1, chunk: PER_CHUNK });
const VMM = grow('vmm', { tokens: TOKENS, bytesPerToken: 1, chunk: PER_CHUNK, reserve: TOKENS });
// The access story of beat 4, from the stepper model: map without a grant, read, grant, read.
const MAPPED = run(PER_CHUNK, [
  { op: 'reserve', size: TOKENS },
  { op: 'create', device: 0, size: PER_CHUNK },
  { op: 'map', chunk: 1, offset: 0 },
]).state;
const READ_BEFORE = apply(MAPPED, { op: 'read', device: 0, offset: 0, size: PER_CHUNK }).outcome;
const GRANTED = apply(MAPPED, { op: 'setAccess', offset: 0, size: PER_CHUNK, device: 0 }).state;
const READ_AFTER = apply(GRANTED, { op: 'read', device: 0, offset: 0, size: PER_CHUNK }).outcome;

const X0 = 40;
const TOP = DOUBLE.steps.reduce((m, s) => Math.max(m, s.to.base + s.to.size), 0); // addresses the doubling run touches
const U = (720 - X0 - 20) / TOP; // pixels per token slot
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

type Phase = 'settled' | 'both' | 'copy';

/** Maps p in [0, 1] onto tokens first..last, giving tokens in `slow` `weight` times the time. */
function pace(p: number, first: number, last: number, slow: (t: number) => boolean, weight: number): { t: number; frac: number } {
  const ts = Array.from({ length: last - first + 1 }, (_, k) => first + k);
  const w = ts.map((t) => (slow(t) ? weight : 1));
  const total = w.reduce((a, b) => a + b, 0);
  let acc = 0;
  const target = clamp(p) * total;
  for (let k = 0; k < ts.length; k++) {
    if (target < acc + w[k] || k === ts.length - 1) return { t: ts[k], frac: clamp((target - acc) / w[k]) };
    acc += w[k];
  }
  return { t: last, frac: 1 };
}
const phaseOf = (s: GrowStep, frac: number): Phase => (!s.moved ? 'settled' : frac < 0.35 ? 'both' : frac < 0.7 ? 'copy' : 'settled');

interface DState {
  t: number;
  phase: Phase;
  blocks: { b: Block; state: 'live' | 'old' | 'freed'; held: number }[];
  copied: number;
  moves: number;
  allocated: number;
  arrow?: { from: Block; to: Block };
}

/** The doubling run after token t, at a phase of t's step. */
function doubling(t: number, phase: Phase): DState {
  const s = DOUBLE.steps[t - 1];
  const freed = DOUBLE.steps.slice(0, t - 1).filter((x) => x.moved).map((x) => x.from as Block);
  const blocks: DState['blocks'] = freed.map((b) => ({ b, state: 'freed', held: 0 }));
  if (s.moved && phase !== 'settled') {
    const old = s.from as Block;
    blocks.push({ b: old, state: 'old', held: t - 1 });
    blocks.push({ b: s.to, state: 'live', held: phase === 'copy' ? t - 1 : 0 });
    return {
      t,
      phase,
      blocks,
      copied: phase === 'copy' ? s.copiedTotal : s.copiedTotal - s.copied,
      moves: phase === 'copy' ? s.pointerChanges : s.pointerChanges - 1,
      allocated: s.during,
      arrow: phase === 'copy' ? { from: old, to: s.to } : undefined,
    };
  }
  if (s.moved) blocks.push({ b: s.from as Block, state: 'freed', held: 0 });
  blocks.push({ b: s.to, state: 'live', held: t });
  return { t, phase, blocks, copied: s.copiedTotal, moves: s.pointerChanges, allocated: s.allocated };
}

function Doubling({ d, dim = false }: { d: DState; dim?: boolean }) {
  const { t } = useLanguage();
  const y = 50;
  const held = d.phase === 'settled' ? d.t : d.t - 1;
  return (
    <g opacity={dim ? 0.45 : 1} data-part="double" data-copied={d.copied} data-moves={d.moves} data-allocated={d.allocated}>
      <text x={X0} y={16} fontSize="12" fontWeight="600">
        Allocate twice as much and copy
      </text>
      <line x1={X0} x2={X0 + TOP * U} y1={y + 36} y2={y + 36} stroke="var(--rule)" />
      <text x={X0 + TOP * U} y={y + 48} fontSize="10" textAnchor="end" style={{ fill: 'var(--ink-3)' }}>
        {t('addresses →', 'địa chỉ →')}
      </text>
      {d.blocks.map(({ b, state, held }) => (
        <g key={b.base + ':' + state} data-part="block" data-base={b.base} data-size={b.size} data-state={state} data-held={held}>
          <rect
            x={X0 + b.base * U}
            y={y}
            width={b.size * U - 2}
            height={30}
            rx="2"
            fill={state === 'freed' ? 'none' : 'var(--cell)'}
            stroke={state === 'freed' ? 'var(--ink-3)' : 'var(--global)'}
            strokeWidth={state === 'live' ? 2 : 1.2}
            strokeDasharray={state === 'freed' ? '3 3' : undefined}
          />
          {Array.from({ length: held }, (_, k) => (
            <rect key={k} x={X0 + (b.base + k) * U + 1.5} y={y + 3} width={U - 5} height={24} fill="var(--global)" opacity={state === 'old' ? 0.5 : 1} />
          ))}
        </g>
      ))}
      {d.arrow ? (
        <path
          d={`M ${X0 + (d.arrow.from.base + d.arrow.from.size / 2) * U} ${y - 2} C ${X0 + (d.arrow.from.base + d.arrow.from.size / 2) * U} ${y - 22}, ${X0 + (d.arrow.to.base + d.arrow.to.size / 4) * U} ${y - 22}, ${X0 + (d.arrow.to.base + d.arrow.to.size / 4) * U} ${y - 4}`}
          fill="none"
          stroke="var(--global)"
          strokeWidth="2"
          markerEnd="url(#gb-arrow)"
          data-part="arrow"
        />
      ) : null}
      <text x={X0} y={y + 64} fontSize="12" data-part="double-counters">
        {t(
          `copied so far: ${d.copied} token${d.copied === 1 ? '' : 's'} · base pointer moved: ${d.moves} time${d.moves === 1 ? '' : 's'} · allocated now: ${d.allocated} slots for ${held} token${held === 1 ? '' : 's'}`,
          `Đã chép: ${d.copied} token · Đổi địa chỉ gốc: ${d.moves} lần · Đã cấp: ${d.allocated} ô chứa ${held} token`,
        )}
      </text>
    </g>
  );
}

interface VState {
  reserved: number;
  mapped: number;
  held: number;
  granted: number;
  copied: number;
  moves: number;
  read?: 'crash' | 'ok';
  pool?: boolean;
}

function Mapping({ v, show = 1 }: { v: VState; show?: number }) {
  const { t } = useLanguage();
  const y = 176;
  return (
    <g opacity={show} data-part="vmm" data-reserved={v.reserved} data-mapped={v.mapped} data-copied={v.copied} data-moves={v.moves} data-granted={v.granted}>
      <text x={X0} y={y - 16} fontSize="12" fontWeight="600">
        Reserve once, map chunks
      </text>
      {v.reserved ? (
        <rect x={X0} y={y} width={v.reserved * U - 2} height={30} rx="2" fill="none" stroke="var(--global)" strokeDasharray="5 3" data-part="reserved" />
      ) : null}
      {Array.from({ length: v.mapped }, (_, c) => (
        <g key={c} data-part="chunk" data-chunk={c}>
          <rect x={X0 + c * PER_CHUNK * U} y={y} width={PER_CHUNK * U - 2} height={30} rx="2" fill="var(--cell)" stroke="var(--global)" strokeWidth="2" />
          <text x={X0 + (c + 0.5) * PER_CHUNK * U} y={y + 46} fontSize="13" textAnchor="middle" style={{ fill: c < v.granted ? 'var(--ok)' : 'var(--fail)' }}>
            {c < v.granted ? '✓' : '✗'}
          </text>
        </g>
      ))}
      {Array.from({ length: v.held }, (_, k) => (
        <rect key={'t' + k} x={X0 + k * U + 1.5} y={y + 3} width={U - 5} height={24} fill="var(--global)" />
      ))}
      {v.mapped ? (
        <text x={X0 + v.reserved * U + 8} y={y + 46} fontSize="11" style={{ fill: 'var(--ink-2)' }}>
          ✓ access granted · ✗ not yet
        </text>
      ) : null}
      {v.pool ? (
        <g data-part="pool">
          <rect x={X0 + (v.reserved + 3) * U} y={y} width={PER_CHUNK * U - 2} height={30} rx="2" fill="var(--global-wash)" stroke="var(--global)" />
          <text x={X0 + (v.reserved + 3 + PER_CHUNK / 2) * U} y={y + 19} fontSize="11" textAnchor="middle">
            new chunk
          </text>
          <text x={X0 + (v.reserved + 3 + PER_CHUNK / 2) * U} y={y + 46} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>
            memory, no address
          </text>
        </g>
      ) : null}
      {v.read ? (
        <text x={X0 + 2} y={y + 68} fontSize="12" fontWeight="600" data-part="read" data-status={v.read} style={{ fill: v.read === 'ok' ? 'var(--ok)' : 'var(--fail)' }}>
          {v.read === 'ok' ? 'kernel reads the first chunk: ok' : 'kernel reads the first chunk: crash, no access granted'}
        </text>
      ) : null}
      <text x={X0} y={y + 94} fontSize="12" data-part="vmm-counters">
        {t(
          `copied so far: ${v.copied} · base pointer moved: ${v.moves} times · memory behind the range: ${v.mapped * PER_CHUNK} slots`,
          `Đã chép: ${v.copied} · Đổi địa chỉ gốc: ${v.moves} lần · Bộ nhớ đã ánh xạ: ${v.mapped * PER_CHUNK} ô`,
        )}
      </text>
    </g>
  );
}

function Stage({ top, bottom, headline }: { top?: ReactNode; bottom?: ReactNode; headline: string }) {
  return (
    <svg viewBox="0 0 720 320" role="img" aria-label="Animation: growing a buffer by copying, and by mapping chunks into a reserved range" style={{ width: '100%', maxWidth: 720, display: 'block' }}>
      <defs>
        <marker id="gb-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--global)" />
        </marker>
      </defs>
      {top}
      <line x1={X0} x2={700} y1={134} y2={134} stroke="var(--rule)" />
      {bottom}
      <text x={X0} y={308} fontSize="13" fontWeight="600" data-part="headline">
        {headline}
      </text>
    </svg>
  );
}

const vmmAt = (t: number, granted: number, held: number): VState => {
  const s = VMM.steps[t - 1];
  return { reserved: TOKENS, mapped: s.mapped ?? 0, held, granted, copied: 0, moves: 0 };
};
const FINAL = doubling(TOKENS, 'settled');

function localizedBeats(tr: ReturnType<typeof useLanguage>['t']): Beat[] {
  return [
    {
      clip: 'grow-buffer-1',
      label: 'The usual way',
      vietnamese: {
        label: 'Cấp phát rồi sao chép',
        caption: 'Đây là cách thường dùng để tăng kích thước bộ đệm. Bộ đệm có chỗ cho bốn token và đã đầy. Ta cấp một bộ đệm mới lớn gấp đôi ở vị trí khác, chép cả bốn token sang rồi giải phóng bộ đệm cũ. Trong chốc lát, cả hai bộ đệm cùng tồn tại. Có chỗ cho mười hai token, nhưng mới chứa bốn.',
      },
      draw: (p) => {
        const firstMove = DOUBLE.steps.find((s) => s.moved) as GrowStep;
        const { t, frac } = pace(p, 1, firstMove.token, (x) => x === firstMove.token, 6);
        const ph = phaseOf(DOUBLE.steps[t - 1], frac);
        const d = doubling(t, ph);
        const headline =
          ph === 'both'
            ? tr(`full: a new buffer of ${firstMove.to.size} slots elsewhere; both exist, ${d.allocated} slots for ${t - 1} tokens`, `Bộ đệm đầy. Cấp ${firstMove.to.size} ô mới. Hai bộ đệm có ${d.allocated} ô cho ${t - 1} token.`)
            : ph === 'copy'
              ? tr(`copy all ${t - 1} tokens across`, `Sao chép cả ${t - 1} token sang bộ đệm mới`)
              : DOUBLE.steps[t - 1].moved
                ? tr('free the old buffer: the base pointer has moved', 'Giải phóng bộ đệm cũ. Địa chỉ gốc đã đổi.')
                : tr(`a buffer of ${DOUBLE.steps[0].to.size} slots, holding ${t} token${t === 1 ? '' : 's'}`, `Bộ đệm ${DOUBLE.steps[0].to.size} ô đang chứa ${t} token`);
        return <Stage top={<Doubling d={d} />} headline={headline} />;
      },
    },
    {
      clip: 'grow-buffer-2',
      label: 'Copies add up',
      vietnamese: {
        label: 'Chi phí sao chép tích lũy',
        caption: 'Khi sinh thêm token, quá trình lặp lại. Ở token thứ chín, ta chép tám token. Ở token thứ mười bảy, ta chép mười sáu token. Mỗi lần chép nhiều hơn và bộ đệm lại có địa chỉ gốc mới. Mọi nơi dùng con trỏ cũ phải được cập nhật. Đến token thứ ba mươi hai, tổng lượng dữ liệu đã chép tương đương hai mươi tám token.',
      },
      draw: (p) => {
        const first = (DOUBLE.steps.find((s) => s.moved) as GrowStep).token + 1;
        const { t, frac } = pace(p, first, TOKENS, (x) => DOUBLE.steps[x - 1].moved, 6);
        const s = DOUBLE.steps[t - 1];
        const ph = phaseOf(s, frac);
        const d = doubling(t, ph);
        const headline = ph === 'copy' ? tr(`token ${t}: copy ${s.copied} tokens into ${s.to.size} new slots`, `Token ${t}: chép ${s.copied} token vào ${s.to.size} ô mới`) : tr(`token ${t}: ${d.copied} tokens copied so far, pointer moved ${d.moves} times`, `Token ${t}: đã chép ${d.copied} token, đổi địa chỉ gốc ${d.moves} lần`);
        return <Stage top={<Doubling d={d} />} headline={headline} />;
      },
    },
    {
      clip: 'grow-buffer-3',
      label: 'Reserve',
      vietnamese: {
        label: 'Dành dải địa chỉ',
        caption: 'Bây giờ thử cách khác. Trước hết, dành một dải địa chỉ đủ cho kích thước tối đa của bộ đệm. Ở đây có tám khối, mỗi khối chứa bốn token. Các địa chỉ chưa trỏ tới bộ nhớ vật lý. Giữ chỗ chỉ tốn địa chỉ, và không gian địa chỉ sáu mươi tư bit có rất nhiều chỗ.',
      },
      draw: (p) => (
        <Stage
          top={<Doubling d={FINAL} dim />}
          bottom={<Mapping v={{ reserved: TOKENS, mapped: 0, held: 0, granted: 0, copied: 0, moves: 0 }} show={ramp(p, 0.05, 0.35)} />}
          headline={tr(`reserve ${TOKENS / PER_CHUNK} chunks of addresses: nothing behind them yet`, `Dành ${TOKENS / PER_CHUNK} khối địa chỉ. Chưa có bộ nhớ vật lý.`)}
        />
      ),
    },
    {
      clip: 'grow-buffer-4',
      label: 'Map and grant',
      vietnamese: {
        label: 'Ánh xạ và cấp quyền',
        caption: 'Tạo một khối bộ nhớ vật lý và ánh xạ nó vào đầu dải. Các địa chỉ giờ đã có bộ nhớ tương ứng. Nếu kernel đọc ngay thì vẫn lỗi vì chưa thiết bị nào được cấp quyền. Cấp quyền xong, kernel mới đọc được khối đầu tiên.',
      },
      draw: (p) => {
        const step = p < 0.3 ? 0 : p < 0.5 ? 1 : p < 0.75 ? 2 : 3;
        const v: VState =
          step === 0
            ? { reserved: TOKENS, mapped: 0, held: 0, granted: 0, copied: 0, moves: 0, pool: true }
            : step === 1
              ? { reserved: TOKENS, mapped: 1, held: 0, granted: 0, copied: 0, moves: 0 }
              : step === 2
                ? { reserved: TOKENS, mapped: 1, held: 0, granted: 0, copied: 0, moves: 0, read: READ_BEFORE.kind === 'crash' ? 'crash' : 'ok' }
                : { reserved: TOKENS, mapped: 1, held: 0, granted: 1, copied: 0, moves: 0, read: READ_AFTER.kind === 'ok' ? 'ok' : 'crash' };
        const headline = [
          tr('create a chunk: memory with no address yet', 'Tạo khối bộ nhớ vật lý, chưa có địa chỉ ảo'),
          tr('map it at the start of the range', 'Ánh xạ khối vào đầu dải địa chỉ'),
          tr('mapped is not accessible: the read crashes', 'Đã ánh xạ mà chưa cấp quyền. Lệnh đọc gây lỗi.'),
          tr('grant access: now a kernel can read it', 'Cấp quyền. Kernel đã có thể đọc khối.'),
        ][step];
        return <Stage top={<Doubling d={FINAL} dim />} bottom={<Mapping v={v} />} headline={headline} />;
      },
    },
    {
      clip: 'grow-buffer-5',
      label: 'Grow in place',
      vietnamese: {
        label: 'Mở rộng tại chỗ',
        caption: 'Để mở rộng, ánh xạ thêm một khối ngay sau khối cuối và cấp quyền cho phần mới. Không cần sao chép và địa chỉ gốc giữ nguyên, nên mọi kernel vẫn dùng con trỏ cũ. Khi bộ đệm chứa ba mươi hai token, cả tám khối đã được ánh xạ và dữ liệu không hề di chuyển. Đó là cách bộ đệm KV có thể lớn dần theo từng token.',
      },
      draw: (p) => {
        const { t, frac } = pace(p, 1, TOKENS, (x) => !!VMM.steps[x - 1].newChunks, 2);
        const s = VMM.steps[t - 1];
        const fresh = !!s.newChunks && frac < 0.5;
        const v = vmmAt(t, (s.mapped ?? 0) - (fresh && t > 1 ? 1 : 0), fresh ? t - 1 : t);
        const headline =
          t === TOKENS && frac > 0.5
            ? tr(`${TOKENS} tokens: copied ${DOUBLE.copiedTotal} against ${VMM.copiedTotal}; the pointer moved ${DOUBLE.pointerChanges} times against ${VMM.pointerChanges}`, `${TOKENS} token: sao chép ${DOUBLE.copiedTotal} so với ${VMM.copiedTotal}, đổi địa chỉ gốc ${DOUBLE.pointerChanges} so với ${VMM.pointerChanges} lần`)
            : fresh
              ? tr(`token ${t}: map chunk ${s.mapped} right after the last, and grant access`, `Token ${t}: đặt khối ${s.mapped} liền sau khối cuối và cấp quyền`)
              : tr(`token ${t}: ${s.mapped} chunk${s.mapped === 1 ? '' : 's'} mapped, nothing copied, same base`, `Token ${t}: đã ánh xạ ${s.mapped} khối, không sao chép, địa chỉ gốc giữ nguyên`);
        return <Stage top={<Doubling d={FINAL} dim />} bottom={<Mapping v={v} />} headline={headline} />;
      },
    },
  ];
}

export function GrowBufferScene() {
  const { t } = useLanguage();
  return <Scene chapter="appC" title="Growing a buffer without copying it" beats={localizedBeats(t)} />;
}
