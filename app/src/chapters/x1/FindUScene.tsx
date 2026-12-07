import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import {
  FALLBACK_WEIGHTS,
  GE_GT,
  SCENE_CFG,
  SCENE_U,
  SCENE_WEIGHTS,
  TOP_U,
  cdfIn,
  fallbackDraw,
  inverseCdf,
  sceneBoundary,
  sceneDraw,
} from '../../sim/draw';
import { f32short } from '../../sim/philox';

// "Finding u in the scan" (section X1.8): one block of 8 threads (display warps of 4, 2
// survivors per thread, chunks of 16) draws from 40 survivors at T = 3 with u = 0.8. Six
// beats, one narration clip each (content/x1/narration/find-u-N.txt). Every sum, flag, ballot
// and token drawn comes from src/sim/draw.ts (drawKernel, sceneBoundary, fallbackDraw),
// pinned in draw.test.ts.
const K = sceneDraw();
const N = SCENE_WEIGHTS.length;
const CHUNK = SCENE_CFG.threads * SCENE_CFG.vec;
const BND = sceneBoundary()!;
const FB = fallbackDraw();

const W = 720;
const H = 340;
const X0 = 20;
const BW = 680;
const MONO = { fontVariationSettings: "'MONO' 1" } as const;
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
type Translate = ReturnType<typeof useLanguage>['t'];
const localNumber = (value: number | string, t: Translate) => t(String(value), String(value).replace('.', ','));
const short = (value: number, t: Translate) => localNumber(f32short(value), t);

/** Bar geometry in double precision (drawing only); the numbers printed come from the kernel trace. */
function geometry(w: number[]) {
  const total = w.reduce((s, x) => s + x, 0);
  const edges: number[] = [0];
  for (const x of w) edges.push(edges[edges.length - 1] + x);
  return { total, xs: edges.map((e) => X0 + (e / total) * BW) };
}
const G = geometry(SCENE_WEIGHTS);

function Frame({ beat, headline, children }: { beat: number; headline: string; children: ReactNode }) {
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={headline} data-beat={beat} style={{ display: 'block' }}>
      <text x={14} y={22} fontSize="13" fontWeight="600" data-headline="" style={{ fill: 'var(--ink)' }}>{headline}</text>
      {children}
    </svg>
  );
}

/** The row as one stacked bar; `state(i)` picks each survivor's look. */
function Bar({ y, state, target = true, chunks = false }: { y: number; state?: (i: number) => 'win' | 'skip' | 'scan' | 'plain'; target?: boolean; chunks?: boolean }) {
  const { t } = useLanguage();
  const tx = X0 + (K.target / K.total) * BW;
  return (
    <g>
      {SCENE_WEIGHTS.map((_, i) => {
        const st = state ? state(i) : 'plain';
        return (
          <rect key={i} data-survivor={i} data-state={st} x={G.xs[i]} y={y} width={Math.max(0.5, G.xs[i + 1] - G.xs[i])} height={26}
            fill={st === 'win' ? 'var(--ink)' : st === 'skip' ? 'var(--rule)' : i % 2 ? 'var(--global-wash)' : 'var(--cell)'}
            stroke={st === 'win' ? 'var(--ink)' : 'var(--global)'} strokeWidth={0.6} opacity={st === 'skip' ? 0.6 : 1} />
        );
      })}
      {[0, 1, 2, 5].map((i) => (
        <text key={i} x={(G.xs[i] + G.xs[i + 1]) / 2} y={y + 17} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink)' }}>{i}</text>
      ))}
      {chunks
        ? Array.from({ length: Math.ceil(N / CHUNK) }, (_, c) => {
            const a = G.xs[c * CHUNK];
            const b = G.xs[Math.min(N, (c + 1) * CHUNK)];
            return (
              <g key={c}>
                <line x1={a} x2={a} y1={y - 6} y2={y + 34} stroke="var(--ink)" strokeWidth={1.4} />
                <text x={b - a < 120 ? b : a + 3} textAnchor={b - a < 120 ? 'end' : 'start'} y={y + 46 + (c % 2) * 14} fontSize="10.5" style={{ fill: 'var(--ink-2)' }}>
                  {t('chunk', 'đoạn')} {c}: #{c * CHUNK} {t('to', 'đến')} #{Math.min(N, (c + 1) * CHUNK) - 1}
                </text>
              </g>
            );
          })
        : null}
      {target ? (
        <g data-target={K.target}>
          <line x1={tx} x2={tx} y1={y - 14} y2={y + 32} stroke="var(--ink)" strokeWidth={2} strokeDasharray="4 2" />
          <text x={tx} y={y - 18} fontSize="11" textAnchor="middle" style={{ fill: 'var(--ink)' }}>target = u × total = {short(K.target, t)}</text>
        </g>
      ) : null}
    </g>
  );
}

const crossing = K.chunks.find((c) => c.crosses)!;

function LaneGrid({ y, upto, flags }: { y: number; upto: number; flags: boolean }) {
  const { t } = useLanguage();
  return (
    <g data-part="lanes">
      <text x={14} y={y - 8} fontSize="11" style={{ fill: 'var(--ink-2)' }}>
        chunk {crossing.c}: aggregate before it {short(crossing.aggBefore, t)}; each lane: carry + its own inclusive sums
      </text>
      {crossing.lanes.map((l) => {
        const x = 14 + l.thread * 87;
        const on = l.thread < upto;
        return (
          <g key={l.thread} opacity={on ? 1 : 0.25} data-lane={l.thread} data-warp={l.warp}>
            <text x={x + 40} y={y + 10} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>
              warp {l.warp}, lane {l.lane}
            </text>
            {l.cum.map((c, j) => {
              const i = l.first + j;
              const f = flags && l.flags[j];
              return (
                <g key={j} data-index={i} data-cum={c} data-flag={flags ? (l.flags[j] ? 1 : 0) : ''}>
                  <rect x={x} y={y + 16 + j * 34} width={80} height={30} rx="3" fill={f ? 'var(--ok-wash)' : 'var(--cell)'} stroke={f ? 'var(--ok)' : 'var(--rule)'} />
                  <text x={x + 5} y={y + 28 + j * 34} fontSize="9.5" style={{ fill: 'var(--ink-2)' }}>#{i}{flags ? (l.flags[j] ? t('  > target', '  > đích') : t('  ≤ target', '  ≤ đích')) : ''}</text>
                  <text x={x + 5} y={y + 41 + j * 34} fontSize="11" style={{ ...MONO, fill: 'var(--ink)' }}>{short(c, t)}</text>
                </g>
              );
            })}
          </g>
        );
      })}
    </g>
  );
}

const ballotBits = (b: number, width: number) =>
  Array.from({ length: width }, (_, l) => ((b >>> l) & 1 ? '1' : '0')).reverse().join('');

const localizedBeats = (t: Translate): Beat[] => [
  {
    clip: 'find-u-1',
    label: 'The target',
    vietnamese: {
      label: 'Giá trị đích',
      caption: 'Đây là bốn mươi ứng viên còn lại sau bước nhiệt độ, ghép thành một thanh. Độ dài thanh là tổng trọng số. Nhân u với tổng để được giá trị đích đánh dấu trên thanh. Token cần chọn là ứng viên đầu tiên có tổng tích lũy lớn hơn hẳn giá trị đích.',
    },
    draw: (p) => (
      <Frame beat={1} headline={t(
        `${N} survivors after temperature, total ${f32short(K.total)}; u = ${SCENE_U}`,
        `${N} ứng viên sau bước nhiệt độ, tổng ${short(K.total, t)}. u = ${localNumber(SCENE_U, t)}`,
      )}>
        <Bar y={90} target={p > 0.35} state={(i) => (p > 0.7 && i === K.index ? 'win' : 'plain')} />
        <text x={14} y={160} fontSize="12" opacity={ramp(p, 0.35, 0.5)} style={{ fill: 'var(--ink)' }}>
          survivor i's width is its weight w_i = exp((l_i − l_0) / T); the bar's length is the total
        </text>
        <text x={14} y={186} fontSize="12" opacity={ramp(p, 0.7, 0.85)} style={{ fill: 'var(--ink)' }} data-token={K.index}>
          the token: the first survivor whose running sum is strictly greater than the target: #{K.index}
        </text>
      </Frame>
    ),
  },
  {
    clip: 'find-u-2',
    label: 'Chunks',
    vietnamese: {
      label: 'Chia đoạn',
      caption: 'Một block phụ trách cả hàng. Block duyệt từng đoạn, mỗi đoạn ở đây có mười sáu ứng viên. Nó cộng tổng của từng đoạn vào tổng đang giữ. Đoạn đầu kết thúc dưới giá trị đích, nên block bỏ qua đoạn đó và không thread nào phải quét nó.',
    },
    draw: (p) => {
      const shown = K.chunks.filter((_, c) => p > 0.2 + c * 0.35);
      return (
        <Frame beat={2} headline={t(
          `walk the row ${CHUNK} survivors at a time; add each chunk to the aggregate`,
          `Duyệt từng đoạn ${CHUNK} ứng viên, cộng mỗi đoạn vào tổng đang giữ.`,
        )}>
          <Bar y={90} chunks state={(i) => {
            const c = Math.floor(i / CHUNK);
            const ch = shown.find((x) => x.c === c);
            return ch && !ch.crosses ? 'skip' : 'plain';
          }} />
          {shown.map((ch) => (
            <text key={ch.c} x={14} y={190 + ch.c * 24} fontSize="12" data-chunk={ch.c} data-crosses={ch.crosses ? 1 : 0} data-agg={ch.aggAfter}
              style={{ ...MONO, fill: 'var(--ink)' }}>
              {t('chunk', 'đoạn')} {ch.c}: {t('sum', 'tổng')} {short(ch.sum, t)}, {t('aggregate', 'cộng dồn')} {short(ch.aggBefore, t)} → {short(ch.aggAfter, t)}
              {ch.crosses ? ` > ${short(K.target, t)}: it crosses, scan it` : ` ≤ ${short(K.target, t)}: skip, no scan`}
            </text>
          ))}
        </Frame>
      );
    },
  },
  {
    clip: 'find-u-3',
    label: 'Scan and flag',
    vietnamese: {
      label: 'Quét và đánh dấu',
      caption: 'Đoạn thứ hai vượt giá trị đích, nên block quét nó. Mỗi lane giữ các tổng bao hàm của riêng các ứng viên nó phụ trách, rồi cộng phần chuyển tiếp từ các lane và warp trước đó, cùng tổng từ những đoạn đã bỏ qua. Lane đánh dấu những ứng viên có tổng lớn hơn đích.',
    },
    draw: (p) => {
      const upto = Math.ceil(ramp(p, 0.05, 0.55) * SCENE_CFG.threads);
      return (
        <Frame beat={3} headline={t(
          `scan chunk ${crossing.c}; a lane flags a survivor whose sum is greater than ${f32short(K.target)}`,
          `Quét đoạn ${crossing.c}. Lane đánh dấu ứng viên có tổng lớn hơn ${short(K.target, t)}.`,
        )}>
          <LaneGrid y={70} upto={upto} flags={p > 0.6} />
          <text x={14} y={210} fontSize="12" opacity={ramp(p, 0.65, 0.8)} style={{ fill: 'var(--ink)' }}>
            {crossing.lanes.reduce((s, l) => s + l.flags.filter(Boolean).length, 0)} survivors flagged; the first of them is the token
          </text>
        </Frame>
      );
    },
  },
  {
    clip: 'find-u-4',
    label: 'The vote',
    vietnamese: {
      label: 'Bỏ phiếu',
      caption: 'Bây giờ các lane bỏ phiếu. Trong mỗi warp, ballot gom các cờ vào mặt nạ. Từ các bit, ta tìm lane có cờ với chỉ số nhỏ nhất. Trong số các warp có cờ, warp có chỉ số nhỏ nhất thắng. Chỉ lane đó ghi vị trí ứng viên, và hàng có token được chọn.',
    },
    draw: (p) => {
      const nW = crossing.ballots.length;
      return (
        <Frame beat={4} headline={t(
          'one ballot per warp; the lowest flagged lane of the lowest flagged warp writes the token',
          'Mỗi warp dùng một ballot. Warp nhỏ nhất có cờ chọn lane nhỏ nhất có cờ để ghi token.',
        )}>
          <LaneGrid y={70} upto={SCENE_CFG.threads} flags />
          {crossing.ballots.map((b, k) => (
            <g key={k} opacity={ramp(p, 0.1 + k * 0.2, 0.25 + k * 0.2)} data-ballot={k} data-bits={b} data-first={crossing.warpFirst[k]}>
              <text x={14} y={220 + k * 22} fontSize="12" style={{ ...MONO, fill: 'var(--ink)' }}>
                warp {k} ballot (lane 0 on the right): {ballotBits(b, SCENE_CFG.warp)} → lowest flagged lane {crossing.warpFirst[k] < 0 ? 'none' : crossing.warpFirst[k]}
              </text>
            </g>
          ))}
          <text x={14} y={226 + nW * 22} fontSize="12.5" fontWeight="700" opacity={ramp(p, 0.65, 0.8)} data-winner={K.index} style={{ fill: 'var(--ok)' }}>
            warp {K.winner!.warp}, lane {K.winner!.lane} (thread {K.winner!.thread}) writes survivor #{K.index}
          </text>
        </Frame>
      );
    },
  },
  {
    clip: 'find-u-5',
    label: 'Near a boundary',
    vietnamese: {
      label: 'Sát ngưỡng',
      caption: 'Gần ranh giới, làm tròn quyết định kết quả. Cùng các ứng viên được cộng theo hai thứ tự: từ trái sang phải và theo thứ tự của kernel. Hai tổng khác nhau ở bit cuối, nên cùng giá trị đích chọn hai token liền kề. Kiểm thử cần chấp nhận cả hai token khi lấy mẫu sát ranh giới như vậy.',
    },
    draw: (p) => {
      const L = cdfIn(SCENE_WEIGHTS, 'f32-loop', SCENE_CFG);
      const i = BND.boundary;
      return (
        <Frame beat={5} headline={t(
          `u = ${f32short(BND.u)}: two orders of addition, one target, neighbouring tokens`,
          `u = ${short(BND.u, t)}: hai thứ tự cộng, cùng đích, hai token liền kề`,
        )}>
          <text x={14} y={70} fontSize="12" style={{ fill: 'var(--ink-2)' }}>the inclusive sum at survivor #{i}, the boundary between #{i} and #{i + 1}</text>
          <g opacity={ramp(p, 0.1, 0.3)} data-order="loop" data-cum={BND.loop.cum} data-index={BND.loop.index}>
            <text x={14} y={104} fontSize="12.5" style={{ ...MONO, fill: 'var(--ink)' }}>
              left to right:    sum {short(BND.loop.cum, t)}, {t('target', 'đích')} {short(BND.loop.target, t)} → not greater → token #{BND.loop.index}
            </text>
          </g>
          <g opacity={ramp(p, 0.35, 0.55)} data-order="kernel" data-cum={BND.kernel.cum} data-index={BND.kernel.index}>
            <text x={14} y={132} fontSize="12.5" style={{ ...MONO, fill: 'var(--ink)' }}>
              kernel's order:   sum {short(BND.kernel.cum, t)}, {t('target', 'đích')} {short(BND.kernel.target, t)} → greater → token #{BND.kernel.index}
            </text>
          </g>
          <text x={14} y={176} fontSize="12" opacity={ramp(p, 0.6, 0.75)} style={{ fill: 'var(--ink)' }}>
            the two sums differ in the last bit; the row's total in double is {localNumber(G.total.toPrecision(9), t)} and float32 total {short(L.total, t)}
          </text>
          <text x={14} y={204} fontSize="12" fontWeight="600" opacity={ramp(p, 0.78, 0.92)} style={{ fill: 'var(--ink)' }}>
            a cross-backend test accepts either #{i} {t('or', 'hoặc')} #{i + 1} for a draw this close to the boundary
          </text>
        </Frame>
      );
    },
  },
  {
    clip: 'find-u-6',
    label: 'The two ends',
    vietnamese: {
      label: 'Hai đầu khoảng',
      caption: 'Cuối cùng là hai đầu khoảng. Nếu u đúng bằng không, phép so sánh lớn hơn hẳn luôn bỏ qua token có trọng số không. Khi làm tròn khiến không tổng nào lớn hơn đích, điều có thể xảy ra vì kernel dùng hai thứ tự cộng, block chọn ứng viên cuối cùng có trọng số dương.',
    },
    draw: (p) => {
      const gt = inverseCdf(GE_GT.weights, GE_GT.u, { rule: 'gt' });
      const ge = inverseCdf(GE_GT.weights, GE_GT.u, { rule: 'ge' });
      const { cum } = cdfIn(FALLBACK_WEIGHTS, 'f32-kernel', SCENE_CFG);
      return (
        <Frame beat={6} headline={t(
          'u = 0 never picks a zero weight; nothing above the target falls back',
          'u = 0 bỏ qua trọng số 0. Nếu không tổng nào vượt đích, dùng trường hợp dự phòng.',
        )}>
          <g opacity={ramp(p, 0.05, 0.2)} data-end="zero" data-gt={gt.index} data-ge={ge.index}>
            <text x={14} y={66} fontSize="12" style={{ fill: 'var(--ink-2)' }}>weights [0, 0.5, 0.5], u = 0, so the target is 0; inclusive sums 0, 0.5, 1</text>
            <text x={14} y={92} fontSize="12.5" style={{ ...MONO, fill: 'var(--ink)' }}>strictly greater than 0: survivor #{gt.index} {t('(weight 0.5)', '(trọng số 0,5)')}</text>
            <text x={14} y={114} fontSize="12.5" style={{ ...MONO, fill: 'var(--fail)' }}>greater or equal:   survivor #{ge.index} {t('(weight 0)', '(trọng số 0)')}</text>
          </g>
          <g opacity={ramp(p, 0.45, 0.6)} data-end="fallback" data-index={FB.index} data-fallback={FB.fallback ? 1 : 0}>
            <text x={14} y={168} fontSize="12" style={{ fill: 'var(--ink-2)' }}>
              {FALLBACK_WEIGHTS.length} {t("survivors, M5's largest u = 1 − 2⁻²⁴: total", 'ứng viên, u lớn nhất của M5 = 1 − 2⁻²⁴: tổng')} {short(FB.total, t)} (strided sums, then warp trees)
            </text>
            <text x={14} y={194} fontSize="12.5" style={{ ...MONO, fill: 'var(--ink)' }}>
              target {short(FB.target, t)}; the scan's last sum {short(cum[cum.length - 1], t)}
              {cum[cum.length - 1] === FB.target ? ', equal, so not greater' : ', below it'}: nothing qualifies
            </text>
            <text x={14} y={220} fontSize="12.5" fontWeight="700" opacity={ramp(p, 0.7, 0.85)} style={{ fill: 'var(--ok)' }}>
              fallback: the last survivor with positive weight, #{FB.index}
            </text>
            <text x={14} y={246} fontSize="11.5" opacity={ramp(p, 0.75, 0.9)} style={{ fill: 'var(--ink-2)' }}>
              u = {short(TOP_U, t)}; the total and the scan add the same weights in different orders
            </text>
          </g>
        </Frame>
      );
    },
  },
];

export function FindUScene() {
  const { t } = useLanguage();
  return <Scene chapter="x1" title="Finding u in the scan" beats={localizedBeats(t)} />;
}
