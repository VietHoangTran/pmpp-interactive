import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { makeProblem } from '../../sim/tiled';

// "Why tiling works": block (0,0) of a 4x4 multiplication with 2x2 tiles, drawn
// from the same small-integer problem the stepper uses. Six beats, one narration
// clip each (content/ch05/narration/why-tiling-N.txt).
const W = 4;
const T = 2;
const prob = makeProblem(W);
const C = 36; // cell size
const MX = 24, MY = 190; // M origin
const NX = 196, NY = 22; // N origin
const PX = 196, PY = 190; // P origin
const SX = 392; // shared tiles and counters

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

interface Frame {
  hotM?: Set<number>;
  hotN?: Set<number>;
  washM?: Set<number>;
  washN?: Set<number>;
  times?: number; // opacity of the "×2" overlay
  tiles?: number; // opacity of tile outlines
  shared?: number; // opacity of the shared tiles
  mds?: (number | null)[];
  nds?: (number | null)[];
  hotShared?: boolean;
  barrier?: string | null;
  sums?: (number | null)[];
  pOut?: boolean;
  headline?: ReactNode;
  bars?: number; // 0..1 growth of the comparison bars
}

function Grid({ x, y, values, name, hot, wash, show = true }: {
  x: number; y: number; values: (number | null)[]; name: string; hot?: Set<number>; wash?: Set<number>; show?: boolean;
}) {
  return (
    <g>
      <text x={x} y={y - 6} fontSize="12" fontWeight="600" style={{ fill: 'var(--global)' }}>{name}</text>
      {values.map((v, i) => {
        const r = Math.floor(i / W);
        const c = i % W;
        const isHot = hot?.has(i);
        const isWash = wash?.has(i);
        return (
          <g key={i}>
            <rect x={x + c * C} y={y + r * C} width={C - 2} height={C - 2} rx="2"
              fill={isHot ? 'var(--global)' : isWash ? 'var(--global-wash)' : 'var(--cell)'}
              stroke={isHot || isWash ? 'var(--global)' : 'var(--rule)'} />
            {show && v != null ? (
              <text x={x + c * C + C / 2 - 1} y={y + r * C + C / 2 + 3} fontSize="12" textAnchor="middle"
                style={{ fill: isHot ? 'var(--page)' : 'var(--ink)' }}>{v}</text>
            ) : null}
          </g>
        );
      })}
    </g>
  );
}

function Tile({ x, y, values, name, hot }: { x: number; y: number; values: (number | null)[]; name: string; hot?: boolean }) {
  return (
    <g>
      <text x={x} y={y - 6} fontSize="12" fontWeight="600" style={{ fill: 'var(--shared)' }}>{name}</text>
      {values.map((v, i) => (
        <g key={i}>
          <rect x={x + (i % T) * C} y={y + Math.floor(i / T) * C} width={C - 2} height={C - 2} rx="2"
            fill={v == null ? 'var(--cell)' : hot ? 'var(--shared)' : 'var(--shared-wash)'} stroke="var(--shared)" />
          {v != null ? (
            <text x={x + (i % T) * C + C / 2 - 1} y={y + Math.floor(i / T) * C + C / 2 + 3} fontSize="12" textAnchor="middle"
              style={{ fill: hot ? 'var(--page)' : 'var(--ink)' }}>{v}</text>
          ) : null}
        </g>
      ))}
    </g>
  );
}

function Stage(f: Frame) {
  const { t } = useLanguage();
  const pVals = prob.ref.map((v, i) => (f.pOut && Math.floor(i / W) < T && i % W < T ? v : null));
  return (
    <svg viewBox="0 0 720 348" role="img" aria-label={t('Animation of one block multiplying matrices', 'Hoạt ảnh nhân ma trận của một khối')} style={{ width: '100%', maxWidth: 720, display: 'block' }}>
      <Grid x={MX} y={MY} values={prob.M} name="M" hot={f.hotM} wash={f.washM} />
      <Grid x={NX} y={NY} values={prob.N} name="N" hot={f.hotN} wash={f.washN} />
      <Grid x={PX} y={PY} values={pVals} name="P = M × N" wash={new Set([0, 1, 4, 5])} />
      <text x={PX + 2 * C + 6} y={PY + C} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t("this block's", 'khối này có')}</text>
      <text x={PX + 2 * C + 6} y={PY + C + 14} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t('4 threads', '4 luồng')}</text>
      {/* "fetched twice" overlay */}
      {f.times
        ? [...(f.washM ?? [])].map((i) => (
            <text key={'m' + i} x={MX + (i % W) * C + C - 6} y={MY + Math.floor(i / W) * C + 11} fontSize="9" textAnchor="end"
              opacity={f.times} style={{ fill: 'var(--fail)' }}>×2</text>
          )).concat([...(f.washN ?? [])].map((i) => (
            <text key={'n' + i} x={NX + (i % W) * C + C - 6} y={NY + Math.floor(i / W) * C + 11} fontSize="9" textAnchor="end"
              opacity={f.times} style={{ fill: 'var(--fail)' }}>×2</text>
          )))
        : null}
      {/* tile outlines */}
      {f.tiles
        ? [0, 1].map((k) => (
            <g key={k} opacity={f.tiles}>
              <rect x={MX + k * T * C - 2} y={MY - 2} width={T * C + 2} height={T * C + 2} fill="none" stroke="var(--ink)" strokeWidth="2.2" />
              <rect x={NX - 2} y={NY + k * T * C - 2} width={T * C + 2} height={T * C + 2} fill="none" stroke="var(--ink)" strokeWidth="2.2" />
            </g>
          ))
        : null}
      {/* shared memory */}
      {f.shared ? (
        <g opacity={f.shared}>
          <Tile x={SX} y={40} values={f.mds ?? [null, null, null, null]} name={t('Mds (shared)', 'Mds (chia sẻ)')} hot={f.hotShared} />
          <Tile x={SX + 120} y={40} values={f.nds ?? [null, null, null, null]} name={t('Nds (shared)', 'Nds (chia sẻ)')} hot={f.hotShared} />
        </g>
      ) : null}
      {f.barrier ? (
        <g>
          <rect x={SX} y={128} width={308} height={26} rx="3" fill="var(--ink)" />
          <text x={SX + 154} y={145} fontSize="12" textAnchor="middle" style={{ fill: 'var(--page)' }}>{f.barrier}</text>
        </g>
      ) : null}
      {f.sums ? (
        <g>
          <text x={SX} y={182} fontSize="12" fontWeight="600" style={{ fill: 'var(--reg)' }}>{t('running sums (one register per thread)', 'tổng tạm (mỗi luồng một thanh ghi)')}</text>
          {f.sums.map((s, i) => (
            <g key={i}>
              <rect x={SX + i * 74} y={190} width={68} height={30} rx="2" fill="var(--reg-wash)" stroke="var(--reg)" />
              <text x={SX + i * 74 + 34} y={210} fontSize="12.5" textAnchor="middle">{s == null ? '0' : s}</text>
            </g>
          ))}
        </g>
      ) : null}
      {f.bars != null ? (
        <g>
          <text x={SX} y={250} fontSize="11.5">{t('fetched once per thread', 'đọc một lần mỗi luồng')}</text>
          <rect x={SX} y={256} width={300 * f.bars} height={14} fill="var(--global)" />
          <text x={SX + 300 * f.bars + 6} y={267} fontSize="11.5">{Math.round(32 * f.bars)}</text>
          <text x={SX} y={292} fontSize="11.5">{t('fetched once per block', 'đọc một lần mỗi khối')}</text>
          <rect x={SX} y={298} width={150 * f.bars} height={14} fill="var(--shared)" />
          <text x={SX + 150 * f.bars + 6} y={309} fontSize="11.5">{Math.round(16 * f.bars)}</text>
        </g>
      ) : null}
      {f.headline ? (
        <text x={SX} y={338} fontSize="13" fontWeight="600">{f.headline}</text>
      ) : null}
    </svg>
  );
}

const idx = (r: number, c: number) => r * W + c;
const ROWS = new Set([0, 1, 2, 3, 4, 5, 6, 7]); // rows 0 and 1 of M
const COLS = new Set([0, 1, 4, 5, 8, 9, 12, 13]); // columns 0 and 1 of N
const mTile = (ph: number) => [idx(0, ph * T), idx(0, ph * T + 1), idx(1, ph * T), idx(1, ph * T + 1)];
const nTile = (ph: number) => [idx(ph * T, 0), idx(ph * T, 1), idx(ph * T + 1, 0), idx(ph * T + 1, 1)];
const partial = (upto: number) =>
  [0, 1, 2, 3].map((t) => {
    const tx = t % T;
    const ty = Math.floor(t / T);
    let s = 0;
    for (let k = 0; k < upto * T; k++) s += prob.M[idx(ty, k)] * prob.N[idx(k, tx)];
    return s;
  });

type Translate = ReturnType<typeof useLanguage>['t'];

function phase(ph: number, p: number, last: boolean, t: Translate): Frame {
  const loading = p < 0.36;
  const waiting = p >= 0.36 && p < 0.52;
  const filled = Math.ceil(ramp(p, 0.04, 0.34) * 4);
  // A slot shows this phase's value once loaded; until then, what the previous phase left there.
  const vals = (src: number[], tileOf: (ph: number) => number[]) =>
    tileOf(ph).map((c, i) => (p >= 0.36 || i < filled ? src[c] : ph > 0 ? src[tileOf(ph - 1)[i]] : null));
  return {
    tiles: 1,
    shared: 1,
    washM: new Set(mTile(ph)),
    washN: new Set(nTile(ph)),
    hotM: loading ? new Set(mTile(ph).slice(0, filled)) : undefined,
    hotN: loading ? new Set(nTile(ph).slice(0, filled)) : undefined,
    mds: vals(prob.M, mTile),
    nds: vals(prob.N, nTile),
    hotShared: p >= 0.52 && p < 0.86,
    barrier: waiting ? t('barrier: every thread waits for all the loads', 'hàng rào: chờ mọi lượt đọc hoàn tất')
      : p >= 0.86 ? (last ? t('last phase done: each thread stores its sum', 'pha cuối xong: mỗi luồng ghi tổng') : t('barrier: no overwriting until all have read', 'hàng rào: chỉ ghi đè khi đã đọc xong')) : null,
    sums: p >= 0.6 ? partial(ph + 1) : partial(ph),
    pOut: last && p >= 0.9,
  };
}

const beats = (t: Translate): Beat[] => [
  {
    clip: 'why-tiling-1',
    label: 'Four threads',
    vietnamese: { label: 'Bốn luồng', caption: 'Bốn luồng trong một khối. Mỗi luồng tính một phần tử của tích, nên nó đi dọc một hàng của M và một cột của N. Mỗi bước đều đọc từ bộ nhớ toàn cục. Hãy nhìn các phần tử mà chúng truy cập.' },
    draw: (p) => {
      const k = Math.min(W - 1, Math.floor(p * 4.4));
      const seenM = new Set<number>();
      const seenN = new Set<number>();
      for (let j = 0; j < k; j++) {
        [0, 1].forEach((r) => seenM.add(idx(r, j)));
        [0, 1].forEach((c) => seenN.add(idx(j, c)));
      }
      return (
        <Stage hotM={new Set([idx(0, k), idx(1, k)])} hotN={new Set([idx(k, 0), idx(k, 1)])} washM={seenM} washN={seenN}
          headline={t(`step k = ${k}: ${8 * (k + 1)} fetches from global memory so far`, `k = ${k}: đã đọc ${8 * (k + 1)} lần từ bộ nhớ toàn cục`)} />
      );
    },
  },
  {
    clip: 'why-tiling-2',
    label: 'Count the fetches',
    vietnamese: { label: 'Đếm lượt đọc', caption: 'Bây giờ hãy đếm. Ba mươi hai lượt đọc, nhưng chỉ có mười sáu phần tử khác nhau. Mỗi phần tử được hai luồng đọc, mỗi luồng một lần. Nếu khối rộng ba mươi hai luồng thì mỗi phần tử sẽ bị đọc ba mươi hai lần. Các luồng đang cùng yêu cầu một dữ liệu.' },
    draw: (p) => (
      <Stage washM={ROWS} washN={COLS} times={ramp(p, 0.1, 0.3)} bars={undefined}
        headline={p < 0.55 ? t('32 fetches, 16 different elements: each one fetched twice', '32 lượt đọc, 16 phần tử: mỗi phần tử đọc hai lần') : t('a block 32 threads wide would fetch each element 32 times', 'khối rộng 32 luồng đọc mỗi phần tử 32 lần')} />
    ),
  },
  {
    clip: 'why-tiling-3',
    label: 'The idea',
    vietnamese: { label: 'Ý tưởng chia ô', caption: 'Hãy đọc mỗi phần tử một lần rồi đặt vào nơi cả khối truy cập được, tức bộ nhớ chia sẻ. Bộ nhớ chia sẻ nhỏ nên khối không thể giữ nguyên các hàng và cột. Nó xử lý lần lượt từng ô dữ liệu.' },
    draw: (p) => <Stage washM={ROWS} washN={COLS} tiles={ramp(p, 0.45, 0.75)} shared={ramp(p, 0.1, 0.4)} headline={t('fetch once, share inside the block, one tile at a time', 'đọc một lần cho cả khối, theo từng ô')} />,
  },
  {
    clip: 'why-tiling-4',
    label: 'Phase 0',
    vietnamese: { label: 'Pha 0', caption: 'Pha không. Mỗi luồng nạp một phần tử của M và một phần tử của N vào các ô trong bộ nhớ chia sẻ. Sau đó mọi luồng chờ ở hàng rào đến khi dữ liệu đã được nạp đủ. Bây giờ chúng tính toán. Mỗi luồng đọc dữ liệu cần từ bộ nhớ chia sẻ và cộng thêm hai tích vào tổng tạm.' },
    draw: (p) => <Stage {...phase(0, p, false, t)} headline={t('phase 0', 'pha 0')} />,
  },
  {
    clip: 'why-tiling-5',
    label: 'Phase 1',
    vietnamese: { label: 'Pha 1', caption: 'Pha một dùng lại các vị trí đó cho ô kế tiếp. Đây là lý do cần hàng rào thứ hai. Chỉ được ghi đè sau khi mọi luồng đã đọc xong. Nạp. Chờ. Tính. Chờ. Sau pha cuối, mỗi luồng ghi tổng của mình.' },
    draw: (p) => <Stage {...phase(1, p, true, t)} headline={t('phase 1: the same eight slots, the next tile', 'pha 1: dùng lại tám vị trí cho ô kế tiếp')} />,
  },
  {
    clip: 'why-tiling-6',
    label: 'What changed',
    vietnamese: { label: 'Kết quả thay đổi thế nào?', caption: 'Kết quả tính vẫn như nhau, nhưng lưu lượng giảm. Mỗi phần tử được đọc từ bộ nhớ toàn cục một lần cho cả khối, thay vì một lần cho từng luồng cần nó. Nếu ô có độ rộng T, lưu lượng còn một phần T. Chi phí là hai hàng rào cho mỗi pha và vài byte bộ nhớ chia sẻ trên mỗi luồng.' },
    draw: (p) => (
      <Stage tiles={1} shared={1} mds={mTile(1).map((c) => prob.M[c])} nds={nTile(1).map((c) => prob.N[c])} sums={partial(2)} pOut
        bars={ramp(p, 0.12, 0.45)} headline={p > 0.5 ? t('tiles T wide: T times less traffic', 'ô rộng T: lưu lượng còn 1/T') : t('same answer, half the fetches', 'cùng kết quả, giảm nửa lượt đọc')} />
    ),
  },
];

export function WhyTilingScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch05" title={t('Why tiling works', 'Vì sao chia ô giảm lượt đọc')} beats={beats(t)} />;
}
