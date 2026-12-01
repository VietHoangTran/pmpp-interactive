import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { EXERCISE_1, FIG_11_3, levels, rangeText, run, totalAdditions } from '../../sim/ksblock';
import { sequentialAdditions } from '../../sim/scan';
import { KsGrid, fromLevels, fromTrace, type GridMark } from './KsGrid';

// "Doubling strides" (section 11.2): exercise 1's eight values scanned by Kogge-Stone in
// lockstep, the count of additions, and the book's race replayed. Every cell, arrow and
// number is computed by src/sim/ksblock.ts: levels() for the lockstep steps, run() with
// the book's race order for the last beat. Six beats, one narration clip each
// (content/ch11/narration/ks-doubling-N.txt).

const LV = levels(EXERCISE_1);
const B = EXERCISE_1.length;
const KS = totalAdditions(B);
const LOOP = sequentialAdditions(B);
export const RACE_TRACE = run({ ...FIG_11_3, threads: B, barrier2: false }, EXERCISE_1, 'book-race');
const after = (pred: (s: (typeof RACE_TRACE.steps)[number]) => boolean) => RACE_TRACE.steps.findIndex(pred) + 1;
/** The race's three moments: thread 4 stores early, thread 6 reads it, the end. */
export const RACE_AT = {
  early: after((s) => s.thread === 4 && s.op === 'write' && s.iter === 1),
  read: after((s) => s.thread === 6 && s.op === 'read' && s.iter === 1),
  end: RACE_TRACE.steps.length,
};

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

function Frame({ upto, reveal, hot, marks = [], headline, sub, bars }: {
  upto: number;
  /** 0..1: how much of the newest row is visible (arrows first, then values). */
  reveal: number;
  hot?: number;
  marks?: GridMark[];
  headline: string;
  sub?: string;
  bars?: number;
}) {
  const { t } = useLanguage();
  const g = fromLevels(LV, upto, { hot, carries: true }, t);
  const additions = LV.slice(1).map((l) => l.added.filter(Boolean).length).join(' + ');
  const rows = g.rows.map((r, i) => (i === upto && reveal < 0.45 && upto > 0 ? r.map(() => null) : r));
  const arrows = g.arrows.filter((a) => a.to[0] < upto || reveal >= 0.12);
  return (
    <KsGrid
      rows={rows}
      labels={g.labels}
      arrows={arrows}
      marks={marks}
      cellW={66}
      label={t('Kogge-Stone on exercise 1', 'Kogge–Stone với dữ liệu bài tập 1')}
      extraHeight={bars != null ? 132 : 64}
      extra={({ y, height }) => (
        <g>
          {bars != null ? (
            <g data-part="bars" data-ks={KS} data-loop={LOOP}>
              <text x={4} y={y(3) + 70} fontSize="11.5">{t(`Kogge-Stone: ${additions} = ${KS} additions`, `Kogge–Stone · ${additions} = ${KS} phép cộng`)}</text>
              <rect x={4} y={y(3) + 76} width={KS * 22 * bars} height={12} fill="var(--shared)" />
              <text x={4} y={y(3) + 104} fontSize="11.5">{t(`the loop of Fig. 11.1: ${LOOP} additions`, `Vòng lặp Hình 11.1 · ${LOOP} phép cộng`)}</text>
              <rect x={4} y={y(3) + 110} width={LOOP * 22 * bars} height={12} fill="var(--ink-3)" />
            </g>
          ) : null}
          <text x={4} y={height - 26} fontSize="13.5" fontWeight="600" data-part="headline">{headline}</text>
          {sub ? <text x={4} y={height - 8} fontSize="11.5" style={{ fill: 'var(--ink-2)' }} data-part="sub">{sub}</text> : null}
        </g>
      )}
    />
  );
}

function RaceFrame({ p }: { p: number }) {
  const { t } = useLanguage();
  const n = p < 0.3 ? RACE_AT.early : p < 0.62 ? RACE_AT.read : RACE_AT.end;
  const g = fromTrace(RACE_TRACE, n, t);
  const six = RACE_TRACE.outputCoef[6];
  const headline =
    n === RACE_AT.early
      ? t('stride 2 again: thread 4 stores x1..x4 before thread 6 has read', 'Bước nhảy 2 · Luồng 4 ghi x1..x4 trước khi luồng 6 đọc')
      : n === RACE_AT.read
        ? t('thread 6 reads the new value and stores x1..x6', 'Luồng 6 đọc giá trị mới rồi ghi x1..x6')
        : t(`stride 4 adds x0..x2: ${rangeText(six)} = ${RACE_TRACE.output[6]}, not ${RACE_TRACE.reference[6]}`,
          `Bước nhảy 4 cộng x0..x2 · ${rangeText(six)} = ${RACE_TRACE.output[6]} (đúng là ${RACE_TRACE.reference[6]})`);
  return (
    <KsGrid
      rows={g.rows}
      labels={g.labels}
      arrows={g.arrows}
      marks={n === RACE_AT.end ? [] : g.marks}
      cellW={66}
      label={t('The race of pp. 257 to 258 on exercise 1', 'Tranh chấp ở tr. 257–258 với dữ liệu bài tập 1')}
      extraHeight={64}
      extra={({ height }) => (
        <g>
          <text x={4} y={height - 26} fontSize="13.5" fontWeight="600" data-part="headline">{headline}</text>
          <text x={4} y={height - 8} fontSize="11.5" style={{ fill: 'var(--ink-2)' }} data-part="sub">
            {p < 0.85 ? t('no barrier between the reads and the stores', 'Thiếu hàng rào giữa lượt đọc và lượt ghi')
              : t('the fix: add into a private temp, wait at barrier 2, then store', 'Cách sửa · Cộng vào biến tạm riêng, chờ ở hàng rào 2 rồi ghi')}
          </text>
        </g>
      )}
    />
  );
}

const beats = (t: ReturnType<typeof useLanguage>['t']): Beat[] => [
  {
    clip: 'ks-doubling-1',
    label: 'Eight values',
    vietnamese: {
      label: 'Tám giá trị',
      caption: 'Đây là tám giá trị trong bài tập một, mỗi vị trí giữ một giá trị. Ban đầu mỗi vị trí chỉ chứa phần tử của chính nó. Mục tiêu của phép quét có tính phần tử hiện tại là để mỗi vị trí giữ tổng từ đầu dãy đến hết vị trí đó. Thuật toán Kogge–Stone làm được điều này trong vài bước, với mọi vị trí làm việc cùng lúc.',
    },
    draw: (p) => <Frame upto={0} reveal={1} headline={t('each position holds only itself', 'Mỗi ô chỉ giữ giá trị ban đầu của mình')}
      sub={p > 0.5 ? t('goal: position i holds x0..xi, the total up to and including it', 'Mục tiêu · Ô i giữ tổng từ x0 đến hết xi') : undefined} />,
  },
  {
    clip: 'ks-doubling-2',
    label: 'Stride 1',
    vietnamese: {
      label: 'Bước nhảy 1',
      caption: 'Bước đầu dùng bước nhảy một. Mọi vị trí trừ vị trí đầu tiên cộng thêm giá trị ngay bên trái, cùng trong một bước. Bây giờ mỗi vị trí giữ tổng trên một cửa sổ rộng hai đầu vào. Vị trí một đã giữ tổng từ vị trí không đến vị trí một. Đó là kết quả cuối của nó và sẽ giữ nguyên.',
    },
    draw: (p) => (
      <Frame upto={1} hot={1} reveal={ramp(p, 0, 0.6) + (p > 0.6 ? 1 : 0)}
        headline={p < 0.45 ? t('stride 1: every position but 0 adds its left neighbour', 'Bước nhảy 1 · Mọi ô trừ ô 0 cộng giá trị liền bên trái')
          : t('windows of 2; position 1 is final', 'Cửa sổ 2 phần tử, ô 1 đã có kết quả cuối')}
        sub={t(`${LV[1].added.filter(Boolean).length} additions in one step`, `${LV[1].added.filter(Boolean).length} phép cộng trong một bước`)} />
    ),
  },
  {
    clip: 'ks-doubling-3',
    label: 'Stride 2',
    vietnamese: {
      label: 'Bước nhảy 2',
      caption: 'Bước thứ hai dùng bước nhảy hai. Mỗi vị trí cộng giá trị cách nó hai ô về bên trái, nếu có. Giá trị đó đã là tổng của một cặp. Cửa sổ vì thế tăng từ hai lên bốn đầu vào. Vị trí hai và ba đã có kết quả cuối. Thuật toán tiến nhanh nhờ dùng lại các tổng mà những vị trí khác đã tính ở bước trước.',
    },
    draw: (p) => (
      <Frame upto={2} hot={2} reveal={ramp(p, 0, 0.5) + (p > 0.5 ? 1 : 0)}
        marks={p > 0.55 ? [{ row: 1, pos: 4, tone: 'read' }, { row: 1, pos: 6, tone: 'read' }, { row: 2, pos: 6, tone: 'write' }] : []}
        headline={p < 0.55 ? t('stride 2: each position adds the pair two to its left', 'Bước nhảy 2 · Cộng tổng của ô cách hai vị trí về bên trái')
          : t(`position 6 = ${rangeText(LV[1].coef[4])} + ${rangeText(LV[1].coef[6])}, built in the step before`,
            `Ô 6 = ${rangeText(LV[1].coef[4])} + ${rangeText(LV[1].coef[6])}, hai tổng từ bước trước`)}
        sub={t('windows of 4; positions 2 and 3 are final', 'Cửa sổ 4 phần tử, ô 2 và ô 3 đã có kết quả cuối')} />
    ),
  },
  {
    clip: 'ks-doubling-4',
    label: 'Stride 4',
    vietnamese: {
      label: 'Bước nhảy 4',
      caption: 'Bước thứ ba dùng bước nhảy bốn. Mỗi cửa sổ có thể chứa tám đầu vào, nên ở ví dụ này nó bao phủ toàn bộ các giá trị từ đầu dãy đến vị trí đang xét. Sau ba bước, mọi vị trí đều có kết quả cuối. Đó là logarit cơ số hai của tám. Với một nghìn không trăm hai mươi tư giá trị, phép quét sẽ mất mười bước.',
    },
    draw: (p) => (
      <Frame upto={3} hot={3} reveal={ramp(p, 0, 0.5) + (p > 0.5 ? 1 : 0)}
        headline={t(`stride 4: windows of 8; every position is final after ${LV.length - 1} steps`,
          `Bước nhảy 4 · Cửa sổ 8 phần tử, mọi ô có kết quả sau ${LV.length - 1} bước`)}
        sub={p > 0.5 ? t(`log2 of ${B} is ${LV.length - 1}; for 1024 values it would be 10`,
          `log₂ ${B} = ${LV.length - 1}. Với 1.024 giá trị, cần 10 bước.`) : undefined} />
    ),
  },
  {
    clip: 'ks-doubling-5',
    label: 'The count',
    vietnamese: {
      label: 'Đếm phép cộng',
      caption: 'Hãy đếm công việc. Ba bước lần lượt thực hiện bảy, sáu và bốn phép cộng, tổng cộng mười bảy. Vòng lặp thường chỉ cần bảy phép cộng. Kogge–Stone giảm số bước nối tiếp bằng cách thực hiện nhiều phép cộng hơn, và chênh lệch tăng theo độ dài mảng. Mục mười một chấm năm sẽ phân tích sự đánh đổi này.',
    },
    draw: (p) => <Frame upto={3} reveal={1} bars={ramp(p, 0.05, 0.5)} headline={t(`${KS} additions against ${LOOP}: fewer steps, more work`,
      `So với ${LOOP} phép cộng của vòng lặp, ${KS} phép cộng chạy trong ít bước hơn`)} />,
  },
  {
    clip: 'ks-doubling-6',
    label: 'The race',
    vietnamese: {
      label: 'Tranh chấp dữ liệu',
      caption: 'Giờ hãy xem tranh chấp dữ liệu. Chạy lại bước nhảy hai, nhưng để luồng bốn ghi giá trị mới trước khi luồng sáu đọc. Luồng sáu lấy tổng từ x một đến x bốn, trong khi nó cần tổng của x ba và x bốn. Bước sau cộng x một và x hai thêm lần nữa. Để sửa, mỗi luồng cộng vào biến tạm riêng, rồi chờ ở hàng rào thứ hai trước khi ghi kết quả.',
    },
    draw: (p) => <RaceFrame p={p} />,
  },
];

export function KsDoublingScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch11" title={t('Doubling strides', 'Nhân đôi bước nhảy')} beats={beats(t)} />;
}
