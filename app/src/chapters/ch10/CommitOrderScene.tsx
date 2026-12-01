import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { f32, f32hex, f32short, f64short, halvingLevels, sceneData, segments, type CommitTrace } from '../../sim/multiblock';

// "Blocks finish in any order" (section 10.9): the same eight block sums committed in
// two seeded orders, then reduced by a fixed second pass. Five beats, one narration
// clip each (content/ch10/narration/commit-order-N.txt). Every value, order and count
// drawn comes from sim/multiblock.ts (sceneData, halvingLevels, segments).
const D = sceneData();
const B = D.seg.blocks; // 8
const PER = D.seg.perBlock; // 8
const LEVELS = halvingLevels(D.sums);
export const MILLION = segments(1_000_000, 1024);

const W = 720;
const H = 348;
const X0 = 30;
const CW = 9; // cell width
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

/** x of input slot i when segments are pulled `gap` pixels apart. */
const cellX = (i: number, gap: number) => X0 + i * CW + Math.floor(i / PER) * gap;
const GAP = 12;
const segMid = (b: number) => cellX(b * PER, GAP) + (PER * CW) / 2;

/** How many commits of a run have happened at progress p. */
const done = (p: number, a = 0.1, b = 0.9) => Math.min(B, Math.floor(ramp(p, a, b) * B + 1e-9));

function Input({ gap, labels, startLabels }: { gap: number; labels: number; startLabels: number }) {
  const { t } = useLanguage();
  return (
    <g>
      <text x={X0} y={16} fontSize="12" fontWeight="600" style={{ fill: 'var(--global)' }}>
        {t(`input: ${D.seg.N} logits in global memory, blocks of ${D.seg.block} threads, segments of ${PER}`,
          `Đầu vào gồm ${D.seg.N} logit trong bộ nhớ toàn cục, ${D.seg.block} luồng mỗi khối, ${PER} giá trị mỗi đoạn`)}
      </text>
      {Array.from({ length: B * PER }, (_, i) => {
        const real = i < D.seg.N;
        return (
          <rect key={i} x={cellX(i, gap)} y={26} width={CW - 1} height={20} rx="1"
            fill={real ? 'var(--global-wash)' : 'url(#co-hatch)'} stroke={real ? 'var(--global)' : 'var(--ink-3)'} strokeWidth="0.7" />
        );
      })}
      {Array.from({ length: B }, (_, b) => (
        <g key={b} opacity={labels}>
          <text x={segMid(b)} y={60} fontSize="11" textAnchor="middle">{t('block', 'khối')} {b}</text>
          <text x={segMid(b)} y={73} fontSize="10" textAnchor="middle" opacity={startLabels} style={{ fill: 'var(--ink-2)' }}>
            {t('starts at', 'từ chỉ số')} {b * PER}
          </text>
        </g>
      ))}
    </g>
  );
}

function Sums({ show, committed, current }: { show: number; committed?: Map<number, number>; current?: number }) {
  return (
    <g opacity={show}>
      {D.sums.map((s, b) => {
        const k = committed?.get(b);
        const on = current === b;
        return (
          <g key={b} data-block={b}>
            <rect x={segMid(b) - 38} y={84} width={76} height={24} rx="3"
              fill={on ? 'var(--reg)' : 'var(--reg-wash)'} stroke="var(--reg)" opacity={k != null && !on ? 0.45 : 1} />
            <text x={segMid(b)} y={100} fontSize="11" textAnchor="middle" style={{ fill: on ? 'var(--page)' : 'var(--ink)' }}>
              {f32short(s)}
            </text>
            {k != null ? (
              <text x={segMid(b) + 34} y={81} fontSize="10" textAnchor="end" fontWeight="600">#{k + 1}</text>
            ) : null}
          </g>
        );
      })}
    </g>
  );
}

/** The atomic total and the log of a run's commits up to `n`. */
function Commits({ run, n, label, y0 = 128 }: { run: CommitTrace; n: number; label: string; y0?: number }) {
  const { t } = useLanguage();
  const total = n > 0 ? run.running[n - 1] : 0;
  const cur = n > 0 ? run.order[n - 1] : -1;
  return (
    <g>
      <text x={X0} y={y0 + 14} fontSize="12" fontWeight="600">{label}</text>
      <rect x={X0} y={y0 + 22} width={200} height={44} rx="3" fill="var(--global-wash)" stroke="var(--global)" />
      <text x={X0 + 10} y={y0 + 38} fontSize="10.5" style={{ fill: 'var(--global)' }}>{t('*output (global memory)', '*output (bộ nhớ toàn cục)')}</text>
      <text x={X0 + 10} y={y0 + 58} fontSize="15" fontWeight="600" data-total={f32hex(total)}>{f32short(total)}</text>
      {cur >= 0 ? (
        <text x={X0 + 192} y={y0 + 38} fontSize="10.5" textAnchor="end" fontWeight="600">+ {t('block', 'khối')} {cur}</text>
      ) : null}
      {run.order.slice(0, n).map((b, k) => (
        <text key={k} x={270} y={y0 + 38 + k * 17} fontSize="11" data-commit={k}>
          {t(`commit ${k + 1}: block ${b} adds ${f32short(D.sums[b])}, total ${f32short(run.running[k])}`,
            `Lượt ${k + 1} · Khối ${b} cộng ${f32short(D.sums[b])}, tổng ${f32short(run.running[k])}`)}
        </text>
      ))}
    </g>
  );
}

/** Two hex strings with the digits where they differ in bold. */
function Hex({ x, y, value, other }: { x: number; y: number; value: number; other: number }) {
  const a = f32hex(value);
  const b = f32hex(other);
  return (
    <text x={x} y={y} fontSize="13" className="mono">
      {[...a].map((ch, i) => (
        <tspan key={i} fontWeight={ch !== b[i] ? 700 : 400} textDecoration={ch !== b[i] ? 'underline' : undefined}>{ch}</tspan>
      ))}
    </text>
  );
}

function Stage({ children, note = true }: { children: ReactNode; note?: boolean }) {
  const { t } = useLanguage();
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t('Blocks committing their sums', 'Các khối ghi tổng của mình')} style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <defs>
        <pattern id="co-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="5" stroke="var(--ink-3)" strokeWidth="1.4" />
        </pattern>
      </defs>
      {children}
      {note ? (
        <text x={W - 10} y={H - 6} fontSize="10" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>
          {t('commit orders are seeded shuffles from the model, not a timing model',
            'Mô hình xáo thứ tự ghi theo hạt giống cố định và bỏ qua thời gian thực thi')}
        </text>
      ) : null}
    </svg>
  );
}

const committedMap = (run: CommitTrace, n: number) => new Map(run.order.slice(0, n).map((b, k) => [b, k]));

const beats = (t: ReturnType<typeof useLanguage>['t']): Beat[] => [
  {
    clip: 'commit-order-1',
    label: 'Segments',
    vietnamese: {
      label: 'Chia đoạn',
      caption: 'Đầu vào dài được chia thành các đoạn, mỗi khối xử lý một đoạn. Một đoạn chứa số phần tử gấp đôi số luồng trong khối. Vị trí bắt đầu của khối b bằng hai lần kích thước khối, nhân với b. Với bốn luồng, mỗi đoạn chứa tám logit. Sáu mươi logit cần tám khối, và khối cuối chỉ đầy một nửa. Các luồng dư vẫn chạy và cộng số không.',
    },
    draw: (p) => {
      const gap = GAP * ramp(p, 0.08, 0.35);
      const last = ramp(p, 0.62, 0.8);
      return (
        <Stage note={false}>
          <Input gap={gap} labels={ramp(p, 0.3, 0.45)} startLabels={ramp(p, 0.4, 0.55)} />
          <g opacity={last}>
            <rect x={cellX((B - 1) * PER, GAP) - 3} y={22} width={PER * CW + 5} height={28} fill="none" stroke="var(--ink)" strokeWidth="2" />
            <text x={segMid(B - 1)} y={98} fontSize="11.5" textAnchor="middle">
              {D.seg.lastReal} {t('real,', 'giá trị thật,')}
            </text>
            <text x={segMid(B - 1)} y={112} fontSize="11.5" textAnchor="middle">
              {D.seg.pastEnd} {t('past the end', 'ô ngoài mảng')}
            </text>
          </g>
          <g opacity={ramp(p, 0.8, 0.92)}>
            <text x={X0} y={160} fontSize="13">
              {t(`block b starts at 2 × ${D.seg.block} × b = ${PER}b; ${D.seg.N} logits need ceil(${D.seg.N} / ${PER}) = ${B} blocks.`,
                `Khối b bắt đầu ở 2 × ${D.seg.block} × b = ${PER}b. ${D.seg.N} logit cần ceil(${D.seg.N} / ${PER}) = ${B} khối.`)}
            </text>
            <text x={X0} y={182} fontSize="13">
              {t("The hatched slots load nothing: those threads add 0 and still join the block's reduction.",
                'Các ô gạch chéo không được đọc. Những luồng tương ứng cộng 0 và vẫn tham gia phép rút gọn của khối.')}
            </text>
          </g>
        </Stage>
      );
    },
  },
  {
    clip: 'commit-order-2',
    label: 'Commit',
    vietnamese: {
      label: 'Cộng vào tổng',
      caption: 'Mỗi khối rút gọn đoạn dữ liệu của mình theo một thứ tự cố định. Sau đó, luồng không của mỗi khối dùng phép cộng nguyên tử để cộng tổng của khối vào tổng chung trong bộ nhớ toàn cục. Phép cộng nguyên tử giữ đầy đủ các lần cập nhật khi hai khối cùng ghi, còn khối nào ghi trước phụ thuộc vào thứ tự chúng hoàn thành. Hãy theo dõi tổng chung. Sau mỗi phép cộng, nó được làm tròn về số thực ba mươi hai bit.',
    },
    draw: (p) => {
      const n = done(p, 0.22, 0.95);
      return (
        <Stage>
          <Input gap={GAP} labels={1} startLabels={0} />
          <Sums show={ramp(p, 0, 0.15)} committed={committedMap(D.runA, n)} current={n > 0 ? D.runA.order[n - 1] : undefined} />
          <Commits run={D.runA} n={n} label={t('run 1: leaders add with an atomic, in the order they finish',
            'Lần 1 · Luồng 0 của mỗi khối cộng nguyên tử theo thứ tự khối hoàn thành')} />
        </Stage>
      );
    },
  },
  {
    clip: 'commit-order-3',
    label: 'Run it again',
    vietnamese: {
      label: 'Chạy lại',
      caption: 'Hãy chạy lại. Tám tổng từng khối vẫn y hệt. Thứ tự cộng thay đổi vì các khối hoàn thành theo thứ tự khác. Các phép làm tròn xảy ra ở những chỗ khác nhau, nên hai tổng chênh nhau một vài đơn vị ở các bit cuối. Cả hai đều là xấp xỉ tốt của tổng thực. Tuy vậy, một phép kiểm tra đòi kết quả trùng từng bit giữa hai lần chạy sẽ thất bại.',
    },
    draw: (p) => {
      const n = done(p, 0.08, 0.55);
      const compare = ramp(p, 0.6, 0.72);
      return (
        <Stage>
          <Input gap={GAP} labels={1} startLabels={0} />
          <Sums show={1} committed={committedMap(D.runB, n)} current={n > 0 && n < B ? D.runB.order[n - 1] : undefined} />
          <g opacity={1 - compare}>
            <Commits run={D.runB} n={n} label={t('run 2: the same block sums, another order',
              'Lần 2 · Cùng các tổng từng khối, thứ tự cộng khác')} />
          </g>
          <g opacity={compare} data-compare="1">
            <text x={X0} y={150} fontSize="12" fontWeight="600">{t('the two runs, side by side', 'So sánh hai lần chạy')}</text>
            <text x={X0} y={178} fontSize="13">{t('run 1', 'Lần 1')} ({D.runA.order.join(', ')}):</text>
            <text x={X0 + 260} y={178} fontSize="13">{f32short(D.runA.total)}</text>
            <Hex x={X0 + 400} y={178} value={D.runA.total} other={D.runB.total} />
            <text x={X0} y={204} fontSize="13">{t('run 2', 'Lần 2')} ({D.runB.order.join(', ')}):</text>
            <text x={X0 + 260} y={204} fontSize="13">{f32short(D.runB.total)}</text>
            <Hex x={X0 + 400} y={204} value={D.runB.total} other={D.runA.total} />
            <text x={X0} y={236} fontSize="13" style={{ fill: 'var(--ink-2)' }}>{t('float64 reference:', 'Giá trị tham chiếu float64')}</text>
            <text x={X0 + 260} y={236} fontSize="13" style={{ fill: 'var(--ink-2)' }}>{f64short(D.ref)}</text>
            <text x={X0 + 400} y={236} fontSize="13" className="mono" style={{ fill: 'var(--ink-2)' }}>{t('nearest float32', 'float32 gần nhất')} {f32hex(f32(D.ref))}</text>
          </g>
        </Stage>
      );
    },
  },
  {
    clip: 'commit-order-4',
    label: 'Second pass',
    vietnamese: {
      label: 'Lượt rút gọn thứ hai',
      caption: 'Thiết kế thứ hai bỏ phép cộng nguyên tử. Luồng không của mỗi khối ghi tổng vào ô mang chỉ số của chính khối trong một mảng. Các khối có thể ghi theo thứ tự bất kỳ. Lần khởi chạy thứ hai dùng một khối để rút gọn mảng theo một cây cố định, nên mọi lần chạy đều cho kết quả trùng từng bit. Đây là chế độ mặc định của phép rút gọn trên thiết bị trong thư viện CUB.',
    },
    draw: (p) => {
      // Sums land in the array in run 2's order, each at its own index. Each tree level
      // sits under the slots it overwrites: slot j absorbs slot j + half.
      const written = done(p, 0.05, 0.35);
      const at = new Set(D.runB.order.slice(0, written));
      const lv = p < 0.42 ? 0 : p < 0.55 ? 1 : p < 0.68 ? 2 : 3;
      const BW = 72;
      const slotX = (j: number) => X0 + 52 + j * (BW + 6);
      const last = LEVELS.length - 1;
      return (
        <Stage>
          <Input gap={GAP} labels={1} startLabels={0} />
          <Sums show={1} />
          <text x={X0} y={140} fontSize="12" fontWeight="600">{t('leaders write partial[blockIdx.x]; a second launch, one block, reduces it',
            'Luồng 0 ghi partial[blockIdx.x]. Lần khởi chạy thứ hai dùng một khối để rút gọn mảng.')}</text>
          {LEVELS.map((level, d) => {
            const y = 152 + d * 34;
            const half = level.length;
            return (
              <g key={d} data-level={d}>
                <text x={X0} y={y + 16} fontSize="10.5" style={{ fill: d === 0 ? 'var(--global)' : 'var(--ink-2)' }} opacity={d === 0 || d <= lv ? 1 : 0}>
                  {d === 0 ? 'partial' : `j += j+${half}`}
                </text>
                {level.map((v, j) => {
                  const visible = d === 0 ? at.has(j) : d <= lv;
                  return (
                    <g key={j} opacity={visible ? 1 : d === 0 ? 0.3 : 0}>
                      <rect x={slotX(j)} y={y} width={BW} height={24} rx="3"
                        fill={d === 0 ? 'var(--global-wash)' : d === last ? 'var(--ink)' : 'var(--shared-wash)'}
                        stroke={d === 0 ? 'var(--global)' : d === last ? 'var(--ink)' : 'var(--shared)'} />
                      <text x={slotX(j) + BW / 2} y={y + 16} fontSize="11" textAnchor="middle"
                        style={{ fill: d === last ? 'var(--page)' : 'var(--ink)' }}>
                        {d === 0 && !visible ? `[${j}]` : f32short(v)}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })}
          <g opacity={ramp(p, 0.75, 0.85)} data-final={f32hex(LEVELS[last][0])}>
            <text x={slotX(2)} y={152 + last * 34 + 11} fontSize="12" className="mono">{t('run 1:', 'Lần 1 ·')} {f32hex(D.twoPass.total)}</text>
            <text x={slotX(2)} y={152 + last * 34 + 26} fontSize="12" className="mono">{t('run 2:', 'Lần 2 ·')} {f32hex(D.twoPass.total)}</text>
            <rect x={slotX(4) + 10} y={152 + last * 34 + 2} width={120} height={22} rx="11" fill="var(--ok-wash)" stroke="var(--ok)" />
            <text x={slotX(4) + 70} y={152 + last * 34 + 17} fontSize="11" textAnchor="middle" style={{ fill: 'var(--ok)' }}>{t('same every run', 'Mọi lần đều như nhau')}</text>
          </g>
        </Stage>
      );
    },
  },
  {
    clip: 'commit-order-5',
    label: 'The cost',
    vietnamese: {
      label: 'Chi phí của hai lượt',
      caption: 'Cách này cần thêm một lần khởi chạy và một số thực cho mỗi khối. Ví dụ ở đây cần tám số thực. Với một triệu logit và một nghìn không trăm hai mươi tư luồng mỗi khối, ta cần bốn trăm tám mươi chín số thực. Phép tìm giá trị lớn nhất và phép tìm chỉ số của giá trị lớn nhất không có phép nguyên tử trên số thực dùng chung cho mọi nền tảng. Rút gọn qua hai lượt là cách dùng được trên các nền tảng đó. Phép tìm chỉ số của giá trị lớn nhất trong bản Metal của llama.cpp cũng dùng cách này.',
    },
    draw: (p) => (
      <Stage note={false}>
        <text x={X0} y={30} fontSize="14" fontWeight="600">{t('what the second pass costs', 'Chi phí của lượt rút gọn thứ hai')}</text>
        <g opacity={ramp(p, 0.05, 0.15)}>
          <text x={X0} y={60} fontSize="13">{t('one more launch, and one float per block:', 'Thêm một lần khởi chạy và một số float cho mỗi khối')}</text>
          <text x={X0 + 20} y={84} fontSize="13">{t(`here: ${B} blocks, ${B} floats, ${4 * B} bytes`, `Ví dụ này có ${B} khối, ${B} số float, ${4 * B} byte`)}</text>
        </g>
        <g opacity={ramp(p, 0.22, 0.32)}>
          <text x={X0 + 20} y={108} fontSize="13" data-million={MILLION.blocks}>
            {t(`1,000,000 logits at 1024 threads: ${MILLION.blocks} blocks, ${MILLION.blocks} floats, ${(4 * MILLION.blocks).toLocaleString('en-US')} bytes`,
              `1.000.000 logit, 1.024 luồng mỗi khối · ${MILLION.blocks} khối, ${MILLION.blocks} số float, ${(4 * MILLION.blocks).toLocaleString('vi-VN')} byte`)}
          </text>
        </g>
        <g opacity={ramp(p, 0.45, 0.55)}>
          <text x={X0} y={150} fontSize="13" fontWeight="600">{t('committing across blocks with an atomic', 'Gộp kết quả từ các khối bằng phép nguyên tử')}</text>
          {[
            ['sum', t('float atomic add on CUDA, HIP and Metal', 'CUDA, HIP và Metal hỗ trợ cộng nguyên tử số float')],
            ['max', t('no float atomic max on Metal or in CUDA’s legacy API (HIP has one)', 'HIP có max nguyên tử cho float. Metal và API CUDA cũ thiếu phép này')],
            ['argmax', t('value and index must move together: a 64-bit key, or two passes', 'Giá trị và chỉ số phải đi cùng nhau, dùng khóa 64 bit hoặc hai lượt')],
          ].map(([op, what], i) => (
            <g key={op}>
              <text x={X0 + 20} y={176 + i * 24} fontSize="13" fontWeight="600">{op}</text>
              <text x={X0 + 90} y={176 + i * 24} fontSize="13">{what}</text>
            </g>
          ))}
        </g>
        <g opacity={ramp(p, 0.75, 0.85)}>
          <text x={X0} y={270} fontSize="13">{t('two passes work on every backend:', 'Hai lượt dùng được trên mọi backend')}</text>
          <text x={X0 + 20} y={294} fontSize="13">{t("llama.cpp's Metal argmax uses two dispatches, a partial pass and a final pass",
            'argmax của llama.cpp trên Metal chạy hai lượt: tính từng phần, rồi rút gọn')}</text>
        </g>
      </Stage>
    ),
  },
];

export function CommitOrderScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch10" title={t('Blocks finish in any order', 'Các khối hoàn thành theo thứ tự bất kỳ')} beats={beats(t)} />;
}
