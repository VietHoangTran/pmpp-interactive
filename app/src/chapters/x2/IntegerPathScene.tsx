import type { ReactNode } from 'react';
import { useLanguage } from '../../lib/language';
import { Scene, type Beat } from '../../components/Scene';
import { INT32_MAX, SCENE_LANES, byteOf, codesOf, hex, integerSceneRow, qsWord, show, tracePath } from '../../sim/qdot';

// "The integer path, one block": llama.cpp's CUDA and HIP decode order for one Q4_0 block
// (notes/today/x2-facts.md D3), drawn from src/sim/qdot.ts on the block quant.ts quantises.
// Five beats, one narration clip each (content/x2/narration/integer-path-N.txt).
const row = integerSceneRow();
const c = row.case0;
const run = tracePath('C', c);
const q8 = run.q8!;
const codes = codesOf(c.block);
const dp = run.steps.filter((s) => s.kind === 'dp4a');
const corr = run.steps.find((s) => s.kind === 'correct')!;
const amaxAt = c.x.findIndex((v) => Math.abs(v) === q8.amax);

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const W = 720;
const H = 330;
const X0 = 30;
const CW = 20.5; // one activation column
type Translate = ReturnType<typeof useLanguage>['t'];
const numberVi = (s: string) => s.replace(/[,.]/g, (mark) => mark === ',' ? '.' : ',');
const printed = (t: Translate, v: number, digits?: number) => {
  const text = show(v, digits);
  return t(text, numberVi(text));
};

function Frame({ children, head }: { children: ReactNode; head: ReactNode }) {
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Animation of the integer path through one block" style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <text x={X0} y={22} fontSize="13" fontWeight="600" data-head="">{head}</text>
      {children}
    </svg>
  );
}

/** Beat 1: the activations, their max, the scale, the bytes and s. */
function Activations({ p }: { p: number }) {
  const { t } = useLanguage();
  const showMax = ramp(p, 0.15, 0.3);
  const coded = Math.floor(ramp(p, 0.35, 0.8) * 32);
  const showS = p > 0.82;
  const mid = 120;
  const k = 38 / q8.amax;
  return (
    <Frame head={t("1. Quantise the block's 32 activations to int8 (Q8_1)", "1. Lượng tử hóa 32 giá trị kích hoạt của khối sang int8 (Q8_1)")}>
      <line x1={X0} x2={X0 + 32 * CW} y1={mid} y2={mid} stroke="var(--rule)" />
      {c.x.map((v, j) => {
        const h = Math.abs(v) * k;
        const hot = showMax > 0 && j === amaxAt;
        return (
          <g key={j}>
            <rect x={X0 + j * CW + 3} y={v >= 0 ? mid - h : mid} width={CW - 6} height={Math.max(1, h)}
              fill={hot ? 'var(--global)' : 'var(--global-wash)'} stroke="var(--global)" strokeWidth="0.8" />
            {j < coded ? (
              <text x={X0 + j * CW + CW / 2} y={196} fontSize="10" textAnchor="middle" data-q8={j} style={{ fill: 'var(--reg)' }}>{q8.qs[j]}</text>
            ) : null}
          </g>
        );
      })}
      <text x={X0} y={58} fontSize="11" style={{ fill: 'var(--ink-2)' }}>x, float (one bar per activation)</text>
      <text x={X0} y={180} fontSize="11" style={{ fill: 'var(--ink-2)' }}>q = roundf(x / d), a signed byte</text>
      <g opacity={showMax}>
        <text x={X0} y={226} fontSize="12.5" data-amax="">
          <tspan x={X0}>{t(
            `warp max of |x|: amax = ${show(q8.amax, 5)} (activation ${amaxAt}); d = amax / 127 = ${show(q8.dFloat, 5)}, stored in FP16 as ${show(q8.d, 6)}`,
            `Trong warp, |x| lớn nhất là ${printed(t, q8.amax, 5)} ở vị trí ${amaxAt}.`,
          )}</tspan>
          <tspan x={X0} dy={17}>{t('', `d = amax / 127 = ${printed(t, q8.dFloat, 5)}. Giá trị lưu trong FP16 là ${printed(t, q8.d, 6)}.`)}</tspan>
        </text>
      </g>
      {showS ? (
        <text x={X0} y={266} fontSize="12.5" data-s="">
          warp sum of the bytes: {q8.sum}; s = d · {q8.sum} = {printed(t, q8.s, 6)} in FP16, kept for the correction
        </text>
      ) : null}
      <text x={X0} y={292} fontSize="11" style={{ fill: 'var(--ink-2)' }} data-shared="">
        <tspan x={X0}>Once per token per block.</tspan>
        <tspan x={X0} dy={15}>Every weight row that reads these activations shares it.</tspan>
      </text>
    </Frame>
  );
}

/** Beat 2: one 32-bit word of weight codes, masked and shifted. */
function Word({ p }: { p: number }) {
  const { t } = useLanguage();
  const v = qsWord(c.block, 0);
  const lowOn = ramp(p, 0.2, 0.4);
  const highOn = ramp(p, 0.55, 0.75);
  const bx = 120;
  const BW = 120;
  return (
    <Frame head={t("2. One 32-bit word of weight codes: four bytes, eight nibbles", "2. Một từ 32 bit gồm bốn byte và tám mã trọng số")}>
      <text x={X0} y={62} fontSize="12">qs word 0 = {hex(v)} (bytes 0 to 3 of the block)</text>
      {[0, 1, 2, 3].map((k) => {
        const byte = byteOf(v, k) & 255;
        const x = bx + (3 - k) * BW;
        return (
          <g key={k}>
            <text x={x + BW / 2 - 2} y={88} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>byte {k}</text>
            <rect x={x} y={96} width={BW / 2 - 4} height={30} fill={highOn ? 'var(--global)' : 'var(--global-wash)'} stroke="var(--global)" />
            <rect x={x + BW / 2} y={96} width={BW / 2 - 4} height={30} fill={lowOn && !highOn ? 'var(--global)' : 'var(--global-wash)'} stroke="var(--global)" />
            <text x={x + BW / 4 - 2} y={116} fontSize="12" textAnchor="middle" style={{ fill: highOn ? 'var(--page)' : 'var(--ink)' }}>{byte >> 4}</text>
            <text x={x + (3 * BW) / 4 - 2} y={116} fontSize="12" textAnchor="middle" style={{ fill: lowOn && !highOn ? 'var(--page)' : 'var(--ink)' }}>{byte & 15}</text>
            <text x={x + BW / 4 - 2} y={142} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>w{k + 16}</text>
            <text x={x + (3 * BW) / 4 - 2} y={142} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>w{k}</text>
          </g>
        );
      })}
      <g opacity={lowOn}>
        <text x={X0} y={186} fontSize="12.5" data-low="">
          v &amp; 0x0F0F0F0F = {hex(v & 0x0f0f0f0f)}: weights 0 to 3, codes {[0, 1, 2, 3].map((j) => codes[j]).join(', ')}
        </text>
      </g>
      <g opacity={highOn}>
        <text x={X0} y={212} fontSize="12.5" data-high="">
          (v &gt;&gt; 4) &amp; 0x0F0F0F0F = {hex((v >> 4) & 0x0f0f0f0f)}: weights 16 to 19, codes {[16, 17, 18, 19].map((j) => codes[j]).join(', ')}
        </text>
      </g>
      <g opacity={ramp(p, 0.8, 0.9)}>
        <text x={X0} y={252} fontSize="12">The codes stay unsigned, 0 to 15: nothing subtracts 8 here.</text>
        <text x={X0} y={272} fontSize="12">Weight j and weight j + 16 share a byte, so one mask and one shift give eight codes.</text>
      </g>
    </Frame>
  );
}

/** Beat 3: eight dp4a, the running integer against the int32 range (log scale). */
function Dp4a({ p }: { p: number }) {
  const { t } = useLanguage();
  const k = Math.min(8, Math.floor(ramp(p, 0.05, 0.85) * 8) + 1);
  const cur = dp[k - 1];
  const gx = 470;
  const gw = 220;
  const logX = (v: number) => gx + (Math.log10(Math.max(1, Math.abs(v))) / Math.log10(INT32_MAX)) * gw;
  return (
    <Frame head={t(`3. Eight four-way byte dot products; this is number ${k}`, `3. Tích vô hướng thứ ${k}/8, bốn cặp byte mỗi lần`)}>
      {dp.map((s, i) => (
        <g key={i} opacity={i < k ? 1 : 0.25}>
          <text x={X0} y={58 + i * 24} fontSize="11.5" data-dp={i + 1}>
            dp4a {i + 1}: [{s.lanes!.map((l) => l.wv).join(', ')}] · [{s.lanes!.map((l) => l.xv).join(', ')}] → sumi = {i < k ? printed(t, s.acc) : '…'}
          </text>
        </g>
      ))}
      <text x={gx} y={58} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>|sumi| against the int32 range (log scale)</text>
      <line x1={gx} x2={gx + gw} y1={92} y2={92} stroke="var(--rule)" strokeWidth="6" />
      {[0, 3, 6, 9].map((e) => (
        <g key={e}>
          <line x1={gx + (e / Math.log10(INT32_MAX)) * gw} x2={gx + (e / Math.log10(INT32_MAX)) * gw} y1={84} y2={100} stroke="var(--ink-3)" />
          <text x={gx + (e / Math.log10(INT32_MAX)) * gw} y={114} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{e === 0 ? '1' : `10^${e}`}</text>
        </g>
      ))}
      <line x1={gx + gw} x2={gx + gw} y1={78} y2={106} stroke="var(--fail)" strokeWidth="2" />
      <text x={gx + gw} y={128} fontSize="9.5" textAnchor="end" style={{ fill: 'var(--fail)' }}>int32 max</text>
      <circle cx={logX(cur.acc)} cy={92} r={6} fill="var(--reg)" />
      <text x={gx} y={152} fontSize="12" data-sumi="">sumi = {printed(t, cur.acc)} (a register, exact)</text>
      <text x={gx} y={176} fontSize="11" style={{ fill: 'var(--ink-2)' }}>at most 60,960 for any Q4_0 block</text>
      <text x={X0} y={290} fontSize="11" style={{ fill: 'var(--ink-2)' }}>Unsigned nibbles times signed bytes: the products are exact integers, and so is their sum.</text>
    </Frame>
  );
}

/** Beat 4: the correction and the rescale, once per block. */
function Correct({ p }: { p: number }) {
  const { t } = useLanguage();
  const v = corr.vals!;
  return (
    <Frame head={t("4. Correct and rescale, once per block", "4. Hiệu chỉnh và nhân hệ số một lần mỗi khối")}>
      <text x={X0} y={70} fontSize="13" opacity={ramp(p, 0.05, 0.2)}>sumi · d8 = {printed(t, v.sumi)} · {printed(t, v.d8)} = {printed(t, v.scaled)}</text>
      <text x={X0} y={102} fontSize="13" opacity={ramp(p, 0.25, 0.4)}>8 · s = 8 · {printed(t, v.s)} = {printed(t, v.off)}   (removes the 8 every unsigned nibble carried)</text>
      <text x={X0} y={134} fontSize="13" opacity={ramp(p, 0.45, 0.6)}>{t('difference =', 'hiệu =')} {printed(t, corr.acc)}</text>
      <text x={X0} y={174} fontSize="14" fontWeight="600" opacity={ramp(p, 0.65, 0.8)} data-result="">
        block result = d4 · {printed(t, corr.acc)} = {printed(t, c.block.d)} · {printed(t, corr.acc)} = {printed(t, run.result)}
      </text>
      <text x={X0} y={214} fontSize="12" opacity={ramp(p, 0.8, 0.9)}>
        Three float multiplies and one subtraction for 32 weights. The float path (B) gave {printed(t, row.b[0])}.
      </text>
    </Frame>
  );
}

/** Beat 5: across the row, lanes then the warp; compared with the float path. */
function Row({ p }: { p: number }) {
  const { t } = useLanguage();
  const shown = Math.floor(ramp(p, 0.05, 0.45) * row.c.length + 0.0001);
  const lanesOn = p > 0.45;
  const outOn = p > 0.65;
  const bw = 80;
  const gapPercent = ((100 * Math.abs(row.outC - row.outB)) / Math.abs(row.outB)).toFixed(2);
  return (
    <Frame head={t("5. Across the row: each lane adds its blocks in float, then the warp reduces", "5. Mỗi lane cộng kết quả các khối bằng float rồi warp giảm tổng")}>
      {row.c.map((v, i) => (
        <g key={i} opacity={i < shown ? 1 : 0.2}>
          <rect x={X0 + i * bw} y={40} width={bw - 6} height={50} fill="var(--cell)" stroke="var(--rule)" />
          <text x={X0 + i * bw + 5} y={54} fontSize="10" style={{ fill: 'var(--ink-2)' }}>block {i}</text>
          <text x={X0 + i * bw + 5} y={69} fontSize="11.5">{printed(t, v, 5)}</text>
          <text x={X0 + i * bw + 5} y={84} fontSize="10" style={{ fill: 'var(--reg)' }}>→ lane {i % SCENE_LANES}</text>
        </g>
      ))}
      {lanesOn
        ? row.lanes.map((v, l) => (
            <g key={l}>
              <rect x={X0 + l * 160} y={110} width={150} height={30} fill="var(--reg-wash)" stroke="var(--reg)" />
              <text x={X0 + l * 160 + 6} y={130} fontSize="11.5">lane {l}: {printed(t, v, 6)}</text>
            </g>
          ))
        : null}
      {outOn ? (
        <g>
          <text x={X0} y={182} fontSize="13" fontWeight="600" data-outc="">integer path (C): {printed(t, row.outC, 6)}</text>
          <text x={X0} y={206} fontSize="13" data-outb="">float path (B), same order: {printed(t, row.outB, 6)}</text>
          <text x={X0} y={230} fontSize="12" style={{ fill: 'var(--ink-2)' }}>exact, with the dequantised weights: {printed(t, row.exact, 7)}</text>
          <text x={X0} y={262} fontSize="12.5" opacity={ramp(p, 0.75, 0.85)}>
            gap {printed(t, Math.abs(row.outC - row.outB), 3)}: the activations' rounding to int8, {t(gapPercent, numberVi(gapPercent))}%{t(' here', ' của giá trị nhánh B')}
          </text>
        </g>
      ) : null}
    </Frame>
  );
}

const beats: Beat[] = [
  { clip: 'integer-path-1', vietnamese: { label: 'Lượng tử hóa kích hoạt', caption: 'Xét một khối ba mươi hai giá trị kích hoạt. Warp tìm độ lớn lớn nhất rồi chia cho một trăm hai mươi bảy để tính hệ số tỉ lệ. Chia mỗi kích hoạt cho hệ số đó, rồi làm tròn thành một byte có dấu từ âm một trăm hai mươi bảy đến dương một trăm hai mươi bảy. Cộng các byte rồi nhân tổng với hệ số tỉ lệ để lưu s, dùng ở bước sau.' }, label: 'Activations to int8', draw: (p) => <Activations p={p} /> },
  { clip: 'integer-path-2', vietnamese: { label: 'Đặt mặt nạ lên mã', caption: 'Tiếp theo là trọng số. Một từ ba mươi hai bit chứa tám mã bốn bit. Mặt nạ giữ bốn bit thấp của mỗi byte, tương ứng các trọng số từ không đến ba. Dịch từ sang phải bốn bit rồi áp dụng lại mặt nạ để lấy các trọng số từ mười sáu đến mười chín. Mã vẫn không dấu, từ không đến mười lăm. Ta chưa trừ tám ở bước này.' }, label: 'Mask the codes', draw: (p) => <Word p={p} /> },
  { clip: 'integer-path-3', vietnamese: { label: 'Tích vô hướng trên byte', caption: 'Một phép tích vô hướng trên bốn cặp byte nhân bốn mã với bốn byte kích hoạt rồi cộng bốn tích vào một số nguyên. Cả khối cần tám phép như vậy. Nhìn tổng trên đồ thị bên phải. So với miền của số nguyên ba mươi hai bit, tổng còn cách rất xa giới hạn. Mọi phép nhân ở đây đều chính xác.' }, label: 'Byte dot products', draw: (p) => <Dp4a p={p} /> },
  { clip: 'integer-path-4', vietnamese: { label: 'Hiệu chỉnh và nhân hệ số', caption: 'Phần hiệu chỉnh chỉ thực hiện một lần mỗi khối. Nhân tổng số nguyên với hệ số tỉ lệ của kích hoạt, rồi trừ tám lần s. Phép trừ bỏ phần bù tám của mọi mã không dấu. Cuối cùng nhân với hệ số tỉ lệ của trọng số. Toàn bộ bước tính dấu phẩy động cho khối gồm ba phép nhân và một phép trừ.' }, label: 'Correct, rescale', draw: (p) => <Correct p={p} /> },
  { clip: 'integer-path-5', vietnamese: { label: 'Tổng trên cả hàng', caption: 'Trên cả hàng, mỗi lane cộng kết quả của các khối mình xử lý bằng số dấu phẩy động. Sau đó, warp cộng kết quả của mọi lane. Hãy so sánh với nhánh dấu phẩy động, vốn giữ nguyên giá trị kích hoạt. Chênh lệch nhỏ ở đây do bước làm tròn kích hoạt về byte. Trong ví dụ này, chênh lệch chỉ bằng một phần của một phần trăm.' }, label: 'Across the row', draw: (p) => <Row p={p} /> },
];

export function IntegerPathScene() {
  return <Scene chapter="x2" title="The integer path, one block" beats={beats} />;
}
