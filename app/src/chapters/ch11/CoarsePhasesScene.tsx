import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { koggeStoneWork, sceneData } from '../../sim/coarsescan';
import { warpScanTrace } from '../../sim/warpscan';

// "Three phases of a coarsened scan" (section 11.6): one block of 4 threads, factor 4, on
// Fig. 11.6's sixteen numbers, in the register-tiled form of Fig. 11.13. Every value drawn
// comes from src/sim/coarsescan.ts (sceneData) and src/sim/warpscan.ts; coarsescan.test.ts
// ties the numbers the narration speaks to the same functions. Six beats, one clip each
// (content/ch11/narration/coarse-phases-N.txt).
const d = sceneData();
const P = d.P;
const F = d.F;
const N = d.N;
const ks = warpScanTrace(d.phases.totals); // phase 2's block scan, step by step
const ksRows = [d.phases.totals, ...ks.steps.map((s) => s.lanes.map((l) => l.after))];

const CW = 34;
const GAP = 12;
const X0 = 128;
const ex = (i: number) => X0 + i * CW + Math.floor(i / F) * GAP;
const GY = 30; // global memory, input
const SY = 100; // shared memory
const RY = 178; // registers
const BY = 252; // phase 2 strip
const OY = 318; // global memory, output
const VW = 720;
const VH = 372;

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const range = (n: number, from = 0) => Array.from({ length: n }, (_, i) => from + i);

type Tier = 'global' | 'shared' | 'reg';
interface Frame {
  shared?: (number | null)[];
  regs?: (number | null)[][];
  hotGlobal?: Set<number>;
  badGlobal?: Set<number>;
  hotShared?: Set<number>;
  hotReg?: Set<string>;
  out?: (number | null)[];
  hotOut?: Set<number>;
  /** Small labels under a row, one per element: who touches it. */
  tags?: { row: 'global' | 'shared' | 'out'; text: string[]; bad?: boolean };
  /** Phase 2 strip: values under each thread's last element. */
  strip?: { values: (number | null)[]; label: string };
  adds?: (string | null)[];
  arrows?: { x1: number; y1: number; x2: number; y2: number; bad?: boolean }[];
  barrier?: string | null;
  headline?: ReactNode;
  note?: ReactNode;
}

function Cell({ x, y, v, tier, hot, bad }: { x: number; y: number; v: number | null; tier: Tier; hot?: boolean; bad?: boolean }) {
  const fill = bad ? 'var(--fail-wash)' : hot ? `var(--${tier})` : v == null ? 'var(--cell)' : `var(--${tier}-wash)`;
  const stroke = bad ? 'var(--fail)' : `var(--${tier})`;
  return (
    <g>
      <rect x={x} y={y} width={CW - 3} height={26} rx="2" fill={fill} stroke={v == null && !hot && !bad ? 'var(--rule)' : stroke} />
      {v != null ? (
        <text x={x + (CW - 3) / 2} y={y + 17} fontSize="12" textAnchor="middle" style={{ fill: hot ? 'var(--page)' : 'var(--ink)' }}>{v}</text>
      ) : null}
    </g>
  );
}

function Stage(f: Frame) {
  const { t } = useLanguage();
  const threadLabel = t('thread', 'luồng');
  const label = (y: number, text: string, tier: Tier) => (
    <text x={8} y={y + 17} fontSize="11.5" fontWeight="600" style={{ fill: `var(--${tier})` }}>{text}</text>
  );
  const tagY = (row: 'global' | 'shared' | 'out') => (row === 'global' ? GY : row === 'shared' ? SY : OY) + 38;
  return (
    <svg viewBox={`0 0 ${VW} ${VH}`} role="img" aria-label={t('One block of four threads scanning sixteen elements', 'Một khối bốn luồng quét mười sáu phần tử')} style={{ width: '100%', maxWidth: VW, display: 'block' }}>
      {label(GY, t('global (input)', 'đầu vào toàn cục'), 'global')}
      {d.values.map((v, i) => (
        <Cell key={'g' + i} x={ex(i)} y={GY} v={v} tier="global" hot={f.hotGlobal?.has(i)} bad={f.badGlobal?.has(i)} />
      ))}
      {label(SY, t('shared: buffer_s', 'dùng chung: buffer_s'), 'shared')}
      {(f.shared ?? new Array(N).fill(null)).map((v, i) => (
        <Cell key={'s' + i} x={ex(i)} y={SY} v={v} tier="shared" hot={f.hotShared?.has(i)} />
      ))}
      {f.barrier ? (
        <g>
          <rect x={ex(0)} y={SY + 32} width={ex(N - 1) + CW - 3 - ex(0)} height={18} rx="3" fill="var(--ink)" />
          <text x={(ex(0) + ex(N - 1) + CW) / 2} y={SY + 45} fontSize="11" textAnchor="middle" style={{ fill: 'var(--page)' }}>{f.barrier}</text>
        </g>
      ) : null}
      {label(RY + 12, t('registers', 'thanh ghi'), 'reg')}
      {range(P).map((t) => (
        <g key={'r' + t}>
          <rect x={ex(t * F) - 4} y={RY} width={F * CW + 5} height={46} rx="4" fill="none" stroke="var(--reg)" strokeDasharray="3 2" />
          <text x={ex(t * F)} y={RY + 10} fontSize="9.5" style={{ fill: 'var(--ink-2)' }}>{threadLabel} {t}</text>
          {range(F).map((k) => (
            <Cell key={k} x={ex(t * F + k)} y={RY + 15} v={f.regs?.[t]?.[k] ?? null} tier="reg" hot={f.hotReg?.has(`${t}-${k}`)} />
          ))}
          {f.adds?.[t] ? (
            <text x={ex(t * F) + F * CW - 2} y={RY - 4} fontSize="11.5" fontWeight="700" textAnchor="end" style={{ fill: 'var(--reg)' }}>{f.adds[t]}</text>
          ) : null}
        </g>
      ))}
      {f.strip ? (
        <g>
          <text x={8} y={BY + 17} fontSize="11.5" fontWeight="600" style={{ fill: 'var(--shared)' }}>{t('block scan', 'quét cấp khối')}</text>
          <text x={8} y={BY + 32} fontSize="10" style={{ fill: 'var(--ink-2)' }}>{f.strip.label}</text>
          {f.strip.values.map((v, t) => (
            <Cell key={'b' + t} x={ex(t * F + F - 1)} y={BY} v={v} tier="shared" />
          ))}
        </g>
      ) : null}
      {label(OY, t('global (output)', 'đầu ra toàn cục'), 'global')}
      {(f.out ?? new Array(N).fill(null)).map((v, i) => (
        <Cell key={'o' + i} x={ex(i)} y={OY} v={v} tier="global" hot={f.hotOut?.has(i)} />
      ))}
      {f.tags
        ? f.tags.text.map((t, i) => (
            <text key={'t' + i} x={ex(i) + (CW - 3) / 2} y={tagY(f.tags!.row)} fontSize="9.5" textAnchor="middle"
              style={{ fill: f.tags!.bad ? 'var(--fail)' : 'var(--ink-2)' }}>{t}</text>
          ))
        : null}
      {f.arrows?.map((a, k) => (
        <line key={'a' + k} x1={a.x1} y1={a.y1} x2={a.x2} y2={a.y2} stroke={a.bad ? 'var(--fail)' : 'var(--ink-2)'} strokeWidth="1.4" strokeDasharray={a.bad ? '3 2' : undefined} />
      ))}
      {f.headline ? <text x={8} y={VH - 6} fontSize="13" fontWeight="600" style={{ fill: 'var(--ink)' }}>{f.headline}</text> : null}
      {f.note ? <text x={VW - 8} y={VH - 6} fontSize="11.5" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>{f.note}</text> : null}
    </svg>
  );
}

const centre = (i: number) => ex(i) + (CW - 3) / 2;
const loaded = (upto: number) => d.values.map((v, i) => (Math.floor(i / P) < upto ? v : null));
const allShared = d.values.slice();
const finalRuns = d.phases.runs.map((r, t) => r.map((v) => v + d.phases.added[t]));

const beats = (t: ReturnType<typeof useLanguage>['t']): Beat[] => [
  {
    clip: 'coarse-phases-1',
    label: 'The block',
    vietnamese: {
      label: 'Khối luồng',
      caption: 'Một khối bốn luồng xử lý mười sáu phần tử, mỗi luồng phụ trách bốn phần tử. Luồng không nhận bốn phần tử đầu, luồng một nhận bốn phần tử tiếp theo, và cứ thế. Ban đầu cả mười sáu giá trị nằm trong bộ nhớ toàn cục ở hàng trên. Chúng đi qua bộ nhớ dùng chung và thanh ghi rồi trở về với kết quả đã quét.',
    },
    draw: (p) => (
      <Stage
        hotGlobal={new Set(range(F, F * Math.min(P - 1, Math.floor(p * P * 1.2))))}
        tags={{ row: 'global', text: d.values.map((_, i) => `t${Math.floor(i / F)}`) }}
        headline={t(`${P} threads, ${N} elements, ${F} each`, `${P} luồng, ${N} phần tử, ${F} phần tử mỗi luồng`)}
        note={t('each thread owns a contiguous run', 'Mỗi luồng một đoạn liền nhau')}
      />
    ),
  },
  {
    clip: 'coarse-phases-2',
    label: 'Load',
    vietnamese: {
      label: 'Nạp dữ liệu',
      caption: 'Đầu tiên là nạp dữ liệu, cần bốn lệnh nạp. Trong mỗi lệnh, bốn luồng chép bốn phần tử liền nhau. Luồng t lấy phần tử thứ t của nhóm, nên cả lượt truy cập chạm một vùng nhớ liền nhau. Nếu mỗi luồng đọc trực tiếp đoạn của mình, một lệnh sẽ chạm bốn vùng riêng.',
    },
    draw: (p) => {
      if (p > 0.78) {
        const c = 0;
        const direct = d.direct[c].elements;
        return (
          <Stage shared={allShared} badGlobal={new Set(direct)}
            tags={{ row: 'global', text: d.values.map((_, i) => (direct.includes(i) ? `t${direct.indexOf(i)}` : '')), bad: true }}
            arrows={direct.map((e) => ({ x1: centre(e), y1: GY + 42, x2: centre(e), y2: SY - 2, bad: true }))}
            headline={t(`own runs instead: one instruction, ${d.direct[c].runs} separate pieces`, `Đọc theo đoạn của từng luồng · Một lệnh chạm ${d.direct[c].runs} vùng riêng`)}
            note={t('the strided alternative', 'Các địa chỉ cách nhau theo bước nhảy')} />
        );
      }
      const c = Math.min(F - 1, Math.floor(ramp(p, 0.05, 0.75) * F));
      const els = d.staged[c].elements;
      return (
        <Stage shared={loaded(c + 1)} hotGlobal={new Set(els)} hotShared={new Set(els)}
          tags={{ row: 'global', text: d.values.map((_, i) => `t${i % P}`) }}
          arrows={els.map((e) => ({ x1: centre(e), y1: GY + 42, x2: centre(e), y2: SY - 2 }))}
          headline={t(`load instruction ${c + 1} of ${F}: thread t takes element t of chunk ${c}`, `Lệnh nạp ${c + 1}/${F} · Luồng t lấy phần tử t của nhóm ${c}`)}
          note={t(`${d.staged[c].runs} contiguous piece`, `${d.staged[c].runs} vùng liền nhau`)} />
      );
    },
  },
  {
    clip: 'coarse-phases-3',
    label: 'Phase 1',
    vietnamese: {
      label: 'Giai đoạn 1',
      caption: 'Giai đoạn một. Sau hàng rào, mỗi luồng đọc lần lượt các phần tử của đoạn mình từ bộ nhớ dùng chung và giữ tổng tích lũy trong thanh ghi. Luồng một quét không, bốn, một, hai thành không, bốn, năm, bảy. Ở đây mỗi luồng tự làm việc. Các luồng không cần trao đổi hay chờ hàng rào trong lúc cộng.',
    },
    draw: (p) => {
      // Fig. 11.13, lines 13 to 16: element k of each run is read from shared memory and added
      // to the running sum in buffer_r[k - 1], all threads at once.
      const k = p < 0.1 ? 0 : Math.min(F, Math.floor(ramp(p, 0.1, 0.9) * F) + 1);
      const regs = d.phases.runs.map((r) => r.map((v, j) => (j < k ? v : null)));
      return (
        <Stage shared={allShared} regs={regs} barrier={p < 0.1 ? t('barrier: the whole segment is in shared memory', 'Qua hàng rào, cả đoạn đã ở bộ nhớ dùng chung') : null}
          hotShared={k > 0 && k <= F ? new Set(range(P).map((t) => t * F + k - 1)) : undefined}
          hotReg={k > 0 ? new Set(range(P).map((t) => `${t}-${k - 1}`)) : undefined}
          arrows={k > 0 ? range(P).map((t) => ({ x1: centre(t * F + k - 1), y1: SY + 50, x2: centre(t * F + k - 1), y2: RY + 13 })) : undefined}
          tags={{ row: 'shared', text: d.values.map((_, i) => `t${Math.floor(i / F)}`) }}
          headline={t('phase 1: each thread scans its own run, in registers', 'Giai đoạn 1 · Mỗi luồng quét đoạn của mình trong thanh ghi')}
          note={t('no barrier, nothing shared', 'Các luồng làm việc độc lập')} />
      );
    },
  },
  {
    clip: 'coarse-phases-4',
    label: 'Phase 2',
    vietnamese: {
      label: 'Giai đoạn 2',
      caption: 'Giai đoạn hai. Giá trị cuối của mỗi luồng là tổng đoạn của nó. Bốn tổng là bảy, bảy, sáu và mười một. Chúng đi qua một phép quét cấp khối, cũng là phép quét song song duy nhất còn lại trong kernel, và trở thành bảy, mười bốn, hai mươi và ba mươi mốt. Mỗi số là tổng từ đầu đến hết đoạn tương ứng.',
    },
    draw: (p) => {
      const step = Math.min(ksRows.length - 1, Math.floor(ramp(p, 0.3, 0.9) * ksRows.length));
      return (
        <Stage shared={allShared} regs={d.phases.runs} hotReg={new Set(range(P).map((t) => `${t}-${F - 1}`))}
          strip={{ values: ksRows[step], label: step === 0 ? t('run totals', 'tổng từng đoạn') : step === ksRows.length - 1 ? t('scanned totals', 'tổng đã quét')
            : t(`Kogge-Stone, stride ${ks.steps[step - 1].stride}`, `bước nhảy ${ks.steps[step - 1].stride}`) }}
          arrows={p < 0.3 ? range(P).map((t) => ({ x1: centre(t * F + F - 1), y1: RY + 41, x2: centre(t * F + F - 1), y2: BY - 2 })) : undefined}
          headline={t('phase 2: one block scan of the 4 run totals', 'Giai đoạn 2 · Quét bốn tổng của các đoạn trong một khối')}
          note={step === ksRows.length - 1 ? d.phases.scannedTotals.join(', ') : ''} />
      );
    },
  },
  {
    clip: 'coarse-phases-5',
    label: 'Phase 3',
    vietnamese: {
      label: 'Giai đoạn 3',
      caption: 'Giai đoạn ba. Mỗi luồng cộng tổng đã quét của luồng đứng trước vào mọi giá trị trong thanh ghi của mình. Luồng không giữ nguyên. Luồng một cộng bảy. Luồng hai cộng mười bốn, và luồng ba cộng hai mươi. Sau đó mỗi luồng ghi đoạn kết quả về bộ nhớ dùng chung.',
    },
    draw: (p) => {
      const added = ramp(p, 0.15, 0.6) >= 1;
      const back = ramp(p, 0.65, 0.95);
      return (
        <Stage shared={back > 0 ? d.phases.final.map((v, i) => (i % F < Math.ceil(back * F) ? v : allShared[i])) : allShared}
          regs={added ? finalRuns : d.phases.runs}
          hotReg={added && back === 0 ? new Set(range(P).flatMap((t) => range(F).map((k) => `${t}-${k}`)).filter((s) => !s.startsWith('0-'))) : undefined}
          hotShared={back > 0 && back < 1 ? new Set(range(N).filter((i) => i % F === Math.ceil(back * F) - 1)) : undefined}
          strip={{ values: d.phases.scannedTotals, label: t('scanned totals', 'tổng đã quét') }}
          adds={d.phases.added.map((a, t) => (t === 0 ? '+0' : `+${a}`))}
          arrows={p > 0.1 && p < 0.6 ? range(P - 1).map((t) => ({ x1: centre(t * F + F - 1), y1: BY, x2: centre((t + 1) * F + 1), y2: RY + 41 })) : undefined}
          headline={t('phase 3: add the scanned total of the thread before', 'Giai đoạn 3 · Cộng tổng đã quét của luồng trước')}
          note={back > 0 ? t('and write the run back', 'rồi ghi đoạn kết quả về') : ''} />
      );
    },
  },
  {
    clip: 'coarse-phases-6',
    label: 'Store',
    vietnamese: {
      label: 'Ghi kết quả',
      caption: 'Cuối cùng, ghi lần lượt từng nhóm về bộ nhớ toàn cục để hợp nhất các lượt ghi. Mỗi phần tử đi qua bộ nhớ dùng chung hai lượt, một lượt lúc vào và một lượt lúc ra. Theo cách đếm của sách, khối thực hiện ba mươi hai phép cộng cho mười sáu phần tử, tức gấp đôi số phần tử. Kogge–Stone trên mười sáu phần tử dùng bốn mươi chín phép cộng.',
    },
    draw: (p) => {
      const c = Math.min(F - 1, Math.floor(ramp(p, 0.05, 0.55) * F));
      const els = d.staged[c].elements;
      const done = p > 0.6;
      return (
        <Stage shared={d.phases.final} regs={finalRuns}
          out={d.phases.final.map((v, i) => (done || Math.floor(i / P) <= c ? v : null))}
          hotShared={done ? undefined : new Set(els)} hotOut={done ? undefined : new Set(els)}
          tags={done ? undefined : { row: 'out', text: d.phases.final.map((_, i) => (Math.floor(i / P) === c ? `t${i % P}` : '')) }}
          arrows={done ? undefined : els.map((e) => ({ x1: centre(e), y1: SY + 26, x2: centre(e), y2: OY - 2 }))}
          headline={done ? t(`${d.perElement} shared accesses per element; ${d.work} additions, Kogge-Stone ${koggeStoneWork(N)}`,
            `${d.perElement} truy cập bộ nhớ dùng chung mỗi phần tử · ${d.work} phép cộng, Kogge–Stone ${koggeStoneWork(N)}`)
            : t(`store instruction ${c + 1} of ${F}, coalesced`, `Lệnh ghi ${c + 1}/${F}, các lượt ghi hợp nhất`)}
          note={done ? t('the scan of all 16', 'Kết quả của 16 phần tử') : ''} />
      );
    },
  },
];

export function CoarsePhasesScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch11" title={t('Three phases of a coarsened scan', 'Ba giai đoạn của phép quét gộp việc')} beats={beats(t)} />;
}
