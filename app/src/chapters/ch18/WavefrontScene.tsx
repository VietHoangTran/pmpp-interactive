import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import {
  MAZE,
  MAZE_BLOCKED,
  MAZE_GOAL,
  MAZE_H,
  MAZE_ROOT,
  MAZE_W,
  backtrace,
  depth,
  levels,
  parentChoices,
  runBFS,
} from '../../sim/bfs';

// "The wavefront": BFS on a 15 × 15 wiring grid (our own layout in the spirit of Fig. 18.5),
// first as levels, then as the push kernel's threads, then as the frontier kernel's, then as
// launches, then as the walk back. Every number and every cell drawn comes from
// src/sim/bfs.ts. Five beats, one narration clip each (content/ch18/narration/wavefront-N.txt).
const LV = levels(MAZE, MAZE_ROOT);
const D = depth(LV); // 30
const SIZES = Array.from({ length: D + 1 }, (_, L) => LV.filter((x) => x === L).length);
// One thread per cell, without rounding up to whole blocks (blockSize 1).
const PUSH = runBFS(MAZE, { variant: 'push', root: MAZE_ROOT, blockSize: 1, warpWidth: 1 });
const FRONT = runBFS(MAZE, { variant: 'frontier', root: MAZE_ROOT, blockSize: 1, warpWidth: 1 });
const CALLS = PUSH.calls.length; // D + 1
const PATH = backtrace(MAZE, MAZE_ROOT, MAZE_GOAL)!;
const CHOICES = parentChoices(MAZE, MAZE_ROOT);
const N = MAZE.n;
const M = MAZE.edges.length;

const C = 21;
const GX = 14;
const GY = 30;
const RX = 352;
const cx = (v: number) => GX + MAZE.cell![v].c * C + C / 2;
const cy = (v: number) => GY + MAZE.cell![v].r * C + C / 2;
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const sum = (a: number[]) => a.reduce((s, x) => s + x, 0);

type CellLook = 'free' | 'visited' | 'wave';
interface Frame {
  beat: number;
  look: (v: number) => CellLook;
  /** Threads: working (on the last wavefront) or idle. */
  dot?: (v: number) => 'work' | 'idle' | null;
  number?: (v: number) => string | null;
  edgesAt?: number | null;
  path?: number[];
  ties?: Set<number>;
  panel: ReactNode;
  data: Record<string, string | number>;
}

function Grid(f: Frame) {
  const blocked = MAZE_BLOCKED.map(([r, c]) => (
    <rect key={`b${r},${c}`} x={GX + c * C} y={GY + r * C} width={C - 1} height={C - 1} rx="1.5" fill="var(--ink)" />
  ));
  return (
    <g>
      {MAZE.cell!.map(({ r, c }, v) => {
        const k = f.look(v);
        return (
          <rect key={v} x={GX + c * C} y={GY + r * C} width={C - 1} height={C - 1} rx="1.5"
            fill={k === 'wave' ? 'var(--global)' : k === 'visited' ? 'var(--global-wash)' : 'var(--cell)'}
            stroke={k === 'free' ? 'var(--rule)' : 'var(--global)'} strokeWidth={k === 'free' ? 0.8 : 0.6} />
        );
      })}
      {blocked}
      {f.edgesAt != null
        ? [[-1, 0], [1, 0], [0, -1], [0, 1]].map(([dr, dc], i) => (
            <line key={i} x1={cx(f.edgesAt!)} y1={cy(f.edgesAt!)} x2={cx(f.edgesAt!) + dc * C} y2={cy(f.edgesAt!) + dr * C} stroke="var(--ink)" strokeWidth="2" />
          ))
        : null}
      {f.number
        ? MAZE.cell!.map((_, v) => {
            const t = f.number!(v);
            return t ? (
              <text key={'n' + v} x={cx(v)} y={cy(v) + 3} fontSize="8.5" textAnchor="middle"
                style={{ fill: f.look(v) === 'wave' ? 'var(--page)' : 'var(--ink)' }}>{t}</text>
            ) : null;
          })
        : null}
      {f.dot
        ? MAZE.cell!.map((_, v) => {
            const k = f.dot!(v);
            return k ? (
              <circle key={'d' + v} cx={cx(v)} cy={cy(v)} r={k === 'work' ? 3.4 : 1.9} data-dot={k}
                fill={k === 'work' ? 'var(--ink)' : 'var(--ink-3)'} opacity={k === 'work' ? 1 : 0.7} />
            ) : null;
          })
        : null}
      {f.path && f.path.length > 1 ? (
        <polyline points={f.path.map((v) => `${cx(v)},${cy(v)}`).join(' ')} fill="none" stroke="var(--ink)" strokeWidth="3.2" strokeLinejoin="round" strokeLinecap="round" />
      ) : null}
      {f.ties ? [...f.ties].map((v) => <circle key={'t' + v} cx={cx(v)} cy={cy(v)} r={7.5} fill="none" stroke="var(--ink)" strokeWidth="1.3" strokeDasharray="2 2" data-tie={v} />) : null}
      {[MAZE_ROOT, MAZE_GOAL].map((v, i) => (
        <g key={'term' + i}>
          <circle cx={cx(v)} cy={cy(v)} r={6} fill="var(--ink)" stroke="var(--page)" strokeWidth="1.5" />
          <text x={cx(v)} y={cy(v) + 3} fontSize="8" fontWeight="700" textAnchor="middle" style={{ fill: 'var(--page)' }}>{i ? 'T' : 'S'}</text>
        </g>
      ))}
    </g>
  );
}

function Stage(f: Frame) {
  const { t } = useLanguage();
  return (
    <svg viewBox="0 0 720 370" role="img" aria-label={t("Breadth-first search on a wiring grid", "Tìm kiếm theo chiều rộng trên lưới đi dây")} style={{ width: '100%', maxWidth: 720, display: 'block' }}>
      <g data-beat={f.beat} {...Object.fromEntries(Object.entries(f.data).map(([k, v]) => ['data-' + k, String(v)]))}>
        <text x={GX} y={18} fontSize="11" style={{ fill: 'var(--ink-2)' }}>
          {t(
            `${MAZE_W} × ${MAZE_H} wiring grid: ${N} free blocks, ${M} edges (each step counted both ways); S source, T target`,
            `Lưới ${MAZE_W} × ${MAZE_H}, ${N} ô trống, ${M} cạnh tính hai chiều. S là nguồn, T là đích.`,
          )}
        </text>
        <Grid {...f} />
        <g transform={`translate(${RX}, 0)`}>{f.panel}</g>
      </g>
    </svg>
  );
}

const Line = ({ y, children, bold = false, data }: { y: number; children: ReactNode; bold?: boolean; data?: string }) => (
  <text x={0} y={y} fontSize={bold ? 13 : 12} fontWeight={bold ? 650 : 400} data-line={data}>{children}</text>
);

/** Bars of cells per level, up to level k. */
function LevelBars({ upto, y }: { upto: number; y: number }) {
  const { t } = useLanguage();
  const h = 6;
  return (
    <g>
      <text x={0} y={y - 96} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t('cells per level', 'Số ô mỗi mức')}</text>
      {SIZES.map((s, L) =>
        L <= upto ? <rect key={L} x={L * 11} y={y - s * h} width={9} height={s * h} fill={L === upto ? 'var(--global)' : 'var(--global-wash)'} stroke="var(--global)" strokeWidth="0.6" /> : null,
      )}
      <line x1={0} y1={y + 0.5} x2={(D + 1) * 11} y2={y + 0.5} stroke="var(--rule)" />
      <text x={0} y={y + 14} fontSize="10" style={{ fill: 'var(--ink-2)' }}>{t('level 0', 'mức 0')}</text>
      <text x={D * 11 - 8} y={y + 14} fontSize="10" style={{ fill: 'var(--ink-2)' }}>{D}</text>
    </g>
  );
}

const visitedUpTo = (k: number) => (v: number): CellLook => (LV[v] < k ? 'visited' : LV[v] === k ? 'wave' : 'free');
const callOf = (p: number) => 1 + Math.min(D, Math.floor(ramp(p, 0.04, 0.94) * (D + 1)));

const makeBeats = (t: ReturnType<typeof useLanguage>['t'], language: 'en' | 'vi'): Beat[] => [
  {
    clip: 'wavefront-1',
    label: 'Blocks and wires',
    vietnamese: {
      label: 'Ô lưới và đường dây',
      caption: 'Đây là một lưới đi dây mười lăm nhân mười lăm có hai vật cản. Mỗi ô trống là một đỉnh, và mỗi bước dây đi sang ô lân cận là một cạnh. Từ ô nguồn, tìm kiếm gán bốn ô ở mức một, tám ô ở mức hai, rồi mười hai ô ở mức ba. Mặt sóng uốn quanh các vật cản.',
    },
    draw: (p) => {
      const k = p < 0.24 ? 0 : Math.min(D, Math.floor(ramp(p, 0.24, 0.96) * (D + 1)));
      return (
        <Stage
          beat={1}
          look={visitedUpTo(k)}
          number={(v) => (LV[v] === k && k > 0 ? String(k) : null)}
          edgesAt={p < 0.24 ? MAZE_ROOT : null}
          data={{ level: k, wave: SIZES[k] }}
          panel={
            <>
              <Line y={40} bold>{p < 0.24
                ? t('a free block is a vertex, a wire step an edge', 'Ô trống là đỉnh, bước dây là cạnh')
                : t(`level ${k}: ${SIZES[k]} block${SIZES[k] === 1 ? '' : 's'}`, `Mức ${k} có ${SIZES[k]} ô`)}</Line>
              <Line y={60}>{k > 0
                ? t(`the wavefront, labelled ${k} by the search`, `Mặt sóng mang nhãn ${k}`)
                : t('the search starts at S, level 0', 'Bắt đầu từ S ở mức 0')}</Line>
              <LevelBars upto={k} y={210} />
            </>
          }
        />
      );
    },
  },
  {
    clip: 'wavefront-2',
    label: 'A thread per cell',
    vietnamese: {
      label: 'Một luồng mỗi ô',
      caption: 'Giờ hãy chạy kernel đẩy theo đỉnh. Mỗi lần gọi khởi chạy một luồng cho mỗi ô trống, tổng cộng một trăm chín mươi bảy luồng. Chỉ luồng nằm trên mặt sóng trước có việc. Các luồng còn lại kiểm tra ô của mình rồi dừng. Sau ba mươi mốt lần gọi, kernel đã khởi chạy sáu nghìn một trăm linh bảy luồng.',
    },
    draw: (p) => {
      const c = callOf(p);
      const cur = PUSH.calls[c - 1];
      const done = PUSH.calls.slice(0, c);
      const working = cur.pastCheck;
      return (
        <Stage
          beat={2}
          look={visitedUpTo(c)}
          dot={(v) => (LV[v] === c - 1 ? 'work' : 'idle')}
          data={{ call: c, launched: cur.items, working, idle: cur.items - working, total: sum(done.map((x) => x.items)) }}
          panel={
            <>
              <Line y={40} bold>{t(`push, call ${c} of ${CALLS}`, `Đẩy, lượt ${c}/${CALLS}`)}</Line>
              <Line y={62}>{t(`${cur.items} threads launched, one per free block`, `${cur.items} luồng, mỗi ô trống một luồng`)}</Line>
              <Line y={82}>{t(`${working} working: on the last wavefront`, `${working} luồng làm việc trên mặt sóng trước`)}</Line>
              <Line y={102}>{t(`${cur.items - working} idle: check their block and stop`, `${cur.items - working} luồng kiểm tra ô rồi dừng`)}</Line>
              <Line y={136} bold>{t(`so far: ${sum(done.map((x) => x.items))} threads launched`, `Đã khởi chạy ${sum(done.map((x) => x.items))} luồng`)}</Line>
              <Line y={156}>{t(`${sum(done.map((x) => x.pastCheck))} of them had work`, `Trong đó ${sum(done.map((x) => x.pastCheck))} luồng có việc`)}</Line>
              <circle cx={6} cy={190} r={3.4} fill="var(--ink)" />
              <text x={16} y={194} fontSize="11">{t('a thread with work', 'Luồng có việc')}</text>
              <circle cx={6} cy={210} r={1.9} fill="var(--ink-3)" opacity={0.7} />
              <text x={16} y={214} fontSize="11">{t('a thread that stops at once', 'Luồng dừng ngay')}</text>
            </>
          }
        />
      );
    },
  },
  {
    clip: 'wavefront-3',
    label: 'A thread per frontier cell',
    vietnamese: {
      label: 'Chỉ khởi chạy trên mặt sóng',
      caption: 'Kernel theo tập đỉnh biên chỉ khởi chạy luồng cho mặt sóng trước, nhiều nhất mười lăm ô cùng lúc. Trong cả lần tìm kiếm, nó khởi chạy một trăm chín mươi bảy luồng, mỗi ô một luồng, và đọc đúng một lần từng cạnh trong sáu trăm bảy mươi hai cạnh. Tổng công việc là tám trăm sáu mươi chín, so với sáu nghìn bảy trăm bảy mươi chín của kernel đẩy. Chỉ khởi chạy cho phần vừa thay đổi giúp giảm tổng công việc.',
    },
    draw: (p) => {
      const c = callOf(p);
      const cur = FRONT.calls[c - 1];
      const done = FRONT.calls.slice(0, c);
      const pushDone = PUSH.calls.slice(0, c);
      const fw = sum(done.map((x) => x.vertexWork + x.edgeWork));
      const pw = sum(pushDone.map((x) => x.vertexWork + x.edgeWork));
      const scale = (language === 'vi' ? 280 : 330) / PUSH.totals.work;
      return (
        <Stage
          beat={3}
          look={visitedUpTo(c)}
          dot={(v) => (LV[v] === c - 1 ? 'work' : null)}
          data={{ call: c, threads: cur.items, 'threads-total': sum(done.map((x) => x.items)), 'edges-total': sum(done.map((x) => x.edgeWork)), work: fw, 'push-work': pw }}
          panel={
            <>
              <Line y={40} bold>{t(`frontier, call ${c} of ${CALLS}`, `Theo tập đỉnh biên, lượt ${c}/${CALLS}`)}</Line>
              <Line y={62}>{t(`${cur.items} thread${cur.items === 1 ? '' : 's'}, one per block of the last wavefront`, `${cur.items} luồng, mỗi ô mặt sóng trước một luồng`)}</Line>
              <Line y={82}>{t(`${cur.edgeWork} edges read`, `Đọc ${cur.edgeWork} cạnh`)}</Line>
              <Line y={116} bold>{t(`so far: ${sum(done.map((x) => x.items))} threads, ${sum(done.map((x) => x.edgeWork))} edges`, `Tích lũy ${sum(done.map((x) => x.items))} luồng, ${sum(done.map((x) => x.edgeWork))} cạnh`)}</Line>
              <text x={0} y={152} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t('work so far: threads + edges read', 'Công việc = số luồng + số cạnh đọc')}</text>
              <rect x={0} y={160} width={pw * scale} height={16} fill="var(--ink-3)" />
              <text x={pw * scale + 6} y={173} fontSize="11.5">{t(`push ${pw}`, `Đẩy ${pw}`)}</text>
              <rect x={0} y={184} width={fw * scale} height={16} fill="var(--ink)" />
              <text x={fw * scale + 6} y={197} fontSize="11.5">{t(`frontier ${fw}`, `Đỉnh biên ${fw}`)}</text>
              {c === CALLS ? <Line y={232} bold data="nm">{fw} = n + m = {N} + {M}</Line> : null}
            </>
          }
        />
      );
    },
  },
  {
    clip: 'wavefront-4',
    label: 'A launch per level',
    vietnamese: {
      label: 'Một lượt khởi chạy mỗi mức',
      caption: 'Mỗi mức tốn một lượt khởi chạy và một lần đọc lại kích thước tập đỉnh biên để máy chủ quyết định có tiếp tục không. Lưới này cần ba mươi mốt lượt cho mỗi loại, dù mặt sóng lớn nhất chỉ có mười lăm ô. Nhiều mức nhỏ làm chi phí cố định lặp lại. Mục sau xử lý bằng một lượt khởi chạy cho toàn bộ tìm kiếm.',
    },
    draw: (p) => {
      const k = Math.min(CALLS, Math.floor(ramp(p, 0.04, 0.9) * (CALLS + 1)));
      const largest = Math.max(...SIZES);
      return (
        <Stage
          beat={4}
          look={k ? visitedUpTo(Math.min(D, k)) : () => 'free'}
          data={{ launches: k, largest }}
          panel={
            <>
              <Line y={40} bold>{t(`${k} launch${k === 1 ? '' : 'es'}, ${k} read-back${k === 1 ? '' : 's'}`, `${k} lượt khởi chạy, ${k} lượt đọc lại`)}</Line>
              <text x={0} y={70} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t('launch', 'Khởi chạy')}</text>
              {Array.from({ length: CALLS }, (_, i) => (
                <rect key={'l' + i} x={i * 11} y={76} width={8} height={18} rx="1" fill={i < k ? 'var(--ink)' : 'none'} stroke="var(--ink-3)" strokeWidth="0.8" />
              ))}
              <text x={0} y={116} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t('read back the frontier size, decide whether to go on', 'Đọc số đỉnh biên để quyết định có tiếp tục')}</text>
              {Array.from({ length: CALLS }, (_, i) => (
                <rect key={'r' + i} x={i * 11} y={122} width={8} height={18} rx="1" fill={i < k ? 'var(--ink-2)' : 'none'} stroke="var(--ink-3)" strokeWidth="0.8" />
              ))}
              <Line y={176}>{t(`largest wavefront: ${largest} of ${N} blocks`, `Mặt sóng lớn nhất có ${largest}/${N} ô`)}</Line>
              <Line y={196}>{t('each launch has a fixed cost, however little it does', 'Mỗi lượt khởi chạy có một chi phí cố định')}</Line>
              {k === CALLS ? <Line y={230} bold>{t(`${CALLS} levels: ${CALLS} fixed costs`, `${CALLS} mức, ${CALLS} lần chịu phí cố định`)}</Line> : null}
            </>
          }
        />
      );
    },
  },
  {
    clip: 'wavefront-5',
    label: 'Walking back',
    vietnamese: {
      label: 'Lần ngược đường đi',
      caption: 'Đích ở mức hai mươi sáu. Lần ngược bằng cách bước tới một ô lân cận thấp hơn đúng một mức, cho tới nguồn. Đường kẻ là một đường dây ngắn nhất, đi qua hai mươi bảy ô. Ở chín ô có hai lựa chọn để lùi một mức. Mô phỏng dùng quy tắc cố định để chọn một ô. Bộ đi dây có thể tận dụng quyền chọn đó cho những dây còn lại.',
    },
    draw: (p) => {
      const shown = Math.max(1, Math.ceil(ramp(p, 0.06, 0.8) * PATH.length));
      const part = PATH.slice(PATH.length - shown);
      const ties = new Set(part.filter((v) => CHOICES[v] > 1));
      return (
        <Stage
          beat={5}
          look={(v) => (LV[v] <= D ? 'visited' : 'free')}
          number={(v) => (part.includes(v) ? String(LV[v]) : null)}
          path={part}
          ties={ties}
          data={{ shown, 'path-length': PATH.length, ties: ties.size, target: LV[MAZE_GOAL] }}
          panel={
            <>
              <Line y={40} bold>{t(`target T at level ${LV[MAZE_GOAL]}`, `Đích T ở mức ${LV[MAZE_GOAL]}`)}</Line>
              <Line y={62}>{t('step to a neighbour one level lower, until S', 'Lùi từng mức qua ô lân cận tới S')}</Line>
              <Line y={96} bold>{t(`${shown} of ${PATH.length} blocks walked`, `Đã lần qua ${shown}/${PATH.length} ô`)}</Line>
              <Line y={118}>{t(`${ties.size} tie${ties.size === 1 ? '' : 's'} so far: two neighbours one level lower`, `${ties.size} ô có hai cách lùi một mức`)}</Line>
              <circle cx={7} cy={146} r={7.5} fill="none" stroke="var(--ink)" strokeWidth="1.3" strokeDasharray="2 2" />
              <text x={20} y={150} fontSize="11">{t('a tie: the fixed rule takes the lower-numbered', 'Khi có hai cách, chọn ô có số nhỏ hơn')}</text>
              {shown === PATH.length ? <Line y={186} bold>{t(`a shortest wire: ${PATH.length - 1} steps`, `Đường dây ngắn nhất dài ${PATH.length - 1} bước`)}</Line> : null}
            </>
          }
        />
      );
    },
  },
];

export function WavefrontScene() {
  const { t, language } = useLanguage();
  return <Scene chapter="ch18" title={t('The wavefront', 'Mặt sóng trên lưới đi dây')} beats={makeBeats(t, language)} />;
}
