import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import { flagsAfter, numbering, schedule, slotAt, type Schedule, type SlotCell } from '../../sim/wavesched';

// "Waiting for everyone, or only for your neighbours" (section 16.3): Fig. 16.21's 4 x 4
// tiles on 2 SMs, then on 4, then the book's persistent row owners started in reverse.
// Five beats, one narration clip each (content/ch16/narration/neighbours-N.txt). Every
// lane, flag and count drawn comes from src/sim/wavesched.ts.
type Translate = ReturnType<typeof useLanguage>['t'];

const T = 4;
export const SCENE = {
  front2: schedule(T, 2, 'front'),
  counter2: schedule(T, 2, 'counter'),
  front4: schedule(T, 4, 'front'),
  counter4: schedule(T, 4, 'counter'),
  rowsReversed: schedule(T, 2, 'rows', 'reversed'),
};
const NUM = numbering(T);

const W = 720;
const H = 340;
const GX = 22; // tile grid
const GY = 62;
const GC = 44;
const LX = 236; // lane labels
const CX = 290; // first step column
const CW = 40;
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

function Defs() {
  return (
    <defs>
      <marker id="nb-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M0,0 L10,5 L0,10 z" fill="var(--ink)" />
      </marker>
    </defs>
  );
}

/** The tile grid: front-order numbers, a flag square per tile, optional marks. */
function Grid({ flags, front, arrowsTo, spin }: {
  flags: Set<number>;
  front?: number[];
  arrowsTo?: [number, number];
  spin?: number[];
}) {
  const { t } = useLanguage();
  const cx = (c: number) => GX + c * GC + GC / 2;
  const cy = (r: number) => GY + r * GC + GC / 2;
  return (
    <g data-grid>
      <text x={GX} y={GY - 12} fontSize="12" fontWeight="600">{t('tiles, in front order', 'ô chia theo thứ tự mặt sóng')}</text>
      {NUM.flatMap((row, r) =>
        row.map((n, c) => {
          const done = flags.has(n);
          const inFront = front?.includes(n);
          const spinning = spin?.includes(n);
          return (
            <g key={n} data-tile={n} data-done={done ? 1 : 0}>
              <rect x={GX + c * GC + 1} y={GY + r * GC + 1} width={GC - 3} height={GC - 3} rx="2"
                fill={done ? 'var(--global-wash)' : 'var(--cell)'}
                stroke={spinning ? 'var(--fail)' : inFront ? 'var(--ink)' : 'var(--rule)'}
                strokeWidth={spinning || inFront ? 2.4 : 1}
                strokeDasharray={spinning ? '4 3' : undefined} />
              <text x={cx(c) - 1} y={cy(r) + 2} fontSize="14" textAnchor="middle">{n}</text>
              <rect data-flag={n} x={GX + c * GC + GC - 13} y={GY + r * GC + GC - 13} width="8" height="8" rx="1"
                fill={done ? 'var(--global)' : 'none'} stroke={done ? 'var(--global)' : 'var(--rule)'} />
            </g>
          );
        }),
      )}
      {arrowsTo ? (() => {
        const [r, c] = arrowsTo;
        return (
          <g data-arrows>
            {r > 0 ? <line x1={cx(c)} y1={cy(r - 1) + 10} x2={cx(c)} y2={cy(r) - 12} stroke="var(--ink)" strokeWidth="1.8" markerEnd="url(#nb-arrow)" /> : null}
            {c > 0 ? <line x1={cx(c - 1) + 10} y1={cy(r)} x2={cx(c) - 12} y2={cy(r)} stroke="var(--ink)" strokeWidth="1.8" markerEnd="url(#nb-arrow)" /> : null}
          </g>
        );
      })() : null}
      <text x={GX} y={GY + T * GC + 20} fontSize="11" style={{ fill: 'var(--ink-2)' }}>
        <tspan x={GX} dy="0">{t("small square: the tile's flag,", 'ô vuông nhỏ là cờ của ô chia,')}</tspan>
        <tspan x={GX} dy="14">{t('set when the tile is done', 'bật khi ô tính xong')}</tspan>
      </text>
    </g>
  );
}

function SlotBox({ cell, t, s, x, y, h, mark }: { cell: SlotCell; t: number; s: number; x: number; y: number; h: number; mark?: boolean }) {
  const { t: tr } = useLanguage();
  const w = CW - 4;
  const common = { 'data-slot': `${t},${s}`, 'data-state': cell.state, 'data-tile': cell.tile ?? '' };
  if (cell.state === 'run')
    return (
      <g {...common}>
        <rect x={x} y={y} width={w} height={h} rx="2" fill="var(--ink)" fillOpacity="0.1" stroke={mark ? 'var(--ink)' : 'var(--ink-2)'} strokeWidth={mark ? 2.6 : 1} />
        <text x={x + w / 2} y={y + h / 2 + 4} fontSize="12.5" textAnchor="middle">{cell.tile}</text>
      </g>
    );
  return (
    <g {...common}>
      <rect x={x} y={y} width={w} height={h} rx="2" fill={cell.state === 'spin' ? 'var(--fail-wash)' : 'none'} stroke="var(--fail)" strokeDasharray="4 3" />
      <text x={x + w / 2} y={y + h / 2 + 4} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--fail)' }}>
        {cell.state === 'spin' ? tr(`wait ${cell.tile}`, `chờ ${cell.tile}`) : tr('empty', 'trống')}
      </text>
    </g>
  );
}

/** One schedule as lanes by steps, showing its first `shown` steps (more than its length repeats a stuck step). */
function Lanes({ sch, shown, y, label, rh = 32, total, mark }: {
  sch: Schedule; shown: number; y: number; label: string; rh?: number; total: number; mark?: [number, number];
}) {
  const boxes: ReactNode[] = [];
  for (let t = 0; t < shown; t++)
    for (let s = 0; s < sch.S; s++) {
      const cell = slotAt(sch, t, s);
      if (cell) boxes.push(<SlotBox key={`${t},${s}`} cell={cell} t={t} s={s} x={CX + t * CW + 2} y={y + s * rh + 2} h={rh - 4} mark={mark && mark[0] === t && mark[1] === s} />);
    }
  const done = Math.min(shown, sch.timeline.length);
  const finished = !sch.stuck && shown >= sch.timeline.length;
  return (
    <g data-lanes={sch.S} data-rule={sch.rule} data-shown={done} data-finished={finished ? 1 : 0}>
      <text x={LX} y={y - 26} fontSize="12" fontWeight="600">{label}</text>
      {Array.from({ length: total }, (_, t) => (
        <text key={t} x={CX + t * CW + CW / 2} y={y - 8} fontSize="10" textAnchor="middle" style={{ fill: 'var(--ink-3)' }}>{t + 1}</text>
      ))}
      {Array.from({ length: sch.S }, (_, s) => (
        <g key={s}>
          <text x={LX} y={y + s * rh + rh / 2 + 4} fontSize="11" style={{ fill: 'var(--ink-2)' }}>SM {s}</text>
          <rect x={CX} y={y + s * rh} width={total * CW} height={rh} fill="none" stroke="var(--rule-soft)" />
        </g>
      ))}
      {boxes}
      {sch.rule === 'front'
        ? sch.barriers.filter((b) => b < shown - 1 || (b === shown - 1 && finished)).map((b) => (
            <line key={b} data-barrier={b} x1={CX + (b + 1) * CW} y1={y - 4} x2={CX + (b + 1) * CW} y2={y + sch.S * rh + 4} stroke="var(--ink-2)" strokeWidth="1.2" strokeDasharray="2 3" />
          ))
        : null}
    </g>
  );
}

function Stage({ beat, headline, children, counter }: { beat: number; headline: string; children: ReactNode; counter?: ReactNode }) {
  const { t } = useLanguage();
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t('Tiles of a wavefront scheduled on a few SMs', 'Lịch chạy các ô chia theo mặt sóng trên một số SM')} style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <Defs />
      <g data-beat={beat}>
        <text data-headline x={GX} y={22} fontSize="13.5" fontWeight="600">{headline}</text>
        {children}
        {counter}
      </g>
    </svg>
  );
}

const Counter = ({ x, y, text, value }: { x: number; y: number; text: string; value: number | string }) => (
  <text data-counter={value} x={x} y={y} fontSize="13" fontWeight="600">{text}</text>
);

/** Steps shown at position p of a beat that plays a schedule of n steps. */
const play = (p: number, n: number, a = 0.06, b = 0.82) => Math.round(ramp(p, a, b) * n);

const beats = (t: Translate): Beat[] => [
  {
    clip: 'neighbours-1',
    label: 'Sixteen tiles',
    vietnamese: {
      label: 'Mười sáu ô chia',
      caption: 'Đây là mười sáu ô chia, đánh số theo thứ tự mặt sóng. Mỗi ô cần ô phía trên và ô bên trái. Vì thế các ô trên cùng đường chéo phụ có thể chạy đồng thời vì không cần kết quả của nhau. Bên cạnh là hai hàng theo dõi lịch chạy, mỗi hàng ứng với một đơn vị đa xử lý của GPU nhỏ trong ví dụ của sách.',
    },
    draw: (p) => {
      const front = p >= 0.55 ? [3, 4, 5] : undefined;
      return (
        <Stage beat={1} headline={p < 0.55
          ? t('each tile needs the tile above and the tile to its left', 'Mỗi ô cần ô phía trên và ô bên trái')
          : t('one front: tiles 3, 4 and 5 need nothing from each other', 'Ô 3, 4 và 5 cùng mặt sóng, có thể chạy độc lập')}>
          <Grid flags={new Set()} arrowsTo={p >= 0.25 ? [1, 1] : undefined} front={front} />
          <Lanes sch={SCENE.front2} shown={0} y={78} label={t("2 SMs, as in the book's example", '2 SM như ví dụ trong sách')} total={10} />
        </Stage>
      );
    },
  },
  {
    clip: 'neighbours-2',
    label: 'A relaunch per front',
    vietnamese: {
      label: 'Khởi chạy theo mặt sóng',
      caption: 'Trước tiên, khởi chạy lại sau mỗi mặt sóng. Một ô chỉ có thể bắt đầu khi toàn bộ mặt sóng trước đã xong. Mặt sóng có một hoặc ba ô để trống một đơn vị xử lý trong một bước, đánh viền đỏ. Đếm được mười bước cho mười sáu ô trên hai đơn vị xử lý. Mỗi lượt khởi chạy mới phải chờ cả mặt sóng trước.',
    },
    draw: (p) => {
      const sch = SCENE.front2;
      const shown = play(p, sch.makespan!);
      const idle = sch.timeline.slice(0, shown).flat().filter((c) => c.state !== 'run').length;
      return (
        <Stage beat={2} headline={t('a relaunch after every front: wait for the whole front', 'Khởi chạy lại sau khi cả mặt sóng hoàn tất')} counter={
          <>
            <Counter x={CX} y={196} text={shown >= sch.makespan! ? t(`${sch.makespan} steps`, `${sch.makespan} bước`) : t(`step ${shown}`, `bước ${shown}`)} value={shown} />
            <text data-idle={idle} x={CX + 120} y={196} fontSize="12" style={{ fill: 'var(--fail)' }}>{t(`${idle} empty lane-steps`, `${idle} lượt SM trống`)}</text>
          </>
        }>
          <Grid flags={flagsAfter(sch, shown)} />
          <Lanes sch={sch} shown={shown} y={78} label={t('relaunch per front, 2 SMs', 'Khởi chạy mỗi mặt sóng, 2 SM')} total={10} />
        </Stage>
      );
    },
  },
  {
    clip: 'neighbours-3',
    label: 'Flags',
    vietnamese: {
      label: 'Dùng cờ',
      caption: 'Bây giờ mỗi ô hoàn tất thì bật một cờ. Bộ đếm giao các ô theo thứ tự mặt sóng. Một ô bắt đầu khi cờ của ô phía trên và ô bên trái đã bật. Ở bước bốn, ô số sáu lấp chỗ trống vì ô bên trái đã xong. Lịch mới mất chín bước. Mỗi ô chỉ chờ những ô lân cận mà nó cần.',
    },
    draw: (p) => {
      const sch = SCENE.counter2;
      const shown = play(p, sch.makespan!);
      const six = sch.timeline.findIndex((row) => row.some((c) => c.state === 'run' && c.tile === 6));
      const sixSlot = sch.timeline[six].findIndex((c) => c.state === 'run' && c.tile === 6);
      const markSix = shown > six && p >= 0.4;
      return (
        <Stage beat={3} headline={t('flags: a tile waits only for its own neighbours', 'Dùng cờ để từng ô chỉ chờ láng giềng')} counter={
          <>
            <Counter x={CX} y={196} text={shown >= sch.makespan! ? t(`${sch.makespan} steps`, `${sch.makespan} bước`) : t(`step ${shown}`, `bước ${shown}`)} value={shown} />
            <text x={CX + 120} y={196} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{t(`a relaunch per front took ${SCENE.front2.makespan}`, `khởi chạy theo mặt sóng mất ${SCENE.front2.makespan} bước`)}</text>
            {markSix ? <text data-mark="six" x={CX + six * CW - 30} y={166} fontSize="11.5">{t(`tile 6 fills the empty lane of step ${six + 1}`, `ô 6 lấp chỗ trống ở bước ${six + 1}`)}</text> : null}
          </>
        }>
          <Grid flags={flagsAfter(sch, shown)} />
          <Lanes sch={sch} shown={shown} y={78} label={t('tiles from a counter, 2 SMs', 'Giao ô qua bộ đếm, 2 SM')} total={10} mark={markSix ? [six, sixSlot] : undefined} />
        </Stage>
      );
    },
  },
  {
    clip: 'neighbours-4',
    label: 'Four SMs',
    vietnamese: {
      label: 'Bốn SM',
      caption: 'Cho cùng lưới đó bốn đơn vị xử lý. Mỗi mặt sóng vừa trong một lượt, nên cả hai cách đều mất bảy bước. Không ô nào có thể chạy sớm hơn. Số đơn vị xử lý bằng độ rộng của mặt sóng lớn nhất, nên không có chỗ trống để tận dụng. Thời gian phụ thuộc vào chuỗi từ ô đầu đến ô cuối dài hai lần tê trừ một ô và phải tính lần lượt.',
    },
    draw: (p) => {
      const a = SCENE.front4;
      const b = SCENE.counter4;
      const shown = play(p, a.makespan!);
      return (
        <Stage beat={4} headline={t('as many SMs as the widest front: nothing to gain', 'Số SM bằng độ rộng cực đại của mặt sóng')} counter={
          <Counter x={CX + 7 * CW + 16} y={190} text={shown >= a.makespan! ? t(`both ${a.makespan} steps`, `cùng ${a.makespan} bước`) : t(`step ${shown}`, `bước ${shown}`)} value={shown} />
        }>
          <Grid flags={flagsAfter(b, shown)} />
          <Lanes sch={a} shown={shown} y={72} rh={28} label={t('relaunch per front, 4 SMs', 'Khởi chạy mỗi mặt sóng, 4 SM')} total={7} />
          <Lanes sch={b} shown={shown} y={222} rh={28} label={t('tiles from a counter, 4 SMs', 'Giao ô qua bộ đếm, 4 SM')} total={7} />
        </Stage>
      );
    },
  },
  {
    clip: 'neighbours-5',
    label: 'Fixed rows',
    vietnamese: {
      label: 'Gán cố định theo hàng',
      caption: 'Cuối cùng, xét các khối thường trú trong sách, mỗi khối phụ trách một hàng ô chia. Giả sử hàng ba và hàng hai chiếm hai chỗ. Hàng ba chờ hàng hai, hàng hai chờ hàng một, còn hàng một không bao giờ có chỗ chạy. Cả hệ thống đứng lại. Nếu cấp ô qua bộ đếm thì lịch sẽ chạy đến hết. Chỉ CUDA có tài liệu bảo đảm công việc đã bắt đầu tiếp tục tiến triển, nên trên Metal vẫn khởi chạy từng mặt sóng.',
    },
    draw: (p) => {
      if (p < 0.5) {
        const sch = SCENE.rowsReversed;
        const shown = 1 + Math.floor(ramp(p, 0.08, 0.42) * 3);
        const waiting = sch.timeline[0].map((c) => c.tile as number);
        return (
          <Stage beat={5} headline={t('row owners started in reverse: every lane waits, nothing moves', 'Khởi chạy ngược thứ tự hàng làm mọi SM chờ')} counter={
            <Counter x={CX} y={196} text={t('0 tiles done', '0 ô xong')} value="stuck" />
          }>
            <Grid flags={new Set()} spin={waiting} />
            <Lanes sch={sch} shown={shown} y={78} label={t('one block per tile row, rows 3 and 2 first', 'Mỗi khối phụ trách một hàng, hàng 3 và 2 chạy trước')} total={10} />
            <g data-notes>
              {[
                t('row 3 waits for row 2', 'hàng 3 chờ hàng 2'),
                t('row 2 waits for row 1', 'hàng 2 chờ hàng 1'),
                t('row 1 has no lane, and never will', 'hàng 1 vẫn không có chỗ chạy'),
              ].map((note, i) => (
                <text key={note} x={CX} y={228 + i * 18} fontSize="12" style={{ fill: i === 2 ? 'var(--fail)' : 'var(--ink-2)' }}>{note}</text>
              ))}
            </g>
          </Stage>
        );
      }
      const sch = SCENE.counter2;
      const shown = play(p, sch.makespan!, 0.55, 0.92);
      return (
        <Stage beat={5} headline={t('tiles from a counter in front order: waits only on started work', 'Giao ô qua bộ đếm để chỉ chờ ô đã bắt đầu')} counter={
          <Counter x={CX} y={196} text={shown >= sch.makespan! ? t(`${sch.makespan} steps`, `${sch.makespan} bước`) : t(`step ${shown}`, `bước ${shown}`)} value={shown} />
        }>
          <Grid flags={flagsAfter(sch, shown)} />
          <Lanes sch={sch} shown={shown} y={78} label={t('tiles from a counter, 2 SMs', 'Giao ô qua bộ đếm, 2 SM')} total={10} />
        </Stage>
      );
    },
  },
];

export function NeighboursScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch16" title={t('Waiting for everyone, or only for your neighbours', 'Chờ cả mặt sóng hay chỉ chờ ô lân cận?')} beats={beats(t)} />;
}
