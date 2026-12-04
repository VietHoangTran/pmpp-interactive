import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import {
  activeThreads,
  cellAt,
  launchPlan,
  launches,
  loadsOf,
  producerOf,
  slotCell,
  stepsPerTile,
  tileOutline,
  type Geometry,
  type Tile,
} from '../../sim/wavetile';

// "Shearing a tile" (book §16.7, pp. 389–394, Figs. 16.13, 16.14, 16.17). Tile (1, 1) of a
// 9 x 9 interior cut into 3 x 3 tiles, square and then sheared, and the whole table at the
// end. Every cell, step, input and count drawn comes from src/sim/wavetile.ts. Five beats,
// one narration clip each (content/ch16/narration/shear-N.txt).

type Translate = ReturnType<typeof useLanguage>['t'];

const SQ: Geometry = { Lseq: 9, W: 3, scheme: 'square' };
const SH: Geometry = { Lseq: 9, W: 3, scheme: 'sheared' };
const TILE: Tile = { row: 1, col: 1 };
const W = SQ.W;

const VW = 720;
const VH = 336;
const C = 44; // a table cell in beats 1 to 4
const X0 = 56; // x of table column 1
const Y0 = 58; // y of table row 3 (the row above the tile)
const R0 = 3; // first table row drawn
const COLS = [1, 2, 3, 4, 5, 6, 7];
const ROWS = [3, 4, 5, 6];
const cx = (q: number) => X0 + (q - 1) * C;
const cy = (r: number) => Y0 + (r - R0) * C;
const RX = 420; // right-hand panel

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));
const stepOf = (p: number, n: number) => Math.min(n - 1, Math.floor(ramp(p, 0.05, 0.93) * n));

const BUSY_SQ = Array.from({ length: stepsPerTile(SQ) }, (_, k) => activeThreads(SQ, TILE, k).length);
const BUSY_SH = Array.from({ length: stepsPerTile(SH) }, (_, k) => activeThreads(SH, TILE, k).length);

function Frame({ beat, data, headline, children }: { beat: number; data: Record<string, string | number>; headline: string; children: ReactNode }) {
  const { t } = useLanguage();
  return (
    <svg viewBox={`0 0 ${VW} ${VH}`} role="img" aria-label={t('Animation: shearing a tile of the Smith-Waterman table', 'Hoạt ảnh biến đổi trượt một ô của bảng Smith-Waterman')} style={{ width: '100%', maxWidth: VW, display: 'block' }}>
      <defs>
        <marker id="shear-arrow-s" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L8,4 L0,8 z" style={{ fill: 'var(--shared)' }} />
        </marker>
        <marker id="shear-arrow-g" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L8,4 L0,8 z" style={{ fill: 'var(--global)' }} />
        </marker>
      </defs>
      <g data-beat={beat} {...Object.fromEntries(Object.entries(data).map(([k, v]) => [`data-${k}`, String(v)]))}>
        {children}
        <text x={VW / 2} y={VH - 10} fontSize="13.5" fontWeight="600" textAnchor="middle" data-headline>{headline}</text>
      </g>
    </svg>
  );
}

/** The faint table around the tile: rows 3 to 6, columns 1 to 7, with their numbers. */
function TableGrid() {
  return (
    <g>
      {COLS.map((q) => (
        <text key={'c' + q} x={cx(q) + C / 2} y={Y0 - 8} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--ink-3)' }}>q {q}</text>
      ))}
      {ROWS.map((r) => (
        <text key={'r' + r} x={X0 - 8} y={cy(r) + C / 2 + 4} fontSize="10.5" textAnchor="end" style={{ fill: 'var(--ink-3)' }}>r {r}</text>
      ))}
      {ROWS.flatMap((r) =>
        COLS.map((q) => (
          <rect key={`${r},${q}`} x={cx(q)} y={cy(r)} width={C - 2} height={C - 2} rx="2" fill="var(--cell)" stroke="var(--rule-soft)" />
        )),
      )}
    </g>
  );
}

type CellLook = 'idle' | 'done' | 'hot' | 'focus' | 'input';
function TileCell({ x, y, label, look, size = C }: { x: number; y: number; label: string; look: CellLook; size?: number }) {
  const fill = look === 'hot' || look === 'focus' ? 'var(--shared)' : look === 'done' || look === 'input' ? 'var(--shared-wash)' : 'var(--cell)';
  return (
    <g>
      <rect x={x} y={y} width={size - 2} height={size - 2} rx="2" fill={fill} stroke="var(--shared)" strokeWidth={look === 'input' || look === 'focus' ? 2.2 : 1.2} />
      <text x={x + (size - 2) / 2} y={y + size / 2 + 3} fontSize="13" textAnchor="middle" fontWeight={look === 'hot' || look === 'focus' ? 650 : 450}
        style={{ fill: look === 'hot' || look === 'focus' ? 'var(--page)' : 'var(--ink)' }}>{label}</text>
    </g>
  );
}

/** Busy and idle threads per step, one column of W lanes per step. */
function BusyBars({ busy, upto, title }: { busy: number[]; upto: number; title: string }) {
  const { t } = useLanguage();
  const lane = 18;
  const gap = 46;
  return (
    <g data-bars={busy.slice(0, upto + 1).join(',')}>
      <text x={RX} y={Y0 + 4} fontSize="12" fontWeight="600">{title}</text>
      {busy.map((b, k) => (
        <g key={k} opacity={k <= upto ? 1 : 0.25}>
          {Array.from({ length: W }, (_, i) => {
            const on = i < b;
            return (
              <rect key={i} x={RX + k * gap} y={Y0 + 20 + (W - 1 - i) * (lane + 3)} width={lane * 1.6} height={lane} rx="2"
                fill={on && k <= upto ? 'var(--shared)' : 'none'} stroke={on ? 'var(--shared)' : 'var(--ink-3)'} strokeDasharray={on ? undefined : '3 2'} />
            );
          })}
          <text x={RX + k * gap + lane * 0.8} y={Y0 + 20 + W * (lane + 3) + 12} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{t(`step ${k}`, `bước ${k}`)}</text>
        </g>
      ))}
      <text x={RX} y={Y0 + 20 + W * (lane + 3) + 34} fontSize="11" style={{ fill: 'var(--ink-2)' }}>{t('filled: a busy thread; dashed: an idle one', 'Tô kín là luồng bận, nét đứt là luồng rảnh')}</text>
    </g>
  );
}

// ---------------------------------------------------------------- beat 1: the square tile

function beat1(p: number, t: Translate) {
  const s = stepOf(p, BUSY_SQ.length);
  const lit = activeThreads(SQ, TILE, s).map((t) => cellAt(SQ, TILE, s, t));
  const busy = BUSY_SQ[s];
  return (
    <Frame beat={1} data={{ step: s, busy, steps: BUSY_SQ.length, lit: lit.map((c) => `${c.r},${c.q}`).join(' ') }}
      headline={t(`step ${s}: ${busy} busy, ${W - busy} idle; ${W * W} cells take ${BUSY_SQ.length} steps, 0 to ${BUSY_SQ.length - 1}`, `Bước ${s}: ${busy} luồng bận, ${W - busy} luồng rảnh. ${W * W} ô cần ${BUSY_SQ.length} bước, từ 0 đến ${BUSY_SQ.length - 1}.`)}>
      <TableGrid />
      {Array.from({ length: W * W }, (_, i) => {
        const rt = Math.floor(i / W);
        const qt = i % W;
        const { r, q } = slotCell(SQ, TILE, rt, qt);
        const k = rt + qt; // the step that computes it (square: d_tile = r_tile + q_tile)
        return <TileCell key={i} x={cx(q)} y={cy(r)} label={String(rt)} look={k === s ? 'hot' : k < s ? 'done' : 'idle'} />;
      })}
      <text x={cx(4)} y={cy(7) + 16} fontSize="11.5" style={{ fill: 'var(--ink-2)' }}>{t('tile (1, 1): each cell shows the thread that computes it', 'Ô chia (1, 1). Mỗi ô nhỏ ghi số luồng tính nó.')}</text>
      <BusyBars busy={BUSY_SQ} upto={s} title={t('threads per step, square tile', 'Số luồng mỗi bước trong ô vuông')} />
    </Frame>
  );
}

// ---------------------------------------------------------------- beat 2: the shear

const DIAGS = Array.from({ length: W }, (_, qt) => [...new Set(Array.from({ length: W }, (_, rt) => { const c = slotCell(SH, TILE, rt, qt); return c.r + c.q; }))]);

function beat2(p: number, t: Translate) {
  const m = ramp(p, 0.1, 0.55);
  const lines = ramp(p, 0.62, 0.8);
  return (
    <Frame beat={2} data={{ shift: m.toFixed(2), diagonals: DIAGS.map((d) => d.join('/')).join(' '), lines: lines > 0 ? 1 : 0 }}
      headline={m < 1
        ? t(`row r_tile slides r_tile cells left: ${Math.round(m * 100)}% of the way`, `Hàng r_tile trượt sang trái r_tile ô: ${Math.round(m * 100)}% quãng đường`)
        : t('each tile column now lies on one anti-diagonal of the table', 'Mỗi cột của ô chia nằm trên một đường chéo phụ của bảng')}>
      <TableGrid />
      {Array.from({ length: W * W }, (_, i) => {
        const rt = Math.floor(i / W);
        const qt = i % W;
        const from = slotCell(SQ, TILE, rt, qt);
        const to = slotCell(SH, TILE, rt, qt);
        const x = cx(from.q) + (cx(to.q) - cx(from.q)) * m;
        return <TileCell key={i} x={x} y={cy(from.r)} label={String(rt)} look={lines > 0 ? 'done' : 'idle'} />;
      })}
      {lines > 0
        ? Array.from({ length: W }, (_, qt) => {
            const top = slotCell(SH, TILE, 0, qt);
            const bot = slotCell(SH, TILE, W - 1, qt);
            const x1 = cx(bot.q) + C / 2 - 26;
            const y1 = cy(bot.r) + C / 2 + 26;
            const x2 = cx(top.q) + C / 2 + 24;
            const y2 = cy(top.r) + C / 2 - 24;
            return (
              <g key={qt} opacity={lines}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--ink-3)" strokeWidth="1.3" strokeDasharray="4 3" />
                <text x={x2 + 3} y={y2 - 3} fontSize="11" fontWeight="600" style={{ fill: 'var(--ink-2)' }}>{qt}</text>
              </g>
            );
          })
        : null}
      <g>
        <text x={RX} y={Y0 + 4} fontSize="12" fontWeight="600">{t('the shear, factor −1', 'Biến đổi trượt với hệ số −1')}</text>
        <text x={RX} y={Y0 + 28} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{t('square: q = W·tile_col + q_tile + 1', 'Ô vuông: q = W·tile_col + q_tile + 1')}</text>
        <text x={RX} y={Y0 + 48} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{t('sheared: q = W·tile_col + q_tile − r_tile + 1', 'Sau khi trượt: q = W·tile_col + q_tile − r_tile + 1')}</text>
        {Array.from({ length: W }, (_, rt) => (
          <text key={rt} x={RX} y={Y0 + 82 + rt * 20} fontSize="12">
            {t(
              `row ${rt} (thread ${rt}): ${rt === 0 ? 'stays' : `${rt} cell${rt === 1 ? '' : 's'} left`}`,
              `hàng ${rt} (luồng ${rt}): ${rt === 0 ? 'giữ nguyên' : `dịch trái ${rt} ô`}`,
            )}
          </text>
        ))}
        <g opacity={lines}>
          <text x={RX} y={Y0 + 160} fontSize="12" fontWeight="600">{t('each tile column, one anti-diagonal:', 'Mỗi cột ứng với một đường chéo phụ:')}</text>
          {DIAGS.map((dg, qt) => (
            <text key={qt} x={RX} y={Y0 + 182 + qt * 19} fontSize="12" style={{ fill: 'var(--ink-2)' }}>{t(`tile column ${qt}: cells with r + q = ${dg.join(', ')}`, `cột ${qt}: các ô có r + q = ${dg.join(', ')}`)}</text>
          ))}
        </g>
      </g>
    </Frame>
  );
}

// ---------------------------------------------------------------- beat 3: the sheared tile runs

const FOCUS_T = 1; // the thread whose inputs are drawn

function inputsFor(k: number) {
  const c = cellAt(SH, TILE, k, FOCUS_T);
  return loadsOf(SH, c).map((ld) => {
    const pr = producerOf(SH, ld.r, ld.q);
    const same = !!pr && pr.tile.row === TILE.row && pr.tile.col === TILE.col;
    return { ...ld, earlier: same ? k - pr!.dTile : null };
  });
}
const NAME = { n: 'north', w: 'west', nw: 'north-west' } as const;
const NAME_VI = { n: 'trên', w: 'trái', nw: 'chéo trên trái' } as const;

function beat3(p: number, t: Translate) {
  const s = stepOf(p, BUSY_SH.length);
  const lit = activeThreads(SH, TILE, s).map((t) => cellAt(SH, TILE, s, t));
  const focus = cellAt(SH, TILE, s, FOCUS_T);
  const ins = inputsFor(s);
  const arrows = ramp(p, 0.05 + (s / 3) * 0.88 + 0.06, 0.05 + (s / 3) * 0.88 + 0.16);
  return (
    <Frame beat={3} data={{ step: s, busy: lit.length, steps: BUSY_SH.length, lit: lit.map((c) => `${c.r},${c.q}`).join(' '), inputs: ins.map((x) => `${x.name}:${x.from}:${x.earlier ?? 'launch'}`).join(' ') }}
      headline={t(`step ${s}: all ${lit.length} threads busy; ${W * W} cells take ${BUSY_SH.length} steps, 0 to ${BUSY_SH.length - 1}`, `Bước ${s}: cả ${lit.length} luồng đều bận. ${W * W} ô cần ${BUSY_SH.length} bước, từ 0 đến ${BUSY_SH.length - 1}.`)}>
      <TableGrid />
      {ins.filter((x) => x.from === 'global').map((x) => (
        <rect key={'g' + x.name} x={cx(x.q)} y={cy(x.r)} width={C - 2} height={C - 2} rx="2" fill="var(--global-wash)" stroke="var(--global)" strokeWidth="1.6" opacity={arrows} />
      ))}
      {Array.from({ length: W * W }, (_, i) => {
        const rt = Math.floor(i / W);
        const qt = i % W;
        const { r, q } = slotCell(SH, TILE, rt, qt);
        const look: CellLook = qt === s ? (rt === FOCUS_T ? 'focus' : 'hot') : qt < s ? (ins.some((x) => x.from === 'tile' && x.r === r && x.q === q) && arrows > 0 ? 'input' : 'done') : 'idle';
        return <TileCell key={i} x={cx(q)} y={cy(r)} label={String(rt)} look={look} />;
      })}
      {ins.map((x) => {
        // From the edge of the input cell to the edge of the focus cell.
        const dx = Math.sign(focus.q - x.q);
        const dy = Math.sign(focus.r - x.r);
        const ax = cx(x.q) + C / 2 - 1;
        const ay = cy(x.r) + C / 2 - 1;
        const bx = cx(focus.q) + C / 2 - 1;
        const by = cy(focus.r) + C / 2 - 1;
        const e = C / 2 - 3;
        return (
          <line key={'a' + x.name} x1={ax + dx * (e - 8)} y1={ay + dy * (e - 8)} x2={bx - dx * e} y2={by - dy * e}
            stroke={x.from === 'tile' ? 'var(--shared)' : 'var(--global)'} strokeWidth="2.4" opacity={arrows}
            markerEnd={`url(#shear-arrow-${x.from === 'tile' ? 's' : 'g'})`} />
        );
      })}
      <BusyBars busy={BUSY_SH} upto={s} title={t('threads per step, sheared tile', 'Số luồng mỗi bước sau khi trượt')} />
      <g opacity={arrows}>
        <text x={RX} y={Y0 + 164} fontSize="12" fontWeight="600">{t(`thread ${FOCUS_T} at step ${s}, cell (${focus.r}, ${focus.q}):`, `Luồng ${FOCUS_T} ở bước ${s}, ô (${focus.r}, ${focus.q}):`)}</text>
        {ins.map((x, i) => (
          <text key={x.name} x={RX} y={Y0 + 186 + i * 19} fontSize="12" data-input={x.name} style={{ fill: x.from === 'tile' ? 'var(--shared)' : 'var(--global)' }}>
            {t(NAME[x.name], NAME_VI[x.name])} ({x.r}, {x.q}): {x.earlier != null
              ? t(`this tile, ${x.earlier} step${x.earlier === 1 ? '' : 's'} earlier`, `cùng ô, sớm hơn ${x.earlier} bước`)
              : t('an earlier launch, global memory', 'lượt trước, bộ nhớ toàn cục')}
          </text>
        ))}
      </g>
    </Frame>
  );
}

// ---------------------------------------------------------------- beat 4: stored as a square

const F4 = { rt: 2, k: 2 };
const F4_LOADS = loadsOf(SH, cellAt(SH, TILE, F4.k, F4.rt));
const SQX = 470;
const SQY = 88;
const SC = 52;

function beat4(p: number, t: Translate) {
  const square = ramp(p, 0.08, 0.25);
  const shown = (['n', 'w', 'nw'] as const).filter((_, i) => p >= 0.35 + i * 0.15);
  const focus = slotCell(SH, TILE, F4.rt, F4.k);
  return (
    <Frame beat={4} data={{ focus: `${F4.rt},${F4.k}`, ...Object.fromEntries(F4_LOADS.map((l) => [l.name, l.slot ? l.slot.join(',') : 'global'])), shown: shown.join(' ') }}
      headline={t('stored column = step: north and west one column left, north-west two', 'Cột lưu bằng bước. Ô trên và ô trái lùi một cột, ô chéo trên trái lùi hai.')}>
      <TableGrid />
      {Array.from({ length: W * W }, (_, i) => {
        const rt = Math.floor(i / W);
        const qt = i % W;
        const { r, q } = slotCell(SH, TILE, rt, qt);
        const isFocus = rt === F4.rt && qt === F4.k;
        const isIn = F4_LOADS.some((l, j) => l.slot && l.slot[0] === rt && l.slot[1] === qt && shown.includes(l.name) && j >= 0);
        return <TileCell key={i} x={cx(q)} y={cy(r)} label={String(rt)} look={isFocus ? 'focus' : isIn ? 'input' : 'done'} />;
      })}
      <text x={cx(focus.q) + C / 2} y={cy(focus.r) + C + 14} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>({focus.r}, {focus.q})</text>
      <g opacity={square}>
        <text x={SQX} y={SQY - 34} fontSize="12" fontWeight="600" style={{ fill: 'var(--shared)' }}>{t('the tile in shared memory', 'Ô chia trong bộ nhớ dùng chung')}</text>
        {Array.from({ length: W }, (_, k) => (
          <text key={'h' + k} x={SQX + k * SC + SC / 2 - 1} y={SQY - 10} fontSize="10.5" textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>{t(`step ${k}`, `bước ${k}`)}</text>
        ))}
        {Array.from({ length: W }, (_, rt) => (
          <text key={'t' + rt} x={SQX - 8} y={SQY + rt * SC + SC / 2 + 4} fontSize="10.5" textAnchor="end" style={{ fill: 'var(--ink-2)' }}>{t(`thread ${rt}`, `luồng ${rt}`)}</text>
        ))}
        {Array.from({ length: W * W }, (_, i) => {
          const rt = Math.floor(i / W);
          const qt = i % W;
          const isFocus = rt === F4.rt && qt === F4.k;
          const ld = F4_LOADS.find((l) => l.slot && l.slot[0] === rt && l.slot[1] === qt && shown.includes(l.name));
          const { r, q } = slotCell(SH, TILE, rt, qt);
          return (
            <g key={i}>
              <TileCell x={SQX + qt * SC} y={SQY + rt * SC} size={SC} label={`${r},${q}`} look={isFocus ? 'focus' : ld ? 'input' : 'done'} />
              {ld ? <text x={SQX + qt * SC + 4} y={SQY + rt * SC + 12} fontSize="9.5" fontWeight="650" style={{ fill: 'var(--shared)' }}>{ld.name}</text> : null}
            </g>
          );
        })}
        {F4_LOADS.filter((l) => l.slot && shown.includes(l.name)).map((l) => {
          const [rt, qt] = l.slot!;
          const dc = F4.k - qt;
          const dr = F4.rt - rt;
          return (
            <text key={'o' + l.name} x={SQX} y={SQY + W * SC + 22 + ['n', 'w', 'nw'].indexOf(l.name) * 18} fontSize="12" data-offset={l.name}>
              load_{l.name}: {dr ? `r_tile − ${dr}, ` : t('same row, ', 'cùng hàng, ')}q_tile − {dc}
            </text>
          );
        })}
      </g>
    </Frame>
  );
}

// ---------------------------------------------------------------- beat 5: the whole table

const PC = 19; // a cell in beat 5
const PANELS: { g: Geometry; x: number; label: string; labelVi: string }[] = [
  { g: SQ, x: 44, label: 'square tiles', labelVi: 'Các ô vuông' },
  { g: SH, x: 392, label: 'sheared tiles', labelVi: 'Các ô sau biến đổi trượt' },
];
const PY = 46;
const NSQ = launches(SQ);
const NSH = launches(SH);

function Panel({ g, x, label, n }: { g: Geometry; x: number; label: string; n: number }) {
  const { t } = useLanguage();
  const L = g.Lseq + 1;
  const total = launches(g);
  const cur = Math.min(n, total - 1);
  const finished = n >= total;
  const plan = launchPlan(g, cur);
  const clip = `shear-clip-${g.scheme}`;
  const all = Array.from({ length: total }, (_, d) => launchPlan(g, d));
  const most = Math.max(...all.map((pl) => pl.tiles.length));
  return (
    <g data-panel={g.scheme} data-launch={finished ? total : cur + 1} data-total={total} data-tiles={finished ? 0 : plan.tiles.length} data-most={most}>
      <defs>
        <clipPath id={clip}>
          <rect x={x + PC} y={PY + PC} width={(L - 1) * PC} height={(L - 1) * PC} />
        </clipPath>
      </defs>
      <text x={x} y={PY - 12} fontSize="12.5" fontWeight="600">{label}</text>
      {Array.from({ length: L * L }, (_, i) => {
        const r = Math.floor(i / L);
        const q = i % L;
        const edge = r === 0 || q === 0;
        return <rect key={i} x={x + q * PC} y={PY + r * PC} width={PC - 1} height={PC - 1} fill={edge ? 'none' : 'var(--cell)'} stroke="var(--rule-soft)" strokeDasharray={edge ? '2 2' : undefined} />;
      })}
      <g clipPath={`url(#${clip})`}>
        {all.flatMap((pl) =>
          pl.tiles.map((t) => {
            const pts = tileOutline(g, t).map(([qx, ry]) => `${x + qx * PC},${PY + ry * PC}`).join(' ');
            const state = pl.d < cur || finished ? 'done' : pl.d === cur ? 'hot' : 'wait';
            return (
              <polygon key={`${t.row},${t.col}`} points={pts} data-tile={`${t.row},${t.col}`} data-state={state}
                fill={state === 'hot' ? 'var(--shared)' : state === 'done' ? 'var(--shared-wash)' : 'none'} fillOpacity={state === 'hot' ? 0.75 : 1}
                stroke="var(--ink)" strokeWidth="1.4" />
            );
          }),
        )}
      </g>
      <text x={x} y={PY + L * PC + 22} fontSize="12" data-count>
        {finished
          ? t(`done: ${total} launches, at most ${most} tiles in one`, `xong sau ${total} lượt, tối đa ${most} ô mỗi lượt`)
          : t(`launch ${cur + 1} of ${total}: ${plan.tiles.length} tile${plan.tiles.length === 1 ? '' : 's'}`, `lượt ${cur + 1}/${total}: ${plan.tiles.length} ô`)}
      </text>
      <g>
        {all.map((pl, d) => (
          <rect key={d} x={x + d * 22} y={PY + L * PC + 34 + (3 - pl.tiles.length) * 9} width={18} height={pl.tiles.length * 9}
            fill={d === cur && !finished ? 'var(--shared)' : d < cur || finished ? 'var(--shared-wash)' : 'none'} stroke="var(--shared)" />
        ))}
        <text x={x + total * 22 + 6} y={PY + L * PC + 58} fontSize="10.5" style={{ fill: 'var(--ink-2)' }}>{t('tiles per launch', 'ô mỗi lượt')}</text>
      </g>
    </g>
  );
}

function beat5(p: number, t: Translate) {
  const n = Math.floor(ramp(p, 0.06, 0.9) * (NSH + 0.999));
  return (
    <Frame beat={5} data={{ n }} headline={n < NSQ
      ? t('same table, same tiles, two schedules', 'Cùng kích thước bảng và ô chia, hai lịch khởi chạy')
      : n < NSH
        ? t(`square tiles are done after ${NSQ}; sheared tiles still need ${NSH - n} more`, `Ô vuông xong sau ${NSQ} lượt. Ô trượt cần thêm ${NSH - n} lượt.`)
        : t(`${NSQ} launches against ${NSH}: the shear's price outside the tile`, `Biến đổi trượt làm tăng số lượt khởi chạy từ ${NSQ} lên ${NSH}.`)}>
      {PANELS.map((pn) => <Panel key={pn.g.scheme} g={pn.g} x={pn.x} label={t(pn.label, pn.labelVi)} n={n} />)}
    </Frame>
  );
}

const beats = (t: Translate): Beat[] => [
  {
    clip: 'shear-1',
    label: 'A square tile',
    vietnamese: {
      label: 'Một ô vuông',
      caption: 'Đây là một ô vuông ba hàng ba cột. Số trong ô nhỏ là số luồng tính ô đó. Mỗi luồng phụ trách một hàng. Số ô sáng ở năm bước lần lượt là một, hai, ba, hai và một. Chín ô cần năm bước, và phần lớn các bước vẫn còn luồng rảnh.',
    },
    draw: (p) => beat1(p, t),
  },
  {
    clip: 'shear-2',
    label: 'Shear it',
    vietnamese: {
      label: 'Biến đổi trượt',
      caption: 'Bây giờ trượt từng hàng của ô. Hàng một dịch sang trái một ô, hàng hai dịch sang trái hai ô. Ô vuông thành hình bình hành. Mỗi cột của ô chia giờ nằm trên một đường chéo phụ của bảng. Số ô trượt sang trái bằng chỉ số hàng trong ô chia.',
    },
    draw: (p) => beat2(p, t),
  },
  {
    clip: 'shear-3',
    label: 'Every thread busy',
    vietnamese: {
      label: 'Mọi luồng đều bận',
      caption: 'Chạy lại ô vừa trượt. Mỗi bước ứng với một cột và cả ba luồng đều có việc. Bên trong ô chia, ô trên và ô trái xong sớm hơn một bước, còn ô chéo trên bên trái xong sớm hơn hai bước. Các đầu vào đều sẵn đúng lúc. Vẫn chín ô nhưng chỉ cần ba bước và không luồng nào rảnh.',
    },
    draw: (p) => beat3(p, t),
  },
  {
    clip: 'shear-4',
    label: 'Stored as a square',
    vietnamese: {
      label: 'Lưu dưới dạng ô vuông',
      caption: 'Bộ nhớ dùng chung vẫn lưu ô dưới dạng hình vuông. Cột đê chứa dữ liệu của bước đê. Vị trí đầu vào phía trên lùi một hàng và một cột. Vị trí đầu vào bên trái lùi một cột. Đầu vào chéo trên bên trái lùi một hàng và hai cột. Đó là các độ lệch trong hàm nạp.',
    },
    draw: (p) => beat4(p, t),
  },
  {
    clip: 'shear-5',
    label: 'The whole table',
    vietnamese: {
      label: 'Toàn bộ bảng',
      caption: 'Xem toàn bộ bảng chín hàng chín cột chia thành các ô cỡ ba nhân ba. Ô vuông cần năm lượt khởi chạy, mỗi lượt tối đa ba ô. Ô sau biến đổi trượt cần tám lượt, mỗi lượt nhiều nhất hai ô và có ô khuyết ở cả hai biên. Phép trượt giúp tăng lượng việc ở mỗi bước bên trong ô, đồng thời làm tăng số lượt khởi chạy cho toàn bảng.',
    },
    draw: (p) => beat5(p, t),
  },
];

export function ShearScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch16" title={t('Shearing a tile', 'Biến đổi trượt một ô chia')} beats={beats(t)} />;
}
