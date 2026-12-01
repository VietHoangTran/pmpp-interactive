import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { useLanguage } from '../../lib/language';
import {
  SCENE_G,
  SCENE_R,
  flagsAt,
  phaseAt,
  rows,
  sceneRuns,
  simulate,
  type Flag,
  type LookbackRun,
  type Phase,
} from '../../sim/lookback';

// "Waiting for the block before you" (section 11.9): six blocks on a device that holds three,
// doing an inter-block scan. Six beats, one narration clip each
// (content/ch11/narration/lookback-N.txt). Every timeline, flag and count drawn comes from
// sim/lookback.ts runs with fixed seeds (sceneRuns).
export const SCENE = sceneRuns();
/** The same claimed-index single lookback with 32 blocks, all resident: the chain the narration names. */
export const SCENE_WIDE = simulate({ G: 32, R: 32, order: 'index', seed: 6, index: 'counter', scheme: 'single', progress: 'started' });

const W = 720;
const H = 340;
const LX = 8; // row labels
const TX = 150; // timeline start
const TW = 400; // timeline width
const FX = 580; // flags column
const TOP = 46;
const RH = 28;
const T_MAX = 24;
const X = (t: number) => TX + (Math.min(t, T_MAX) / T_MAX) * TW;
const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

const FILL: Record<Phase, string> = {
  local: 'var(--ink-3)',
  look: 'var(--ink)',
  spin: 'url(#lb-spin)',
  barrier: 'url(#lb-spin)',
  scan: 'var(--ink)',
  finish: 'var(--ink-2)',
  starved: 'none',
};

function Defs() {
  return (
    <defs>
      <pattern id="lb-spin" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <rect width="6" height="6" fill="var(--global-wash)" />
        <line x1="0" y1="0" x2="0" y2="6" stroke="var(--global)" strokeWidth="2" />
      </pattern>
    </defs>
  );
}

function Legend({ y }: { y: number }) {
  const { t } = useLanguage();
  const items: [string, ReactNode][] = [
    [t('scanning its segment', 'quét đoạn riêng'), <rect key="a" width="14" height="10" fill="var(--ink-3)" opacity="0.6" />],
    [t('spinning on a flag', 'chờ cờ'), <rect key="b" width="14" height="10" fill="url(#lb-spin)" />],
    [t('looking back, adding', 'tra ngược và cộng'), <rect key="c" width="14" height="10" fill="var(--ink)" />],
    [t('adding and storing', 'cộng rồi ghi'), <rect key="d" width="14" height="10" fill="var(--ink-2)" />],
    [t('resident, not run', 'chiếm chỗ, chưa chạy'), <rect key="e" width="14" height="10" fill="none" stroke="var(--fail)" strokeDasharray="3 2" />],
  ];
  // Five items in one row from the left edge: about 5.3 px a character at this size.
  let x = LX;
  return (
    <g>
      {items.map(([label, sw]) => {
        const g = (
          <g key={label} transform={`translate(${x} ${y})`}>
            {sw}
            <text x={18} y={9} fontSize="10" style={{ fill: 'var(--ink-2)' }}>{label}</text>
          </g>
        );
        x += 18 + label.length * 5.3 + 22;
        return g;
      })}
    </g>
  );
}

interface StageProps {
  run: LookbackRun;
  /** Time shown, in rounds. */
  t: number;
  headline?: ReactNode;
  lines?: ReactNode[];
  /** Draw the chain of scanned sums (dependency links) up to time t. */
  chain?: boolean;
  /** Highlight the message passing between block 0 and block 1 (part 2). */
  message?: number;
  banner?: { text: string; tone: 'fail' | 'ok' } | null;
}

function Stage({ run, t, headline, lines = [], chain, message = 0, banner }: StageProps) {
  const { t: tr } = useLanguage();
  const rs = rows(run);
  const flags = flagsAt(run, Math.floor(t));
  const counter = run.config.index === 'counter';
  const resident = run.blocks.filter((b) => b.start != null && b.start <= t && (b.end == null || b.end > t)).length;
  const rowY = (hw: number) => TOP + rs.findIndex((b) => b.hw === hw) * RH;
  const rowOfIdx = (idx: number) => rs.find((b) => b.idx === idx);
  const indexSource = counter ? tr('claimed from a counter', 'lấy từ bộ đếm') : tr('from blockIdx.x', 'từ blockIdx.x');
  const scheme = run.config.scheme === 'decoupled' ? tr('decoupled lookback', 'tra ngược tách rời') : tr('single lookback', 'tra ngược một bước');
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={tr('Blocks of a single-pass scan waiting for each other', 'Các khối chờ nhau trong phép quét một lượt')} style={{ width: '100%', maxWidth: W, display: 'block' }}>
      <Defs />
      <text x={LX} y={16} fontSize="12" fontWeight="600">
        {tr(`${run.config.G} blocks, ${run.config.R} slots; index ${indexSource}; ${scheme}`, `${run.config.G} khối, ${run.config.R} chỗ chạy · chỉ số ${indexSource} · ${scheme}`)}
      </text>
      <text x={TX} y={34} fontSize="10.5" style={{ fill: 'var(--ink-2)' }} data-resident={resident}>
        {tr(`round ${Math.floor(t)} · resident ${resident} of ${run.config.R}`, `vòng ${Math.floor(t)} · đang chiếm ${resident}/${run.config.R} chỗ`)}
      </text>
      <text x={FX} y={34} fontSize="10.5" fontWeight="600" style={{ fill: 'var(--global)' }}>{tr('flags (global memory)', 'cờ (bộ nhớ toàn cục)')}</text>
      {[0, 6, 12, 18, 24].map((r) => (
        <g key={r}>
          <line x1={X(r)} x2={X(r)} y1={TOP - 4} y2={TOP + rs.length * RH - 4} stroke="var(--rule-soft)" />
          <text x={X(r)} y={TOP + rs.length * RH + 8} fontSize="9.5" textAnchor="middle" style={{ fill: 'var(--ink-3)' }}>{r}</text>
        </g>
      ))}
      {rs.map((b, k) => {
        const y = TOP + k * RH;
        const now = phaseAt(b, Math.floor(t));
        const waiting = b.start == null || b.start > t;
        const queued = tr(' (queued)', ' (đang đợi)');
        return (
          <g key={b.hw} data-row={b.hw} data-idx={b.idx ?? ''} data-phase={now}>
            <text x={LX} y={y + 15} fontSize="11">
              {!counter
                ? tr(`block ${b.hw}`, `khối ${b.hw}`) + (waiting ? queued : '')
                : waiting ? `blockIdx ${b.hw}${queued}` : tr(`index ${b.idx} · blockIdx ${b.hw}`, `chỉ số ${b.idx} · blockIdx ${b.hw}`)}
            </text>
            {waiting ? (
              <rect x={TX} y={y + 4} width={TW} height={RH - 10} rx="2" fill="none" stroke="var(--rule)" strokeDasharray="3 3" />
            ) : null}
            {b.spans.filter((s) => s.from < t).map((s, i) => {
              const x0 = X(s.from);
              const x1 = X(Math.min(s.to, t));
              return s.phase === 'starved' ? (
                <rect key={i} x={x0} y={y + 4} width={Math.max(0.5, x1 - x0)} height={RH - 10} fill="none" stroke="var(--fail)" strokeDasharray="3 2" />
              ) : (
                <rect key={i} x={x0} y={y + 4} width={Math.max(0.5, x1 - x0)} height={RH - 10}
                  fill={FILL[s.phase]} opacity={s.phase === 'local' ? 0.6 : 1} />
              );
            })}
            {b.end != null && b.end <= t ? (
              <text x={X(b.end) + 4} y={y + 15} fontSize="10.5" style={{ fill: 'var(--ok)' }}>{tr('done', 'xong')}</text>
            ) : null}
          </g>
        );
      })}
      {/* the flags, one per index */}
      {flags.map((f: Flag, i) => {
        const y = TOP + i * RH;
        return (
          <g key={i} data-flag={i} data-state={f}>
            <rect x={FX} y={y + 4} width={18} height={RH - 10} rx="2" fill={f === 'inclusive' ? 'var(--global)' : f === 'own' ? 'var(--global-wash)' : 'var(--cell)'} stroke="var(--global)" />
            <text x={FX + 24} y={y + 15} fontSize="10" style={{ fill: 'var(--ink-2)' }}>
              {i}: {f === 'inclusive' ? tr('prefix ready', 'đã có tiền tố') : f === 'own' ? tr('own total', 'tổng riêng') : '—'}
            </text>
          </g>
        );
      })}
      {/* chain links: from the block whose scanned sum was used to the block that used it */}
      {chain
        ? rs.flatMap((b) => {
            if (b.dep == null || b.idx == null) return [];
            const pub = run.events.find((e) => e.kind === 'inclusive' && e.idx === b.dep);
            const mine = run.events.find((e) => e.kind === 'inclusive' && e.idx === b.idx);
            const from = rowOfIdx(b.dep);
            if (!pub || !mine || !from || mine.t > t) return [];
            return [
              <line key={'c' + b.hw} data-link={`${b.dep}-${b.idx}`} x1={X(pub.t)} y1={rowY(from.hw) + RH - 6} x2={X(mine.t - 0.5)} y2={rowY(b.hw) + 4}
                stroke="var(--global)" strokeWidth="1.8" markerEnd="none" />,
            ];
          })
        : null}
      {message > 0 ? (
        <g opacity={message}>
          {(() => {
            const b0 = rowOfIdx(0)!;
            const b1 = rowOfIdx(1)!;
            const pub = run.events.find((e) => e.kind === 'inclusive' && e.idx === 0)!;
            return (
              <g data-message="0-1">
                <line x1={X(pub.t)} y1={rowY(b0.hw) + RH / 2} x2={FX - 4} y2={TOP + RH / 2} stroke="var(--global)" strokeDasharray="3 2" />
                <line x1={FX - 4} y1={TOP + RH / 2} x2={X(pub.t + 0.5)} y2={rowY(b1.hw) + RH / 2} stroke="var(--global)" strokeWidth="1.8" />
                <text x={X(pub.t) + 6} y={rowY(b0.hw) - 1} fontSize="10">{tr('store sum, then release the flag', 'ghi tổng rồi đặt cờ bằng release')}</text>
                <text x={X(pub.t + 1) + 6} y={rowY(b1.hw) + RH + 6} fontSize="10">{tr('acquire the flag, then read the sum', 'đọc cờ bằng acquire rồi đọc tổng')}</text>
              </g>
            );
          })()}
        </g>
      ) : null}
      <line x1={X(t)} x2={X(t)} y1={TOP - 8} y2={TOP + rs.length * RH - 2} stroke="var(--ink)" strokeWidth="1.2" />
      <Legend y={TOP + rs.length * RH + 16} />
      {banner ? (
        <g data-banner={banner.tone}>
          <rect x={TX} y={TOP + rs.length * RH + 34} width={TW} height={24} rx="3" fill={banner.tone === 'fail' ? 'var(--fail)' : 'var(--ok)'} />
          <text x={TX + TW / 2} y={TOP + rs.length * RH + 50} fontSize="12" textAnchor="middle" fontWeight="600" style={{ fill: 'var(--page)' }}>{banner.text}</text>
        </g>
      ) : null}
      {headline ? <text x={LX} y={H - 40} fontSize="13" fontWeight="600" data-headline>{headline}</text> : null}
      {lines.map((l, i) => (
        <text key={i} x={LX} y={H - 22 + i * 15} fontSize="11" style={{ fill: 'var(--ink-2)' }} data-line={i}>{l}</text>
      ))}
    </svg>
  );
}

const S = SCENE.single;
const firstPublish = S.events.find((e) => e.kind === 'inclusive' && e.idx === 0)!.t;
const b1 = S.blocks.find((b) => b.idx === 1)!;
const b1Read = b1.spans.find((s) => s.phase === 'look')!.from;

const beats = (t: ReturnType<typeof useLanguage>['t']): Beat[] => [
  {
    clip: 'lookback-1',
    label: 'Six blocks, three slots',
    vietnamese: {
      label: 'Sáu khối, ba chỗ chạy',
      caption: 'Ta có sáu khối và một thiết bị chỉ chứa được ba khối cùng lúc. Mỗi khối quét đoạn mảng của mình. Trước khi hoàn thành, nó cần thêm một số: tổng của tất cả các đoạn đứng trước. Những khối còn lại xếp hàng cho đến khi có chỗ trống.',
    },
    draw: (p) => (
      <Stage run={S} t={ramp(p, 0.05, 0.95) * (firstPublish - 2)}
        headline={t(`${SCENE_G} blocks, ${SCENE_R} slots: the first ${SCENE_R} start, the rest queue`, `${SCENE_G} khối, ${SCENE_R} chỗ chạy: ${SCENE_R} khối đầu bắt đầu, các khối còn lại xếp hàng`)}
        lines={[t('Each block scans its segment; then it needs the total of every segment before it.', 'Mỗi khối quét đoạn của mình rồi cần tổng của tất cả các đoạn đứng trước.')]} />
    ),
  },
  {
    clip: 'lookback-2',
    label: 'One flag',
    vietnamese: {
      label: 'Một cờ báo',
      caption: 'Với cách tra ngược một bước, các khối lấy chỉ số không, một và hai từ bộ đếm theo thứ tự bắt đầu. Khối một quét xong đoạn của mình trước khối không và liên tục kiểm tra cờ của khối không. Khối không ghi tổng rồi đặt cờ bằng release. Khối một đọc cờ bằng acquire và sau đó mới đọc tổng.',
    },
    draw: (p) => {
      const time = firstPublish - 2 + ramp(p, 0.05, 0.85) * (b1Read + 2 - (firstPublish - 2));
      return (
        <Stage run={S} t={time} message={time >= firstPublish ? 1 : 0}
          headline={t("indices 0, 1, 2 claimed in start order; index 1 spins on index 0's flag", 'Chỉ số 0, 1, 2 theo thứ tự bắt đầu. Khối 1 liên tục kiểm tra cờ của khối 0.')}
          lines={[t(`index 1 spins ${b1.wait} round${b1.wait === 1 ? '' : 's'}; it reads the sum only after the flag is set`, `Khối 1 chờ ${b1.wait} vòng và chỉ đọc tổng sau khi cờ đã được đặt.`)]} />
      );
    },
  },
  {
    clip: 'lookback-3',
    label: 'The chain',
    vietnamese: {
      label: 'Chuỗi phụ thuộc',
      caption: 'Bây giờ cứ để phép quét chạy. Mỗi khối đợi khối liền trước, nên các tổng tiền tố lan qua từng khối một. Sáu khối tạo thành chuỗi năm liên kết. Nếu cả ba mươi hai khối cùng có mặt trên thiết bị, chuỗi có ba mươi mốt liên kết và khối cuối phải chờ tất cả.',
    },
    draw: (p) => {
      const time = b1Read + 2 + ramp(p, 0.02, 0.7) * (S.time - b1Read - 2);
      return (
        <Stage run={S} t={time} chain
          headline={t(`a chain of ${S.criticalPath} links for ${SCENE_G} blocks`, `Chuỗi ${S.criticalPath} liên kết cho ${SCENE_G} khối`)}
          lines={[p > 0.72
            ? t(`with ${SCENE_WIDE.config.G} blocks all resident: ${SCENE_WIDE.criticalPath} links, finished after ${SCENE_WIDE.time} rounds`, `Nếu cả ${SCENE_WIDE.config.G} khối cùng chiếm chỗ: ${SCENE_WIDE.criticalPath} liên kết, xong sau ${SCENE_WIDE.time} vòng`)
            : t(`finished after ${S.time} rounds; ${S.waitTotal} rounds spent spinning in all`, `Xong sau ${S.time} vòng. Cộng dồn ${S.waitTotal} vòng chờ cờ.`)]} />
      );
    },
  },
  {
    clip: 'lookback-4',
    label: 'Without the counter',
    vietnamese: {
      label: 'Bỏ bộ đếm',
      caption: 'Bây giờ bỏ bộ đếm và dùng chỉ số phần cứng. Giả sử bộ lập lịch chạy các khối ba, bốn và năm trước. Khối ba chờ khối hai, vốn chưa bắt đầu. Khối bốn và khối năm chờ các khối cũng đang chờ. Vì không khối nào hoàn thành để nhường chỗ, thiết bị rơi vào bế tắc.',
    },
    draw: (p) => {
      const D = SCENE.deadlock;
      return (
        <Stage run={D} t={ramp(p, 0.05, 0.75) * (D.time + 1)}
          banner={p > 0.78 ? { text: t('deadlock: every resident block spins, no slot can free', 'Bế tắc: mọi khối đang chiếm chỗ đều chờ'), tone: 'fail' } : null}
          headline={t(`the scheduler starts blocks ${D.dispatch.slice(0, SCENE_R).join(', ')} first`, `Bộ lập lịch cho các khối ${D.dispatch.slice(0, SCENE_R).join(', ')} bắt đầu trước`)}
          lines={[D.stuck.map((s) => t(`${s.idx} waits on ${s.on}`, `${s.idx} chờ ${s.on}`) + (s.onStarted ? '' : t(' (not started)', ' (chưa bắt đầu)'))).join(' · ')]} />
      );
    },
  },
  {
    clip: 'lookback-5',
    label: 'Decoupled',
    vietnamese: {
      label: 'Tra ngược tách rời',
      caption: 'Trong cách tra ngược tách rời, mỗi khối công bố tổng riêng ngay khi quét xong đoạn của mình. Khối đang chờ đi ngược qua các khối trước và cộng các tổng riêng, cho đến khi gặp một khối đã có tổng tiền tố đầy đủ. Ở đây số vòng chờ giảm từ năm xuống một, đổi lại phải thêm bốn phép cộng.',
    },
    draw: (p) => {
      const D = SCENE.decoupled;
      return (
        <Stage run={D} t={ramp(p, 0.03, 0.75) * D.time} chain
          headline={t(`spinning: ${S.waitTotal} rounds single, ${D.waitTotal} decoupled; ${D.repeated} extra additions`, `Số vòng chờ từ ${S.waitTotal} xuống ${D.waitTotal}, thêm ${D.repeated} phép cộng`)}
          lines={[t(`chain ${S.criticalPath} links single, ${D.criticalPath} decoupled; finished after ${S.time} rounds single, ${D.time} decoupled`, `Chuỗi từ ${S.criticalPath} còn ${D.criticalPath} liên kết. Tổng thời gian từ ${S.time} còn ${D.time} vòng.`)]} />
      );
    },
  },
  {
    clip: 'lookback-6',
    label: 'Who promises progress',
    vietnamese: {
      label: 'Bảo đảm tiến triển',
      caption: 'CUDA ghi rõ khối đã bắt đầu sẽ tiếp tục tiến triển, nên việc chờ khối đã lấy chỉ số trước sẽ kết thúc. Tài liệu AMD không nêu bảo đảm đó, nên ở đây HIP vẫn chưa được xác minh. Metal cũng không có bảo đảm này. Một kỹ sư Apple cho biết giả định đó là hành vi không xác định. Vì vậy Metal chạy phép quét bằng các lượt dispatch riêng, lần lượt nối tiếp nhau.',
    },
    draw: (p) => {
      const M = SCENE.metal;
      return (
        <Stage run={M} t={ramp(p, 0.05, 0.6) * (M.time + 1)}
          banner={p > 0.62 ? { text: t('no progress guarantee: the waiter runs, the block it waits for does not', 'Khối chờ chạy, khối mà nó đợi không tiến triển'), tone: 'fail' } : null}
          headline={t('CUDA documents progress for a started block; AMD and Metal do not', 'CUDA bảo đảm khối đã bắt đầu tiếp tục chạy. AMD và Metal chưa nêu bảo đảm đó.')}
          lines={[t('CUDA: claimed index is safe · HIP: unverified · Metal: unsafe, use separate dispatches', 'CUDA: lấy chỉ số an toàn · HIP: chưa xác minh · Metal: dùng các lượt dispatch riêng')]} />
      );
    },
  },
];

export function LookbackScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch11" title={t('Waiting for the block before you', 'Chờ khối đứng trước')} beats={beats(t)} />;
}
