import { useLanguage } from '../../lib/language';
import { useBackendText } from './backendLanguage';
import type { ReactNode } from 'react';
import { Scene, type Beat } from '../../components/Scene';
import { ENTRY_POINTS, METAL_NORM_NAMES, ONE_CALL, PROJECT_NAME, cell, fuseGraph, metalNormName } from '../../sim/backendmap';

// "One RMSNorm call, three codebases": the start of a Llama layer in llama.cpp's graph, the CUDA
// fusion pass consuming RMS_NORM and MUL before the switch, the fused kernel in norm.cu, the
// Metal switch and the name string, the host_name instantiation it matches, and the rule.
// Every label is drawn from sim/backendmap.ts (ONE_CALL, fuseGraph, metalNormName,
// METAL_NORM_NAMES, ENTRY_POINTS, the RMSNorm cells). Six beats, one narration clip each
// (content/x3/narration/one-call-N.txt).

const G = ONE_CALL.graph;
const FUSED = fuseGraph(G, true);
const PLAIN = fuseGraph(G, false);
const RMS = G.indexOf('RMS_NORM');
const METAL = metalNormName(G, RMS);
const HIP_TAGS = cell('rmsnorm', 'llama.cpp', 'hip').tags;

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const ramp = (p: number, a: number, b: number) => clamp((p - a) / (b - a));

const NW = 128, NH = 34, NX = 24, NY = 34, GAP = 18; // graph nodes
const nodeX = (i: number) => NX + i * (NW + GAP);

function Node({ i, show = 1, hot = false, gone = false }: { i: number; show?: number; hot?: boolean; gone?: boolean }) {
  return (
    <g opacity={show * (gone ? 0.25 : 1)}>
      <rect x={nodeX(i)} y={NY} width={NW} height={NH} rx="3" fill={hot ? 'var(--ink)' : 'var(--cell)'} stroke="var(--ink)" strokeWidth={hot ? 1.5 : 1} />
      <text x={nodeX(i) + NW / 2} y={NY + 21} fontSize="11.5" textAnchor="middle" style={{ fill: hot ? 'var(--page)' : 'var(--ink)' }}>
        GGML_OP_{G[i]}
      </text>
      {i < G.length - 1 ? <line x1={nodeX(i) + NW} y1={NY + NH / 2} x2={nodeX(i + 1)} y2={NY + NH / 2} stroke="var(--ink-3)" /> : null}
    </g>
  );
}

function Box({ x, y, w, h = 30, text, sub, dim = false, strong = false, op = 1 }: {
  x: number; y: number; w: number; h?: number; text: ReactNode; sub?: ReactNode; dim?: boolean; strong?: boolean; op?: number;
}) {
  return (
    <g opacity={op}>
      <rect x={x} y={y} width={w} height={h} rx="3" fill="var(--page)" stroke={dim ? 'var(--ink-3)' : 'var(--ink)'} strokeWidth={strong ? 2 : 1}
        strokeDasharray={dim ? '4 3' : undefined} />
      <text x={x + 10} y={y + (sub ? 13 : h / 2 + 4)} fontSize="11.5" style={{ fill: dim ? 'var(--ink-3)' : 'var(--ink)' }}
        textDecoration={dim ? 'line-through' : undefined}>{text}</text>
      {sub ? <text x={x + 10} y={y + 26} fontSize="10.5" style={{ fill: 'var(--ink-2)' }}>{sub}</text> : null}
    </g>
  );
}

function Frame({ children, headline }: { children: ReactNode; headline?: ReactNode }) {
  return (
    <svg viewBox="0 0 720 330" role="img" aria-label="Animation of one RMSNorm call through llama.cpp's CUDA and Metal backends"
      style={{ width: '100%', maxWidth: 720, display: 'block' }}>
      {children}
      {headline ? <text x={24} y={318} fontSize="13" fontWeight="600">{headline}</text> : null}
    </svg>
  );
}

const fusedCall = FUSED.find((d) => d.fused)!;
const plainRms = PLAIN.find((d) => d.nodes[0] === RMS)!;

const makeBeats = (t: ReturnType<typeof useLanguage>['t'], backendText: ReturnType<typeof useBackendText>): Beat[] => [
  {
    clip: 'one-call-1',
    label: 'The graph',
    vietnamese: { label: 'Đồ thị phép toán', caption: 'Đây là phần đầu của một lớp Llama trong llama.cpp. Sau khi tra embedding là nút RMSNorm, phép nhân với trọng số của lớp chuẩn hóa, rồi phép nhân ma trận đầu tiên. Mỗi nút mới chỉ là một mã phép toán trong đồ thị. Chưa có nút nào chạy.' },
    draw: (p) => (
      <Frame headline={t('a graph of op numbers; nothing has run yet', 'Đồ thị các mã phép toán, chưa có nút nào chạy')}>
        <text x={NX} y={22} fontSize="12" fontWeight="600">llama.cpp graph (start of a Llama layer)</text>
        {G.map((_, i) => <Node key={i} i={i} show={ramp(p, i * 0.15, i * 0.15 + 0.15)} hot={p > 0.7 && (i === RMS || i === RMS + 1)} />)}
        <text x={nodeX(RMS)} y={NY + NH + 22} fontSize="11" opacity={ramp(p, 0.7, 0.85)} style={{ fill: 'var(--ink-2)' }}>
          the norm, then a multiply by its weight
        </text>
      </Frame>
    ),
  },
  {
    clip: 'one-call-2',
    label: 'Fusion pass',
    vietnamese: { label: 'Lượt hợp nhất', caption: 'Trên CUDA, lượt hợp nhất đọc đồ thị trước khâu điều phối. Khi thấy RMSNorm đứng ngay trước phép nhân, nó thay cả hai nút bằng một lời gọi hợp nhất. Hàm RMSNorm thường mà bạn thấy đầu tiên trong switch vì thế không chạy. Có thể tắt hợp nhất bằng biến môi trường.' },
    draw: (p) => {
      const scan = Math.min(G.length - 1, Math.floor(ramp(p, 0, 0.45) * G.length));
      const matched = p >= 0.45;
      const merge = ramp(p, 0.5, 0.7);
      return (
        <Frame headline={matched ? t(`${fusedCall.call} consumes two nodes; ${plainRms.call} is never reached`, `${fusedCall.call} xử lý 2 nút, bỏ qua lời gọi thường`) : t('the CUDA backend scans the graph before its switch', 'Backend CUDA quét đồ thị trước switch')}>
          <text x={NX} y={22} fontSize="12" fontWeight="600">CUDA: fusion pass, then ggml_cuda_compute_forward</text>
          {G.map((_, i) => <Node key={i} i={i} hot={!matched && i === scan} gone={matched && fusedCall.nodes.includes(i) && merge >= 1} />)}
          {matched ? (
            <g opacity={merge}>
              <rect x={nodeX(RMS) - 4} y={NY - 4} width={2 * NW + GAP + 8} height={NH + 8} rx="4" fill="none" stroke="var(--ok)" strokeWidth="2" />
              <Box x={nodeX(RMS)} y={NY + NH + 22} w={2 * NW + GAP} text={fusedCall.call} sub={t('ggml_cuda_can_fuse matched RMS_NORM, MUL', 'ggml_cuda_can_fuse tìm thấy RMS_NORM và MUL')} strong />
            </g>
          ) : null}
          <Box x={NX} y={170} w={430} h={44} op={ramp(p, 0.55, 0.8)} dim={matched}
            text={`switch (dst->op), case GGML_OP_RMS_NORM: ${plainRms.call}`} sub={undefined} />
          <text x={NX + 440} y={196} fontSize="11" opacity={ramp(p, 0.75, 0.9)} style={{ fill: 'var(--ink-2)' }}>not reached while fusion is on</text>
          <text x={NX} y={250} fontSize="11" opacity={ramp(p, 0.85, 1)} style={{ fill: 'var(--ink-2)' }}>GGML_CUDA_DISABLE_FUSION turns the pass off</text>
        </Frame>
      );
    },
  },
  {
    clip: 'one-call-3',
    label: 'norm.cu',
    vietnamese: { label: 'Kernel trong norm.cu', caption: 'Lời gọi hợp nhất chạy kernel trong tệp norm chấm xê u. Mỗi khối nhận một hàng. Từng luồng tính tổng bình phương trên phần tử của mình. Khối gộp các tổng riêng theo hai giai đoạn như ở chương mười. Sau đó mỗi luồng nhân các phần tử của mình với hệ số. Bản HIP biên dịch chính tệp này.' },
    draw: (p) => {
      const rows = 4;
      const lanes = 8;
      const stage1 = ramp(p, 0.15, 0.45);
      const stage2 = ramp(p, 0.45, 0.7);
      return (
        <Frame headline={p > 0.8 ? `HIP: ${HIP_TAGS.includes('same source as CUDA') ? t('the same file, compiled as HIP', 'cùng tệp được biên dịch dưới dạng HIP') : ''}` : t('one block per row, a two-stage sum of squares', 'Mỗi khối một hàng, tính tổng bình phương qua hai giai đoạn')}>
          <Box x={NX} y={14} w={420} text={t(`${ONE_CALL.cudaKernel.file}: ${ONE_CALL.cudaKernel.kernel}, lines ${ONE_CALL.cudaKernel.lines[0]} to ${ONE_CALL.cudaKernel.lines[1]}`, `${ONE_CALL.cudaKernel.file}: ${ONE_CALL.cudaKernel.kernel}, dòng ${ONE_CALL.cudaKernel.lines[0]} đến ${ONE_CALL.cudaKernel.lines[1]}`)} strong />
          {Array.from({ length: rows }, (_, r) => (
            <g key={r}>
              <text x={NX} y={78 + r * 50} fontSize="11" style={{ fill: 'var(--ink-2)' }}>block {r}</text>
              {Array.from({ length: lanes * 2 }, (_, c) => (
                <rect key={c} x={NX + 52 + c * 14} y={66 + r * 50} width={12} height={14} rx="1" fill="var(--global-wash)" stroke="var(--global)" strokeWidth="0.6" />
              ))}
              <g opacity={stage1}>
                {Array.from({ length: 4 }, (_, k) => (
                  <rect key={k} x={NX + 300 + k * 18} y={66 + r * 50} width={14} height={14} rx="1" fill="var(--reg-wash)" stroke="var(--reg)" />
                ))}
              </g>
              <g opacity={stage2}>
                <rect x={NX + 390} y={66 + r * 50} width={14} height={14} rx="1" fill="var(--shared-wash)" stroke="var(--shared)" />
                <text x={NX + 412} y={77 + r * 50} fontSize="11">scale = rsqrt(mean + eps)</text>
              </g>
            </g>
          ))}
          <text x={NX + 52} y={58} fontSize="10.5" style={{ fill: 'var(--global)' }}>row in global memory</text>
          <text x={NX + 300} y={58} fontSize="10.5" opacity={stage1} style={{ fill: 'var(--reg)' }}>partial sums</text>
          <text x={NX + 390} y={58} fontSize="10.5" opacity={stage2} style={{ fill: 'var(--shared)' }}>shared</text>
          <g opacity={ramp(p, 0.8, 0.95)}>
            <rect x={530} y={14} width={166} height={30} rx="3" fill="var(--ok-wash)" stroke="var(--ok)" />
            <text x={540} y={33} fontSize="11.5">{backendText(HIP_TAGS[0])}</text>
          </g>
        </Frame>
      );
    },
  },
  {
    clip: 'one-call-4',
    label: 'Metal switch',
    vietnamese: { label: 'Switch trên Metal', caption: 'Metal có switch riêng trên cùng các mã phép toán. Nhánh RMSNorm gọi hàm chuẩn hóa. Hàm báo đã xử lý hai nút, gồm chuẩn hóa và nhân trọng số. Tiếp theo, host lấy pipeline bằng một chuỗi tên gồm kernel, RMS norm, mul và F ba mươi hai.' },
    draw: (p) => {
      const typed = METAL.name.slice(0, Math.round(ramp(p, 0.55, 0.9) * METAL.name.length));
      return (
        <Frame headline={p > 0.9 ? t(`n_fuse = ${METAL.consumed}; the pipeline is asked for by name`, `n_fuse = ${METAL.consumed}. Tra pipeline theo tên`) : t('Metal: its own switch over the same op numbers', 'Metal dùng switch riêng trên cùng mã phép toán')}>
          <text x={NX} y={22} fontSize="12" fontWeight="600">Metal: {ONE_CALL.metalSwitch.fn} ({t('line', 'dòng')} {ONE_CALL.metalSwitch.line})</text>
          {G.map((_, i) => <Node key={i} i={i} hot={p > 0.3 && i >= RMS && i < RMS + METAL.consumed} />)}
          <Box x={NX} y={110} w={430} op={ramp(p, 0.1, 0.3)} text={t(`case GGML_OP_RMS_NORM (line ${ONE_CALL.metalSwitch.caseLine}): ${ONE_CALL.metalSwitch.host}`, `case GGML_OP_RMS_NORM (dòng ${ONE_CALL.metalSwitch.caseLine}): ${ONE_CALL.metalSwitch.host}`)}
            sub={p > 0.35 ? t(`consumed ${METAL.consumed} nodes: RMS_NORM, MUL`, `Xử lý ${METAL.consumed} nút: RMS_NORM, MUL`) : undefined} h={40} />
          <g opacity={ramp(p, 0.5, 0.6)}>
            <text x={NX} y={190} fontSize="11" style={{ fill: 'var(--ink-2)' }}>pipeline name, as a string</text>
            <rect x={NX} y={198} width={330} height={34} rx="3" fill="var(--cell)" stroke="var(--ink)" />
            <text x={NX + 12} y={220} fontSize="14" className="mono" style={{ fontFamily: 'ui-monospace, monospace' }}>"{typed}"</text>
          </g>
        </Frame>
      );
    },
  },
  {
    clip: 'one-call-5',
    label: 'host_name',
    vietnamese: { label: 'Tên kernel trong host_name', caption: 'Chuỗi đó xuất hiện trên một dòng trong tệp norm chấm Metal. Thuộc tính host name gán tên cho bản khởi tạo template chuẩn hóa cấp hợp nhất hai. Host tra kernel theo tên này. Vì thế, hãy tìm chuỗi đó trong các tệp Metal.' },
    draw: (p) => {
      const sweep = Math.min(METAL_NORM_NAMES.length - 1, Math.floor(ramp(p, 0.1, 0.55) * METAL_NORM_NAMES.length));
      const found = p >= 0.55;
      return (
        <Frame headline={found ? t(`found by name: ${ONE_CALL.metalTemplate} with F = ${METAL.F}`, `Tìm theo tên: ${ONE_CALL.metalTemplate} với F = ${METAL.F}`) : t('search the .metal files for the string', 'Tìm chuỗi tên trong các tệp .metal')}>
          <text x={NX} y={22} fontSize="12" fontWeight="600">norm.metal, the float instantiations (lines 178 to 185)</text>
          <rect x={NX} y={34} width={330} height={28} rx="3" fill="var(--cell)" stroke="var(--ink)" />
          <text x={NX + 12} y={53} fontSize="13" style={{ fontFamily: 'ui-monospace, monospace' }}>"{METAL.name}"</text>
          {METAL_NORM_NAMES.map((m, k) => {
            const hit = found && m.name === METAL.name;
            const looking = !found && k === sweep;
            return (
              <g key={m.name}>
                <rect x={NX} y={86 + k * 50} width={672} height={38} rx="3" fill={hit ? 'var(--ok-wash)' : 'var(--page)'}
                  stroke={hit ? 'var(--ok)' : looking ? 'var(--ink)' : 'var(--rule)'} strokeWidth={hit ? 2 : 1} />
                <text x={NX + 10} y={109 + k * 50} fontSize="11.5" style={{ fontFamily: 'ui-monospace, monospace' }}>
                  template [[host_name("{m.name}")]] … {ONE_CALL.metalTemplate}&lt;float, {m.F}&gt;;
                </text>
              </g>
            );
          })}
        </Frame>
      );
    },
  },
  {
    clip: 'one-call-6',
    label: 'The rule',
    vietnamese: { label: 'Cách tìm kernel', caption: 'Cả ba dự án đều có một nơi chuyển phép toán thành lời gọi backend. Với llama.cpp, đó là switch. Với MLX, đó là phương thức eval GPU. Với PyTorch, đó là bảng điều phối. Từ đó, lần theo một tên hàm. Trên Metal, hãy lần theo chuỗi mà host ghép. Ba bước này đưa bạn đến các phép toán trong chuyên đề.' },
    draw: (p) => (
      <Frame headline={t('start at the dispatch, follow one name, on Metal follow the string', 'Từ điểm điều phối, lần theo tên hàm hoặc chuỗi tên trên Metal')}>
        {ENTRY_POINTS.map((e, k) => (
          <g key={e.project} opacity={ramp(p, k * 0.2, k * 0.2 + 0.25)}>
            <rect x={NX + k * 228} y={20} width={216} height={250} rx="4" fill="var(--page)" stroke="var(--rule)" />
            <text x={NX + k * 228 + 12} y={44} fontSize="13" fontWeight="600">{PROJECT_NAME[e.project]}</text>
            <foreignObject x={NX + k * 228 + 8} y={52} width={200} height={214}>
              <div style={{ fontFamily: 'var(--sans)', fontSize: 11, lineHeight: 1.35, color: 'var(--ink)' }}>
                <p style={{ margin: '0 0 6px', color: 'var(--ink-2)' }}>{backendText(e.what)}</p>
                <p style={{ margin: '0 0 6px' }}><b>CUDA</b> {backendText(e.cuda)}</p>
                <p style={{ margin: '0 0 6px' }}><b>HIP</b> {backendText(e.hip)}</p>
                <p style={{ margin: 0 }}><b>Metal</b> {backendText(e.metal)}</p>
              </div>
            </foreignObject>
          </g>
        ))}
      </Frame>
    ),
  },
];

export function OneCallScene() {
  const { t } = useLanguage();
  const backendText = useBackendText();
  return <Scene chapter="x3" title="One RMSNorm call, three codebases" beats={makeBeats(t, backendText)} />;
}
