import { useState, type CSSProperties } from 'react';
import { Bench } from '../../components/notes';
import { useLanguage } from '../../lib/language';
import { href } from '../../lib/router';
import {
  ERAS,
  ROWS,
  ROW_LABEL,
  SITES,
  SITE_LABEL,
  VERDICT_LABEL,
  changed,
  grid,
  tone,
  type Era,
  type EraId,
  type Platform,
  type RowId,
  type SiteId,
  type Verdict,
} from '../../sim/derefmap';

import costVi from './derefCostsVi.json';

export type { EraId } from '../../sim/derefmap';

// "Who can dereference what, era by era": the map of appendix C. Every cell comes
// from app/src/sim/derefmap.ts; this file only draws it. Used on the start page
// and, compact, on the summary page.

/** Which section page goes deeper into an era. */
const ERA_PAGES: Record<EraId, string[]> = {
  copies: [],
  fermi: ['C.1'],
  zerocopy: ['C.2'],
  uva: ['C.3'],
  kepler: ['C.4', 'C.5'],
  'um-limited': ['C.6'],
  pascal: ['C.7', 'C.8'],
  vmm: ['C.9'],
  hmm: ['C.8'],
};

const PLATFORM_LABEL: Record<Platform, string> = {
  cuda: 'CUDA, by era',
  hip: 'HIP today (ROCm 10.2)',
  metal: 'Metal today (Apple silicon)',
};

const PLATFORM_VI: Record<Platform, string> = {
  cuda: 'CUDA qua từng giai đoạn',
  hip: 'HIP (ROCm 10.2)',
  metal: 'Metal (Apple silicon)',
};

const ERA_VI: Record<EraId, Pick<Era, 'strip' | 'title' | 'vehicle' | 'book' | 'adds' | 'note'> & { date?: string }> = {
  copies: {
    strip: 'tr. 623', title: 'Chỉ sao chép', vehicle: 'GPU đời đầu và chương 2', book: 'các thế hệ đầu',
    adds: 'Hai bộ nhớ vật lý riêng. Dữ liệu vào bằng cudaMemcpy trước khi kernel chạy và được sao chép ra sau đó.',
  },
  fermi: {
    strip: 'C.1', title: 'Một không gian địa chỉ trên GPU', vehicle: 'Fermi', book: '2009',
    date: 'sách trắng năm 2009, sản phẩm ra mắt tháng 3/2010',
    adds: 'Bộ nhớ chia sẻ, cục bộ và toàn cục dùng chung một không gian địa chỉ. Một kiểu con trỏ dùng cho cả ba.',
  },
  zerocopy: {
    strip: 'C.2', title: 'Đọc bộ nhớ máy chủ không cần sao chép', vehicle: 'CUDA 2.2', book: '2009',
    date: 'tháng 5/2009, khớp với sách',
    adds: 'Kernel đọc trực tiếp bộ nhớ máy chủ đã ghim qua kết nối CPU–GPU, bằng một giá trị con trỏ thứ hai.',
    note: 'Bản đồ theo thứ tự trong sách. Theo thời gian, CUDA 2.2 (tháng 5/2009) ra trước sản phẩm Fermi (tháng 3/2010).',
  },
  uva: {
    strip: 'C.3', title: 'Không gian địa chỉ ảo hợp nhất', vehicle: 'CUDA 4', book: '2011',
    date: 'tháng 5/2011, khớp với sách',
    adds: 'Máy chủ và các thiết bị dùng một không gian địa chỉ ảo. Giá trị con trỏ cho biết bộ nhớ nằm ở đâu, còn quyền giải tham chiếu hầu như giữ nguyên.',
  },
  kepler: {
    strip: 'C.4–C.5', title: 'Địa chỉ rộng và các GPU ngang hàng', vehicle: 'Kepler', book: '2013',
    date: 'tháng 3/2012. Fermi đã có địa chỉ 64 bit và bộ nhớ hơn 4 GB',
    adds: 'Địa chỉ đủ rộng để truy cập hơn 4 GB. Một GPU có thể giải tham chiếu con trỏ vào bộ nhớ GPU khác.',
  },
  'um-limited': {
    strip: 'C.6', title: 'Unified Memory ở chế độ giới hạn', vehicle: 'CUDA 6 trên Kepler và Maxwell', book: '2013',
    date: 'công bố tháng 11/2013, phát hành tháng 4/2014',
    adds: 'Bộ nhớ managed dùng một con trỏ cho CPU và GPU. Các trang được chuyển hàng loạt sang GPU mỗi lần khởi chạy.',
    note: 'Quy tắc này vẫn áp dụng cho Windows, WSL và một số hệ thống Tegra trong tài liệu đối chiếu (A10).',
  },
  pascal: {
    strip: 'C.7–C.8', title: 'Xử lý lỗi trang trên GPU', vehicle: 'Pascal và CUDA 8', book: '2016',
    date: 'CUDA 8 phát hành tháng 9/2016. Sách ghi Pascal vào năm 2016',
    adds: 'Địa chỉ 49 bit và lỗi trang GPU cho phép di chuyển các trang managed khi chạm lần đầu.',
    note: 'Áp dụng trên Linux với GPU có compute capability từ 6.0 và không có HMM (A12, A14).',
  },
  vmm: {
    strip: 'C.9', title: 'Điều khiển không gian địa chỉ', vehicle: 'các lời gọi quản lý bộ nhớ ảo', book: 'CUDA 11, không ghi năm',
    date: 'CUDA 10.2, tháng 11/2019',
    adds: 'Dành trước một vùng địa chỉ, tạo bộ nhớ, ánh xạ vào vùng đó rồi cấp quyền truy cập.',
  },
  hmm: {
    strip: 'Ngoài sách', title: 'Toàn bộ bộ nhớ máy chủ', vehicle: 'HMM trên Linux hoặc ATS trên Grace Hopper và Grace Blackwell', book: null,
    date: 'bài viết của NVIDIA về HMM được công bố tháng 8/2023',
    adds: 'Kernel dùng được bộ nhớ malloc thông thường qua chính con trỏ máy chủ.',
    note: 'HMM cần Linux từ 6.1.24, compute capability từ 7.5 và trình điều khiển từ 535 với mô-đun nhân mở (A12).',
  },
};

const CUDA_ROWS: Record<RowId, string> = {
  malloc: 'bộ nhớ máy chủ cấp bằng malloc',
  pinned: 'bộ nhớ máy chủ ghim (cudaHostAlloc, cudaMallocHost)',
  registered: 'bộ nhớ máy chủ đăng ký (cudaHostRegister)',
  device: 'cudaMalloc trên GPU này',
  peer: 'cudaMalloc trên GPU ngang hàng',
  managed: 'bộ nhớ managed (cudaMallocManaged)',
  shared: 'biến __shared__',
  vmm: 'vùng ánh xạ VMM (cuMemMap)',
};
const ROW_VI: Record<Platform, Record<RowId, string>> = {
  cuda: CUDA_ROWS,
  hip: {
    ...CUDA_ROWS,
    pinned: 'bộ nhớ máy chủ ghim (hipHostMalloc)',
    registered: 'bộ nhớ máy chủ đăng ký (hipHostRegister)',
    device: 'hipMalloc trên GPU này',
    peer: 'hipMalloc trên GPU ngang hàng',
    managed: 'bộ nhớ managed (hipMallocManaged)',
    vmm: 'vùng ánh xạ VMM (hipMemMap)',
  },
  metal: {
    malloc: 'bộ nhớ cấp bằng malloc',
    pinned: 'bộ đệm chia sẻ (Metal không mô tả bộ nhớ ghim)',
    registered: 'bộ nhớ căn theo trang, bọc bằng newBufferWithBytesNoCopy',
    device: 'bộ đệm riêng',
    peer: 'bộ đệm của GPU khác',
    managed: 'chế độ lưu trữ managed (đã lỗi thời)',
    shared: 'biến threadgroup',
    vmm: 'bộ đệm placement sparse (Metal 4)',
  },
};
const GPU_SITES: Record<SiteId, string> = {
  host: 'mã máy chủ',
  arg: 'kernel nhận con trỏ qua đối số',
  chased: 'kernel dùng con trỏ đọc từ bộ nhớ',
};
const SITE_VI: Record<Platform, Record<SiteId, string>> = {
  cuda: GPU_SITES,
  hip: GPU_SITES,
  metal: {
    host: 'mã CPU qua contents',
    arg: 'kernel nhận bộ đệm được gắn làm đối số',
    chased: 'kernel dùng địa chỉ đọc từ bộ nhớ',
  },
};
const VERDICT_VI: Record<Verdict, string> = {
  local: 'có, tại chỗ',
  remote: 'có, qua kết nối',
  fault: 'có, chuyển trang ở lần chạm đầu',
  bulk: 'có, chuyển hàng loạt lúc chạy',
  'other-ptr': 'chỉ qua một con trỏ khác',
  'not-while-running': 'chỉ khi kernel đã dừng',
  'after-enable': 'chỉ sau khi cấp quyền truy cập',
  no: 'không',
  'not-yet': 'chưa có',
  unknown: 'chưa có tài liệu',
};
const COST_VI: Record<string, string> = costVi;
type Translate = ReturnType<typeof useLanguage>['t'];

const chipStyle = (v: Verdict): CSSProperties => {
  const t = tone(v);
  const base: CSSProperties = { whiteSpace: 'normal', lineHeight: 1.25, textAlign: 'left' };
  if (t === 'neutral') return { ...base, border: '1px solid var(--rule)', color: 'var(--ink)', background: 'var(--page)' };
  if (t === 'absent') return { ...base, border: '1px dashed var(--rule)', color: 'var(--ink-3)', background: 'transparent' };
  return base;
};
const chipClass = (v: Verdict) => {
  const t = tone(v);
  return 'chip' + (t === 'ok' ? ' ok' : t === 'fail' ? ' fail' : '');
};

export function VerdictChip({ v }: { v: Verdict }) {
  const { t } = useLanguage();
  return (
    <span className={chipClass(v)} style={chipStyle(v)} data-chip={v}>
      {t(VERDICT_LABEL[v], VERDICT_VI[v])}
    </span>
  );
}

/** "p. 625; A3" read aloud: book pages say "book", bare items name the appendix C facts file. */
export function sourceText(src: string, t: Translate = (en) => en): string {
  return src
    .split(';')
    .map((part) => {
      const p = part.trim();
      if (/^(p\.|pp\.|ch\.)/.test(p)) {
        const vi = p.replace(/^p{1,2}\./, 'tr.').replace(/^ch\./, 'chương');
        return t('book ' + p, 'sách, ' + vi);
      }
      if (/^[A-D]\d/.test(p)) return 'appC-facts ' + p;
      return p;
    })
    .join(t('; ', ', '));
}

export function DerefMap({
  initialEra = 'copies',
  platform: initialPlatform = 'cuda',
  compact = false,
}: {
  initialEra?: EraId;
  platform?: 'cuda' | 'hip' | 'metal';
  compact?: boolean;
}) {
  const { t } = useLanguage();
  const rowLabel = (p: Platform, r: RowId) => t(ROW_LABEL[p][r], ROW_VI[p][r]);
  const siteLabel = (p: Platform, s: SiteId) => t(SITE_LABEL[p][s], SITE_VI[p][s]);
  const verdict = (v: Verdict) => t(VERDICT_LABEL[v], VERDICT_VI[v]);
  const [platform, setPlatform] = useState<Platform>(initialPlatform);
  const [eraIdx, setEraIdx] = useState(Math.max(0, ERAS.findIndex((e) => e.id === initialEra)));
  const [xnack, setXnack] = useState(false);
  const [sel, setSel] = useState<{ row: RowId; site: SiteId }>({ row: 'malloc', site: 'arg' });
  const e = ERAS[eraIdx];
  const g = grid(platform, e.id, { xnack });
  const diff = platform === 'cuda' ? changed(e.id) : [];
  const isNew = (r: RowId, s: SiteId) => diff.some((d) => d.row === r && d.site === s);
  const c = g[sel.row][sel.site];

  return (
    <Bench
      title="Who can dereference what, era by era"
      task={compact ? undefined : 'Step through the eras, switch platform, and click any cell.'}
      foot={
        <>
          One cell is one documented rule, and costs are classes, not numbers. Sources: "book p." is the book;
          A1 to D5 are items of notes/today/appC-facts.md, checked 2026-11-20. "Not documented" means our sources do not
          say, not that the answer is no.
        </>
      }
    >
      <div className="row" style={{ marginBottom: '0.8rem' }}>
        <span className="seg" role="group" aria-label="Platform">
          {(['cuda', 'hip', 'metal'] as Platform[]).map((p) => (
            <button key={p} aria-pressed={platform === p} data-platform={p} onClick={() => setPlatform(p)}>
              {t(PLATFORM_LABEL[p], PLATFORM_VI[p])}
            </button>
          ))}
        </span>
        {platform === 'hip' ? (
          <label className="check ui">
            <input type="checkbox" checked={xnack} onChange={(ev) => setXnack(ev.target.checked)} />
            HSA_XNACK=1 with an HMM driver (CDNA2 or later)
          </label>
        ) : null}
      </div>

      {platform === 'cuda' ? (
        <>
          <div className="row ui" style={{ gap: '0.4rem', marginBottom: '0.7rem', alignItems: 'stretch' }}>
            <button className="quiet" onClick={() => setEraIdx((i) => Math.max(0, i - 1))} disabled={eraIdx === 0}>
              Previous
            </button>
            <div role="group" aria-label="Eras" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.3rem', flex: '1 1 20rem' }}>
              {ERAS.map((x, i) => (
                <button
                  key={x.id}
                  data-era={x.id}
                  aria-pressed={i === eraIdx}
                  className={i === eraIdx ? undefined : 'quiet'}
                  onClick={() => setEraIdx(i)}
                  title={t(x.title, ERA_VI[x.id].title)}
                  style={{ fontSize: '0.8rem', padding: '0.25rem 0.55rem' }}
                >
                  {t(x.strip, ERA_VI[x.id].strip)}
                </button>
              ))}
            </div>
            <button className="quiet" onClick={() => setEraIdx((i) => Math.min(ERAS.length - 1, i + 1))} disabled={eraIdx === ERAS.length - 1}>
              Next
            </button>
          </div>
          <div className="panel" data-era-head={e.id} style={{ marginBottom: '0.8rem' }}>
            <p style={{ margin: 0 }}>
              <b>
                {t(e.strip === 'beyond the book' ? 'Beyond the book' : e.strip, ERA_VI[e.id].strip)}: {t(e.title, ERA_VI[e.id].title)}
              </b>{' '}
              <span className="muted">({t(e.vehicle, ERA_VI[e.id].vehicle)})</span>
            </p>
            <p className="ui" style={{ margin: '0.3rem 0 0', fontSize: '0.85rem' }}>
              <span data-date="book">The book: {t(e.book ?? 'not in the book', ERA_VI[e.id].book ?? 'ngoài sách')}.</span>{' '}
              {e.corrected ? (
                <span data-date="ours">
                  Our sources: {t(e.corrected.date, ERA_VI[e.id].date ?? e.corrected.date)} ({e.corrected.item}).
                </span>
              ) : null}
            </p>
            {compact ? null : <p style={{ margin: '0.4rem 0 0' }}>{t(e.adds, ERA_VI[e.id].adds)}</p>}
            {e.note && !compact ? (
              <p className="muted" style={{ margin: '0.3rem 0 0', fontSize: '0.92rem' }}>
                {t(e.note, ERA_VI[e.id].note ?? e.note)}
              </p>
            ) : null}
            {ERA_PAGES[e.id].length ? (
              <p className="ui" style={{ margin: '0.4rem 0 0', fontSize: '0.85rem' }}>
                More on this step:{' '}
                {ERA_PAGES[e.id].map((s, i) => (
                  <span key={s}>
                    {i ? ', ' : ''}
                    <a href={href('appC', s)}>section {s}</a>
                  </span>
                ))}
                .
              </p>
            ) : null}
          </div>
        </>
      ) : (
        <div className="panel" style={{ marginBottom: '0.8rem' }}>
          <p style={{ margin: 0 }}>
            {platform === 'hip' ? (
              <>
                <b>HIP today</b> <span className="muted">(ROCm 10.2, AMD's documentation and headers; appC-facts B1 to B7)</span>. AMD has the
                book's eras too, chosen per GPU and per process instead of by date: the XNACK switch above is the
                difference between the limited and the page-faulting kind (B5).
              </>
            ) : (
              <>
                <b>Metal today</b> <span className="muted">(Apple silicon, the MSL 4.1 specification and the macOS 27 SDK; appC-facts C1 to C6)</span>.
                One physical memory, and kernels receive buffers by binding them, never as raw CPU pointers (C3). The
                rows are the nearest Metal counterparts of CUDA's.
              </>
            )}
          </p>
        </div>
      )}

      <div style={{ overflowX: 'auto' }}>
        <table className="data" data-derefmap style={{ margin: 0, fontSize: compact ? 'clamp(0.7rem, 2.4vw, 0.78rem)' : 'clamp(0.7rem, 2.4vw, 0.84rem)' }}>
          <thead>
            <tr>
              <th style={{ width: '28%' }}>Pointer to</th>
              {SITES.map((s) => (
                <th key={s} style={{ width: '24%' }}>
                  {siteLabel(platform, s)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ROWS.map((r) => (
              <tr key={r}>
                <th scope="row" style={{ fontWeight: 500, overflowWrap: 'anywhere' }}>
                  {rowLabel(platform, r)}
                </th>
                {SITES.map((s) => {
                  const v = g[r][s].verdict;
                  const on = sel.row === r && sel.site === s;
                  const fresh = isNew(r, s);
                  return (
                    <td key={s} data-row={r} data-site={s} data-verdict={v} data-changed={fresh ? '1' : undefined} style={{ padding: '0.25rem 0.4rem 0.25rem 0' }}>
                      <button
                        className="quiet"
                        aria-pressed={on}
                        aria-label={`${rowLabel(platform, r)}, ${siteLabel(platform, s)}: ${verdict(v)}`}
                        onClick={() => setSel({ row: r, site: s })}
                        style={{
                          display: 'block',
                          width: '100%',
                          textAlign: 'left',
                          padding: '0.25rem 0.35rem',
                          background: on ? 'var(--rule-soft)' : 'transparent',
                          color: 'var(--ink)',
                          borderColor: on ? 'var(--ink)' : fresh ? 'var(--ink-3)' : 'transparent',
                          borderStyle: fresh && !on ? 'dashed' : 'solid',
                          fontWeight: 450,
                          // The table's font, not the app's button size, so the map narrows with the screen.
                          fontSize: 'inherit',
                        }}
                      >
                        <VerdictChip v={v} />
                        {fresh ? (
                          <span className="ui muted" style={{ fontSize: '0.7rem', marginLeft: '0.35rem' }}>
                            changed
                          </span>
                        ) : null}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="narrate" data-detail style={{ marginTop: '0.8rem' }}>
        <p style={{ margin: 0 }}>
          <b>{rowLabel(platform, sel.row)}</b>, {siteLabel(platform, sel.site)}: <VerdictChip v={c.verdict} />
        </p>
        <p style={{ margin: '0.35rem 0 0' }} data-cost>
          {t(c.cost, COST_VI[c.cost] ?? c.cost)}
        </p>
        <p className="muted ui" style={{ margin: '0.3rem 0 0', fontSize: '0.8rem' }} data-source>
          {t('Source:', 'Nguồn')} {sourceText(c.source, t)}.
        </p>
      </div>

      {platform === 'cuda' && !compact && eraIdx > 0 ? (
        <div style={{ marginTop: '0.8rem' }} data-changes>
          <p className="ui" style={{ margin: '0 0 0.3rem', fontSize: '0.85rem' }}>
            <b>What this step changed</b>{' '}
            {diff.length ? null : <span className="muted">in the cells: nothing. It changes addresses, not access.</span>}
          </p>
          {diff.length ? (
            <ul className="ui" style={{ margin: 0, paddingLeft: '1.1rem', fontSize: '0.85rem' }}>
              {diff.map((d) => (
                <li key={d.row + d.site}>
                  <a
                    href="#"
                    onClick={(ev) => {
                      ev.preventDefault();
                      setSel({ row: d.row, site: d.site });
                    }}
                  >
                    {rowLabel('cuda', d.row)}, {siteLabel('cuda', d.site)}
                  </a>
                  {t(
                    `: from "${VERDICT_LABEL[d.from]}" to "${VERDICT_LABEL[d.to]}"`,
                    `: từ “${VERDICT_VI[d.from]}” sang “${VERDICT_VI[d.to]}”`,
                  )}
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
    </Bench>
  );
}
