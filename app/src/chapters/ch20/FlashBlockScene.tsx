import { useLanguage } from '../../lib/language';
import { Scene, type Beat } from '../../components/Scene';
import { TOY, makeProblem, runBlock, type KStep } from '../../sim/flashkernel';
import { FlashBlockView } from './FlashBlockView';

// "One block's journey through the flash kernel" (section 20.5): block 1 (rows 4 to 7) of
// the toy kernel, lanes in lockstep, warps taking turns. Every frame is a snapshot of
// src/sim/flashkernel.ts's trace; the scripts are content/ch20/narration/flash-block-N.txt.
export const PROB = makeProblem(TOY.n, TOY.d);
export const TRACE = runBlock(TOY, PROB, 1, 'lockstep', 'together');
const S = TRACE.steps;
const first = (pred: (s: KStep) => boolean, from = 0) => {
  const i = S.findIndex((s, k) => k >= from && pred(s));
  return i < 0 ? S.length : i;
};

// Step ranges [a, b): the frame shows the state after steps a+1 ... b as p runs from 0 to 1.
const loadQEnd = first((s) => s.op !== 'load_Q');
const tile0Barrier = first((s) => s.op === 'release_syncthreads' && s.barrier === 'load');
const tile0P = first((s) => s.op === 'compute_P_and_update_D');
const tile0End = first((s) => s.op === 'release_syncthreads' && s.barrier === 'end');
const storeAt = first((s) => s.op === 'store_O');
export const RANGES: [number, number][] = [
  [0, loadQEnd],
  [loadQEnd, tile0Barrier + 1],
  [tile0Barrier + 1, tile0P],
  [tile0P, tile0End],
  [tile0End, storeAt],
  [storeAt, S.length],
];

const frame = (k: number, p: number) => {
  const [a, b] = RANGES[k];
  return Math.min(b, a + 1 + Math.floor(p * (b - a)));
};

const captions = [
  'block 1 loads rows 4 to 7 of Q into registers',
  'tile 0 of K (transposed) and V into shared memory, then a block barrier',
  'scores from shuffled Q, masked by index; the max updates m and D',
  'P in place, a warp barrier, then O rescaled and P·V added',
  'tile 2 lies above the diagonal: every P is 0, the book computes it anyway',
  'divide by D once; write O and L = m + log D',
];

const makeBeats = (t: ReturnType<typeof useLanguage>['t']): Beat[] => [
  {
    clip: 'flash-block-1',
    label: 'Load Q',
    vietnamese: { label: 'Nạp Q', caption: 'Khối một phụ trách bốn hàng của quy, từ hàng bốn đến hàng bảy. Trong ví dụ nhỏ, warp có bốn lane. Mỗi warp nạp hai hàng vào thanh ghi và chia xen kẽ giữa các lane. Lane không lấy cột không và bốn, lane một lấy cột một và năm. Các lane cạnh nhau nạp phần tử cạnh nhau.' },
    draw: (p) => <FlashBlockView trace={TRACE} prob={PROB} at={frame(0, p)} caption={t(captions[0], 'Khối 1 nạp hàng 4 đến 7 của Q vào thanh ghi')} />,
  },
  {
    clip: 'flash-block-2',
    label: 'Load a tile',
    vietnamese: { label: 'Nạp ô lát', caption: 'Ở ô lát không, cả tám luồng sao chép bốn hàng key vào bộ nhớ dùng chung và chuyển vị để mỗi key thành một cột. Chúng cũng sao chép bốn hàng value tương ứng. Hàng rào khối đợi mọi luồng nạp xong rồi mới cho các warp đọc.' },
    draw: (p) => <FlashBlockView trace={TRACE} prob={PROB} at={frame(1, p)} caption={t(captions[1], 'Nạp ô lát 0 của K đã chuyển vị và V, rồi đồng bộ cả khối')} />,
  },
  {
    clip: 'flash-block-3',
    label: 'Scores',
    vietnamese: { label: 'Điểm attention', caption: 'Mỗi warp duyệt các hàng của mình. Để tính điểm ở cột của lane, luồng dùng shuffle lấy từng phần tử query từ lane đang giữ phần tử đó. Sau khi nhân hệ số, bỏ các cột tương lai theo chỉ số. Giá trị lớn nhất của warp cập nhật mờ và đổi thang mẫu số.' },
    draw: (p) => <FlashBlockView trace={TRACE} prob={PROB} at={frame(2, p)} caption={t(captions[2], 'Gom Q qua shuffle, che theo chỉ số, dùng max để cập nhật m và D')} />,
  },
  {
    clip: 'flash-block-4',
    label: 'P and O',
    vietnamese: { label: 'P và O', caption: 'Điểm được đổi thành hàm mũ ngay trong cùng mảng dùng chung, rồi tổng các hàm mũ được cộng vào mẫu số. Hàng rào warp để các lane đọc được phần tử của nhau. Mỗi lane đổi thang phần đầu ra đang giữ rồi cộng phần tích với value của ô lát này.' },
    draw: (p) => <FlashBlockView trace={TRACE} prob={PROB} at={frame(3, p)} caption={t(captions[3], 'Tính P tại chỗ, đồng bộ warp, hiệu chỉnh O rồi cộng P·V')} />,
  },
  {
    clip: 'flash-block-5',
    label: 'Every tile',
    vietnamese: { label: 'Duyệt mọi ô lát', caption: 'Sau hàng rào khối thứ hai, ô lát tiếp theo có thể ghi đè các mảng dùng chung. Khối lặp lại với từng ô lát. Với nhóm hàng này, ô lát hai nằm hoàn toàn trên đường chéo nên mọi điểm bị che và đóng góp bằng không. Flash Attention hai có thể bỏ qua ô lát đó.' },
    draw: (p) => <FlashBlockView trace={TRACE} prob={PROB} at={frame(4, p)} caption={t(captions[4], 'Ô lát 2 nằm trên đường chéo và có P bằng 0, bản in vẫn xử lý')} />,
  },
  {
    clip: 'flash-block-6',
    label: 'Store',
    vietnamese: { label: 'Ghi kết quả', caption: 'Sau ô lát cuối, mỗi warp chia đầu ra cho mẫu số đúng một lần rồi ghi các hàng của ô. Cạnh mỗi hàng, nó ghi giá trị lớn nhất cộng lô ga rít của mẫu số, cần cho huấn luyện. Điểm và xác suất đều chỉ nằm trong bộ nhớ dùng chung.' },
    draw: (p) => <FlashBlockView trace={TRACE} prob={PROB} at={frame(5, p)} caption={t(captions[5], 'Chia D một lần rồi ghi O và L = m + log D')} />,
  },
];

export function FlashBlockScene() {
  const { t } = useLanguage();
  return <Scene chapter="ch20" title="One block's journey through the flash kernel" beats={makeBeats(t)} />;
}
