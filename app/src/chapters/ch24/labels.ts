import type { GoalId, Step } from '../../sim/booksteps';
import type { LimitId, RowId } from '../../sim/hwtable';

export const GOAL_VI: Record<GoalId, string> = {
  matmul: 'nhân ma trận',
  attention: 'attention',
  sampling: 'lấy mẫu',
  quantised: 'phép toán lượng tử hóa',
  backends: 'các backend khác',
  reading: 'đọc mã thực tế',
};

export const STEPS_VI: Record<Step, { name: string; chapters: string; what: string }> = {
  1: { name: 'Bước một', chapters: 'Chương 2 đến 6', what: 'Kernel, ánh xạ luồng vào dữ liệu, mô hình thực thi và bộ nhớ, danh sách kiểm tra tối ưu.' },
  2: { name: 'Bước hai', chapters: 'Chương 7 đến 15', what: 'Các mẫu song song để áp dụng kỹ thuật tối ưu của bước một.' },
  3: { name: 'Bước ba', chapters: 'Chương 16 đến 23', what: 'Các mẫu và ứng dụng nâng cao, gồm cách phân rã khác và cấu trúc dữ liệu tương ứng.' },
  outside: { name: 'Ngoài ba bước của sách', chapters: 'Chương 1, Chương 24, phụ lục và các mô-đun bổ sung', what: 'Giới thiệu, tài liệu tham khảo và ba mô-đun do khóa học bổ sung.' },
};

export const ROW_VI: Record<RowId, string> = {
  fp32: 'Thông lượng tính toán FP32',
  tensor: 'Thông lượng tính toán Tensor Core',
  membw: 'Băng thông bộ nhớ',
  memcap: 'Dung lượng bộ nhớ',
  pcie: 'Liên kết host (PCIe x16, mỗi chiều)',
  nvlink: 'Liên kết giữa các GPU (NVLink)',
};

export const LIMIT_VI: Record<LimitId, string> = {
  compute: 'thông lượng tính toán',
  membw: 'băng thông bộ nhớ',
  memcap: 'dung lượng bộ nhớ',
  hostlink: 'liên kết host',
  gpulink: 'liên kết giữa các GPU',
};

export const LIMIT_CARD_VI: Record<LimitId, { from: string; card: string; why: string; source: string }> = {
  hostlink: {
    from: 'Từ Chương 2',
    card: 'Sao chép trọng số mô hình từ bộ nhớ host sang bộ nhớ thiết bị bằng cudaMemcpy.',
    why: 'Dữ liệu từ host sang thiết bị phải đi qua liên kết giữa hai bộ nhớ. Băng thông của liên kết giới hạn tốc độ sao chép.',
    source: 'Chương 2, mục 2.4, tr. 28–32 về sao chép. Hàng thứ tư của bảng ghi liên kết PCIe',
  },
  membw: {
    from: 'Từ Chương 5 và 20',
    card: 'Sinh một token với batch 1 và bộ đệm KV. Mỗi trọng số được đọc một lần để nhân ma trận với vector.',
    why: 'Mỗi trọng số được đọc một lần và dùng một lần. Tỉ số gần 1 FLOP/B, nên kernel phải đợi bộ nhớ, như sách mô tả với quá trình sinh token.',
    source: 'Chương 5, mục 5.1, tr. 93–97 và Chương 20, mục 20.4, tr. 491–492',
  },
  compute: {
    from: 'Từ Chương 20',
    card: 'Prefill một prompt dài bằng các phép nhân ma trận lớn.',
    why: 'Phép nhân ma trận tái sử dụng mỗi toán hạng nhiều lần. Tỉ số cao khiến tốc độ của các đơn vị tính toán chi phối. Sách xem prefill thường bị giới hạn bởi tính toán.',
    source: 'Chương 20, mục 20.4, tr. 491–492',
  },
  memcap: {
    from: 'Từ Chương 20',
    card: 'Xác định trọng số và bộ đệm KV của mọi chuỗi đang hoạt động có vừa bộ nhớ thiết bị hay không.',
    why: 'Mỗi chuỗi trong batch cần một bộ đệm KV riêng. Số byte bộ nhớ thiết bị giới hạn số chuỗi có thể phục vụ đồng thời.',
    source: 'Chương 20, mục 20.6, tr. 505–506',
  },
  gpulink: {
    from: 'Từ Chương 23',
    card: 'Chạy all-reduce bằng NCCL giữa các GPU trong một nút có liên kết NVLink.',
    why: 'Thao tác tập thể chuyển dữ liệu qua liên kết giữa các GPU, ở đây là NVLink. Theo sách, NCCL nhận biết cấu trúc kết nối và dùng các liên kết như PCIe và NVLink (tr. 564).',
    source: 'Chương 23, mục 23.4, tr. 563–568 và tài liệu all-reduce của NCCL (notes/today/ch24-facts.md, A16)',
  },
};

export const DEVICE_VI: Record<string, { label: string; note: string }> = {
  book2007: { label: 'Cột năm 2007 trong sách', note: 'Hình 24.1, tr. 578: 0,345 TFLOPS chia 86,4 GB/s.' },
  book2025: { label: 'Cột năm 2025 trong sách, FP32', note: 'Hình 24.1, tr. 578: 80 TFLOPS chia 8.000 GB/s.' },
  book2025tc: { label: 'Cột năm 2025 trong sách, Tensor Core', note: 'Hình 24.1, tr. 578: 2.200 TFLOPS chia 8.000 GB/s. Đây là TF32 có tính độ thưa, chỉ áp dụng với công việc dạng nhân ma trận.' },
  book2025dense: { label: 'Năm 2025, TF32 mật độ đầy đủ theo NVIDIA', note: 'Thông lượng TF32 mật độ đầy đủ là 1,1 petaFLOPS theo NVIDIA, chia 8.000 GB/s theo sách. Mức này chỉ áp dụng với công việc dạng nhân ma trận.' },
};

export function markVi(id: string, tile: number) {
  const labels: Record<string, string> = {
    vecadd: 'cộng vector',
    naive: 'nhân ma trận trực tiếp',
    tiled: `nhân ma trận chia ô, T = ${tile}`,
    lin1: 'lớp tuyến tính 16 bit, batch 1',
    out128: 'ô lát đầu ra 128 × 128',
    lin512: 'lớp tuyến tính 16 bit, batch 512',
  };
  return labels[id];
}
