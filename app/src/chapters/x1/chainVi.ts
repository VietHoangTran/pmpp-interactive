import type { StageId } from '../../sim/chain';

export const STAGE_VI: Record<StageId, string> = {
  penalties: 'hình phạt',
  dry: 'DRY',
  'top-n-sigma': 'top-n-sigma',
  'top-k': 'top-k',
  typical: 'typical',
  'top-p': 'top-p',
  'min-p': 'min-p',
  xtc: 'XTC',
  temperature: 'nhiệt độ',
};

export const KERNEL_STEP_VI: Record<string, string> = {
  'count the tokens of each row': 'đếm lượt xuất hiện của token trên từng hàng',
  'repetition, sign-aware': 'phạt lặp theo dấu của logit',
  'frequency and presence': 'phạt theo tần suất và sự xuất hiện',
  'find the k-th largest logit by radix select': 'tìm logit lớn thứ k bằng phép chọn theo cơ số',
  'gather the candidates in column order': 'thu các ứng viên theo thứ tự cột',
  'sort the k survivors, descending and stable': 'sắp xếp k ứng viên còn lại theo thứ tự giảm dần và ổn định',
  'softmax of the survivors at T = 1': 'tính softmax của các ứng viên còn lại tại T = 1',
  'scan and keep mask': 'quét tiền tố và tạo mặt nạ giữ',
  'count the prefix at or above max + ln(min-p)': 'đếm tiền tố có logit từ max + ln(min-p) trở lên',
  'divide the survivors by T inside the draw': 'chia logits còn lại cho T trong bước lấy mẫu',
  'Philox u, then an inverse-CDF search over a scan': 'sinh u bằng Philox rồi tìm theo hàm phân phối tích lũy ngược',
  'argmax, ties to the lowest id': 'argmax, nếu hòa thì chọn ID nhỏ nhất',
};
