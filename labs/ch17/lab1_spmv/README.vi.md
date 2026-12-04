# Lab 17.1 – CSR và ELL SpMV trên các hàng lệch độ dài

Đọc Mục 17.2 đến 17.5 (trang 404–415), Hình 17.5, 17.9 và 17.12.

SpMV là phép nhân ma trận thưa với vectơ **và cộng dồn**: `y = A·x + y` (trang 403).
Bạn viết hai bản, mỗi bản giao một luồng cho mỗi hàng. Với CSR, một hàng là đoạn phần tử
giữa hai con trỏ. Với ELL, mọi hàng được đệm đến cùng độ rộng, rồi hình chữ nhật được
lưu theo cột để các luồng trong warp đọc địa chỉ liền nhau ở mỗi vòng lặp. Chương trình
điều khiển còn chạy dạng hỗn hợp ở Mục 17.5. Phần dư của hàng dài hơn K chuyển sang COO.
Kernel có sẵn cộng phần đó bằng phép nguyên tử trước khi kernel ELL của bạn chạy.

Phép đo đặt câu hỏi của chương trên thiết bị của bạn. Thêm đệm, lưu theo cột, sắp hàng
theo độ dài và tách phần dư giúp được gì khi các hàng đồng đều, phân tán, đã sắp xếp
hoặc có một số hàng dài hơn hẳn?

Khóa học liên hệ bài toán này với batch gồm các chuỗi dài ngắn khác nhau. Đệm mọi chuỗi
tới chuỗi dài nhất giống ELL. Gom nhóm theo độ dài giống sắp xếp JDS. Xử lý riêng vài
chuỗi dài giống dạng hỗn hợp.

## Phần bạn thực hiện

- **`spmvCsrKernel`** và **`launchSpmvCsr`** giao một luồng mỗi hàng. Duyệt các phần tử
  `rowPtrs[row] .. rowPtrs[row+1] - 1`, giữ tổng trong thanh ghi rồi cộng vào
  `y[row]`. Xem Hình 17.9.
- **`spmvEllKernel`** và **`launchSpmvEll`** giao một luồng mỗi hàng trên mảng lưu
  theo cột. Vị trí `t` của hàng `r` ở `t * stride + r` với `stride >= numRows`.
  Ô đệm giữ cột −1 và giá trị 0. Dừng ở `nnzPerRow[row]` như sách, hoặc duyệt hết
  `width` vị trí rồi bỏ những vị trí có chỉ số cột âm như các thư viện. Cuối cùng cộng tổng
  vào `y[row]`. Xem Hình 17.12 và các chỉnh sửa bên dưới.
- Hai hàm khởi chạy dùng khối `SPMV_BLOCK` luồng (128, định nghĩa trong `spmv.h`).
  Tạo đủ khối cho mọi hàng. Khi `numRows` bằng 0, bỏ qua khởi chạy.
- Bản Metal gồm `spmv_csr` và `spmv_ell` lấy chỉ số hàng trực tiếp từ
  `[[thread_position_in_grid]]`. Hai hàm `encodeSpmvCsr` và `encodeSpmvEll`
  bỏ qua dispatch khi `numRows` bằng 0. Nếu có hàng, dùng `dispatchThreads`
  để gửi đúng một luồng mỗi hàng. Mỗi nhóm luồng có kích thước nhỏ hơn hoặc bằng
  `SPMV_BLOCK` và `maxTotalThreadsPerThreadgroup` của pipeline, lấy số nhỏ hơn trong hai.

## Các điểm khác với mã trong sách

- **Truyền từng mảng trực tiếp.** Sách truyền cấu trúc `CSRMatrix`, `ELLMatrix`
  hay `COOMatrix` nhưng chưa đưa định nghĩa cấu trúc hay mã phía host. Lab truyền
  từng mảng làm đối số riêng cùng kích thước rõ ràng để tương ứng với các vị trí gắn
  bộ đệm của Metal (`notes/today/ch17-facts.md` A11, C2). Hàm khởi chạy do khóa học viết.
- **Kernel ELL cộng dồn.** Hình 17.12 kết thúc bằng `y[row] = sum;`, còn Hình 17.9 dùng
  `y[row] += sum;`. Sách gọi cả hai là cộng dồn (trang 409, 412). SpMV cần nhân và cộng
  dồn, đúng như những gì các thư viện tính (ch17-facts A10). Dùng `+=` trong cả hai bản.
  Điều này cũng cho phép chạy COO trước trong dạng hỗn hợp. Nếu dùng `=`, ELL sẽ
  ghi đè phần COO đã cộng.
- **Dùng bước lưu.** Hình 17.12 đi từ vị trí này của hàng sang vị trí kế tiếp bằng
  `numRows`. Lab dùng `stride`, có thể lớn hơn. Sách gợi ý thêm vài hàng trước khi lưu
  theo cột để mỗi vòng đọc từ địa chỉ đã căn chỉnh (trang 413). Kiểm thử dùng
  `stride = numRows`, `numRows` làm tròn lên bội 8 và `numRows + 37`.
- **Ô đệm dùng cột −1.** Sách cho giá trị đệm bằng 0 nhưng chưa quy định chỉ số cột.
  Lab dùng −1 theo Sliced ELL của cuSPARSE và ELL của rocSPARSE (ch17-facts A6, B3).
  Nếu lặp hết độ rộng, kiểm tra cột trước khi đọc `x`.
- Kernel COO có sẵn theo Hình 17.5, dùng `cuda::atomic_ref`, `fetch_add` và
  `memory_order_relaxed`, cùng `#include <cuda/atomic>` mà đoạn mã in chưa ghi
  (ch17-facts A1).

## Các tệp

- Chỉnh `work/kernel.cu` cho CUDA, HIP và hai trình giả lập:
  - `__global__ void spmvCsrKernel(const int* rowPtrs, const int* colIdx, const float* values, const float* x, float* y, int numRows)`
  - `void launchSpmvCsr(` với cùng đối số `)`
  - `__global__ void spmvEllKernel(const int* colIdx, const float* values, const int* nnzPerRow, const float* x, float* y, int numRows, int width, int stride)`
  - `void launchSpmvEll(` với cùng đối số `)`
- Chỉnh `work/kernel.metal` (`spmv_csr`, `spmv_ell`) và `work/launch.mm`
  (`encodeSpmvCsr`, `encodeSpmvEll`). Chữ ký kernel và các vị trí gắn bộ đệm đã có sẵn.
- Tệp chỉ đọc gồm `spmv.h` (`SPMV_BLOCK`), `provided/coo_spmv.cu`,
  `provided/coo_spmv.metal` và `provided/coo_spmv.mm` (`launchSpmvCoo` và
  `encodeSpmvCoo` cho phần COO của dạng hỗn hợp), và `main.cpp` (sinh ma trận,
  dựng định dạng, bản tham chiếu CPU, kiểm thử và phép đo).

## Các lệnh

- Kiểm thử bằng `python3 labs/pmpp.py run 17.1 --backend emu` trước, rồi
  `python3 labs/pmpp.py run 17.1`.
- Kiểm tra phép nguyên tử của dạng hỗn hợp bằng ThreadSanitizer:
  `python3 labs/pmpp.py run 17.1 --backend race`.
- Đo trên thiết bị thật bằng `python3 labs/pmpp.py run 17.1 --bench`.
- Muốn thử lời giải tham chiếu, thêm `--solution`.

## Phạm vi kiểm thử

Mọi định dạng đều được dựng trên host từ cùng một ma trận đã sinh. Bản tham chiếu CPU
cộng dồn bằng double. Một hàng qua kiểm thử khi sai lệch so với bản tham chiếu không
vượt `1e-4 × (1 + |y0| + Σ|a·x|)`. Dung sai theo độ lớn các hạng tử trong hàng, tránh
chỉ dùng sai số tương đối gần 0. Metal mặc định không dùng chế độ IEEE nghiêm ngặt
(ch05-facts C7) và cộng nguyên tử float trong bộ nhớ toàn cục đưa số dưới chuẩn về 0
(ch10-facts A6).

- **Ma trận**, mỗi ca chạy CSR và ELL: 0 hàng; 1 hàng dài 12 trong 20 cột; 7, 33, 65
  và 129 hàng có độ dài ngẫu nhiên (đều không chia hết cho độ rộng khối); 300 hàng
  × 305 cột; cứ ba hàng có một hàng rỗng; mọi hàng rỗng; mọi hàng dài 5; hàng dài
  từ 1 tới 3 với một hàng dài 40; và 200 hàng có độ dài ngẫu nhiên từ 0 tới 12. Thiết bị
  thật chạy thêm bốn ma trận dùng để đo ở bên dưới, mỗi ma trận 65.541 hàng.
- **ELL** dùng độ rộng bằng hàng dài nhất và stride bằng `numRows`, `numRows` làm tròn
  lên bội của 8, và `numRows + 37` (ma trận lớn còn thử làm tròn lên bội của 32).
  Có thêm một ca độ rộng hơn hàng dài nhất 3 phần tử, nên một số cột toàn đệm.
- **Dạng hỗn hợp** dùng bốn ma trận với K bằng 0 (toàn bộ ở COO), 1, trung vị độ dài hàng
  và độ dài lớn nhất (không còn COO). Chạy kernel COO có sẵn trước rồi chạy kernel ELL
  của bạn trên cùng `y`. Kernel COO cũng được thử riêng để phát hiện lỗi trong bản đó.
- `y` khởi đầu với các giá trị ngẫu nhiên khác 0 là `y0`, và phải kết thúc bằng
  `y0 + A·x`. Nếu mọi hàng sai chỉ chứa `A·x` (dùng gán thay vì cộng), hoặc vẫn
  chứa `y0` (chưa chạy gì), thông báo sẽ nêu rõ.
- Vùng `y` có 128 phần tử sau hàng cuối, điền một giá trị bảo vệ phải được giữ nguyên.
  Các mảng đầu vào của kernel cũng có vài phần tử sau rìa, nên luồng quá hàng cuối có
  thể vẫn đọc trong bộ đệm. Giá trị các phần tử được chọn để lượt ghi thừa làm đổi vùng
  bảo vệ của `y`.
- Trên CUDA, HIP, `emu` và `race`, `x` được truyền thành địa chỉ đầu bộ đệm cộng 1.
  Phần tử trước `x[0]` là NaN. Đọc `x` ở cột đệm −1 làm kết quả hàng thành NaN và
  thông báo chỉ ra trường hợp này.
- Các vị trí ELL thuộc hàng căn chỉnh `numRows .. stride-1` chứa giá trị NaN và chỉ số
  cột 0. Kernel dùng bước `numRows` thay cho `stride` sẽ thất bại.

Những gì từng nền tảng có thể phát hiện:

- `emu` chạy lần lượt từng luồng theo ba thứ tự cố định dưới AddressSanitizer để phát hiện
  chỉ số sai, thiếu kiểm tra hàng và đọc quá mảng. Nó cũng kiểm tra `numRows = 0`.
  Khởi chạy 0 khối là lỗi ở đây và ở HIP (ch02-facts B4). Tài liệu CUDA chưa nêu
  trường hợp đó, nên lỗi có thể không lộ khi chạy CUDA.
- `race` chạy các ma trận 33 và 65 hàng với luồng đồng thời dưới ThreadSanitizer. Kernel
  của bạn có một luồng sở hữu mỗi hàng nên không cần phép nguyên tử. Riêng COO của
  dạng hỗn hợp cần phép này. Dùng `+=` thông thường ở đó sẽ bị báo kèm dòng mã.
- **Metal** không đặt NaN bảo vệ trước `x`. Chế độ fast math mặc định có thể không
  truyền NaN như mong đợi, và các hàm encode nhận trọn bộ đệm nên lab không có cách
  đã kiểm thử để đưa `x + 1` vào kernel. Đọc `x[-1]` sẽ đọc vùng trước bộ đệm và
  có thể không lộ lỗi. Dùng `emu` để kiểm tra ca này. Với `dispatchThreads`, không
  có luồng vượt hàng cuối. Ca kiểm tra biên hàng chỉ có tác dụng nếu dispatch theo
  cả nhóm luồng. Với `numRows = 0`, chương trình thay encoder bằng bộ đếm. Mọi lệnh
  dispatch đều bị tính mà không chạy, và làm ca kiểm thử thất bại.

## Khác biệt giữa các nền tảng

- **CUDA** dùng `cuda::atomic_ref<float, cuda::thread_scope_device>` từ
  `<cuda/atomic>`. Chỉ rõ thứ tự như trong sách vì mặc định là `seq_cst`
  (ch17-facts A1). Thiết bị CUDA được tài liệu đối chiếu dùng đoạn 32 byte để hợp nhất
  truy cập. Vòng lặp ELL bắt đầu đúng biên nếu bước lưu là bội của 8 số float
  (ch17-facts A3, phép tính của khóa học). Mỗi vòng của warp 32 luồng đọc 128 byte
  liền nhau ở từng mảng.
- **HIP** dùng cùng mã nguồn. `<cuda/atomic>` đến từ libhipcxx ở ROCm 10.1 trở đi
  (infra-facts B2). AMD ghi nhận dòng 64 và 128 byte. Để căn chỉnh, bước lưu cần là
  bội của 16 hoặc 32 số float. Một wavefront 64 lane đọc 256 byte liền nhau ở mỗi
  vòng ELL (ch17-facts B1). Lab chưa được xác nhận trên phần cứng AMD.
- **Metal** dùng `[[thread_position_in_grid]]` làm chỉ số hàng, và `dispatchThreads`
  tạo đúng `numRows` luồng (ch05-facts C4, C5). Kernel COO khai báo `y` kiểu
  `device atomic_float*` và cộng bằng `atomic_fetch_add_explicit(..., memory_order_relaxed)`
  trong bộ nhớ thiết bị (Metal 3 và Apple7, ch17-facts C1). Kernel ELL gắn cùng bộ đệm
  dưới kiểu `device float*`. Hai dispatch COO và ELL trong cùng compute pass chạy
  theo thứ tự (ch02-facts C9). Apple chưa có tài liệu về đơn vị hợp nhất truy cập,
  quy tắc căn chỉnh hay mô hình phân kỳ (ch17-facts C3). Kết quả của Metal đến từ
  phép đo trên máy.

## Dự đoán trước khi đo

Phép đo dựng bốn ma trận có cùng số hàng, trung bình khoảng 16 phần tử mỗi hàng
và các cột nằm trong phạm vi ±2048 quanh đường chéo.

- `uniform`: mọi hàng dài 16.
- `spread`: độ dài trải đều từ 1 tới 31 theo thứ tự ngẫu nhiên.
- `spread_sorted`: cùng các hàng, sắp dài trước theo JDS ở Mục 17.6. Các hàng giữ
  nguyên chỉ số cột, nên hai hàng kề nhau không còn nhất thiết đọc các đoạn kề nhau của `x`.
- `skewed`: hầu hết hàng dài 16, cứ 512 hàng có một hàng dài 256.

Phép đo chạy `csr`, `ell` (stride = `numRows`), `ell_aligned` (stride làm tròn
lên bội của 32 số float), và với `spread` cùng `skewed` còn chạy `hybrid`
(K = 16, độ dài thường gặp, đo COO và ELL cùng nhau). Ghi các dự đoán sau trước khi chạy.
Trang bài học lưu hai dự đoán đầu theo ID dưới đây.

1. Với `uniform`, lấy thời gian CSR chia thời gian ELL (`ch17/labs/p-lab1-uniform`).
2. Với `skewed`, lấy thời gian ELL chia thời gian CSR, rồi dự đoán dạng hỗn hợp có đạt
   hoặc vượt tốc độ CSR không (`ch17/labs/p-lab1-skewed`). Chương trình in CSR / ELL,
   riêng với `skewed` in thêm ELL / CSR.
3. Các dự đoán không lưu: CSR trên `spread_sorted` có nhanh hơn `spread` không?
   `ell_aligned` có nhanh hơn `ell` không?

Các mô hình của bài đếm số yêu cầu bộ nhớ và số vòng bị phân kỳ, bỏ qua cache.
Apple chưa công bố mô hình hợp nhất truy cập hoặc phân kỳ (ch17-facts C3). Phép đo
cho biết kết quả trên thiết bị của bạn.

## Đọc kết quả

- Kích thước được chọn theo thiết bị. Bắt đầu ở 2^16 + 5 hàng, tăng gấp đôi khi CSR trên
  `uniform` còn chạy dưới 2 ms, tối đa 2^21 + 5 và chỉ khi ma trận `skewed` ở dạng ELL
  còn vừa trong một phần tư bộ nhớ thiết bị báo. Phần `+ 5` cố ý làm `stride = numRows`
  không chia hết cho 8. Định dạng vượt dung lượng sẽ báo bỏ qua cùng số byte cần cấp.
- Kiểm thử kết quả từng định dạng bằng bản CPU trước khi đo. Nếu sai, chương trình báo
  lỗi và không ghi thời gian. Số đo là lượt nhanh nhất trong `--reps` lượt (mặc định 5)
  sau một lượt làm nóng. Metal đo thời gian GPU từ đầu đến cuối một command buffer.
  CUDA và HIP đo thời gian thực phía host qua các lượt khởi chạy và một lần đồng bộ.
- `width`, `stride` cho biết hình dạng của phần ELL. `pad` là tỷ lệ vị trí ELL
  không có phần tử, tính cả các hàng căn chỉnh. `COO` là số phần tử chuyển sang COO.
- `matrix MB` là kích thước định dạng lưu (`matrix_bytes`). Kernel dừng ở
  `nnzPerRow[row]` không đọc phần đệm. Con số này thể hiện số byte vòng lặp
  hết độ rộng sẽ đọc, còn lượt đọc thực tế của kernel có thể ít hơn.
- `GB/s` lấy số byte hữu ích chia thời gian. Số byte hữu ích tính 8 mỗi phần tử cộng
  16 mỗi hàng (một con trỏ hay độ dài, nạp `x` một lần, và đọc rồi ghi `y`).
  Đây là lưu lượng tối thiểu dùng chung làm tử số cho mọi định dạng. Lưu lượng phần
  cứng thực hiện có thể cao hơn.
- `pmpp.py` còn ghi mỗi dòng (`name: spmv`, với `matrix`, `format`, `rows`, `nnz`,
  `width`, `stride`, `k` cho dạng hỗn hợp, `coo_entries`, `seconds`,
  `matrix_bytes`, `pad_fraction`, `gbps`) vào `reports/runs/` để ứng dụng đọc.

Các số đo phản ánh thiết bị của bạn ở kích thước đó.

## Làm thêm

- Bài tập 5 (trang 422) yêu cầu viết kernel JDS. Ma trận `spread_sorted` đã sắp các hàng
  theo thứ tự JDS. Phần còn lại là lưu theo cột không đệm và xây mảng `iterPtr`.
- Bài tập 4 (trang 422) yêu cầu chạy phần COO của dạng hỗn hợp trên host. Đo cách đó
  với K = 16 trên `skewed`, tính cả sao chép, rồi so với kernel đã cung cấp.
- Thay vòng lặp ELL bằng cách đúng còn lại (lặp hết độ rộng và kiểm tra cột, hoặc dừng theo
  `nnzPerRow`), rồi đo cả hai trên `spread` và `skewed`. Cách nào đọc phần đệm?
