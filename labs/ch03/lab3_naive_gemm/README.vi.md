# Lab 3.3 · GEMM cơ bản cho lớp tuyến tính (nửa đầu mốc M1)

Đọc mục 3.4 (trang 59–64), Hình 3.11 (trang 61) và định nghĩa phép nhân ma trận chữ
nhật ở trang 60. Hình 3.11 chỉ triển khai trường hợp ma trận vuông.

Viết kernel của Hình 3.11 cho `C[j x l] = A[j x k] * B[k x l]`, dùng `float`
lưu theo hàng, với kích thước bất kỳ. Mỗi luồng phụ trách một phần tử C, mỗi khối
có 16 × 16 luồng. Trong hình chỉ có một `Width`. Với ba kích thước, mỗi chỗ
xuất hiện `Width` sẽ tương ứng với đúng một trong ba giá trị đó.

Trong lớp tuyến tính, j là kích thước batch (chiều đầu tiên), k là số đặc trưng
đầu vào và l là số đặc trưng đầu ra. B giữ trọng số theo dạng (in, out). PyTorch
lưu trọng số theo dạng chuyển vị, (out, in), và tính `y = x W^T`. Nếu chuẩn bị
`B = W^T` trên host thì kernel này tính cùng kết quả `y`. Một ca kiểm thử làm
đúng như vậy. PyTorch và ggml (llama.cpp) lưu trọng số theo dạng (out, in) và đọc
cả hai toán hạng dọc theo hàng. Lab này dùng quy ước trong sách, đọc toán hạng
thứ hai dọc theo cột. Lab 5.3 giữ nguyên thứ tự đối số và cách lưu để kernel
chia ô có thể thay thế kernel này.

- Sửa `work/kernel.cu`. Viết `naiveGemmKernel` và `launchNaiveGemm`. Lưới phủ l
  theo chiều x và j theo chiều y.
- Sửa `work/kernel.metal` (kernel `naive_gemm`) và `work/launch.mm`
  (`encodeNaiveGemm`). Kernel nhận `[[thread_position_in_grid]]`. Dùng
  `dispatchThreadgroups` để khởi chạy các nhóm nguyên vẹn 16 × 16 và giữ điều
  kiện biên trong kernel. Phép nhân ma trận MPS của PyTorch và backend Metal của
  llama.cpp đều làm tròn lên và kiểm tra biên như vậy. MLX gọi `dispatchThreads`
  để khởi chạy đúng kích thước lưới yêu cầu. Khi đó mọi luồng đều nằm trong miền
  dữ liệu và có thể bỏ điều kiện biên. Cả hai cách đều qua kiểm thử.
- Kiểm thử bằng `python3 labs/pmpp.py run 3.3`. Bắt đầu với `--backend emu`,
  chạy dưới AddressSanitizer để dừng và báo dòng xảy ra truy cập đầu tiên ngoài
  buffer. Tùy chọn `--backend race` chạy các luồng giả lập đồng thời dưới
  ThreadSanitizer để báo khi hai luồng ghi cùng một phần tử.
- Đo hiệu năng bằng `python3 labs/pmpp.py run 3.3 --bench`. Chương trình đo ma
  trận vuông cạnh 256, 512 và 1024, rồi đo lớp 1024 → 4096 ở Lab 5.3 với batch
  1, 16 và 256.

Các phép kiểm thử dùng ma trận vuông và chữ nhật, đầu ra một hàng (kích thước ở
bước giải mã), đầu ra một cột (ma trận nhân vectơ, bài tập 2 trong sách) và chiều
trong bằng 1. C được điền sẵn để phát hiện phần tử chưa được ghi. Khi chạy backend
`race` hoặc thiết bị thật, phép kiểm thử cũng báo nếu có giá trị bị ghi quá cuối C.

Trước khi đo, hãy dự đoán kernel mất thời gian gấp bao nhiêu lần trên GPU của bạn
khi tăng chiều rộng từ 512 lên 1024. Số phép tính tăng tám lần. Thời gian đo được
sẽ là mốc tham chiếu cho Chương 5.

Đây là nửa đầu của M1. Chương 4 hoàn tất mốc này bằng cách chọn cấu hình khởi
chạy từ thông tin truy vấn trên thiết bị thay cho cấu hình cố định 16 × 16.
