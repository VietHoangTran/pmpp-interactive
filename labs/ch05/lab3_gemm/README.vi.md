# Lab 5.3 · GEMM cho ma trận kích thước bất kỳ (mốc M2 của dự án)

Tham khảo sách §5.5 (trang 112–115), Hình 5.13 và bài tập mở rộng sang ma trận chữ nhật.

Mở rộng kernel chia ô để tính `C[j x l] = A[j x k] * B[k x l]` với mọi kích
thước. Đây là phép tính của lớp tuyến tính: j là kích thước batch, k là số đầu vào
và l là số đầu ra.

Có ba thay đổi so với Lab 5.2. Trước hết, `Width` trong bản vuông đại diện cho
ba kích thước khác nhau. Thứ hai, kích thước ma trận không còn mặc định là bội số
của độ rộng ô, nên mỗi lượt truy cập bộ nhớ cần kiểm tra biên riêng và số pha
phải làm tròn lên. Cuối cùng, lưới khởi chạy có thể là hình chữ nhật.

- Sửa `work/kernel.cu`, hoặc `work/kernel.metal` và `work/launch.mm` với Metal.
- Kiểm thử bằng `python3 labs/pmpp.py run 5.3`. Trình giả lập chạy với
  AddressSanitizer. Khi thiếu kiểm tra biên dẫn đến truy cập ngoài vùng cấp phát,
  báo cáo sẽ chỉ dòng mã liên quan.
- Đo hiệu năng bằng `python3 labs/pmpp.py run 5.3 --bench`. Phép đo chạy lớp
  có 1024 đầu vào và 4096 đầu ra ở các kích thước batch từ 1 đến 1024.

Trước khi đo, hãy dự đoán thông lượng GFLOP/s ở batch 256 gấp bao nhiêu lần batch 1.
