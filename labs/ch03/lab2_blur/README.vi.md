# Lab 3.2 · Làm mờ ảnh

Đọc mục 3.3 (trang 55–59), Hình 3.8 (trang 57).

Viết kernel làm mờ và phần khởi chạy. Mỗi luồng vẫn phụ trách một điểm ảnh đầu ra
như ở Lab 3.1. Giờ mỗi luồng dùng vòng lặp để tính trung bình các điểm ảnh đầu vào
trong một vùng vuông quanh vị trí của nó, bỏ qua phần vùng vượt ra ngoài mép ảnh.

- Sửa `work/kernel.cu` (CUDA, HIP hoặc trình giả lập). Viết `blurKernel` và
  `launchBlur` với khối 16 × 16.
- Sửa `work/kernel.metal` và `work/launch.mm` (Metal). Lệnh khởi chạy gọi
  `dispatchThreadgroups`, nhận số nhóm luồng nên cần làm tròn lên tương tự lưới
  CUDA. Vị trí Metal truyền cho kernel có kiểu không dấu, còn độ lệch trong vùng
  lân cận có thể âm.
- Kiểm thử bằng `python3 labs/pmpp.py run 3.2`. Bắt đầu với `--backend emu`.
- Đo hiệu năng bằng `python3 labs/pmpp.py run 3.2 --bench`.

Trong sách, hằng số `BLUR_SIZE` được khai báo bên ngoài kernel để cố định bán kính
của vùng lân cận. Bài thực hành dùng đối số `r` để có thể đổi bán kính khi đo.
Cạnh của vùng dài 2r + 1 điểm ảnh. Chú thích ở dòng 09 của Hình 3.8 ghi
“BLUR_SIZE x BLUR_SIZE”, còn phần giải thích ở trang 58 cho công thức đúng.

## Các phép kiểm thử

Phép kiểm thử so sánh đầu ra với kết quả tham chiếu trên CPU, cho phép sai lệch
tối đa một mức xám.

- Kích thước và bán kính gồm ảnh 62 × 76 với r = 1, 2 và 3, ảnh 1 × 1, ảnh 1 × 9
  và 9 × 1, ảnh 3 × 3 với r = 3 (vùng lớn hơn ảnh), ảnh 33 × 17 với r = 7 và ảnh
  1500 × 2000 khi chạy trên thiết bị thật. Kích thước ghi theo thứ tự hàng × cột
  như trong sách.
- Ảnh đồng nhất phải giữ nguyên độ đồng nhất sau khi làm mờ.
- Khi có lỗi, báo cáo đếm riêng số điểm ảnh sai ở viền (vùng lấy trung bình vượt
  mép ảnh) và số điểm ảnh sai bên trong. Nếu chỉ viền sai, hãy kiểm tra điều kiện
  biên trong và số chia. Nếu phần bên trong sai, hãy kiểm tra cách ánh xạ luồng
  vào điểm ảnh.
- Trước mỗi lần khởi chạy, bộ kiểm thử điền một giá trị đánh dấu vào toàn bộ đầu
  ra. Điểm ảnh còn giữ giá trị đó chưa từng được ghi.
- Trên trình giả lập, các buffer vừa khít kích thước ảnh. AddressSanitizer dừng
  chương trình khi phát hiện truy cập ngoài buffer và báo dòng xảy ra lỗi. Trên
  thiết bị thật, buffer lớn hơn ảnh và các byte sau vùng đầu ra phải giữ nguyên.
- Ca đầu tiên là ngoại lệ. Kernel nhận 62 hàng trên cùng của một buffer 66 hàng.
  Đọc quá mép phải của một hàng sẽ lấy trúng đầu hàng tiếp theo, vẫn thuộc vùng
  nhớ hợp lệ. Lỗi đó chỉ lộ ra khi so sánh giá trị. Với buffer vừa khít, trình
  kiểm tra truy cập bộ nhớ chỉ bắt được lỗi này ở hàng cuối cùng.

## Trước khi đo

Phép đo làm mờ một ảnh lớn lần lượt với r = 1, 2, 4 và 8.

Khi tăng r từ 1 lên 4, mỗi luồng đọc từ 9 lên 81 giá trị. Hãy dự đoán kernel sẽ
chạy lâu gấp mấy lần trên GPU của bạn rồi thực hiện phép đo. Chương trình sẽ in
tỷ lệ thời gian đo được.
