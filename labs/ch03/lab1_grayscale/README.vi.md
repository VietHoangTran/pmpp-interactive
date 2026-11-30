# Lab 3.1 — Chuyển ảnh màu sang ảnh xám

Xem mục 3.2, trang 48–55 của sách, Hình 3.4 ở trang 53 và lệnh khởi chạy ở trang 50. [Bản tiếng Anh](README.md)

Viết kernel chuyển ảnh RGB sang ảnh xám và hàm khởi chạy. Dùng một luồng mỗi điểm ảnh, lưới hai chiều gồm các khối hai chiều làm tròn lên, phép kiểm tra biên cho luồng ngoài ảnh và hai độ lệch phẳng. Đầu ra dùng một byte mỗi điểm ảnh, đầu vào dùng ba byte. Tính độ xám theo công thức L = 0,299 r + 0,587 g + 0,114 b, rồi bỏ phần lẻ để ghi một byte.

- Sửa `work/kernel.cu` cho CUDA, HIP và trình giả lập, gồm `colorToGrayscaleKernel` và `launchGrayscale`. Hàm khởi chạy nhận hình dạng khối qua đối số. Dùng đối số đó thay cho giá trị 16 cố định.
- Sửa `work/kernel.metal` và `work/launch.mm` cho Metal. Kernel đọc các buffer `uchar` thông thường và nhận vị trí từ `thread_position_in_grid`. Hàm khởi chạy dùng `setBytes` để truyền hai kích thước và `dispatchThreads` để tạo lưới đúng bằng ảnh.

Bắt đầu kiểm thử từ thư mục gốc bằng trình giả lập.

```sh
python3 labs/pmpp.py run 3.1 --backend emu
```

Sau đó có thể bỏ `--backend emu` để thử các backend khả dụng. Để đo thời gian trên thiết bị thật, chạy lệnh sau.

```sh
python3 labs/pmpp.py run 3.1 --bench
```

Kích thước được ghi theo cách của sách, hàng trước cột. Ảnh 62 × 76 có 62 hàng, mỗi hàng 76 điểm ảnh, nên `height` bằng 62 và `width` bằng 76.

## Bốn chỗ cần sửa trong Hình 3.4

Hãy thử tự tìm bốn điểm khác nhau giữa bản in và lời giải. Bộ kiểm thử cũng có thể giúp bạn phát hiện chúng.

1. **Ép kiểu.** Dòng 19 in `(unsigned char) 0.21f*r+0.71f*g+0.07f*b`. Ép kiểu có độ ưu tiên cao hơn `*`, nên chỉ áp dụng cho `0.21f`, biến nó thành 0 và làm mất thành phần đỏ. Trình biên dịch không báo lỗi. Hãy đặt cả tổng trong ngoặc.
2. **Các hệ số.** Mã in ghi 0,21, 0,71 và 0,07. Phần văn bản ở trang 52 đưa 0,299, 0,587 và 0,114. Lab dùng bộ thứ hai, có tổng bằng 1 nên giữ nguyên màu trắng. Bộ trong mã in có tổng 0,99.
3. **Thứ tự đối số.** Khai báo in nhận `(Pout, Pin, width, height)`, còn lời gọi trang 50 truyền `(Pin_d, Pout_d, m, n)`. Lab đặt đầu vào trước trong cả hai.
4. **Tên hàm.** Mã in dùng `colortoGrayscaleConvertion`, phần văn bản dùng `colorToGrayscaleConversion`. Lab dùng `colorToGrayscaleKernel`.

Hai chi tiết nhỏ hơn là `Pin` có định tính `const` và lưới được làm tròn lên bằng phép chia nguyên ở chỗ trang 50 viết `ceil(m/16.0)`.

Kernel Metal là phần mở rộng của lab. Nó có cùng bẫy ép kiểu do dùng cùng ngữ pháp. Ngoài ra, `uchar3` trong Metal Shading Language chiếm bốn byte. Dùng con trỏ `uchar3` cho các điểm ảnh ba byte sẽ đọc sai dữ liệu.

## Kiểm thử kiểm tra gì?

Đầu ra được so với bản tham chiếu CPU, cho phép lệch một mức xám về mỗi phía. Phép ép kiểu bỏ phần lẻ, nên thứ tự cộng ba tích mà trình biên dịch chọn có thể làm byte chênh một đơn vị.

- Trước hết là các ảnh màu đồng nhất: đỏ thuần, lục thuần và lam thuần cho 76, 149 và 29, còn trắng cho 255.
- Tiếp theo là ảnh chuyển sắc có nhiễu ở các kích thước 62 × 76 (ảnh trong sách), 16 × 16, 1 × 1, 1 × 300, 300 × 1, 33 × 17 và 64 × 80. Trên thiết bị thật có thêm 1500 × 2000. Mỗi ảnh được chạy với khối 16 × 16, 32 × 8 và 8 × 32 luồng.
- Trước mỗi lần khởi chạy, buffer đầu ra được điền một giá trị đánh dấu. Điểm ảnh vẫn giữ giá trị đó là điểm ảnh chưa được ghi. Thông báo lỗi sẽ đếm chúng.
- Trên trình giả lập, buffer có đúng kích thước ảnh và AddressSanitizer dừng ở truy cập đầu tiên ngoài buffer, rồi chỉ dòng kernel. Trên thiết bị thật, bộ kiểm thử thêm byte phía sau ảnh và kiểm tra các byte đó giữ nguyên.

## Trước khi đo

Phép đo chạy một ảnh lớn với các khối 8 × 8, 16 × 16, 32 × 32, 256 × 1 và 1 × 256 luồng, bỏ qua hình dạng mà thiết bị từ chối.

Khối ngang 256 × 1 và khối dọc 1 × 256 khởi chạy cùng số luồng, và mỗi luồng làm cùng lượng việc. Điểm khác là các luồng cùng khối xử lý một dãy điểm ảnh theo hàng hoặc theo cột. Hướng dẫn NVIDIA nói số chiều là cách tổ chức chỉ số. Cùng đoạn đó nói x thay đổi nhanh nhất khi đánh số luồng, điều này ảnh hưởng cách chia chúng vào warp. Hãy dự đoán thời gian khối dọc chia cho thời gian khối ngang. Sau đó chạy phép đo để đối chiếu. Chương 4 và 6 giải thích vì sao hai cách có thể khác về tốc độ.
