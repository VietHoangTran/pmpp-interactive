# Lab 2.3 — Các phép toán theo từng phần tử của Transformer (mốc M0)

Xem mục 2.3 đến 2.6, trang 26–39 của sách. Cấu trúc kernel nằm ở Hình 2.10, trang 35. Phép biến đổi affine nằm ở bài tập 9, Hình 2.15, trang 42. Hàm phụ trợ dùng chung dựa vào hàng `__host__ __device__` của Hình 2.11, trang 36, và bài tập 10. Phép cộng bias, nhân hệ số, cộng phần dư và phiên bản Metal là phần bổ sung của khóa học. [Bản tiếng Anh](README.md)

Viết ba kernel, hàm khởi chạy tương ứng với mỗi kernel và một hàm host nối cả ba phép toán trên thiết bị.

- `addBiasKernel` tính `Y[r][j] = X[r][j] + bias[j]` cho tensor kích thước `rows x d` và bias gồm `d` giá trị. Mỗi luồng xử lý một phần tử. Tensor có hai chiều, còn lưới luồng được trải phẳng thành một chiều.
- `scaleShiftKernel` tính `Y[i] = alpha * X[i] + beta` qua `scaleShift`. Trình biên dịch tạo hai phiên bản của hàm phụ trợ này, một cho host và một cho thiết bị.
- `addResidualKernel` cộng tại chỗ bằng `X[i] += R[i]`.
- `launchAddBias`, `launchScaleShift` và `launchAddResidual` chỉ tính số khối với 256 luồng mỗi khối rồi khởi chạy.
- `blockTail` tính `y = alpha * (x + bias) + beta + r` cho các mảng host. Chép đầu vào sang thiết bị một lượt, khởi chạy ba kernel liên tiếp, kiểm tra một lần, chờ một lần, chép kết quả về một lượt rồi giải phóng bộ nhớ.

Các mốc sau dùng cùng quy ước. Tensor `float` lưu theo hàng (row-major), chiều batch đứng đầu. Kernel nhận con trỏ thiết bị và kích thước tường minh. Mỗi kernel đi cùng một hàm `launch<Name>`. Bản tham chiếu CPU nằm trong `main.cpp`. Hàm khởi chạy chỉ tính kích thước lưới rồi khởi chạy kernel. Bên gọi chịu trách nhiệm đọc trạng thái lỗi và chờ, nhờ đó có thể xếp nhiều kernel liên tiếp trong khi dữ liệu vẫn nằm trên thiết bị. Các mốc sau sẽ gọi lại `launchAddBias`, `launchScaleShift` và `launchAddResidual`.

## CUDA, HIP và trình giả lập

Sửa `work/kernel.cu`. Hàm `scaleShiftOnHost` và macro `CHECK` đã được cung cấp.

## Metal

Sửa `work/kernel.metal` với hàm phụ trợ `scale_shift` và ba kernel `add_bias`, `scale_shift_k`, `add_residual`. Sửa `work/launch.mm` với `encodeAddBias`, `encodeScaleShift`, `encodeAddResidual` và `blockTail`.

Mỗi hàm `encode` ghi một lệnh điều phối vào encoder mà bên gọi đã mở. `blockTail` đưa cả ba lệnh vào một command buffer và chờ một lần. Theo tài liệu Apple, `computeCommandEncoder` thông thường thực thi các lệnh điều phối theo thứ tự. Buffer được tạo từ thiết bị mặc định theo dõi xung đột truy cập, nên mỗi lệnh điều phối thấy dữ liệu lệnh trước đã ghi (`notes/today/ch02-facts.md`, C9).

Metal không có `scaleShiftOnHost` hay bài kiểm thử dành cho hàm đó. Mọi hàm trong tệp `.metal` là mã GPU, viết bằng ngôn ngữ riêng và biên dịch riêng với chương trình host. Tài liệu Apple không nêu cách biên dịch một định nghĩa cho cả CPU và GPU (`notes/today/ch02-facts.md`, C7). Hàm `scale_shift` trong `kernel.metal` chỉ đóng vai trò hàm phụ trợ `__device__`. Các dự án như llama.cpp dùng chung tệp tiêu đề cho hằng số và struct, còn hàm được viết riêng cho mỗi phía (D2).

Giữ nguyên tên và chữ ký của các hàm. Giữ nguyên chương trình điều khiển trong `main.cpp`. Từ thư mục gốc, bắt đầu bằng trình giả lập. Sau đó có thể bỏ `--backend emu` để thử các backend khả dụng.

```sh
python3 labs/pmpp.py run 2.3 --backend emu
```

Đo hiệu năng trên thiết bị thật.

```sh
python3 labs/pmpp.py run 2.3 --bench
```

## Kiểm thử kiểm tra những gì?

Mỗi hàm khởi chạy được kiểm thử riêng trên tensor đã nằm sẵn trên thiết bị. Các kích thước là `1 x 1`, `1 x 257`, `3 x 100`, `4 x 256` và `7 x 33`. Thiết bị thật kiểm thử thêm `64 x 4099). Trong số đó, chỉ một kích thước có tổng số phần tử chia hết cho 256.

- Mọi giá trị đầu vào nằm trong khoảng 1 đến 4, và mọi kết quả đúng cách xa 0. Đầu ra ban đầu là NaN, nên bộ kiểm thử nhận ra phần tử chưa được luồng nào ghi.
- Bias thay đổi theo cột. Mọi kích thước trừ `1 x 1` đều có số hàng ít hơn số cột. Dùng chỉ số hàng để tra bias hoặc đổi chỗ hàng và cột sẽ cho kết quả sai.
- Bộ kiểm thử đọc lại đầu vào sau lời gọi và kiểm tra dữ liệu còn nguyên. Riêng `addResidual` được kiểm tra theo phép cộng tại chỗ.
- Kernel nhân hệ số được đối chiếu với bản tham chiếu CPU. Trên CUDA, HIP và trình giả lập, từng phần tử còn được so với `scaleShiftOnHost` theo dung sai của bộ kiểm thử. Hai kết quả có thể khác ở mức bit. Trình biên dịch có thể gộp phép nhân và phép cộng thành một phép chỉ làm tròn một lần, và hai lượt biên dịch cho host và thiết bị có thể chọn khác nhau.
- Nếu luồng truy cập vượt biên tensor, AddressSanitizer trên trình giả lập sẽ dừng lần chạy và chỉ dòng trong kernel. GPU có thể không báo lỗi. Trên GPU, chương trình điều khiển đặt một vùng giá trị đánh dấu sau mỗi tensor rồi kiểm tra chúng còn nguyên.
- `blockTail` được so với chuỗi ba phép toán tương ứng trên CPU, ở cùng các kích thước. Hàm phải trả 0, giữ nguyên đầu vào và ghi đè mọi phần tử của `y_h`, vốn được khởi tạo bằng NaN.

## Trước khi đo

Ghi một dự đoán. Ở kích thước mà phép đo chọn, giữ dữ liệu trên thiết bị cho cả chuỗi ba phép toán sẽ nhanh gấp bao nhiêu lần so với chuyển dữ liệu đi và về riêng cho từng phép?

Mục 2.3 đếm được 9 lượt truyền cỡ tensor so với 5 lượt cho một chuỗi mà mỗi phép toán đem theo một tensor đầy đủ. Trong lab này, bias chỉ là một hàng và phép nhân hệ số dùng hai số vô hướng. Hãy đếm số lượt sao chép cỡ tensor của mỗi cách. Thiết bị sẽ quyết định số lượt đó tốn bao nhiêu thời gian.

Phép đo tăng kích thước tensor bằng cách giữ 4096 cột và nhân đôi số hàng cho đến khi một kernel chạy đủ lâu để đo, tối đa 2²⁶ phần tử. Phép đo dừng sớm nếu cấp phát thất bại. Sau đó chương trình thực hiện hai phép so sánh.

- Đo từng kernel trên dữ liệu đã nằm sẵn trên thiết bị và in lượng truy cập bộ nhớ toàn cục được yêu cầu mỗi giây. Hai phép cộng yêu cầu 12 byte mỗi phần tử, còn phép nhân hệ số yêu cầu 8 byte. Đây là lưu lượng tính theo yêu cầu truy cập. Chẳng hạn, `addBias` yêu cầu đọc đi đọc lại cùng một hàng bias.
- Đo một lời gọi `blockTail` rồi so với cùng ba phép toán được chạy thành ba lượt chuyển riêng. Chương trình điều khiển ghép các hàm khởi chạy hoặc ghi lệnh của bạn, với lượt chép vào và chép ra riêng cho mỗi phép. Cuối cùng nó in tỉ lệ thời gian.

Trên Metal, các lượt đi và về chép mảng host vào buffer dùng chung rồi chép kết quả ra (C3). Số đo phản ánh chi phí của giao diện nhận mảng host. Nếu giữ dữ liệu trong buffer dùng chung xuyên suốt, các lượt chép này được bỏ qua.

## Tình trạng lời giải tham khảo

Lời giải đã được xác nhận trên Metal, kiểm tra bằng trình giả lập và kiểm tra ở bước biên dịch front-end. Nó chưa được chạy trên thiết bị CUDA hoặc HIP.
