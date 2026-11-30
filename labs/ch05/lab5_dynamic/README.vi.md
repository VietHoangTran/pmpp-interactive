# Lab 5.5 · Chọn độ rộng ô khi chạy

Tham khảo sách §5.6 (trang 116–118), Hình 5.14. Bản in của hình có một số lỗi.
Bài học chỉ ra từng lỗi.

Viết kernel chia ô có kiểm tra biên. Truyền độ rộng ô làm đối số thay cho
`#define` và dùng bộ nhớ chia sẻ cấp động:

- CUDA dùng một mảng `extern __shared__` không ghi kích thước, tự chia thành hai ô.
  Truyền số byte của mảng làm tham số thứ ba trong cấu hình khởi chạy.
- Metal dùng tham số kernel `threadgroup float*` gắn với `[[threadgroup(0)]]`.
  Host chọn dung lượng bằng `setThreadgroupMemoryLength:atIndex:`.

Chương trình điều khiển truy vấn giới hạn thiết bị, tính độ rộng ô lớn nhất
có thể dùng, rồi kiểm thử các độ rộng 4, 8, 16 và độ rộng lớn nhất bằng cùng
một bản biên dịch.

- Sửa `work/kernel.cu`, hoặc `work/kernel.metal` và `work/launch.mm` với Metal.
- Kiểm thử bằng `python3 labs/pmpp.py run 5.5`.
- Đo bằng `python3 labs/pmpp.py run 5.5 --bench`. Phép đo dùng ma trận rộng
  512, 1024, 2048 và 4096 với mọi độ rộng ô là lũy thừa của hai còn vừa giới hạn.
  Phép đo Lab 5.2 có thể chọn các độ rộng ma trận này: nó bắt đầu ở 512 rồi
  tăng gấp đôi đến khi kernel cơ bản chạy đủ lâu để đo, tối đa 4096. Trang bài
  thực hành so sánh hai kernel ở độ rộng ma trận Lab 5.2 đã chọn. Hãy chạy phép
  đo Lab 5.2 trên cùng backend.

Trước khi đo, hãy dự đoán. Với cùng ô rộng 16 và cùng độ rộng ma trận, kernel này
nhanh hơn, chậm hơn hay bằng kernel Lab 5.2, nơi độ rộng ô là hằng số lúc biên
dịch? Giải thích lý do.
