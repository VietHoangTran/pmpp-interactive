# Lab 20.3: Tìm lỗi đồng bộ trong FlashAttention

Sách: mục 20.5 (tr. 492–504), Hình 20.9 đến 20.16. Các mục như (A3) nằm trong
`notes/today/ch20-facts.md`.

`work/kernel.cu` và `work/kernel.metal` chứa kernel FlashAttention của Lab 20.2, với
cùng giao diện và bộ kiểm thử. Cả hai tệp có cùng **ba lỗi độc lập**. Mã vẫn biên
dịch được. Hãy tìm và sửa cả ba lỗi, rồi ghi lại backend nào phát hiện được từng lỗi.

Bạn đã biết loại lỗi của từng trường hợp. Hãy xác định vị trí:

1. Thiếu một hàng rào đồng bộ giữa các lane trong cùng một warp.
2. Thiếu một hàng rào đồng bộ cho cả khối.
3. Một giá trị theo dõi của softmax trực tuyến bị sai. Trường hợp này không liên quan đến đồng bộ.

Nếu chưa làm Lab 20.2, hãy đọc README của lab đó trước. Hai mục "Thiết kế" và "Những
điểm khác với sách" mô tả cách kernel đúng hoạt động.

## Dự đoán trước khi chạy

Sao chép bảng và điền mỗi ô bằng "kiểm thử trượt", "có báo cáo" (ThreadSanitizer
chỉ ra các dòng mã dù số liệu có thể đúng), hoặc "kiểm thử đạt". Câu hỏi
`ch20/labs/q-detector` ở trang thực hành yêu cầu bạn dự đoán cho lỗi 1.

| Lỗi | `emu` | `race` | GPU của bạn |
|---|---|---|---|
| 1. Hàng rào warp | | | |
| 2. Hàng rào khối | | | |
| 3. Giá trị theo dõi | | | |

Dựa vào cách các backend thực thi:

- `emu` thực thi từng luồng một. Luồng chạy đến điểm đồng bộ tiếp theo
  (`__syncthreads()` hoặc bất kỳ lời gọi `_sync` nào của warp, kể cả shuffle), rồi
  nhường cho luồng kế tiếp. Bộ giả lập thử ba thứ tự cố định. Tại shuffle, các lane
  trong warp gặp nhau. Chỉ khi mọi lane đến nơi, chúng mới tiếp tục chạy.
- `race` thực thi đồng thời các luồng dưới ThreadSanitizer. Tương tự GPU, shuffle
  không áp đặt thứ tự truy cập bộ nhớ (A3). `__syncwarp()` và `__syncthreads()` có
  áp đặt thứ tự.
- GPU có thể thực thi các warp chồng lấp theo bất kỳ thứ tự nào. Phần cứng có thể
  giữ các lane trong warp chạy cùng nhịp dù mã không yêu cầu. Tài liệu Apple không
  cam kết các lane trong một SIMD-group chạy cùng nhịp (C4).

## Cách làm

Làm theo các bước tương tự Lab 5.4:

1. `python3 labs/pmpp.py run 20.3 --backend emu`. Thứ tự luồng được xác định trước,
   nên những lỗi mà trình giả lập phát hiện được sẽ làm kiểm thử trượt lặp lại.
   AddressSanitizer dừng ở truy cập ngoài giới hạn và chỉ ra dòng mã. Kernel này
   chạy chậm trong trình giả lập. Hãy chạy lệnh và đọc mã trong lúc chờ.
2. Sửa một lỗi rồi chạy lại. Dạng lỗi kiểm thử có thể thay đổi sau mỗi lần sửa.
3. `python3 labs/pmpp.py run 20.3 --backend race`. ThreadSanitizer chỉ ra hai dòng mã
   có thao tác ghi và đọc xung đột, giúp khoanh vùng hàng rào bị thiếu. Khi trình
   biên dịch nội tuyến hóa hàm, một đầu của cặp có thể chỉ hiện
   `flashAttentionKernel` mà thiếu số dòng. Đầu còn lại vẫn chỉ ra dòng mã. Công cụ
   chỉ thấy xung đột đã xảy ra trong lần chạy đó và chỉ báo mỗi cặp dòng một lần
   trong mỗi lượt. Một lần chạy không có báo cáo chưa đủ để kết luận mã đúng.
4. Chạy trên GPU bằng `python3 labs/pmpp.py run 20.3`. Ghi lại lỗi xuất hiện và lỗi
   bị che khuất. Kiểm thử đạt trên GPU cũng chưa chứng minh mọi lịch chạy đều đúng.
5. Khi cả ba backend đạt kiểm thử, đối chiếu `work/` với `solution/`. Các dòng đã
   sửa đều được đánh dấu trong lời giải.

Khi tìm lỗi, bộ dữ liệu "max xuất hiện muộn" khiến max đang giữ tăng ở mỗi ô lát.
Vì vậy, lỗi đổi thang thường xuất hiện trước ở bộ dữ liệu này. Thông báo lỗi cho
biết hàng, đầu attention và cách sinh dữ liệu.

## Tệp

- `work/kernel.cu` (CUDA, cũng biên dịch cho HIP và hai trình giả lập) và
  `work/kernel.metal` là các tệp cần sửa.
- `work/launch.mm` là mã host Metal tham chiếu của Lab 20.2. Mã chọn `B_c` cho thiết
  bị, dùng giá trị đó để biên dịch `kernel.metal`, kiểm tra pipeline rồi điều phối
  kernel. Mã này hoạt động đúng.
- `main.cpp` là trình điều khiển. Bộ kiểm thử, lời giải CPU và dung sai dùng lại từ
  Lab 20.2, trong `../shared-g11/flash_test.hpp`. GPU dùng cùng các kích thước, còn
  trình giả lập dùng bài toán nhỏ (`emu`: n = 1, 33, 64, 70. `race`: n = 33 và 40).

Lab 20.2 đã đo hiệu năng của kernel này.
