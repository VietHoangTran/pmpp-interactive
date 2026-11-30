# Lab 4.3 · Tìm lỗi hàng rào đồng bộ

Đọc mục 4.3 về quy tắc của `__syncthreads()` (trang 72), mục 4.4 về giả định
thứ tự bất kỳ trong một khối (trang 74) và bài tập 5 (trang 91). Kernel do
khóa học bổ sung.

`work/kernel.cu` và `work/kernel.metal` chứa kernel đảo ngược từng đoạn mảng
tại chỗ. Khối b phụ trách đoạn từ `b*blockDim.x` đến trước `(b+1)*blockDim.x`,
và đoạn cuối dừng ở cuối mảng. Mỗi luồng đọc phần tử vào thanh ghi rồi ghi
vào vị trí đối xứng trong đoạn. Kernel biên dịch được và có **ba lỗi độc lập**.
Hãy tìm và sửa cả ba.

- Sửa `reverseBlocksKernel` trong `work/kernel.cu` và `reverse_blocks` trong
  `work/kernel.metal`. Hai kernel có cùng ba lỗi. Lời khởi chạy
  `launchReverseBlocks(a, n, threadsPerBlock)` và tệp `work/launch.mm` đã đúng.
- Kiểm thử bằng `python3 labs/pmpp.py run 4.3 --backend emu` rồi
  `python3 labs/pmpp.py run 4.3`.

Chương trình điều khiển chọn khối 32, 48, 64 và 96 luồng, rồi các khối bằng
một, hai và bốn lần độ rộng thiết bị báo. CUDA và HIP lấy từ `warpSize`,
Metal lấy từ `threadExecutionWidth` của pipeline. Mỗi khối được thử với
độ dài mảng chia hết và không chia hết kích thước khối.

## Cách chẩn đoán

1. Bắt đầu với `python3 labs/pmpp.py run 4.3 --backend emu`. Trình giả lập
   chạy một luồng đến khi gặp hàng rào hoặc kết thúc, rồi mới chạy luồng
   tiếp theo. Nó dùng ba thứ tự cố định. Kernel cần hàng rào mà thiếu nó
   luôn cho kết quả sai trong mô hình này.
2. Sửa một lỗi rồi chạy lại. Kết quả thay đổi sau mỗi lần sửa. Hãy tìm điểm
   chung của các ca đạt hoặc thất bại, như kích thước khối và độ dài có
   chia hết cho kích thước khối hay không.
3. Nhận diện biểu hiện trên trình giả lập:
   - **Giá trị sai.** Thông báo cho biết phần tử sai đầu tiên, khối và luồng.
   - **Ghi ngoài mảng.** Buffer vừa khít mảng, nên AddressSanitizer dừng ở
     lượt ghi đầu tiên như vậy. Ở đầu báo cáo, xem `WRITE`, khung đầu tiên
     chỉ tới số dòng trong `kernel.cu`, và địa chỉ nằm trước hoặc sau vùng
     hợp lệ bao nhiêu byte. Các ca sau lỗi chưa chạy.
4. `python3 labs/pmpp.py run 4.3 --backend race` chạy các luồng giả lập đồng
   thời dưới ThreadSanitizer. Khi phát hiện đọc và ghi cùng phần tử mà
   thiếu hàng rào giữa hai thao tác, công cụ báo cả hai dòng mã.
   `python3 labs/pmpp.py doctor` cho biết trình biên dịch có thể tạo backend
   `race` không.
5. Chạy trên GPU bằng `python3 labs/pmpp.py run 4.3`. Mảng được đặt giữa
   các phần tử canh biên, mỗi kích thước chạy 40 lần trên dữ liệu mới, và
   ca thất bại báo số lần sai trong 40 lượt.

Hàng rào Metal nhận cờ chỉ vùng nhớ cần bảo đảm thứ tự. Kernel trao đổi dữ
liệu qua bộ nhớ nhóm luồng truyền `mem_flags::mem_threadgroup`. Hãy xác
định cờ đó có phù hợp với kernel này không.

## Thí nghiệm của bài tập 5

Bài tập 5 nêu giả thuyết rằng khối 32 luồng có thể bỏ `__syncthreads()`.
Hãy thử trên thiết bị của bạn sau khi mọi kiểm thử đã qua.

Trước khi chạy, ghi hai dự đoán. Khi bỏ hàng rào, kiểm thử GPU có thất bại
với khối rộng đúng một warp (ca `1 x width`) không? Với khối rộng bốn warp
(`4 x width`) thì sao?

1. Bỏ hàng rào khỏi bản đã sửa của `work/kernel.cu` hoặc `work/kernel.metal`.
2. Chạy `python3 labs/pmpp.py run 4.3 --backend emu`. Mọi ca đều thất bại
   với mọi thứ tự.
3. Chạy `python3 labs/pmpp.py run 4.3` trên GPU năm lần. Với mỗi kích thước
   khối, ghi ca thất bại trong bao nhiêu lần chạy và sai bao nhiêu trong 40
   lượt khởi chạy của ca đó.
4. Đặt lại hàng rào.

Hãy đối chiếu kết quả với các bảo đảm trong `notes/today/ch04-facts.md`:

- Độ rộng phụ thuộc thiết bị. NVIDIA nói `warpSize` thường là 32. HIP báo
  64 trên gfx9 và 32 từ gfx10. Apple chỉ chỉ ra cách đọc độ rộng (A8, B6, C2).
- Từ compute capability 7.0, NVIDIA cho mỗi luồng một bộ đếm chương trình
  riêng và yêu cầu đồng bộ tường minh khi mã cần warp cùng nhịp (A10).
  AMD bảo đảm cùng nhịp trong warp (B5). Tài liệu Apple không nói (C2).
- Khối rộng hơn một warp có nhiều warp. Cần hàng rào để đặt thứ tự giữa
  chúng. NVIDIA mô tả các warp thực thi độc lập (A9). Compute unit AMD
  đổi sang warp thường trú khác khi có warp tạm dừng (B8). Apple mô tả
  các nhóm SIMD tiến triển độc lập nếu thiếu hàng rào nhóm luồng (C2).

Một ca qua 40 lượt cho bạn quan sát 40 lịch thực thi cụ thể. Trình giả lập
chọn ba thứ tự để dễ làm lộ lỗi. Lab này chỉ kiểm tra tính đúng.
