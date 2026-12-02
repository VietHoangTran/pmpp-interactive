# Lab 11.4 — Quét phân cấp với độ dài bất kỳ

Sách: mục 11.9 (trang 273–276), Hình 11.14 và 11.15.

Lab 11.1 và 11.2 quét riêng từng đoạn của mỗi khối. Ở đây bạn nối các đoạn
thành một phép quét bao gồm phần tử hiện tại trên cả n phần tử, theo hai thiết
kế ba kernel trong sách:

- **Quét–quét–cộng** (Hình 11.14). Kernel 1 quét mọi đoạn và ghi tổng của
  từng đoạn. Kernel 2 quét các tổng đó. Kernel 3 cộng tổng đã quét của mọi
  đoạn trước vào từng phần tử của đoạn hiện tại. Sách tính 16 + 8/S byte
  bộ nhớ toàn cục mỗi phần tử, với S phần tử mỗi đoạn (trang 274).
- **Rút gọn–quét–quét** (Hình 11.15). Kernel 1 chỉ rút gọn mỗi đoạn thành
  một tổng, như Chương 10. Kernel 2 quét các tổng. Kernel 3 cộng tổng của
  các đoạn trước vào phần tử đầu rồi quét đoạn, cho trực tiếp kết quả
  cuối. Sách tính 12 + 12/S byte mỗi phần tử (trang 275).

Sách không in mã của hai thiết kế và cho kernel 2 quét các tổng “trong một
khối” (trang 273). Điều đó giới hạn n ở S × S phần tử. Ở lab này, kernel 2
áp dụng đệ quy cả thiết kế cho các tổng cho đến khi chúng vừa một đoạn. Vì
thế có thể xử lý mọi n trong phạm vi yêu cầu.

Yêu cầu: Một khối `block` luồng giữ một đoạn gồm S = `COARSE_FACTOR` ×
`block` phần tử liền nhau. `COARSE_FACTOR` bằng 4, được định nghĩa một lần
cho mỗi backend (`kernel.cu` cho CUDA, `launch.mm` cho Metal). Trình điều
khiển đọc qua `coarseFactor()`. Kích thước khối là lũy thừa của hai từ 64
đến 1024. n từ 1 đến dưới 2^31. Phần tử ở chỉ số từ n trở đi nạp 0, phần
tử trung hòa của phép cộng, và không ghi. `scratch` chứa
`scratchFloats(n, block)` số float với nội dung ban đầu bất kỳ.

**Phần bạn làm**

- **`scanSegment`**: chuyển `RegisterTiledScanKernel` từ lab 11.2 thành hàm
  thiết bị và bổ sung hai việc. Hàm cộng `carry` vào phần tử đầu trước
  khi quét (kernel 3 trong Hình 11.15) và trả về tổng của đoạn.
- **`ScanSegmentsKernel` và `AddBlockSumsKernel`**: kernel 1 và 3 trong
  Hình 11.14.
- **`ReduceSegmentsKernel` và `ScanWithCarryKernel`**: kernel 1 và 3
  trong Hình 11.15. Phép rút gọn xử lý cùng đoạn như phép quét, với cùng
  kiểu nạp hợp nhất.
- **`scratchFloats`, `launchScanScanAdd`, `launchReduceScanScan`**: tính
  dung lượng bộ nhớ tạm cần cho đệ quy và viết các hàm khởi chạy. Mỗi hàm
  tự gọi lại trên các tổng để thực hiện kernel 2. Bố trí bộ nhớ tạm theo tầng.
- **Metal**: viết các kernel tương ứng trong `kernel.metal`, rồi viết
  `scratchFloats`, `encodeScanScanAdd` và `encodeReduceScanScan` trong
  `launch.mm`. Chúng ghi nhiều lượt dispatch vào cùng compute encoder mà
  trình điều khiển đã mở. Mỗi lượt thấy dữ liệu lượt trước ghi. Apple nêu
  hai lý do: `computeCommandEncoder` thông thường thực thi tuần tự các
  lệnh tính toán, và bộ đệm tạo từ thiết bị được theo dõi xung đột theo
  mặc định (Chương 2, mục C9). Các nhóm luồng không trao đổi với nhau
  trong cùng một dispatch.

## Tệp

- Sửa `work/kernel.cu` (CUDA, HIP và hai trình giả lập): `scanSegment`,
  bốn kernel, `scratchFloats`, `launchScanScanAdd` và `launchReduceScanScan`.
- Sửa `work/kernel.metal` (`scan_segment`, `scan_segments`, `add_block_sums`,
  `reduce_segments`, `scan_with_carry`) và `work/launch.mm`
  (`scratchFloats`, `encodeScanScanAdd`, `encodeReduceScanScan`). Mỗi hàm
  encode trả về false và không dispatch nếu một pipeline không chạy được
  kích thước khối.
- Starter cấp sẵn `warpScan` và `blockScan` từ lab 11.1, `warpReduce` từ
  lab 10.1 và phép kiểm tra `fits` trên Metal. Có thể thay bằng bản của bạn.
- Tệp cấp sẵn trong `../shared-g13/`: `global_copy.cu` và `.metal`
  (sao chép đơn giản làm mốc băng thông), cùng `global_launch.mm`.

## Lệnh chạy

- Kiểm thử trước với `python3 labs/pmpp.py run 11.4 --backend emu` rồi chạy
  `python3 labs/pmpp.py run 11.4`.
- Kiểm tra hàng rào bằng ThreadSanitizer:
  `python3 labs/pmpp.py run 11.4 --backend race`.
- Đo bằng `python3 labs/pmpp.py run 11.4 --bench` trên thiết bị thật.
- Thêm `--solution` để chạy lời giải tham khảo.

Trình giả lập chạy chậm, chủ yếu ở ca ba tầng mô tả dưới đây.

## Bộ kiểm thử kiểm tra gì

- Thiết bị thật: n nhận 1, 2, 255, 256, 257, 1000, 4096, 4097, 65536, 70001,
  2^20 + 1 và 2^24 + 7, với khối 64, 256 và 1024 luồng. Ở khối 64 (S = 256),
  2^24 + 7 đi qua bốn tầng: 65.537 đoạn, rồi 257, rồi 2, rồi 1.
- `emu`: n đến 4097 với khối 64 và 256 luồng, thêm n = 70001 với khối 64.
  Ca đó có 274 đoạn, tổng của chúng tạo 2 đoạn, rồi tổng của 2 đoạn tạo
  1 đoạn. Đệ quy đi qua ba tầng. Ca này chậm nên chỉ dùng dữ liệu số nguyên.
- `race`: n = 1000 và 5000 với khối 64 luồng, tương ứng 4 và 20 khối,
  để chạy nhiều khối cùng lúc.
- Ba loại dữ liệu. Dữ liệu toàn số 1 và số nguyên từ -3 đến 3 cho tổng tiền
  tố chính xác với mọi thứ tự cộng chừng nào tổng |x| chưa vượt 2^24. Trong
  giới hạn đó, kết quả phải khớp tuyệt đối. Vượt giới hạn (toàn 1 ở n =
  2^24 + 7), hoặc với dữ liệu phân bố đều trong [-1, 1], so với vòng lặp
  Hình 11.1 chạy ở độ chính xác double. Sai số cho phép bằng 1e-5 nhân
  tổng |x| đến phần tử đang xét, cộng 1e-6. Mỗi đầu ra đi qua tối đa khoảng
  16 phép cộng làm tròn mỗi tầng. Với 4 tầng, trường hợp xấu nhất là
  64 × 2^-24 ≈ 3.8e-6 nhân tổng đó.
- Mỗi thiết kế chạy hai lần trên cùng bộ đệm. Lần đầu, đầu ra và vùng tạm
  chứa NaN để lộ trường hợp đọc tổng trước khi ghi. Lần hai dùng dữ liệu
  mới và để nguyên những gì lần đầu để lại trong vùng tạm, giúp phát hiện
  kernel cộng vào vùng tạm thay vì ghi đè.
- Có giá trị canh gác sau đầu ra và vùng tạm. Phép thử báo nếu luồng vượt
  n vẫn ghi hay hàm khởi chạy dùng nhiều vùng tạm hơn `scratchFloats` yêu
  cầu. Dữ liệu đầu vào phải giữ nguyên.
- Kernel sao chép cấp sẵn cũng được kiểm thử để phát hiện tệp cấp sẵn bị lỗi.

Mỗi backend phát hiện được gì:

- `emu` chạy từng luồng theo ba thứ tự cố định và điền dữ liệu rác vào bộ
  nhớ dùng chung mỗi khối. Sai chỉ số, thiếu hàng rào và truy cập ngoài
  biên đều làm kiểm thử thất bại.
- `race` chạy đồng thời các luồng của một khối và nhiều khối dưới
  ThreadSanitizer. Công cụ báo hàng rào còn thiếu trong kernel. Lab này
  truyền dữ liệu giữa các khối qua ranh giới khởi chạy, nên phần kiểm
  tra đó chỉ tìm lỗi thứ tự bên trong từng lượt.
- Trình giả lập chạy chậm và không mô hình hóa thời gian. Đo chi phí của
  hai thiết kế trên thiết bị thật.

## Khác biệt giữa các backend ngoài phạm vi sách

- **HIP**: như lab 11.1, mặt nạ làn cần kiểu 64 bit riêng. `warpSize`
  bằng 64 trên gfx9 và 32 trên phần cứng AMD đời sau (Chương 11, mục B1).
  Lab không dùng nguyên tử. Chưa xác minh bằng cách biên dịch hay chạy với ROCm.
- **Metal**: dùng phép quét toàn cục này. Metal không công bố bảo đảm tiến
  triển giữa các nhóm luồng. Một kỹ sư Apple gọi giả định của phép quét
  một lượt là hành vi không xác định (Chương 11, mục C5). Vì vậy kernel
  một lượt của lab 11.5 không có bản Metal. llama.cpp dùng quét–quét–cộng
  với ba lượt dispatch trên Metal. Backend MPS của PyTorch dùng ba lượt
  rút gọn, quét rồi chuyển tổng (Chương 11, mục D1, D4).
- **Metal**: có thể gắn bộ đệm tại một độ lệch byte bằng
  `setBuffer:offset:atIndex:`, nên một bộ đệm tạm chứa được mọi tầng.
  Với mảng `float`, độ lệch phải là bội số của 4 (Chương 6, mục C3).
  Metal cần kernel riêng cho trường hợp không có tổng, nơi CUDA có
  thể truyền `nullptr`.
- **Thư viện**: `DeviceScan` của CUB và phép quét của rocPRIM dùng một lượt
  với tra ngược tách rời. MPSGraph có `cumulativeSum` (Chương 11, A8, B2, C6).

## Dự đoán trước khi đo

Ghi lại dự đoán. Bài học hỏi câu đầu theo ID trong ngoặc.

1. Với n = 2^26 trên thiết bị của bạn, rút gọn–quét–quét nhanh gấp mấy lần
   quét–quét–cộng? Đếm byte cho tỷ lệ 16/12, khoảng 1,33
   (`ch11/11.9/p-rss`, hỏi ở mục 11.9).
2. Mỗi thiết kế đạt bao nhiêu phần trăm thông lượng của kernel sao chép?
   Nếu cả hai chuyển byte với cùng tốc độ kernel sao chép chuyển 8 byte,
   quét–quét–cộng sẽ mất gấp đôi thời gian sao chép và rút gọn–quét–quét
   mất gấp một lần rưỡi.

## Đọc kết quả

Phép đo quét n = 2^26 số float. n giảm nếu thiết bị báo dung lượng dưới bốn
lần mức 512 MB cho đầu vào và đầu ra. Phép đo chạy khối 256 và 1024 luồng
(S = 1024 và 4096). Với mỗi kích thước khối, phép đo chạy sao chép rồi
quét–quét–cộng và rút gọn–quét–quét, kiểm tra kết quả trước khi báo cáo.

- `time ms` là thời gian tốt nhất trong năm lần chạy sau một lần làm nóng
  không tính giờ. Số này gồm mọi kernel ở mọi tầng. Chương trình chạy
  sao chép không tính giờ trong một phần tư giây trước để kernel đo đầu
  tiên không chịu chi phí đánh thức thiết bị.
- `Gelem/s` là n chia cho thời gian, tính theo tỷ phần tử mỗi giây.
- `book B/elem` là số byte bộ nhớ toàn cục mỗi phần tử theo sách (trang
  272–275): 8 cho sao chép, 16 + 8/S và 12 + 12/S cho hai thiết kế.
  `GB/s book` lấy số byte đó nhân n rồi chia thời gian. Đây là lưu lượng
  theo mô hình, nên theo cách đếm này một thiết kế có thể cho GB/s cao
  hơn kernel sao chép.
- `of copy` lấy thời gian sao chép chia cho thời gian của thiết kế.
- Dòng cuối mỗi kích thước khối đặt tỷ lệ đo được cạnh tỷ lệ từ số byte
  trong sách.

Kết quả cũng xuất hiện ở mục 11.9 và trang lab, cạnh kết quả lab 11.5.
Chúng phản ánh máy này với đúng kích thước đã đo. Hãy đo nhiều lần trước
khi so với dự đoán. Nếu các lần chạy khác nhau, độ dao động cũng là một
phần của kết quả đo.

## Làm thêm

- Trang 276 lưu ý một số phép rút gọn Chương 10 giả định toán tử giao
  hoán. Dòng nào trong `ReduceSegmentsKernel` của bạn có giả định đó?
  Xem một luồng gộp những phần tử nào. Bạn sẽ viết lại thế nào nếu toán
  tử chỉ có tính kết hợp và không giao hoán?
- Tăng `COARSE_FACTOR` lên 8. S tăng gấp đôi nên có ít tầng hơn và các
  số hạng 8/S, 12/S giảm một nửa. Thời gian thay đổi ra sao? Xem giới hạn
  bộ nhớ dùng chung trong chú thích đầu `kernel.cu`.
- Đổi sang phép quét loại trừ phần tử hiện tại (mục 11.1), như cấp phát
  bộ nhớ và lấy mẫu top-p cần. Với mỗi thiết kế, phải đổi kernel nào?
