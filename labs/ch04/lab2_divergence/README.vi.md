# Lab 4.2 · Đo chi phí phân kỳ warp

Đọc mục 4.5 (trang 79–82), Hình 4.9 và 4.10. Sách minh họa hai dạng phân kỳ
bằng các đoạn mã trong hình. Lab triển khai thành ba kernel.

Theo mục 4.5, warp có luồng chọn các nhánh khác nhau thực thi từng lượt, mỗi
lượt chạy một nhánh và tạm ngừng các luồng còn lại. Lab dùng các mẫu rẽ nhánh
do chương trình điều khiển chọn để đo chi phí đó trên thiết bị của bạn.

**Phần bạn viết** gồm ba kernel và mã khởi chạy. Mỗi mảng có `n` phần tử,
và luồng `i` của lưới phụ trách phần tử `i`.

- `branchKernel` tính `out[i]` bằng `pathA(in[i], iters)` khi `which[i] == 0`,
  còn lại dùng `pathB(in[i], iters)`. Mỗi luồng chạy một nhánh. Đây là dạng
  của Hình 4.9 với dữ liệu thay cho điều kiện `threadIdx.x < 24`.
- `selectKernel` tính cùng `out[i]`, nhưng luồng điều khiển của mỗi luồng
  không phụ thuộc `which[i]`.
- `loopKernel` tạo `out[i]` từ `in[i]` sau `trips[i]` lượt `stepA`. Đây
  là dạng của Hình 4.10. `trips[i]` có thể bằng 0.

## Các tệp

- Sửa `work/kernel.cu` (CUDA, HIP, trình giả lập). Viết ba kernel và
  `launchBranch`, `launchSelect`, `launchLoop`.
- Sửa `work/kernel.metal` (`branch_kernel`, `select_kernel`, `loop_kernel`)
  và `work/launch.mm` (`encodeBranch`, `encodeSelect`, `encodeLoop`).
- Dùng nguyên `paths.h` và `paths.metal.h`. Chúng định nghĩa `pathA`,
  `pathB`, `stepA` và `stepB`. Hai nhánh có cùng số bước `iters`. Chú
  thích trong `paths.h` giải thích vì sao chúng dùng vòng lặp.
- Chương trình điều khiển dùng kernel thăm dò có sẵn `provided/simd_probe.metal`.

Hai chi tiết trên Metal:

- `kernel.metal` dùng `#include "paths.metal.h"`, nhưng chương trình biên
  dịch lúc chạy và Apple chỉ tài liệu hóa việc nhập thư viện Metal mặc định
  theo cách đó (`notes/today/ch05-facts.md`, C7). Chương trình ghép nội dung
  header trước khi biên dịch. Thông báo vẫn chỉ tới `kernel.metal` và số dòng.
- Khởi chạy nhóm luồng nguyên vẹn bằng `dispatchThreadgroups` như chú thích
  trong `launch.mm` giải thích.

## Lệnh chạy và kiểm thử

- Kiểm thử bằng `python3 labs/pmpp.py run 4.2 --backend emu` rồi
  `python3 labs/pmpp.py run 4.2`.
- Đo trên thiết bị thật bằng `python3 labs/pmpp.py run 4.2 --bench`.

Bộ kiểm thử chạy tám mẫu A và B (tất cả A, tất cả B, nửa đầu mảng là A, xen
theo warp, chia đôi lane mỗi warp, xen theo lane, một lane mỗi warp và chia
ngẫu nhiên theo hạt giống). Khối rộng 1, 2 hoặc 8 lần độ rộng warp. Độ dài
mảng có thể chia hết hoặc không chia hết kích thước khối. `selectKernel` phải
trùng kết quả với `branchKernel`. `loopKernel` được thử với số lượt bằng 0,
tăng dần, cùng dãy đã xáo trộn và một giá trị cố định. Kiểm thử kiểm tra
giá trị. Cần phép đo để quan sát cách viết bỏ nhánh ảnh hưởng tốc độ ra sao.

## Lấy độ rộng ở đâu?

Các mẫu dùng độ rộng mà thiết bị báo.

- CUDA và HIP dùng `warpSize` từ thuộc tính thiết bị. Warp của một luồng là
  chỉ số tuyến tính trong khối chia độ rộng. NVIDIA công bố quy tắc chia.
  AMD công bố thứ tự tuyến tính và dùng cách tính lane tương tự trong ví dụ
  (`notes/today/ch04-facts.md`, A8 và B6).
- Metal dùng `threadExecutionWidth` của pipeline đã biên dịch. Đặc tả để
  cách chia nhóm SIMD phụ thuộc triển khai (C2). Chương trình điều khiển
  chạy kernel thăm dò cùng hình dạng, đọc nhóm và lane của từng luồng rồi
  dựng các mẫu như “một lane mỗi nhóm SIMD”. Kết quả kiểm thử in các giá trị
  quan sát. Kernel thăm dò khác kernel bạn viết, nên quan sát cho biết hành
  vi thiết bị ở lần chạy thăm dò. Xem chú thích trong `provided/simd_probe.metal`.
- Trình giả lập không chạy các luồng của warp cùng nhịp và không mô phỏng chi
  phí. Nó thử logic với độ rộng giả định 4, 32 và 64.

## Dự đoán trước khi đo

1. Mỗi warp chia đều các lane cho hai nhánh. `branchKernel` sẽ mất thời gian
   gấp bao nhiêu lần mẫu đã sắp xếp với cùng khối lượng việc (nửa đầu mảng
   chọn A, nửa sau chọn B)?
2. Trên cùng mẫu chia đều, cách tính cả hai nhánh rồi chọn nhanh hơn hay chậm
   hơn rẽ nhánh?

Sau đó hãy tự tính thêm. Theo mô hình ở trang 80, warp chạy bao nhiêu lượt
khi một lane chọn B và các lane còn lại chọn A? Với `loopKernel`, cùng
các số lượt lặp nhưng một lần được sắp xếp và một lần xáo trộn, cách nào
chậm hơn? Vì sao trường hợp mọi luồng dùng số lượt trung bình cũng đáng so?

## Đọc kết quả

Phép đo tăng `iters` đến khi trường hợp tất cả A chạy đủ lâu rồi in một hàng
cho mỗi mẫu:

- `branch ms` đo `branchKernel` trên mẫu đó.
- `sorted, same mix` đo `branchKernel` với cùng số A và B, nhưng đưa A lên
  trước. Lượng phép tính giữ nguyên và cách bố trí thay đổi.
- `branch / sorted` đo tác động của bố trí, là tỷ lệ ở dự đoán đầu.
- `select ms` và `select / branch` dành cho dự đoán thứ hai.

Ba hàng tiếp theo của `loopKernel` lần lượt dùng số lượt đã sắp, cùng số lượt
xáo trộn và mọi số lượt bằng trung bình. Độ rộng và kích thước khối có ở dòng
đầu và trong từng hàng được ghi.

Đối chiếu số đo với tài liệu trong `notes/today/ch04-facts.md`. NVIDIA mô
tả warp phân kỳ chạy từng nhánh với các luồng ngoài nhánh bị vô hiệu hóa
(A9). AMD mô tả hai nhánh chạy nối tiếp và nêu thực thi có điều kiện như
cách `selectKernel` dùng (B7). Tài liệu Apple không mô tả cơ chế hay chi phí
phân kỳ nhóm SIMD (C4), nên dùng bảng từ máy bạn.

Số đo áp dụng cho ba kernel trên máy của bạn ở kích thước đã thử. Nhánh
chỉ vài lệnh có thể được trình biên dịch đổi thành lệnh chọn. Tài liệu nhà
cung cấp không quy định khi nào phép đổi xảy ra (A9, C4).
