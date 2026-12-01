# Lab 10.1 — Một phép tính tổng, ba kernel

Sách: các mục 10.6 đến 10.10 (tr. 236–248), Hình 10.10, 10.13, 10.16, 10.18,
10.20 và bài tập 5 (tr. 250).

Bạn sẽ viết ba phép rút gọn tính tổng và so thời gian chạy với hai kernel đầu tiên
đã được cung cấp theo sách. Phép rút gọn hai giai đoạn trong một khối ở phần (b)
sẽ được dùng lại để tính softmax và argmax trong lab 10.3, mốc M4 của dự án.

**Phần bạn thực hiện**

- **(a) `SharedMemorySumReductionKernel`** (Hình 10.10). Khối b rút gọn hàng b gồm
  `2*blockDim.x` số float vào `out[b]`. Mỗi luồng cộng hai phần tử ngay lúc nạp chúng,
  rồi cây trong bộ nhớ dùng chung hoàn tất phép tính. Hình 10.10 ghi vào `*output`
  nhưng thiếu tham số `output`. Hãy bổ sung tham số.
- **(b) `warp_reduce` và `TwoStageWarpLevelSumReductionKernel`** (Hình 10.13 và 10.16),
  viết để dùng được trên nhiều backend. Xử lý các hàng giống phần (a). Mỗi warp rút
  gọn các giá trị của mình bằng shuffle. Làn 0 của mỗi warp chuyển tổng qua bộ nhớ
  dùng chung. Sau một hàng rào, warp 0 rút gọn các tổng ấy.
  - Dùng kiểu riêng cho mặt nạ làn, `unsigned int` trên CUDA và kiểu 64 bit trên HIP.
    Tránh giá trị hằng `0xffffffff`.
  - Vòng lặp shuffle bắt đầu từ `warpSize/2`. Tính làn và warp từ `threadIdx.x`
    và `warpSize`, để mã làm việc được với nhiều độ rộng.
  - Mảng tổng theo warp có `1024/32` ô, tính theo warp hẹp nhất trong tài liệu.
  - Chặn lượt đọc ngoài mảng ở giai đoạn 2. Làn không có warp tương ứng dùng 0.
- **(c) `CoarsenedSumReductionKernel`** (hoàn thiện Hình 10.18 và 10.20, kèm bài tập 5).
  Hỗ trợ n bất kỳ. Hệ số gộp việc là đối số khi chạy. Mỗi luồng trước hết cộng nối
  tiếp `2*coarse` phần tử cách nhau `blockDim.x`. Phần tử ngoài mảng đóng góp 0.
  Sau phép rút gọn hai giai đoạn trong khối như ở (b), mỗi khối thực hiện một
  `fetch_add(..., cuda::memory_order_relaxed)` qua
  `cuda::atomic_ref<float, cuda::thread_scope_device>` như trong sách. Bản HIP dùng
  `atomicAdd` của API cũ, xem phần bên dưới. Hàm khởi chạy đặt `*out` về 0 bằng
  `cudaMemset` rồi khởi chạy `ceil(n / (2*coarse*block))` khối.

Mỗi hàm khởi chạy nhận kích thước khối là lũy thừa của hai từ 64 đến 1.024,
để bộ kiểm thử có thể thử nhiều cấu hình.

## Tệp cần xem

- Sửa `work/kernel.cu` cho CUDA, HIP và hai trình giả lập. Tệp chứa ba kernel,
  `warp_reduce`, `launchSharedMemorySum`, `launchTwoStageWarpSum` và
  `launchCoarsenedSum`.
- Sửa `work/kernel.metal` (`shared_memory_sum`, `warp_reduce`, `two_stage_warp_sum`,
  `coarsened_sum`) và `work/launch.mm` (`encodeSharedMemorySum`, `encodeTwoStageWarpSum`,
  `encodeCoarsenedSum`). Mỗi hàm encode trả về false và bỏ qua lần khởi chạy nếu
  khối vượt `maxTotalThreadsPerThreadgroup` của pipeline. Hai kernel dùng SIMD-group
  cũng từ chối khối có số luồng không chia hết cho độ rộng `threadExecutionWidth`
  hoặc có số SIMD-group vượt số làn trong một SIMD-group.
- Mã được cung cấp gồm `SimpleSumReductionKernel` (Hình 10.5) và
  `ConvergentSumReductionKernel` (Hình 10.8) trong `../shared/inplace_sum.cu`,
  `../shared/inplace_sum.metal` và `../shared/inplace_launch.mm`. Mỗi khối rút gọn
  một hàng ngay tại chỗ. Dùng các kernel này để so sánh.

## Lệnh chạy

- Kiểm thử bằng `python3 labs/pmpp.py run 10.1 --backend emu` trước, rồi chạy
  `python3 labs/pmpp.py run 10.1`.
- Kiểm tra phép nguyên tử bằng `python3 labs/pmpp.py run 10.1 --backend race`.
- Đo với `python3 labs/pmpp.py run 10.1 --bench` trên thiết bị thật.
- Thêm `--solution` để dùng lời giải tham khảo.

## Bộ kiểm thử kiểm tra gì?

- Phần (a), (b) và hai kernel có sẵn chạy với 1, 3 và 37 hàng, ở kích thước khối
  64, 128, 256 và 1.024 luồng. Trình giả lập dùng 1 và 3 hàng với khối 64 và 256
  luồng. `race` dùng 2 hàng với khối 64 luồng. Metal dùng những khối pipeline
  chấp nhận, và trình chạy in các khối bị bỏ qua. Cả hai kernel có sẵn đều được
  kiểm thử để phát hiện lỗi trong các tệp cung cấp.
- Phần (c) dùng n bằng 1, 2, 31, 32, 33, 255, 256, 257, 1000, 4097, 100003 và
  2^22, với hệ số 1, 2, 3 và 8, ở kích thước khối 64 và 256 luồng. Hai giá trị n
  cuối chỉ chạy trên thiết bị thật. Với `race`, dùng n bằng 33, 1000 và 4097
  với khối 64 luồng để phần lớn trường hợp có ít nhất 4 khối chạy đồng thời.
- Có ba loại dữ liệu. Dãy toàn số 1 và dãy số nguyên từ −3 đến 3 cho tổng float
  chính xác bất kể thứ tự cộng, nên kết quả phải khớp tuyệt đối. Các giá trị phân bố
  đều trong [−1, 1] được phép sai lệch trong 1e-6 nhân tổng |x|, cộng 1e-6.
  Thành phần dung sai tuyệt đối có mặt vì phép nguyên tử float của CUDA trên bộ nhớ
  toàn cục đưa các số dưới chuẩn về 0 (ch10 facts A6).
- Đầu ra khởi tạo là NaN để phát hiện hàng kernel bỏ sót. Mỗi ca ở phần (c) chạy
  hai lần trên cùng đầu ra. Hàm khởi chạy phải đặt lại `*out` về 0 ở mỗi lần.

Các lỗi từng backend có thể phát hiện

- `emu` điền dữ liệu rác vào bộ nhớ dùng chung của mỗi khối rồi chạy từng luồng theo
  ba thứ tự cố định. Hàng rào đặt sai, lượt đọc giai đoạn 2 thiếu điều kiện chặn hoặc
  luồng thoát trước shuffle đều khiến kiểm thử thất bại trong mỗi lần chạy, dù lỗi
  có thể chỉ xuất hiện ở một phần trong ba thứ tự.
- `race` chạy các khối đồng thời dưới ThreadSanitizer. Nếu dùng
  `*output += partialSum` thay phép nguyên tử, công cụ sẽ báo dòng mã gây tranh chấp.
  `emu` không thấy lỗi thiếu phép nguyên tử này.
- Metal chạy trên GPU thật. Trên máy dùng để xây dựng lab, lượt đọc giai đoạn 2
  thiếu điều kiện chặn lại vượt qua kiểm thử vì phần bộ nhớ threadgroup chưa ghi
  tình cờ chứa 0. Hãy bắt đầu với `emu`.
- Trên Mac cần đọc mã để kiểm tra hai lỗi HIP, gồm mặt nạ `0xffffffff` và vòng lặp
  bắt đầu ở 16. Cả hai trình giả lập mô phỏng warp 32 làn, còn Metal không dùng mặt
  nạ. HIP từ chối mặt nạ 32 bit lúc biên dịch vì các hàm `_sync` dùng `static_assert`
  đòi mặt nạ 64 bit. Với wavefront 64 làn, vòng lặp bắt đầu ở 16 cộng riêng từng nửa
  wavefront (ch10 facts B1, infra facts B3).

## Khác biệt giữa các backend

- **HIP** dùng kiểu mặt nạ đã nêu. `warpSize` là 64 trên gfx9 (Instinct) và 32 trên
  các dòng AMD về sau. Ở độ rộng 64, khối 1.024 luồng có 16 warp, nên lượt đọc
  giai đoạn 2 cần điều kiện chặn (ch10 facts B2). Trên HIP, `<cuda/atomic>` đến
  từ libhipcxx. Bản dựng HIP của khóa học chỉ liên kết thư viện ở nơi ROCm cung cấp
  (infra facts B2). Vì thế tệp chỉ nạp tiêu đề khi `__HIPCC__` chưa được định nghĩa,
  và bản HIP gộp tổng bằng `atomicAdd(output, value)` của API cũ, cũng có thứ tự
  relaxed và phạm vi thiết bị (infra facts A1, B1). Bản ROCm ở đây chưa được biên
  dịch hoặc chạy để xác minh.
- **Metal** dùng `simd_shuffle_down(v, delta)` và không có mặt nạ. Tài liệu Metal
  không quy định cách chia threadgroup thành các SIMD-group, nên lấy chỉ số nhóm và
  làn qua `[[simdgroup_index_in_threadgroup]]` và `[[thread_index_in_simdgroup]]`.
  Tính `t / width` có thể sai (ch04 facts C2). Đọc độ rộng qua
  `[[threads_per_simdgroup]]`. Phép nguyên tử float cần `device atomic_float*` và
  `atomic_fetch_add_explicit` với `memory_order_relaxed`, có từ Metal 3 trên
  Apple7 trở đi (infra facts C1). Metal không có `cudaMemset` trong lượt tính.
  Bộ đệm dùng chế độ lưu trữ chia sẻ và command buffer chưa được gửi. Do đó
  `launch.mm` có thể ghi 0 qua `out.contents` từ CPU (ch05 facts C6).
- Các kernel Metal có sẵn chuyển tổng từng phần qua bộ nhớ thiết bị. Hàng rào của
  chúng là `threadgroup_barrier(mem_flags::mem_device)` (ch05 facts C2).

## Dự đoán trước khi đo

Hãy ghi câu trả lời trước khi chạy đo. Bài học dùng các mã câu hỏi dưới đây.

1. Trên mỗi hàng, kernel hai giai đoạn sẽ nhanh gấp bao nhiêu lần kernel đơn giản
   (`ch10/labs/p-lab1-warp`)?
2. Hệ số gộp việc nào từ 1 đến 128 sẽ nhanh nhất trên mảng có từ 2^26 số float?
   Trình chạy nhân đôi n trên thiết bị nhanh, tối đa 2^28, và chỉ bắt đầu với n
   thấp hơn khi thiếu bộ nhớ. Xem phần đọc kết quả (`ch10/10.10/p-coarse`).
3. Với cùng đầu vào, 20 lần chạy bản nguyên tử sẽ cho bao nhiêu kết quả khác nhau
   (`ch10/10.9/p-distinct`)?

Với 256 phần tử, sách tính hiệu suất sử dụng tài nguyên thực thi là 30% cho kernel
đơn giản và 66% cho kernel gom các luồng hoạt động (tr. 231 và 234). Số yêu cầu bộ
nhớ toàn cục lần lượt là 141, 36 và 9 cho kernel đơn giản, kernel gom luồng và
kernel dùng bộ nhớ dùng chung (tr. 235 và 237). Mức chênh lệch thời gian phụ thuộc
vào thiết bị của bạn.

## Đọc kết quả

Bộ đo in ba bảng. Bài học cũng dùng các hàng này ở mục 10.8, 10.9, 10.10 và
trang bài lab.

- **`rows`** đo bốn kernel theo hàng trên 2^24 số float, chia thành các hàng 512
  giá trị với khối 256 luồng. Mỗi lần đo nhận một bản đầu vào vừa tải lên vì
  các kernel có sẵn ghi đè đầu vào. Trình chạy cho thiết bị khởi động bằng một
  phần tư giây làm việc ngoài thời gian đo để tránh cộng chi phí ấy vào kernel
  đầu tiên. `time ms` là thời gian tốt nhất trong năm lần. `GB/s` lấy số byte đầu
  vào (4 byte mỗi float) chia cho thời gian đó. Đây là lượng dữ liệu phép tính
  tổng cần đọc, còn lượng dữ liệu hệ thống bộ nhớ thực sự di chuyển có thể khác.
- **`any length`** đo kernel gộp việc trên một mảng với các hệ số từ 1 đến 128.
  n bắt đầu ở 2^26 và nhân đôi trong khi hệ số 1 mất dưới nửa mili giây, với trần
  là 2^28 phần tử và một phần tư dung lượng bộ nhớ thiết bị báo cáo. `blocks` là
  số khối được khởi chạy. Trên CUDA và HIP, thời gian tính cả `cudaMemset` cho
  một số float trong hàm khởi chạy. Trên Metal, CPU ghi 0 ngoài thời gian đo.
- **`determinism`** chạy kernel gộp việc 20 lần trên cùng 2^24 số float với hệ số 1
  và đếm số mẫu bit khác nhau trong 20 kết quả.

Mỗi con số gắn với máy và kích thước dữ liệu cụ thể trong phép đo.

## Thử thêm

Bảng về tính lặp lại thể hiện sự khác biệt giữa hai thiết kế nhiều khối trong
sách. Phép gộp nguyên tử cộng tổng các khối theo thứ tự chúng hoàn thành. Ghi
tổng từng khối rồi rút gọn bằng kernel thứ hai giữ thứ tự cố định (tr. 245–246).
CUB gọi hai chế độ là `not_guaranteed` và `run_to_run`, trong đó `run_to_run`
là mặc định của `cub::DeviceReduce` (ch10 facts A13). Hãy thử ghi tổng từng khối
ở phần (c) vào mảng, rút gọn mảng bằng kernel phần (b), rồi đếm lại số kết quả
khác nhau. Điều này quan trọng với mô hình ngôn ngữ khi một prompt cần cho
cùng chuỗi token. Vài bit cuối của mẫu số softmax có thể quyết định token nào
thắng khi hai xác suất gần bằng nhau trong giải mã tham lam.
