# Lab 11.1 — Ba cách quét trong một khối

Sách: mục 11.2 đến 11.4 (trang 254–265), Hình 11.3, 11.5 và 11.8 đến 11.10.

Bạn sẽ viết hai phép quét bao gồm phần tử hiện tại ở cấp khối rồi đo thời gian so với
kernel hai hàng rào trong Hình 11.3, đã được cung cấp. Phép quét ở phần (b) sẽ được
dùng lại trong lab 11.2, 11.3 và 11.6.

Mọi kernel có cùng yêu cầu. Khối b quét đoạn riêng gồm `blockDim.x` phần tử bằng phép
cộng bao gồm phần tử hiện tại và không cần thông tin từ khối khác. n có thể nhận mọi
giá trị từ 1 trở lên. Luồng vượt cuối mảng nạp 0, phần tử trung hòa của phép cộng, vẫn
tham gia mọi hàng rào và shuffle, rồi bỏ qua bước ghi. Kích thước khối là lũy thừa của
hai từ 64 đến 1024, chọn lúc chạy. Vì thế hãy dùng `blockDim.x` thay cho `SEG_SIZE` và
khai báo mảng dùng chung đủ chỗ cho khối lớn nhất.

**Phần bạn làm**

- **(a) `KoggeStoneDoubleBufferKernel`** (Hình 11.5). Bắt đầu từ Hình 11.3 có sẵn và
  bỏ hàng rào thứ hai bằng hai bộ đệm dùng chung đổi vai trò sau mỗi vòng. Khi đó mỗi
  vòng chỉ cần một hàng rào. Luồng không cộng vẫn phải chép giá trị sang bộ đệm bên kia.
  Sau lần đổi cuối, đọc kết quả từ `inBuffer_s`.
- **(b) `warpScan`, `blockScan` và `WarpScanKernel`** (Hình 11.8 đến 11.10), viết để
  chạy trên nhiều backend:
  - Mặt nạ làn có kiểu riêng, `unsigned int` trên CUDA và 64 bit trên HIP. Tránh dùng
    hằng `0xffffffff`.
  - Vòng shuffle chạy khi `stride < warpSize`. Tính `laneIdx()` và `warpIdx()` từ
    `threadIdx.x` cùng `warpSize`, thay vì cố định độ rộng là 32.
  - Khai báo mảng tổng warp trong kernel, đủ cho warp hẹp nhất được nêu trong tài liệu
    (`1024/32` mục), rồi truyền con trỏ vào `blockScan`. Hình 11.9 khai báo mảng trong
    `blockScan`, cách mà Metal từ chối và HIP không đề cập trong tài liệu.
  - Kiểm tra chỉ số trước khi đọc ở giai đoạn 2. Làn không có tổng warp tương ứng
    đưa 0 vào phép quét.
  - Mọi luồng đều gọi `blockScan`, kể cả khi chỉ số vượt cuối mảng.
- **Riêng Metal, (b2) `warp_scan_prefix`**. Dùng cùng phép quét cấp khối nhưng thay phép
  quét từng nhóm SIMD bằng một lần gọi `simd_prefix_inclusive_sum`, để so sánh hàm
  dựng sẵn với vòng lặp của bạn.

## Tệp

- Sửa `work/kernel.cu` (CUDA, HIP và hai trình giả lập): `KoggeStoneDoubleBufferKernel`,
  `warpScan`, `blockScan`, `WarpScanKernel`, `launchKoggeStoneDB` và `launchWarpScan`.
- Sửa `work/kernel.metal` (`ks_double_buffer`, `warp_scan`, `block_scan_shuffle`,
  `warp_scan_shuffle`, `block_scan_prefix`, `warp_scan_prefix`) và `work/launch.mm`
  (`encodeKoggeStoneDB`, `encodeWarpScanShuffle`, `encodeWarpScanPrefix`). Mỗi hàm
  encode trả về false và không dispatch nếu pipeline không chạy được kích thước khối.
  Điều này xảy ra khi số luồng vượt `maxTotalThreadsPerThreadgroup`. Với hai kernel
  dùng nhóm SIMD, khối cũng phải là bội số của `threadExecutionWidth`, và số nhóm
  SIMD trong khối không được vượt số làn của một nhóm.
- Các tệp cấp sẵn trong `../shared-g11/`: `bs_two_barrier.cu` và `.metal` (mốc
  Hình 11.3), `bs_copy.cu` và `.metal` (sao chép đơn giản để làm mốc băng thông) và
  `bs_launch.mm`.

## Lệnh chạy

- Kiểm thử trước với `python3 labs/pmpp.py run 11.1 --backend emu`, rồi chạy
  `python3 labs/pmpp.py run 11.1`.
- Kiểm tra hàng rào bằng `python3 labs/pmpp.py run 11.1 --backend race`.
- Đo bằng `python3 labs/pmpp.py run 11.1 --bench` trên thiết bị thật.
- Thêm `--solution` để chạy lời giải tham khảo.

## Bộ kiểm thử kiểm tra gì

- n nhận 1, 31, 32, 33, 255, 256, 257, 1000, 4097, 100003 và 2^22, với khối 64, 128,
  256 và 1024 luồng. Trình giả lập chạy đến n = 4097, với khối 64 và 256 luồng.
  `race` chạy n = 33 và 1000 với khối 64 luồng, tương ứng 1 và 16 khối, để có cả
  trường hợp nhiều khối chạy cùng lúc. Trên Metal, các kernel dùng nhóm SIMD chỉ
  chạy kích thước hợp lệ với pipeline; trình điều khiển in các trường hợp bị bỏ qua.
- Ba loại dữ liệu. Khi toàn số 1, phần tử i phải thành `i mod block + 1`. Số nguyên
  từ -3 đến 3 cho tổng tiền tố chính xác với mọi thứ tự cộng, nên kết quả phải khớp
  tuyệt đối. Dữ liệu phân bố đều trong [-1, 1] được so với vòng lặp Hình 11.1 chạy
  ở độ chính xác double trên từng đoạn, với sai số cho phép bằng 1e-6 nhân tổng |x|
  từ đầu đoạn đến phần tử đang xét, cộng thêm 1e-6.
- Đầu ra khởi đầu bằng NaN, nên phép thử phát hiện phần tử bị bỏ ghi. Các giá trị
  canh gác đặt sau đầu ra đến hết khối cuối và thêm 16 vị trí. Phép thử báo nếu luồng
  có chỉ số từ n trở đi vẫn ghi.
- Các kernel cấp sẵn cũng được kiểm thử để phát hiện tệp cấp sẵn bị lỗi.

Mỗi backend phát hiện được gì:

- `emu` điền dữ liệu rác vào bộ nhớ dùng chung mỗi khối và chạy từng luồng lần lượt
  theo ba thứ tự cố định. Thiếu nhánh sao chép, thiếu hàng rào trong (a), hoặc dùng
  `threadIdx.x` thay cho chỉ số làn trong `warpScan` đều làm kiểm thử thất bại mỗi lần.
- `race` cho các luồng trong khối và nhiều khối chạy đồng thời dưới ThreadSanitizer.
  Khi thiếu hàng rào, công cụ báo hai dòng mã liên quan.
- Đọc giai đoạn 2 thiếu kiểm tra vẫn qua kiểm thử trên mọi backend ở đây. Dữ liệu
  rác mà làn dư đọc chỉ lan sang các làn sau nó, và không ai lấy kết quả ở đó.
  Kiểm tra chỉ số nhằm ngăn đọc ngoài mảng. Trên wavefront 64 làn, làn 32 đến 63
  sẽ đọc vượt mảng 32 mục (suy luận của khóa học từ Chương 11, mục B1). Hãy giữ
  bước kiểm tra.
- Các kiểm thử trên Mac không bắt được hai lỗi HIP sau. Cả hai trình giả lập đều
  mô hình hóa warp 32 làn, và Metal không có mặt nạ. Hãy kiểm tra bằng cách đọc mã:
  - Mặt nạ `0xffffffff`. HIP từ chối khi biên dịch vì các hàm `_sync` dùng
    `static_assert` để yêu cầu mặt nạ 64 bit (Chương 11, mục B1; tài liệu hạ tầng B3).
  - Cố định độ rộng warp là 32. Trên wavefront 64 làn, vòng lặp dừng ở bước nhảy 16
    sẽ quét riêng từng nửa 32 làn. Cách đó chỉ đúng nếu mọi phép tính khác, gồm chỉ
    số làn, chỉ số warp và điều kiện làn cuối, cũng dùng 32. Trộn hai độ rộng sẽ
    cho kết quả sai (Chương 11, mục B1).

## Khác biệt giữa các backend ngoài phạm vi sách

- **HIP** dùng kiểu mặt nạ nêu trên. `warpSize` là 64 trên gfx9 (Instinct) và 32
  trên phần cứng AMD đời sau. Từ ROCm 7.0, đây không còn là hằng lúc biên dịch
  (Chương 5, mục B5; Chương 10, mục B2). Giống CUDA, các làn dưới bước nhảy nhận
  lại giá trị của mình từ `__shfl_up_sync` (Chương 11, mục A3, B1). Các nhận định
  này chưa được xác minh bằng cách biên dịch hay chạy trên ROCm trong khóa học.
- **Metal** không dùng mặt nạ. `simd_shuffle_up(v, delta)` giữ nguyên `delta` làn
  thấp, như trên CUDA. Tài liệu Metal không nói cách chia nhóm luồng thành các
  nhóm SIMD. Hãy lấy chỉ số làn, chỉ số nhóm SIMD và độ rộng từ
  `[[thread_index_in_simdgroup]]`, `[[simdgroup_index_in_threadgroup]]` và
  `[[threads_per_simdgroup]]` (tài liệu hạ tầng C5). Hàm phụ trợ không thể khai báo
  biến trong vùng nhớ `threadgroup`. Trình biên dịch báo “variables in the
  threadgroup address space cannot be declared in a non-qualified function”
  (Chương 11, mục C2).
- `simd_prefix_inclusive_sum` tính tổng trên các luồng **đang hoạt động** của nhóm
  SIMD. Luồng thoát sớm sẽ không tham gia cộng hay được tính, nên luồng vượt n vẫn
  ở lại kernel và đưa vào 0. Apple không công bố thứ tự cộng. Các bit cuối có thể
  khác kết quả vòng lặp của bạn (Chương 11, mục C1).
- CUDA không có hàm warp scan một lần gọi cho `float`. Thư viện cung cấp
  `cub::WarpScan` và `cooperative_groups::inclusive_scan` trên một ô luồng
  (Chương 11, mục A4).

## Dự đoán trước khi đo

Ghi lại dự đoán trước. Bài học hỏi theo các ID trong ngoặc.

1. Với khối 1024 luồng, bản quét shuffle trong warp nhanh gấp mấy lần kernel
   hai hàng rào (`ch11/labs/p-lab1-warp`)?
2. Chỉ đổi sang hai bộ đệm thì nhanh gấp mấy lần kernel hai hàng rào
   (`ch11/11.3/p-double`, hỏi ở mục 11.3)?
3. Trên Metal, vòng lặp shuffle của bạn nhanh hơn, chậm hơn hay bằng bản gọi
   `simd_prefix_inclusive_sum` một lần? Chênh lệch bao nhiêu?

Sách đếm hai hàng rào mỗi vòng trong Hình 11.3, một mỗi vòng trong Hình 11.5 và hai
hàng rào tổng cộng trong Hình 11.9 (trang 258–265). Sách cũng nêu phép quét chuyển
ít nhất 8 byte mỗi phần tử, và ngay cả sao chép cũng chưa đạt băng thông đỉnh công
bố (trang 272–273). Số hàng rào ảnh hưởng bao nhiêu đến thời gian tùy thiết bị.

## Đọc kết quả

Phép đo quét n = 2^24 số float, một đoạn mỗi khối, với khối 256, 512 và 1024 luồng.
n giảm nếu thiết bị báo dung lượng nhỏ hơn bốn lần mức 128 MiB cần cho đầu vào và
đầu ra. Ở mỗi kích thước khối, phép đo lần lượt chạy kernel sao chép, kernel hai
hàng rào, phần (a), phần (b) và trên Metal có cả (b2).

- `time ms` là thời gian tốt nhất trong năm lần chạy, sau một lần làm nóng không
  tính giờ. Chương trình chạy sao chép không tính giờ trong một phần tư giây trước
  để kernel đo đầu tiên không chịu chi phí đánh thức thiết bị.
- `GB/s` lấy 8 byte mỗi phần tử (đọc 4 byte và ghi 4 byte) chia thời gian. Số này
  biểu thị lượng byte tối thiểu phép quét cần chuyển. Lưu lượng thật của hệ thống
  bộ nhớ có thể khác.
- `of copy` là thông lượng kernel chia cho thông lượng kernel sao chép với cùng
  kích thước khối. Sao chép làm mốc vì nó chuyển cùng số byte trên chính máy này.
  Mức đỉnh do nhà cung cấp công bố có thể khác.

Các hàng kết quả này cũng xuất hiện ở mục 11.3, 11.4 và trang lab. Chúng phản ánh
máy này với đúng kích thước đã đo, và có thể thay đổi theo thiết bị hay đầu vào.

## Làm thêm

- Cho warp scan tự điền phần tử trung hòa trên Metal. Lệnh
  `simd_shuffle_and_fill_up(val, 0.0f, d)` điền 0 vào các làn thấp, giúp bỏ điều
  kiện kiểm tra làn. Lệnh cần Apple8 trở lên, nên M1 không hỗ trợ (Chương 11, mục C1).
  MLX dùng lệnh này với kiểu 8 byte (mục D3).
- Đổi phép quét bao gồm phần tử hiện tại thành phép quét loại trừ phần tử hiện tại
  như lấy mẫu top-p cần (mục 11.1). Thử dịch một làn bằng một shuffle nữa, hoặc
  trừ đầu vào. Cách nào trả lại đúng các giá trị đã tính trong phép quét bao gồm
  phần tử hiện tại, cách nào thêm sai số làm tròn, và tại sao điều đó quan trọng
  ở ranh giới top-p?
