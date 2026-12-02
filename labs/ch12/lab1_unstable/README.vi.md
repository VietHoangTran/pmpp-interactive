# Lab 12.1: ba cách lọc không ổn định

Sách: mục 12.2 đến 12.4 (trang 290–297), Hình 12.2, 12.3 và 12.6.

Viết ba phép lọc không ổn định ghi ra mảng riêng cho các khóa kiểu `unsigned int`. Giữ khóa
nếu nó nhỏ hơn `threshold`. Cả ba nhận cùng đối số `(input, output, n, threshold,
outputSize)` và để các khóa được giữ trong `output[0, *outputSize)` theo thứ tự bất kỳ.

- `filterAtomicKernel` (Metal: `filter_atomic`), Hình 12.2. Mỗi luồng nhận một khóa.
  Luồng giữ khóa lấy vị trí bằng một lệnh `fetch_add` qua `cuda::atomic_ref` phạm vi
  thiết bị trên `*outputSize` (relaxed), rồi ghi khóa vào vị trí đó.
- `filterWarpAggregatedKernel` (Metal: `filter_warp_aggregated`), phiên bản Hình 12.3
  dựa trên hành vi được tài liệu mô tả. Mọi làn biểu quyết bằng `__ballot_sync` trên mặt
  nạ đầy đủ kiểu `lane_mask_t`. Warp dừng nếu kết quả biểu quyết bằng 0. Làn giữ khóa có
  chỉ số nhỏ nhất (`maskFfs(vote) - 1`) làm trưởng, thực hiện một phép nguyên tử cộng
  `maskPopc(vote)`. Lệnh shuffle với mặt nạ đầy đủ chuyển vị trí đầu cho mọi làn.
  Mỗi làn giữ khóa cộng số làn giữ đứng trước nó, `maskPopc(vote & (((lane_mask_t)1 << lane) - 1))`.
  Chỉ số làn được tính theo `warpSize`.
- `filterPrivatisedKernel` (Metal: `filter_privatised`), Hình 12.6. Dùng danh sách
  riêng `BLOCK_DIM` vị trí và bộ đếm riêng trong bộ nhớ dùng chung. Tăng bộ đếm riêng
  bằng phép nguyên tử phạm vi khối, dùng ba rào đồng bộ, và thực hiện một phép nguyên tử
  phạm vi thiết bị cho mỗi khối để giữ chỗ trong danh sách chung. Khi ghi ra, luồng k
  chép mục k trong danh sách riêng.

Tệp và lệnh:

- Sửa `work/kernel.cu` (ba kernel và các hàm gọi `launchFilterAtomic`,
  `launchFilterWarpAggregated`, `launchFilterPrivatised`), `work/kernel.metal` (ba
  kernel tương ứng trên Metal) và `work/launch.mm` (điều phối).
- Bên gọi đặt `*outputSize` về 0 trước mỗi lượt. Kernel không thực hiện bước này.
- Hệ thống build đặt `BLOCK_DIM` (mặc định 256). Mỗi luồng nhận một khóa, một khối có
  `BLOCK_DIM` luồng. Trên Metal, một nhóm có `BLOCK_DIM` luồng hoặc ít hơn nếu
  pipeline không chạy được đến mức đó.
- `lane_mask_t`, `maskPopc` và `maskFfs` đã có ở đầu `work/kernel.cu`. Đọc phần
  giải thích trước khi dùng.
- `provided/copy_keys.cu`, `.metal` và `.mm` (`launchCopyKeys`, `copy_keys`,
  `encodeCopyKeys`) chép n khóa để làm mốc băng thông. Các tệp này cũng được kiểm thử
  và giữ nguyên khi làm lab.
- Kiểm thử: `python3 labs/pmpp.py run 12.1`. Bắt đầu với `--backend emu`, rồi
  `--backend race`.
- Đo trên GPU: `python3 labs/pmpp.py run 12.1 --bench`.

## Khác biệt so với sách

- **Điều kiện giữ.** Sách để `cond(val)` làm chỗ trống và không định nghĩa. Lab dùng
  `val < threshold`, trong đó `threshold` là đối số kernel để chương trình kiểm thử
  và benchmark chọn được tỷ lệ khóa giữ lại.
- **Kiểu mặt nạ.** Hình 12.3 lưu mặt nạ bằng `unsigned int`, tạo mặt nạ các làn có
  chỉ số nhỏ hơn bằng `(1 << laneIdx()) - 1` và gọi `__popc` và `__ffs`. Cách này
  đúng cho warp 32 làn. Trên HIP, mã không biên dịch. Sửa một dòng có thể giúp biên
  dịch nhưng kết quả vẫn sai. Mọi hàm nội tại `_sync` trên HIP đòi mặt nạ 64 bit và
  `__ballot_sync` trả về `unsigned long long`. `__popc` và `__ffs` nhận 32 bit,
  còn `1 << lane` có hành vi không xác định với làn 32 đến 63 trên wavefront 64 làn
  (`notes/today/ch12-facts.md` B1). Vì thế mặt nạ có kiểu riêng `lane_mask_t`
  (`unsigned` trên CUDA và trình giả lập, `unsigned long long` khi có `__HIPCC__`).
  Đếm bit qua hàm phụ có kiểu, với bản mẫu bị xóa để sai kiểu đối số thành lỗi biên
  dịch (cách của llama.cpp, D1). Phép dịch dùng `(lane_mask_t)1 << lane`.
- **Biểu quyết thay cho `__activemask`.** Hình 12.3 gọi `__activemask()` bên trong
  nhánh và coi kết quả là tập các làn giữ khóa. Hướng dẫn NVIDIA nêu rằng
  `__activemask()` không xác định được những làn nào chạy nhánh đó. Nó chỉ chụp các làn
  đang hội tụ tại lúc gọi (A1). Kernel trong sách vẫn đúng vì mỗi tập làn chụp được lấy
  một vùng riêng và lệnh shuffle `_sync` hội tụ lại tập đó. Số phép nguyên tử có thể
  lớn hơn một mỗi warp. Biểu quyết với mọi làn, bên ngoài nhánh, cho đúng tập làn giữ
  khóa. Vì vậy không luồng nào thoát trước biểu quyết, luồng ngoài phạm vi bỏ phiếu 0
  và shuffle dùng mặt nạ đầy đủ vì mọi làn đều chạy nó. Header của AMD nêu rằng
  `__activemask()` của họ chính xác (B1). Apple không công bố bảo đảm tương ứng
  (C3), nên kernel Metal cũng gọi các hàm nhóm SIMD từ mọi luồng.
- **Không cần nhóm cooperative.** Nhóm làn gộp truy cập ở Hình 12.4 và hàm
  `num_threads()` (tên CUDA hiện dùng cho `size()` trong sách, A5) không cần thiết
  ở đây. Biểu quyết cho cùng làn trưởng, số đếm và hạng, đồng thời biên dịch được cho
  HIP.
- **Bên gọi đặt bộ đếm về 0** cho cả ba kernel. Sách chỉ nêu điều này ở Hình 12.2
  (trang 291).
- **Phép nguyên tử trên HIP.** `<cuda/atomic>` đến từ libhipcxx của AMD trên HIP.
  Bản build HIP của khóa học liên kết `libhipcxx::libhipcxx` khi CMake tìm thấy thư
  viện (đi kèm ROCm 10.1 trở lên, `notes/today/infra-facts.md` B2). Thiếu thư viện
  thì mã dùng `<cuda/atomic>` không biên dịch. Mã khóa học vẫn chưa được xác minh
  trên máy ROCm có thư viện. Lab vì vậy có nhánh thay thế: bên cạnh mỗi
  `cuda::atomic_ref`, viết `atomicAdd` kiểu cũ dưới `#if defined(__HIPCC__)`.
  Theo tài liệu HIP, lệnh này dùng relaxed và hợp lệ trên bộ nhớ dùng chung lẫn toàn
  cục (B1), không cần thư viện bổ sung. Lời giải tham khảo có mẫu để đối chiếu.

Trên Metal, các hàm nguyên tử chỉ nhận kiểu nguyên tử. Bộ đếm dùng `device atomic_uint*`
và bộ đếm riêng dùng `threadgroup atomic_uint`, không có tham số chọn phạm vi
(`notes/today/infra-facts.md` C1). Các bước cấp warp dùng bốn hàm nhóm SIMD liệt kê trong
`work/kernel.metal` (ch12-facts C1). Điều phối bằng `dispatchThreadgroups` để các luồng
có chỉ số từ n trở đi vẫn tồn tại và tham gia.

## Chương trình kiểm thử kiểm tra gì?

Phép lọc không ổn định có thể xếp các khóa giữ lại theo thứ tự bất kỳ, nên trình chạy
không so trực tiếp hai mảng. Với mỗi đầu vào, nó kiểm tra `*outputSize` bằng số khóa mà
phép lọc tuần tự giữ. Nó sắp xếp `output[0, count)` và danh sách của phép lọc tuần tự rồi
so sánh để phát hiện mất hoặc lặp khóa. Nó còn kiểm tra mọi ô từ `count` đến trước `n`
vẫn giữ giá trị đánh dấu `0xFFFFFFFF` đã ghi trước khi gọi. Các khóa đều nhỏ hơn 2^24,
nên giá trị đánh dấu không thể là khóa. Sau đó trình chạy lại đặt `*outputSize` về 0,
gọi kernel lần thứ hai và lặp lại ba phép kiểm tra.

- Kích thước: 1, 31, 32, 33, 255, 256, 257, 1000, 4099. Trên GPU có thêm 65537,
  2^20 và 3 × 2^20 + 17. Nền tảng `race` dừng ở 1000 vì mỗi luồng trong khối
  chạy bằng một luồng hệ điều hành.
- Khóa phân bố đều trong [0, 2^24) với tỷ lệ giữ 0, 0.001, 0.03, 0.5, 0.97 và 1.
- Các mẫu: giữ tất cả, bỏ tất cả, chỉ giữ khóa cuối, chỉ giữ khóa 31 trong mỗi nhóm
  32, chỉ giữ khóa 32 đến 63 trong mỗi nhóm 64, giữ xen kẽ, và dải 40 giữ xen dải 40
  bỏ vượt qua ranh giới warp và khối. Mẫu “32 đến 63” đặt mọi khóa được giữ vào nơi
  mặt nạ 32 bit không nhìn thấy trên wavefront 64 làn. Trên trình giả lập, Metal và
  NVIDIA, đây là một mẫu kiểm thử bổ sung.

Mỗi nền tảng cho thấy gì:

- `emu` chạy một luồng mỗi lần cho đến rào đồng bộ, lệnh `_sync` cấp warp hoặc tới
  lúc luồng kết thúc. Thiếu rào sẽ cho kết quả sai ở ít nhất một trong ba thứ tự chạy
  luồng. AddressSanitizer dừng khi ghi ngoài phạm vi và chỉ dòng mã. Lệnh `++`
  thông thường trên bộ đếm không cho kết quả sai ở đây vì luồng không bị ngắt giữa
  lệnh.
- `race` chạy các luồng đồng thời dưới ThreadSanitizer và báo hai luồng truy cập
  cùng vùng nhớ mà thiếu đồng bộ, kèm cả hai dòng nguồn.
- GPU chỉ để lộ khóa mất hoặc lặp khi lịch chạy tình cờ làm lỗi xuất hiện.

## Trước khi đo

`--bench` tăng n từ 2^22 đến khi phép chép cấp sẵn mất ít nhất 3 ms, với tối đa
2^26 khóa và tổng bộ nhớ đầu vào cộng đầu ra không vượt một phần tư dung lượng thiết bị
báo. Sau đó nó đo ba phép lọc với khóa phân bố đều, ở tỷ lệ giữ 0, 0.001, 0.01, 0.03,
0.1, 0.25, 0.5, 0.75 và 1. Lấy thời gian tốt nhất trong 5 lần và kiểm tra chính xác
mọi kết quả trước khi báo cáo. Chương trình in mili giây và GB/s theo lưu lượng tối
thiểu của phép lọc (đọc 4n byte, ghi 4 byte mỗi khóa giữ lại và 4 byte cho bộ đếm).
Phép chép dùng 8n byte mỗi lần, bằng mức của phép lọc giữ mọi khóa. Thời gian đặt
`*outputSize` về 0 không được tính.

Ghi dự đoán trước:

1. Tại tỷ lệ giữ nào kernel nguyên tử trực tiếp chậm hơn kernel tư hữu hóa nhiều nhất?
   Ghi một số từ 0 đến 1 (trang lab lưu dưới `ch12/labs/p-lab1-worst`).
2. Ở tỷ lệ giữ 0.5, thời gian của kernel nguyên tử trực tiếp chia cho thời gian của
   kernel gộp theo warp bằng bao nhiêu? (`ch12/labs/p-lab1-agg`)

Mô hình trong sách (mục 12.2, trang 291) tính mỗi khóa được giữ là một phép nguyên tử
tuần tự trên cùng bộ đếm. Tỷ lệ giữ càng cao thì tranh chấp càng nhiều. Kernel tư hữu
hóa dùng một phép nguyên tử trên bộ đếm chung mỗi khối ở mọi tỷ lệ. Tuy vậy, tỷ lệ giữ
tăng cũng làm tăng số byte truyền và số phép nguyên tử trên bộ đếm riêng.

Nếu tỷ lệ thứ hai gần 1 thì trình biên dịch có thể đã gộp các phép nguyên tử trực tiếp,
để Hình 12.2 chạy giống Hình 12.3. Sách nói trình biên dịch làm vậy (trang 294). NVIDIA
chỉ nêu trong một bài blog cập nhật năm 2017 rằng điều này xảy ra “trong nhiều trường
hợp” và không đưa điều kiện (`notes/today/ch12-facts.md` A7). Backend LLVM của AMD có
một lượt tối ưu chuyển phép nguyên tử cùng địa chỉ thành đúng trình tự biểu quyết, tính
hạng, chọn làn trưởng và phát giá trị như Hình 12.3. Lượt này bật mặc định từ `-O1`
trở lên (B4, đọc ở LLVM thượng nguồn, chưa xác nhận với `amdclang++` của ROCm 10.2).
Apple không công bố thông tin tương ứng. Hãy dùng số đo trên thiết bị của bạn để xác
định tỷ lệ, và xem mã đã biên dịch (PTX hoặc SASS, hoặc hợp ngữ AMDGPU) để biết trình
biên dịch đã làm gì.

Các số liệu phản ánh thiết bị chạy phép đo.
