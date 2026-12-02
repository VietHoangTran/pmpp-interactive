# Lab 12.3: lọc ổn định bằng phép quét

Sách: mục 12.5 (trang 297–298, Hình 12.7 và 12.8), mục 12.6 (trang 298–300, Hình
12.9 và 12.10) và bài tập 1, 3, 4 (trang 302). Các mã tham chiếu như (A1) và (D4)
nằm trong `notes/today/ch12-facts.md`.

Viết hai phép lọc ổn định ghi ra mảng riêng cho các khóa `unsigned int`. Giữ khóa
nếu `key < threshold`. Các khóa giữ lại xuất hiện theo thứ tự đầu vào, ghi liên tiếp
từ `output[0]`. `*outputSize` nhận số khóa. Bên gọi bảo đảm `n >= 1`. Khi không
có khóa, không có khóa cuối để ghi số đếm và hàm gọi sẽ khởi chạy không khối nào,
điều HIP từ chối (`notes/today/ch02-facts.md` B4). Do đó hai hàm gọi không cần xử
lý trường hợp này. Cả hai phép lọc không chờ giữa các khối, nên chạy được trên CUDA,
HIP và Metal. Hình 12.8 gọi phép quét toàn lưới trong một kernel và cần khối chờ các
khối đứng trước. Chỉ CUDA công bố bảo đảm để cách đó an toàn (A10, B6, C4). Lab 12.5
xây dựng phiên bản ấy.

**Phần A, bài tập 1: ba bước.**

- `keepFlagsKernel`: `keep[i]` bằng 1 nếu giữ khóa, bằng 0 nếu bỏ.
- Phép quét cấp sẵn: `offset` là phép quét loại trừ của `keep`.
- `scatterKernel`: ghi khóa giữ lại vào `output[offset[i]]`. Luồng xử lý khóa cuối
  ghi `*outputSize = offset[n-1] + keep[n-1]`.
- `launchStableFilterFlags(input, output, n, threshold, outputSize, keep, offset, scanScratch)`
  chạy ba bước theo thứ tự.

**Phần B, bài tập 3 và 4 theo dạng rút gọn rồi quét.** Khối `b` phụ trách một phân
đoạn gồm `256 * coarse` khóa, xử lý trong `coarse` vòng, mỗi vòng 256 khóa liên
tiếp để lượt đọc được gộp.

- `countKeptKernel`: mỗi vòng, từng warp đếm khóa giữ lại bằng một lượt biểu quyết
  rồi đếm số bit 1. Cộng các tổng warp trong bộ nhớ dùng chung. Một luồng ghi
  `blockCounts[b]`.
- Phép quét cấp sẵn chuyển `blockCounts` thành `blockOffsets`.
- `stagedScatterKernel`: khối đọc lại từng vòng của phân đoạn. Vị trí của mỗi khóa
  được giữ trong bộ đệm dùng chung bằng số khóa giữ ở các vòng trước, cộng số khóa
  giữ ở các warp trước trong vòng này, cộng số làn giữ có chỉ số nhỏ hơn trong cùng
  warp. Số hạng cuối là tổng tiền tố nhị phân ở trang 293: lấy AND giữa kết quả
  biểu quyết và mặt nạ các làn có chỉ số nhỏ hơn, rồi đếm bit 1. Hết các vòng, các
  luồng liền nhau chép dải trong bộ đệm vào `output[blockOffsets[b] + j]`.
  Khối cuối ghi `*outputSize`. Bộ đệm là `extern __shared__`, rộng
  `256 * coarse * 4` byte, tức 16 KiB khi hệ số gộp việc là 16.
- `launchStableFilterStaged(input, output, n, threshold, outputSize, blockCounts,
  blockOffsets, scanScratch, coarse)`.

Phần B có cấu trúc của `torch.nonzero_static` trên CUDA trong PyTorch (đếm theo khối,
quét số đếm, ghi theo vị trí, D4) và `nonzero` trên MPS (ba lượt điều phối, D5).

Quy tắc biểu quyết trong mã CUDA của phần B:

- Biểu quyết cả warp bằng `__ballot_sync`. Mọi làn đều gọi, bất kể giữ hay bỏ và
  kể cả quá cuối đầu vào. Với luồng điều khiển đồng nhất, kết quả chính là tập các
  làn giữ khóa. Tránh gọi `__activemask()` trong nhánh như Hình 12.3. NVIDIA lưu ý
  rằng kết quả không xác định được tập làn warp thực thi một nhánh nhất định (A1).
- Dùng kiểu cấp sẵn `lane_mask_t` cho mọi mặt nạ và `maskPopc` để đếm bit 1. Trên
  HIP, mặt nạ rộng 64 bit và `__popc` sẽ bỏ nửa trên mà không báo lỗi (B1).
  Không dùng `0xffffffff`.
- Tính chỉ số làn và warp từ `threadIdx.x` và `warpSize`, tránh cố định bằng 32.

Trên Metal, biểu quyết và đếm bit được thay bằng `simd_sum(keep ? 1u : 0u)`, hạng
được tính bằng `simd_prefix_exclusive_sum(keep ? 1u : 0u)` (C1). Mọi luồng đều gọi.

## Các tệp

- Sửa `work/kernel.cu` (CUDA, HIP và cả hai trình giả lập).
- Sửa `work/kernel.metal` (các hàm `keep_flags`, `scatter_flags`, `count_kept`,
  `staged_scatter` đã có chữ ký) và `work/launch.mm` (`encodeStableFilterFlags`,
  `encodeStableFilterStaged`). Mỗi hàm mã hóa nhiều lượt điều phối vào cùng một
  compute encoder nhận được, với phép quét cấp sẵn ở giữa. Encoder tạo bằng
  `computeCommandEncoder` thông thường chạy các lượt điều phối theo thứ tự và cho
  lượt sau thấy dữ liệu mà lượt trước đã ghi (`notes/today/ch02-facts.md` C9).
  Đây là cách tương ứng với ba lượt chạy trên một luồng CUDA. Đọc độ rộng nhóm SIMD
  từ `threadExecutionWidth` của pipeline. Đặt dung lượng bộ nhớ nhóm luồng bằng
  `setThreadgroupMemoryLength:atIndex:` (bội số của 16 byte, `ch05-facts.md` C8).
  Trả về false nếu dung lượng vượt `maxThreadgroupMemoryLength` của thiết bị.
- Các tệp cấp sẵn, giữ nguyên: `labs/ch12/shared-g12/scan_u32.cu`, `scan_u32.metal`
  và `scan_u32_launch.mm`. Đây là phép quét loại trừ phân cấp của `uint32`. Mỗi khối
  quét một phân đoạn 1024 phần tử, quét các tổng phân đoạn theo cùng cách rồi cộng
  các tổng thích hợp vào kết quả (quét–quét–cộng, mục 11.9, Hình 11.14, trang
  273–274). Các khối không chờ nhau. `scanScratchElems(n)` cho biết số phần tử
  vùng tạm, do trình chạy cấp phát. Các tệp này cũng cung cấp kernel chép để đối
  chiếu trong benchmark.

## Lệnh

- Kiểm thử: chạy `python3 labs/pmpp.py run 12.3 --backend emu` trước (mất vài phút
  vì mọi luồng GPU chạy trên CPU), rồi `python3 labs/pmpp.py run 12.3`.
- Phát hiện tranh chấp bộ nhớ dùng chung: `python3 labs/pmpp.py run 12.3 --backend race`.
  Mỗi vòng ghi lại bộ đệm và các tổng warp. Thiếu rào đồng bộ sẽ bị báo kèm cả hai
  dòng nguồn, kể cả khi tình cờ ra đáp án đúng.
- Đo trên thiết bị thật: `python3 labs/pmpp.py run 12.3 --bench`.
- Chạy lời giải tham khảo: thêm `--solution`.

## Chương trình kiểm thử kiểm tra gì?

- Kiểm tra riêng phép quét cấp sẵn bằng cách so với quét loại trừ trên CPU, cả ghi
  ra mảng riêng và một ca tại chỗ.
- Trên GPU: n = 1, 31, 32, 33, 255, 256, 257, 1000, 4099, 65537, 2^20 và
  3 × 2^20 + 17. Trình giả lập chạy phần A đến 4099, thêm 65537 với riêng tỷ lệ giữ
  một nửa, và phần B đến 4099. Nền tảng race chạy n đến 2048.
- Phần A và phần B với hệ số gộp việc 1, 2, 4, 8, 16. Hệ số 16 chỉ chạy khi
  bộ đệm vừa trong bộ nhớ dùng chung của thiết bị. Nếu vượt giới hạn, trình chạy báo đã bỏ qua.
- Tỷ lệ giữ 0, 0.001, 0.5, 0.97 và 1. Năm mẫu: chỉ giữ khóa đầu, chỉ giữ khóa cuối,
  giữ xen kẽ, các dải dài 12 vượt ranh giới phân đoạn, và một dải lấp đầy đúng một
  phân đoạn.
- Các khóa giữ lại đều khác nhau và không theo thứ tự tăng dần, nên phép kiểm thử
  bắt được khóa bị đặt sai vị trí. Số đếm phải chính xác và `output[0..count)`
  phải bằng kết quả lọc ổn định CPU từng phần tử. Mọi ô từ số đếm trở đi, kể cả
  64 ô sau cuối mảng, phải còn giá trị đánh dấu. Trình chạy điền dữ liệu rác vào
  `keep`, `offset`, `blockCounts`, `blockOffsets` và vùng tạm của phép quét trước mỗi lần chạy.

## Trước khi đo

Ghi lại hai dự đoán. Trang lab lưu chúng dưới `ch12/labs/p-lab3-staged` và
`ch12/labs/p-lab3-coarse`:

1. Khi gộp việc hệ số 4 và giữ một nửa, thời gian phần A chia cho phần B bằng bao nhiêu?
2. Hệ số gộp việc nào nhanh nhất khi giữ một nửa?

Mô hình dùng số byte mỗi khóa ở mục 12.5, với tỷ lệ giữ f:

- Các mảng của phần A: đọc đầu vào hai lần (8), ghi `keep` một lần và đọc hai lần
  (12), ghi `offset` một lần và đọc một lần (8), ghi khóa giữ lại (4f). Tổng
  28 + 4f, tức 30 byte mỗi khóa khi giữ một nửa.
- Phần B: đọc đầu vào hai lần (8) và ghi khóa giữ lại (4f). Số đếm theo khối chỉ
  vài byte trên mỗi nghìn khóa. Tổng khoảng 8 + 4f, tức khoảng 10 khi giữ một nửa.

Mô hình tính 8 byte mỗi phần tử cho phép quét (đọc `keep`, ghi `offset`). Phép
quét cấp sẵn truyền 16 byte vì bước cộng đọc và ghi lại `offset` (trang 274).
Lưu lượng thực của phần A vì thế cao hơn mô hình khoảng 8 byte mỗi khóa. Bộ đệm
cache quyết định phần còn lại. Lượt đọc thứ hai của một phân đoạn trong phần B
có thể lấy từ cache, còn các mảng của phần A có thể không. Hãy xem số đo trên thiết bị.

Benchmark bắt đầu ở n = 2^24 rồi nhân đôi n đến khi sao chép đầu vào mất 3 ms,
trong giới hạn một phần tám bộ nhớ thiết bị. Với tỷ lệ giữ 0.001, 0.01, 0.1, 0.5,
0.9 và 1, nó đo phần A (“flags”) và phần B (“staged”) ở mọi hệ số gộp việc vừa
giới hạn bộ nhớ. Mỗi hàng cho biết thời gian tốt nhất trong 5 lượt, GB/s theo
lưu lượng tối thiểu `4n + 4 x kept + 4` byte, số byte trên mỗi khóa theo mô hình và
số byte trên mỗi khóa mà kernel chép có thể truyền trong cùng thời gian. So sánh
hai cột cuối để đối chiếu mô hình với thiết bị. Mọi kết quả được kiểm tra trước
khi báo số đo. Đây là số đo của máy bạn.

## Khả năng chạy trên nhiều nền tảng

- HIP: biểu quyết dùng `lane_mask_t` rộng 64 bit và dùng `__popcll` qua `maskPopc`.
  Tính chỉ số làn từ `warpSize`. Warp rộng 64 làn thì khối 256 luồng có 4 warp.
  Mã ở đây chưa được xác minh bằng biên dịch hoặc chạy trên thiết bị AMD.
- Metal: các hàm nhóm SIMD cần họ GPU Apple7, có trên mọi máy Mac dùng Apple silicon
  (infra-facts C2). Kernel không giả định độ rộng nhóm SIMD. Mã `launch.mm`
  tính kích thước mảng nhóm SIMD từ `threadExecutionWidth`.
- Thiết kế ba bước không đòi bảo đảm tiến triển giữa các khối, nên làm phương án
  cơ sở cho nhiều nền tảng (A10, B6, C4). Lab 12.5 dùng bảo đảm đó để mỗi khóa chỉ
  được đọc một lần.
