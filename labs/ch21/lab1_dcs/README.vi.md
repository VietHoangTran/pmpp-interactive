# Lab 21.1: Cộng Coulomb trực tiếp bằng scatter, gather và nhiều điểm mỗi luồng

Sách: mục 21.2 đến 21.4 (tr. 515–522), Hình 21.5, 21.6, 21.8, 21.10 và Bài tập 1
(tr. 528).

Tính một lát cắt của bản đồ thế tĩnh điện theo ba cách. Tại mỗi điểm, tính tổng
điện tích chia khoảng cách trên mọi nguyên tử. Nguyên tử được gửi lên thiết bị
theo các đoạn đủ nhỏ cho bộ nhớ hằng. Mỗi lượt khởi chạy cộng đóng góp của một
đoạn (tr. 517). Bài này tập trung vào các quyết định lập trình theo thứ tự của
chương: scatter giao một đầu vào cho mỗi luồng và dùng atomic trên đầu ra,
gather giao một đầu ra cho mỗi luồng, sau đó giao bốn đầu ra cho mỗi luồng để
tái sử dụng toán hạng trong thanh ghi. Cách chọn bốn điểm cho mỗi luồng quyết
định truy cập ghi có được gộp hay không.

## Phần bạn viết

Ba kernel cùng các hàm khởi chạy trong `work/kernel.cu`:

1. Mảng `__constant__` chứa một đoạn tối đa `CHUNK_MAX` nguyên tử, mỗi nguyên
   tử gồm bốn float (x, y, z, điện tích).
2. `dcsScatterKernel` và `launchDcsScatter` theo Hình 21.5. Dùng một luồng
   trên mỗi nguyên tử của đoạn, trong khối 1D gồm `BLOCK_X` luồng. Mỗi luồng
   duyệt cả lát cắt và dùng `atomicAdd` float để cộng đóng góp của nguyên tử
   vào mọi điểm. Thêm tham số số nguyên tử mà mã in còn thiếu. Luồng có chỉ số
   vượt cuối đoạn phải kết thúc.
3. `dcsGatherKernel` và `launchDcsGather` theo Hình 21.6. Dùng một luồng
   mỗi điểm, với khối `BLOCK_X x BLOCK_Y`. Luồng tính tổng của đoạn trong
   thanh ghi rồi cộng vào điểm của nó bằng một `+=`. Kiểm tra biên `i` và
   `j` vì lát cắt không được đệm cho vừa khối.
4. `dcsCoarsenedKernel` và `launchDcsCoarsened` theo Hình 21.10. Mỗi luồng
   phụ trách `COARSEN` (bốn) điểm trên một hàng, cách nhau `blockDim.x`.
   Luồng `t` phụ trách `t`, `t + blockDim.x`, `t + 2 blockDim.x` và
   `t + 3 blockDim.x` trong đoạn `4 blockDim.x` điểm của khối. Đọc mỗi
   nguyên tử một lần, dùng chung `dy*dy + dz*dz` và điện tích cho bốn điểm,
   rồi kiểm tra từng điểm có nằm trong hàng trước khi ghi.

Mỗi hàm khởi chạy dùng vòng lặp host ở tr. 517 (Bài tập 1). Chép tối đa
`chunk` nguyên tử vào mảng hằng bằng `cudaMemcpyToSymbol`, khởi chạy,
rồi lặp đến khi cộng hết. Đoạn cuối thường ngắn hơn. `dcs.h` nêu các yêu cầu:

- Lưới gồm `nz x ny x nx` float lưu theo hàng, x thay đổi nhanh nhất, truyền
  dưới dạng con trỏ thiết bị.
- Dữ liệu nguyên tử gồm `numatoms x 4` float trong bộ nhớ **host**.
- Lượt chạy **cộng vào** mọi điểm của lát cắt `k` và giữ các lát khác.
- `1 <= chunk <= CHUNK_MAX`.

Viết cùng ba kernel trong `work/kernel.metal` (`dcs_scatter`, `dcs_gather`,
`dcs_coarsened`) và vòng lặp theo đoạn của chúng trong `work/launch.mm`
(`encodeDcsScatter`, `encodeDcsGather`, `encodeDcsCoarsened`).

## Tệp

- Sửa `work/kernel.cu` (CUDA, HIP và hai trình giả lập), `work/kernel.metal`
  và `work/launch.mm`.
- `dcs.h` có các kích thước và khai báo hàm khởi chạy. `CHUNK_MAX` là
  1.024 nguyên tử, tức 16 KB bộ nhớ hằng mỗi tệp. `BLOCK_X` là 64,
  `BLOCK_Y` là 4 và `COARSEN` là 4. Dùng tên hằng trong mã.
- `../shared/coarse_adjacent.cu`, `coarse_adjacent.metal` và
  `coarse_adjacent_launch.mm` đã được cung cấp. Đó là Hình 21.8 với dòng
  05 đã sửa (xem bên dưới). Mỗi luồng phụ trách bốn điểm **liền nhau**.
  Đây là mốc đo cho kernel có bước nhảy của bạn và cũng được kiểm thử.
  Nó có mảng hằng riêng `atoms_adj` để tránh đụng dữ liệu của kernel kia.
- `main.cpp` cung cấp bộ kiểm thử, tham chiếu CPU và phép đo. Giữ nguyên tệp này.

## Lệnh

- Kiểm thử: chạy `python3 labs/pmpp.py run 21.1 --backend emu` trước, rồi
  dùng `--backend race`, sau đó chạy `python3 labs/pmpp.py run 21.1` trên GPU.
- Đo hiệu năng: `python3 labs/pmpp.py run 21.1 --bench` trên thiết bị thật.
- Làm lại từ đầu: `python3 labs/pmpp.py reset 21.1 --yes`.

## Metal

- Metal không có symbol để chép vào như trên CUDA. Mọi nguyên tử nằm trong
  một vùng đệm `float4`, 16 byte mỗi nguyên tử. Mỗi đoạn dùng lại vùng đệm
  với độ lệch tới nguyên tử đầu đoạn:
  `setBuffer:atoms offset:16 * start atIndex:1`. Kernel nhận
  `constant float4* atoms`. Apple không nêu cache hằng phía sau không gian
  địa chỉ này hay giới hạn dung lượng của nó (`notes/today/ch21-facts.md`, C1).
- Hàm atomic của Metal nhận kiểu atomic. Kernel scatter khai báo lưới
  `device atomic_float*` và cộng bằng
  `atomic_fetch_add_explicit(&grid[p], v, memory_order_relaxed)`. Kernel
  gather và kernel nhiều điểm dùng cùng vùng đệm dưới kiểu `device float*`.
  Atomic float yêu cầu GPU Apple7 (M1) trở lên (C2).
- Các lượt điều phối trong cùng một compute encoder thông thường chạy theo
  thứ tự mã hóa và thấy dữ liệu do lượt trước ghi (`notes/today/ch02-facts.md`,
  C9). Vòng lặp qua các đoạn vì thế không cần hàng rào bổ sung.
- Điều phối kernel nhiều điểm bằng `dispatchThreadgroups:threadsPerThreadgroup:`
  với các threadgroup đủ `BLOCK_X x BLOCK_Y` luồng và
  `ceil(nx / (4 x BLOCK_X))` nhóm theo chiều ngang. `dispatchThreads` cắt
  bớt threadgroup tại biên lưới (ch05-facts C5). Luồng bị cắt có thể phụ
  trách điểm hợp lệ, khiến không luồng nào tính điểm đó. Đọc bước nhảy từ
  `[[dispatch_threads_per_threadgroup]]`, tức kích thước đã điều phối.
  Scatter và gather có thể dùng `dispatchThreads` với đúng một luồng trên
  mỗi nguyên tử hoặc mỗi điểm.

## HIP

Cùng `kernel.cu` được viết để biên dịch cho HIP mà không cần sửa. Chưa có
máy HIP xác minh. Mã chỉ dùng những phần `pmpp/vendors/hip.h` ánh xạ trực
tiếp: luồng và khối, bộ nhớ hằng, atomic cũ và các lời gọi runtime.
`cudaMemcpyToSymbol` ánh xạ sang `hipMemcpyToSymbol`. Các hàm nội tại warp
`_sync`, cooperative groups và header độ chính xác nửa thì cần điều chỉnh.
Trên AMD, `atomicAdd` float được biên dịch thành thao tác an toàn, có thể là
vòng lặp so sánh và hoán đổi, trừ khi truyền `-munsafe-fp-atomics`. RDNA1 và
CDNA1 không có phép cộng atomic float phần cứng (`notes/today/infra-facts.md`,
B1 và ch21-facts B1). Bản HIP của khóa học không truyền cờ này, nên phép đo
scatter trên AMD dùng dạng an toàn. AMD không nêu kích thước bộ nhớ hằng.
Cache vô hướng dùng cho dữ liệu hằng chỉ có ích khi mọi lane của wavefront
đọc cùng địa chỉ, như ở gather. Scatter đọc các địa chỉ riêng.

## Bộ kiểm thử

Mỗi trường hợp chạy một lát cắt hoàn chỉnh bằng hàm khởi chạy của bạn rồi
so từng điểm của lát `k` với tổng double trong `main.cpp`. Dung sai từng
điểm là `1e-4 x (sum over atoms of |charge| / distance)`. Dung sai tính đến
fast math của Metal (ch21-facts C3) và thứ tự không cố định của atomic
float, khiến tổng scatter có thể khác vài bit cuối giữa các lượt (A6).

- Lát cắt `nx x ny`: 37 × 11 và 300 × 5. Cả hai chiều rộng đều không chia
  hết cho `4 x BLOCK_X`, nên khối cuối mỗi hàng lấn ra ngoài. Hàng 300 điểm
  gồm một đoạn đầy 256 điểm và 44 điểm nữa.
- 150 nguyên tử với đoạn tối đa 64: ba lượt 64, 64, 22. Cũng thử cả 150
  trong một đoạn `CHUNK_MAX` và trường hợp chỉ có một nguyên tử.
- Lát 1 trên 3 và lát 2 trên 3. Mọi lát khác có giá trị canh gác phải giữ
  nguyên từng bit. Lát 2 là lát cuối, nên ghi quá cuối hàng cuối ở đây sẽ
  ra ngoài vùng cấp phát.
- Điện tích lấy đều trong [-1, 1], có cả hai dấu. Tọa độ z của nguyên tử
  nằm giữa hai mặt phẳng lát cắt nên không có khoảng cách bằng 0. Khoảng
  lưới là 0,5 và có một trường hợp 0,25.
- GPU thử thêm lát 1000 × 333 với 2.000 nguyên tử theo đoạn tối đa 1.024.
- Cả bốn kernel (ba của bạn và bản cung cấp) chạy mọi trường hợp. Bộ kiểm
  thử còn đối chiếu gather với kernel nhiều điểm trong cùng dung sai.

Lưới được cấp đúng `nz x ny x nx` float. Khi ghi ra ngoài trên `emu`,
AddressSanitizer dừng lượt chạy và chỉ rõ dòng mã.

## Lỗi mỗi backend có thể phát hiện

- `emu` chạy từng luồng và không ngắt giữa một thao tác `+=`, nên
  **không thấy lỗi thiếu atomic**. Scatter dùng `+=` thường vẫn có thể đạt.
  Trình giả lập phát hiện chỉ số sai, thiếu kiểm tra biên (AddressSanitizer),
  đọc nguyên tử cũ vì thiếu kiểm tra số lượng, dùng `=` ở nơi cần `+=`
  (trường hợp ba lượt khởi chạy) và thiếu độ lệch lát cắt (trường hợp canh gác).
- `race` chạy đồng thời các luồng dưới ThreadSanitizer. Công cụ chỉ dòng
  scatter dùng `+=` thường dù tổng có thể đúng, và báo cả trường hợp
  nhiều luồng của kernel xử lý nhiều điểm ghi chồng nhau. Chế độ này
  không kiểm tra biên.
- GPU chỉ làm lộ lỗi thiếu atomic qua tổng sai, khi hai luồng tình cờ
  cập nhật cùng lúc.
- Hàng rộng 37 điểm chỉ chứa điểm đầu tiên của mỗi luồng. Bộ kiểm thử
  phát hiện lỗi `dx1`, `dx2` hoặc `dx3` bằng trường hợp rộng 300.

## Dự đoán trước khi đo

Ghi lại hai dự đoán trên trang thực hành trước khi chạy:

1. **Scatter và gather** (`p-scatter`). Trên GPU của bạn, gather nhanh
   gấp bao nhiêu lần scatter ở phép so sánh A? Sách nói atomic làm scatter
   chậm “đáng kể” (tr. 518) nhưng không cho số. Các hãng cũng không cho tỷ
   lệ (ch21-facts A6). Xét các luồng của một đoạn làm gì cùng một lúc.
2. **Bước nhảy và điểm liền nhau** (`p-strided`). Kernel theo bước nhảy
   nhanh gấp bao nhiêu lần bản liền nhau ở đoạn 64 nguyên tử? Chênh lệch
   tăng hay giảm ở đoạn 1.024? Trên NVIDIA, đơn vị là sector 32 byte mỗi
   warp. Bốn lệnh ghi liền nhau chạm 64 sector, bốn lệnh theo bước nhảy
   chạm 16 (ch21-facts A8, E2). Mỗi lượt khởi chạy đọc rồi ghi mỗi điểm một
   lần, còn vòng lặp nguyên tử chạy `chunk` lần mỗi điểm (E3). Khóa học
   dự đoán chênh lệch giảm khi đoạn dài hơn, điều này chưa được xác minh.
   AMD nhóm các địa chỉ của wavefront vào dòng 64 hoặc 128 byte (B3, E2).
   Từ đó suy ra số dòng, còn thời gian phải đo. Wavefront có thể rộng 64
   lane và atomic float phụ thuộc cờ trình biên dịch (B1). Apple không
   nêu quy tắc gộp truy cập hay chi phí atomic (C2, C4).

## Đo hiệu năng

Chỉ đo trên thiết bị thật. Mỗi số là thời gian cho cả một lát, gồm mọi
đoạn, ở lượt nhanh nhất trong `--reps` lượt (mặc định 5). Các kernel chạy
luân phiên. Trên CUDA và HIP, thời gian gồm cả các lần chép
`cudaMemcpyToSymbol`. Trên Metal, nguyên tử đã nằm trong vùng đệm và mỗi
đoạn chỉ cần gắn lại vùng đệm ở độ lệch phù hợp.

- **A**, scatter và gather: lát 256 × 256, 1.024 nguyên tử, đoạn 256.
  Giữ kích thước nhỏ vì scatter chỉ có một luồng mỗi nguyên tử của đoạn,
  còn mỗi luồng phải duyệt cả lát.
- **B**, gather, `coarse_adjacent` và `coarse_strided` (của bạn): lát
  1024 × 1024, 4.096 nguyên tử, các đoạn 64, 256, 512, 1.024. 512 nguyên
  tử chiếm 8 KB, kích thước tập làm việc của cache hằng trên mỗi SM theo
  tài liệu NVIDIA (A5). Dùng phép đo này để xem có thay đổi ở ngưỡng đó hay không.

Mỗi hàng báo kernel (`scatter`, `gather`, `coarse_adjacent`,
`coarse_strided`), `nx`, `ny`, số nguyên tử, kích thước đoạn, số giây mỗi
lát, số cặp nguyên tử–điểm mỗi giây và chiều rộng nhóm. Trên CUDA và HIP
đó là `warpSize`, còn trên Metal là `threadExecutionWidth` của pipeline
`dcs_coarsened`. Trang 21.2 và 21.5 dùng chiều rộng đã ghi của Metal ở lựa
chọn “Apple”. Kết quả đo phản ánh máy đã chạy.

## Tùy chọn trên CUDA: đếm sector

Bảng bộ nhớ của Nsight Compute báo số sector mỗi yêu cầu. Với truy cập
32 bit từ cả warp, 4 là mức tối ưu (ch21-facts A8). Phân tích
`dcsCoarsenedKernel` và `dcsCoarseAdjacentKernel` rồi so các lượt ghi
bộ nhớ toàn cục. Máy dùng để biên soạn lab không có thiết bị CUDA để đo.

## Những điểm khác với sách

- **Hình 21.8, dòng 05.** Bản in dùng `i = blockIdx.x * blockDim.x*COARSEN_FACTOR +
  threadIdx.x`, cộng trực tiếp `threadIdx.x` trong khi mỗi luồng ghi từ
  `i` đến `i+3`. Các luồng kề nhau vì vậy ghi chồng và
  `3 x blockDim.x - 3` điểm cuối đoạn của mỗi khối bị bỏ sót. Xem “Unclear in the
  PDF” trong ghi chú và ch21-facts E2. Bản cung cấp nhân `threadIdx.x` với hệ
  số như mô tả ở tr. 521. Dòng 05 đó đúng trong Hình 21.10 vì hình này gán điểm
  theo bước nhảy.
- Lát cắt được truyền qua `int k` và có tọa độ z bằng `k x gridspacing`.
  Hình 21.6 truyền `z` kiểu float và tính `k = z / gridspacing` rồi cắt phần
  lẻ. Hình 21.3 và 21.4 dùng hai cách khác để lập chỉ số lát cắt.
- Lab dùng kích thước `nx` và `ny`. Sách truyền `dim3 grid`.
- Các kernel trong sách không kiểm tra biên, và Hình 21.5 không có số
  nguyên tử. Hình 21.9 vẽ lưới đã đệm cho vừa khối, dù phần giải thích
  không nêu. Lưới của lab không đệm, nên mọi kernel đều kiểm tra biên.
- Sách chưa nêu lời gọi điền bộ nhớ hằng (ghi chú, Bài tập 1). Lab dùng
  `cudaMemcpyToSymbol`.
- `atomicAdd` cho `float` trong sách vẫn có trong CUDA. NVIDIA xếp nó vào
  API atomic cũ và hướng tới `cuda::atomic_ref`, đã dùng ở Chương 9
  (infra-facts A1, A2).

## Mở rộng

PyTorch áp dụng lựa chọn của chương này khi tính gradient của bảng embedding
theo hai cách tùy backend. Trên CUDA và ROCm, thư viện có thể sắp xếp ID
token để gom hàng rồi giao một bên ghi cho mỗi đầu ra theo gather tất định.
Nó chỉ chọn nhánh atomic gộp khi ước lượng gather có ít việc song song và
chế độ tất định tắt. Trên MPS, kernel Metal dùng mẫu Hình 21.5, mỗi luồng
phụ trách một đầu vào và cộng atomic vào gradient. PyTorch báo lỗi ở chế độ
tất định (ch21-facts D1, D2). Dựa trên số đo ở phép so sánh A và ghi chú A6
về thứ tự cộng atomic float, bạn sẽ chọn cách nào trong từng trường hợp?
