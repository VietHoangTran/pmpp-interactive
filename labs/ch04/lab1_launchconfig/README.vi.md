# Lab 4.1 · Truy vấn thiết bị và chọn cấu hình khởi chạy (nửa sau mốc M1)

Đọc mục 4.8 (trang 87–89) về truy vấn, mục 4.7 (trang 85–86) về cách tính khe
tài nguyên, và mục 4.4 (trang 75) về cách chia khối thành warp. Kernel là GEMM
cơ bản của Lab 3.3, dùng tên của lớp tuyến tính và được cung cấp sẵn.

Lab 3.3 khởi chạy kernel với khối 16 × 16 theo hình trong sách. Ở đây, bạn tự
truy vấn thiết bị rồi dùng thông số nó báo để chọn khối và lưới. Việc này hoàn
thành mốc M1.

## CUDA, HIP và trình giả lập · `work/kernel.cu`

Viết ba hàm dưới đây. Kernel `linearKernel`, lời khởi chạy `launchLinearWith`
và các hàm cuối tệp đã có sẵn.

1. `queryDevices(info, maxDevices)` là vòng lặp ở trang 88. Hỏi số thiết bị,
   truy vấn thuộc tính từng thiết bị rồi chép các trường mà `DeviceInfo` yêu cầu
   trong tệp có sẵn `launch_config.h`. Kiểm tra mã trả về của cả hai lời gọi.
   Đoạn mã trên trang sách bỏ qua cả hai.
2. `chooseLaunch(d, rows, cols, &grid, &block)` là hàm thuần. Không gọi CUDA
   trong hàm để bộ kiểm thử có thể truyền thông số của những thiết bị bạn không
   có. Trả về cấu hình thỏa mọi quy tắc bên dưới hoặc `false` nếu không tìm được.
3. `launchLinear(X, W, Y, batch, in, out)` truy vấn, chọn cấu hình rồi khởi
   chạy qua `launchLinearWith`. Chương trình điều khiển đọc lại cấu hình mà
   lời gọi này ghi.

Bộ kiểm thử kiểm tra riêng từng quy tắc của `chooseLaunch` và nêu tên quy tắc
chưa đạt:

- Khối nằm trong `maxThreadsPerBlock` và không vượt `maxThreadsDim` trên từng chiều.
- Số luồng của khối là bội của `warpSize`. Lấy độ rộng từ thiết bị.
- Các khối kích thước đó có thể lấp đầy khe luồng của SM. Mục 4.7 nêu hai trường
  hợp không lấp đầy: khối quá nhỏ khiến khe khối hết trước, hoặc kích thước
  khối không chia hết số khe luồng. Trường bằng 0 nghĩa là thiết bị không cung
  cấp thông số đó. Bỏ qua quy tắc cần trường còn thiếu.
- Khối không cao hơn `rows` và `block.z` bằng 1.
- Lưới vừa đủ số khối phủ `rows x cols`, có `grid.z` bằng 1 và nằm trong
  `maxGridSize`.

Có nhiều khối thỏa mọi quy tắc. Bạn chọn một khối và dùng phép đo để đánh giá
lựa chọn. Các quy tắc là điểm xuất phát của khóa học cho kernel mỗi đầu ra một
luồng.

### Những chỗ trang 89 khác tệp header

Xem `notes/today/ch04-facts.md`, A16 và A18.

- CUDA 13.0 đã xóa `devProp.clockRate` khỏi `cudaDeviceProp`. Tệp đọc trường
  này không biên dịch trên phiên bản đó. HIP vẫn có trường, nhưng nên bỏ qua.
- Trang sách mô tả `regsPerBlock` là số thanh ghi của SM. Giá trị đó nằm trong
  `regsPerMultiprocessor`. `regsPerBlock` là giới hạn cho một khối.
- Trang sách thiếu `maxThreadsPerMultiProcessor` và `maxBlocksPerMultiProcessor`,
  tức số khe luồng và khe khối của mục 4.7.
- Vòng lặp trong sách so chỉ số `unsigned int` với số lượng kiểu `int` và bỏ
  qua cả hai giá trị trả về. Mẫu của NVIDIA dùng `int` và hướng dẫn kiểm tra
  mọi giá trị trả về.

HIP biên dịch cùng tệp qua `pmpp/vendors/hip.h`. Các trường `DeviceInfo` yêu
cầu đều có trong `hipDeviceProp_t` với cùng cách viết (`notes/today/ch05-facts.md`,
B2). Một số trường có nghĩa khác (ch04 facts B9). `major` và `minor` tạo mã
kiến trúc AMD, còn `maxBlocksPerMultiProcessor` được tính từ khe luồng nên
không phải giới hạn riêng. Tài liệu AMD nói một số trường có thể trả về 0. Khi
đó hãy bỏ qua quy tắc dùng trường ấy để tránh chia cho 0.

## Metal · `work/kernel.metal` và `work/launch.mm`

Thiết bị báo tên và các giới hạn cho kernel đơn giản nhất. Độ rộng nhóm SIMD
và giới hạn luồng thực tế thuộc kernel đã biên dịch, nên đọc từ trạng thái
pipeline. Thuộc tính thiết bị không có số lõi, số thanh ghi hay số luồng
thường trú đồng thời (facts C1, C5).

1. Trong `kernel.metal`, viết kernel thăm dò `simd_probe`. Mỗi luồng ghi
   `[[simdgroup_index_in_threadgroup]]`, `[[thread_index_in_simdgroup]]` và
   `[[threads_per_simdgroup]]`. CUDA có quy tắc chia warp được công bố, nên
   tính được hai giá trị đầu từ chỉ số luồng. Cách chia nhóm SIMD trên Metal
   phụ thuộc triển khai (facts C2), nên kernel đọc giá trị được truyền vào.
   Kernel tuyến tính đã có sẵn.
2. Trong `launch.mm`, `queryMetal(device, pipeline)` điền `MetalInfo`. Bốn
   trường lấy từ thiết bị và hai trường lấy từ pipeline.
3. `encodeLinear(...)` chọn nhóm luồng theo công thức Apple (facts C6). Chiều
   rộng bằng `threadExecutionWidth`. Chiều cao bằng
   `maxTotalThreadsPerThreadgroup` chia chiều rộng và chặn ở kích thước batch.
   `dispatchThreads` nhận kích thước lưới theo số luồng và thu nhỏ nhóm ở
   rìa. Kernel đã cho không kiểm tra biên, nên `dispatchThreadgroups` sẽ ghi
   ngoài Y. `dispatchThreads` cần GPU họ Apple4 trở lên. Chương trình điều
   khiển kiểm tra và báo nếu thiết bị cũ hơn.
4. `encodeProbe(...)` khởi chạy kernel thăm dò với kích thước lưới và nhóm
   luồng mà chương trình điều khiển truyền vào.

## Lệnh chạy

- Kiểm thử bằng `python3 labs/pmpp.py run 4.1`. Bắt đầu với `--backend emu`.
- Đo trên thiết bị thật bằng `python3 labs/pmpp.py run 4.1 --bench`.
- Thêm `--solution` để chạy bản tham chiếu.

## Các phép kiểm thử

- `queryDevices`. Mỗi trường của thiết bị 0 phải bằng giá trị bộ kiểm thử
  tự đọc.
- `chooseLaunch`. Chín cấu hình giả lập được kết hợp với bốn kích thước đầu
  ra (1 × 4096, 3 × 40, 64 × 4096, 1000 × 1000). Các cấu hình làm lộ từng
  quy tắc: thiết bị ví dụ, thiết bị có 1536 khe luồng và 16 khe khối, warp
  rộng 64 với giới hạn khối 256 luồng, `maxThreadsDim` nhỏ hơn
  `maxThreadsPerBlock`, trường khe bằng 0 ở độ rộng 32 và 64, và lưới quá
  nhỏ với phần lớn kích thước. Bộ kiểm thử thử mọi khối trong giới hạn để
  xác định có cấu hình hợp lệ hay không. Nếu không có thì phải trả `false`.
- `launchLinear`. So kết quả với CPU trong dung sai cho đầu ra 1 × 1000,
  3 × 40, 37 × 53 và 64 × 257. Kiểm tra cấu hình đã dùng theo quy tắc của
  thiết bị thật. Y được điền sẵn để phát hiện phần tử chưa ghi. Thiết bị
  thật kiểm tra lần ghi quá cuối Y. Trình giả lập dùng AddressSanitizer để
  dừng tại truy cập đầu tiên ngoài buffer và báo dòng.
- Metal. So `MetalInfo` với giá trị chương trình điều khiển tự đọc từ ba
  pipeline: hai kernel của `kernel.metal` và `linear_layer` biên dịch lại
  với giới hạn luồng thấp hơn mức thiết bị, qua
  `MTLComputePipelineDescriptor.maxTotalThreadsPerThreadgroup` (facts C5).
  Apple mô tả giới hạn thiết bị cho shader đơn giản, nên hai pipeline đầu có
  thể báo cùng giá trị. Pipeline thứ ba làm lộ truy vấn nhầm đối tượng.
  Nhóm luồng `encodeLinear` trả về ở cả hai pipeline tuyến tính phải không
  vượt `maxTotalThreadsPerThreadgroup`, có số luồng là bội của
  `threadExecutionWidth` và không cao hơn batch. Kết quả thăm dò phải có
  lane nhỏ hơn độ rộng, không có hai luồng cùng nhóm và lane, và mọi nhóm
  SIMD đều đầy trừ nhóm cuối có thể thiếu luồng. Bộ kiểm thử chỉ dựa trên
  các bảo đảm đó.

Thông số thiết bị của trình giả lập được tạo cho trình giả lập, với độ rộng
warp cố định.

## Trước khi đo

Phép đo chạy lớp tuyến tính có 1024 đầu vào và 4096 đầu ra (ví dụ §20.6 cũng
dùng trong Lab 5.3) ở batch 1 và 64. Nó chạy luân phiên cấu hình bạn chọn và
khối cố định 16 × 16, rồi báo số giây và GFLOP/s. Hãy ghi hai dự đoán:

1. Với batch 1, cấu hình bạn chọn nhanh gấp bao nhiêu lần khối 16 × 16 trên
   GPU của bạn? CUDA và HIP để 15 hàng luồng không có việc trong khối 16 × 16.
   Metal dùng `dispatchThreads` để thu nhóm theo lưới, nên chỉ chạy 16 × 1.
   Hãy xét điều đó có thay đổi dự đoán không.
2. Thiết bị sẽ báo độ rộng bao nhiêu?

Phép đo in kết quả truy vấn, khối và lưới đã chọn, và trên Metal còn in độ
rộng kernel thấy, số nhóm SIMD mỗi nhóm luồng và các nhóm có là dãy chỉ số
tuyến tính liên tiếp trong các lần chạy đó không. Giá trị “yes” ghi nhận
hành vi của GPU trong phép đo.

Kết quả phụ thuộc máy. Nếu cấu hình suy ra chậm hơn 16 × 16 ở một batch nào
đó, hãy dùng kết quả để xem lại quy tắc. Tập trung lựa chọn trong một hàm giúp
đổi quy tắc dễ dàng.
