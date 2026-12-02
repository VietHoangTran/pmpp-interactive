# Lab 11.2 — Gộp việc và chia ô trong thanh ghi

Sách: mục 11.6 đến 11.8 (trang 267–273), Hình 11.11 đến 11.13 và bài tập 4 (trang 286).

Bạn sẽ viết phép quét cấp khối có gộp việc trong Hình 11.12 và bản chia ô trong
thanh ghi ở Hình 11.13. Sau đó đo thời gian so với biến thể cấp sẵn bỏ qua bộ nhớ
dùng chung và với kernel sao chép. Để quét tổng của các luồng, hãy dùng
`blockScan` mà bạn viết ở lab 11.1.

Yêu cầu: Khối b quét đoạn riêng gồm `COARSE_FACTOR*blockDim.x` phần tử bằng phép
cộng bao gồm phần tử hiện tại và không cần thông tin từ khối khác. n có thể nhận
mọi giá trị từ 1 trở lên. Phần tử ở chỉ số từ n trở đi được nạp dưới dạng 0 và
không ghi ra. Số luồng mỗi khối là lũy thừa của hai từ 64 đến 1024.
`COARSE_FACTOR` nhận 1, 2, 4, 8 hoặc 16.

**Phần bạn làm**

- **(a) `CoarsenedScanKernel`** (Hình 11.12). Khối nạp đoạn vào bộ nhớ dùng chung
  qua `COARSE_FACTOR` lượt. Mỗi lượt, luồng t nạp phần tử thứ t của nhóm
  `blockDim.x` phần tử tiếp theo, để các luồng trong warp đọc địa chỉ liền nhau.
  Sau đó mỗi luồng quét nối tiếp đoạn riêng của mình gồm `COARSE_FACTOR` phần tử
  liền nhau trong bộ nhớ dùng chung. `blockScan` quét các tổng đoạn. Mỗi luồng
  cộng tổng của các đoạn đứng trước đoạn của mình, rồi cả khối ghi theo từng lượt
  như khi nạp.
- **(b) `RegisterTiledScanKernel`** (Hình 11.13). Quy trình giống (a), nhưng đoạn
  nằm trong mảng cục bộ `buffer_r[COARSE_FACTOR]`. Mỗi phần tử chỉ được đọc từ bộ
  nhớ dùng chung một lần, và các vòng lặp qua mảng dùng `#pragma unroll`. Bộ
  nhớ dùng chung chỉ để các địa chỉ đọc và ghi toàn cục liền nhau (trang 272).
- Sửa một điểm trong mã sách. Các kernel của sách không dùng `N` nên chỉ chạy
  đúng khi n là bội số của độ dài đoạn. Kernel của bạn kiểm tra mọi lượt nạp và
  ghi toàn cục. Phần tử ngoài phạm vi đóng góp 0.
- `COARSE_FACTOR` là tham số mẫu (`template <unsigned int COARSE_FACTOR>`), nên
  một lần biên dịch kiểm thử và đo được cả năm hệ số. Hàm khởi chạy nhận hệ số
  làm đối số cuối, rồi chọn phiên bản bằng `switch`. Trên Metal, đây là macro
  tiền xử lý được đặt lúc trình điều khiển tạo pipeline, mỗi hệ số một pipeline.
- Bộ đệm đoạn dùng bộ nhớ dùng chung động, `extern __shared__ float buffer_s[];`,
  định kích thước bằng đối số thứ ba của `<<< >>>`. Trong sách đây là mảng tĩnh
  `COARSE_FACTOR*BLOCK_DIM`, với `BLOCK_DIM` biết lúc biên dịch. Nếu luôn cấp đủ
  cho khối lớn nhất thì khối 256 luồng sẽ chiếm gấp bốn lần lượng nó dùng, ảnh
  hưởng đến kết quả đo. Giới hạn `COARSE_FACTOR*blockDim.x` ở mức 8192 (hệ số 16
  chỉ với khối tối đa 512 luồng) để tổng vẫn trong 48 KiB mỗi khối mà không cần
  bật thêm tùy chọn (Chương 5, mục A3).

## Tệp

- Sửa `work/kernel.cu` (CUDA, HIP và hai trình giả lập): `CoarsenedScanKernel`,
  `RegisterTiledScanKernel`, `blockScan` và các hàm phụ trợ bạn chép từ lab 11.1,
  cùng `launchCoarsenedScan` và `launchRegisterTiledScan`.
- Sửa `work/kernel.metal` (`coarsened_scan`, `register_tiled_scan`, và
  `block_scan` từ lab 11.1) và `work/launch.mm` (`encodeCoarsenedScan`,
  `encodeRegisterTiledScan`). Encoder trả về false và không dispatch khi
  pipeline không chạy được cấu hình: nhiều luồng hơn
  `maxTotalThreadsPerThreadgroup`, khối không gồm số nguyên nhóm SIMD hoặc
  nhiều hơn `width` nhóm, hay cần nhiều bộ nhớ nhóm luồng hơn
  `maxThreadgroupMemoryLength` của thiết bị.
- Các tệp cấp sẵn trong `../shared-g11/`: `bs_threadmajor.cu` và `.metal` (biến
  thể theo đoạn của từng luồng, mô tả bên dưới), `bs_copy.cu` và `.metal`, cùng
  `bs_launch.mm`.

Kernel **theo đoạn của từng luồng** là biến thể Hình 11.13 bỏ bước trung chuyển:
mỗi luồng đọc đoạn `COARSE_FACTOR` phần tử liền nhau trực tiếp từ bộ nhớ toàn cục
rồi ghi trực tiếp về đó. Trong cùng một lệnh nạp, các làn chạm địa chỉ cách nhau
`COARSE_FACTOR` số float. Đây là mẫu truy cập trang 269 lưu ý. Cách này có trong
phần mềm thực tế: cumsum của llama.cpp trên CUDA nạp theo mẫu đó, và phép quét
Metal của MLX cũng để từng luồng đọc nhóm giá trị liền nhau của nó (Chương 11,
mục D1, D3). Phép đo cho biết chi phí trên thiết bị của bạn.

## Lệnh chạy

- Kiểm thử trước với `python3 labs/pmpp.py run 11.2 --backend emu`, rồi chạy
  `python3 labs/pmpp.py run 11.2`.
- Kiểm tra cập nhật bộ nhớ dùng chung với `python3 labs/pmpp.py run 11.2 --backend race`.
- Đo bằng `python3 labs/pmpp.py run 11.2 --bench` trên thiết bị thật.
- Thêm `--solution` để chạy lời giải tham khảo.

## Bộ kiểm thử kiểm tra gì

- n nhận 1, 2, 33, 1000, 4097, 65537 và 2^22 + 3, với hệ số 1, 2, 4, 8 và 16
  và khối 64, 256 và 1024 luồng. Khi không đủ bộ nhớ, cấu hình bị bỏ qua và
  trình điều khiển in lý do. Trình giả lập chạy đến n = 4097 với hệ số 1, 4 và 8,
  ở khối 64 và 256 luồng. `race` chạy n = 1000 với khối 64 luồng.
- Cùng ba loại dữ liệu và sai số cho phép như lab 11.1, tính riêng từng đoạn.
  Dữ liệu toàn 1 và số nguyên từ -3 đến 3 phải khớp tuyệt đối. Dữ liệu phân bố
  đều trong [-1, 1] được so với vòng lặp Hình 11.1 chạy ở độ chính xác double.
  Sai số cho phép bằng 1e-6 nhân tổng |x| từ đầu đoạn đến phần tử đang xét, cộng
  thêm 1e-6.
- Trước các kiểm tra còn lại, kiểm tra riêng phần tử đầu mỗi đoạn (phép quét bắt
  đầu lại), phần tử cuối mỗi đoạn (tổng đoạn) và phần tử cuối khi đoạn cuối
  không đủ độ dài.
- Đầu ra khởi đầu bằng NaN. Các giá trị canh gác đặt sau đầu ra đến hết đoạn
  cuối và thêm 16 vị trí, nên phép thử phát hiện lượt ghi ở chỉ số từ n trở đi.
- Các kernel theo đoạn của từng luồng và sao chép cấp sẵn cũng được kiểm thử.

Mỗi backend phát hiện được gì:

- `emu` chạy từng luồng lần lượt với dữ liệu rác trong bộ nhớ dùng chung, dưới
  AddressSanitizer. Mỗi lỗi sau đều làm kiểm thử thất bại: nạp mà không kiểm tra n
  (AddressSanitizer chỉ dòng mã), ghi mà không kiểm tra n (giá trị canh gác bị
  đổi), nạp đoạn theo thứ tự này nhưng đọc theo thứ tự kia, và thiếu hàng rào
  sau nạp hoặc trước ghi.
- `race` chạy các luồng cùng lúc dưới ThreadSanitizer, báo hai dòng mã liên quan
  nếu thiếu hàng rào.
- Metal chạy trên GPU thật để đo tốc độ của kernel ngoài việc kiểm tra kết quả.

## Khác biệt giữa các backend ngoài phạm vi sách

- **HIP** giữ nguyên cú pháp `extern __shared__`, khai báo mẫu và `#pragma unroll`
  (Chương 5, mục B4; tài liệu hạ tầng B7). Các quy tắc về mặt nạ và độ rộng warp
  của lab 11.1 vẫn áp dụng cho `blockScan`. Trình điều khiển lấy giới hạn bộ
  nhớ dùng chung từ thiết bị (`sharedMemPerBlock`), có thể khác trên AMD. Mã
  chưa được xác minh bằng cách biên dịch hay chạy với ROCm trong khóa học.
- **Metal** dùng tham số kernel `threadgroup float*` đánh dấu
  `[[threadgroup(0)]]` cho bộ nhớ nhóm luồng động. Đặt kích thước bằng
  `setThreadgroupMemoryLength:atIndex:`, theo bội số của 16 byte (Chương 5,
  mục C8). Giới hạn do `maxThreadgroupMemoryLength` của thiết bị quyết định,
  tính cả các mảng tĩnh của kernel (`staticThreadgroupMemoryLength`, mục C3).
  Vì vậy một số cặp hệ số và kích thước khối chạy trên CUDA phải bỏ qua trên
  Metal. Tài liệu MSL không nêu cách điều khiển unroll (tài liệu hạ tầng,
  “Where the backends really differ”). Đoạn của mỗi luồng là mảng cục bộ có
  kích thước cố định, số vòng lặp là hằng và trình biên dịch tự quyết định.
- Trên Metal cũng có thể xây dựng `block_scan` từ `simd_prefix_inclusive_sum`
  (lab 11.1, phần (b2)). Cả hai cách đều dùng được với bộ kiểm thử.

## Dự đoán trước khi đo

Ghi lại dự đoán trước. Bài học hỏi theo các ID trong ngoặc.

1. Hệ số nào từ 1 đến 16 nhanh nhất với khối 256 luồng
   (`ch11/labs/p-lab2-best`)?
2. Ở hệ số tốt nhất, kernel chia ô trong thanh ghi đạt bao nhiêu phần trăm băng
   thông sao chép (`ch11/11.8/p-copy`, hỏi ở mục 11.8)?
3. Kernel chia ô trong thanh ghi (b) trung chuyển qua bộ nhớ dùng chung nhanh
   gấp mấy lần kernel cấp sẵn nạp trực tiếp từng đoạn từ bộ nhớ toàn cục với
   cùng hệ số (`ch11/11.6/p-staging`, mục 11.6, khối 256 luồng và hệ số 4)?

Theo mô hình của sách, với P luồng và N phần tử, gộp việc giảm lượng công việc
từ khoảng N·log2(N) xuống khoảng 2N + P·log2(P), và đưa số bước về khoảng
2N/P + log2(P) (trang 269–270). Một phép quét chuyển ít nhất 8 byte mỗi phần
tử. Sách coi kernel bị giới hạn bởi bộ nhớ là tối ưu tốt nếu đạt hơn 80%
băng thông và tránh truy cập thừa (trang 272–273). Ở đây, lấy kernel sao chép
của chính bạn làm mốc.

## Đọc kết quả

Phép đo quét n = 2^26 số float với khối 256 và 1024 luồng. n giảm nếu đầu vào
và đầu ra chiếm nhiều hơn một phần tư dung lượng thiết bị báo. Ở mỗi kích
thước khối, chương trình đo kernel sao chép, sau đó lần lượt đo kernel gộp việc,
kernel chia ô trong thanh ghi và kernel theo đoạn của từng luồng với từng hệ
số từ 1 đến 16. Cấu hình vượt giới hạn được in là bỏ qua, kèm lý do.

- `time ms` là thời gian tốt nhất trong năm lần chạy, sau một lần làm nóng không
  tính giờ. Chương trình chạy sao chép không tính giờ trong một phần tư giây trước
  để kernel đo đầu tiên không chịu chi phí đánh thức thiết bị.
- `GB/s` lấy 8 byte mỗi phần tử (đọc 4 byte và ghi 4 byte) chia thời gian. Số này
  biểu thị lượng byte tối thiểu phép quét cần chuyển. Lưu lượng thật của hệ thống
  bộ nhớ có thể khác.
- `of copy` là thông lượng kernel chia cho thông lượng kernel sao chép với cùng
  kích thước khối.

Các hàng kết quả cũng xuất hiện ở mục 11.6, 11.7, 11.8 và trang lab. Đây là số
đo của máy này với đúng kích thước đã dùng. Chúng có thể thay đổi theo thiết bị
hay đầu vào.

## Làm thêm (chưa kiểm thử)

Bắt đầu bài tập 4 (trang 286) từ kernel chia ô trong thanh ghi của bạn:

- **Nạp vectơ** cho các lượt từ toàn cục vào dùng chung và chiều ngược lại.
  Cách trong sách trên CUDA ép `float*` sang `float4*`. Tài liệu nhà cung
  cấp không nêu phép ép kiểu đó (tài liệu hạ tầng A6, B6). Trên Metal, hãy khai
  báo bộ đệm là `device const float4*`, cách được tài liệu nêu để đọc bốn
  float cùng lúc (tài liệu hạ tầng C7). Mỗi luồng giờ chuyển bốn phần tử
  liền nhau mỗi lượt, nên phải đổi các lượt và chỉ số. n có thể không chia hết
  cho 4, nên cần xử lý phần đuôi.
- **Chèn đệm** cho các truy cập bộ nhớ dùng chung theo bước nhảy. Luồng t đọc
  `buffer_s[t*F + c]`, nên các làn kề nhau cách F số float. Trên CUDA với 32
  bank, mỗi bank 4 byte (tài liệu hạ tầng A10), mọi F chẵn đều gây xung đột
  bank theo cách tính của khóa học. Chèn đệm để chỉ số i nằm ở `i + i/32`, rồi
  đo xem có chênh lệch không. Apple không công bố cách chia bank của bộ nhớ
  nhóm luồng (tài liệu hạ tầng C13), nên trên Metal phải dựa vào phép đo.
