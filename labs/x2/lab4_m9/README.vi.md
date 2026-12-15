# Lab X2.4 · Bước giải mã lượng tử hóa (mốc M9)

Mô-đun X2 mở rộng mục A.5 của phụ lục A (trang 593, ghi trong `notes/appA.md`). Định dạng số
nhỏ hơn truyền ít byte hơn trên mỗi phép toán, nhờ đó tăng cường độ tính toán của kernel bị
giới hạn bởi băng thông. Một bước giải mã cũng có đặc điểm đó. Ở batch 1, mọi phép chiếu là
nhân ma trận với vector, đọc mỗi trọng số một lần (`ch22-facts` A5). Định dạng dữ liệu lấy từ
llama.cpp, còn cấu trúc bước lấy từ lab 22.2. Các mục như (D1) bên dưới nằm trong
`notes/today/x2-facts.md`.

Lab lấy bước giải mã greedy của lab 22.2 (M8), lưu trọng số ở Q8_0 hoặc Q4_0 rồi đo trên
thiết bị của bạn. Hãy xem tỉ lệ byte tiết kiệm chuyển thành bao nhiêu tốc độ và sai số đầu
ra so với bước float32 tăng bao nhiêu.

## Phần bạn triển khai

(a) `launchEmbedQ(E, tokens, H, batch)`, phép gather có giải lượng tử hóa. Mỗi luồng xử lý
một phần tử của H như lab 22.2. Luồng phụ trách `H[r][j]` tìm phần tử j ở hàng
`tokens[r]` của E. Nếu E đã lượng tử hóa, nó đọc mã và hệ số của khối. Q8_0 dùng
`code * scale`. Q4_0 dùng `(code - 8) * scale`, với vị trí k trong khối nằm ở 4 bit
thấp của byte k khi k < 16, hoặc 4 bit cao của byte k − 16 khi k >= 16. Theo D1,
llama.cpp đặt trọng số j cùng j + 16 trong một byte. Kết quả phải khớp từng bit với
bộ giải lượng tử hóa CPU, tức một phép nhân float.

(b) `launchQLinear(X, W, Y, batch)` tính `Y = X W^T`. Dựa vào `W.fmt`, dispatch đến
`launchGemvGather` của lab 22.1 (F32), `launchGemvQ8_0` của lab X2.1 hoặc
`launchGemvQ4_0` của lab X2.2. Batch tối đa là 8. Đây là kernel nhân ma trận với vector,
như các kernel llama.cpp dùng với tối đa 8 token (`ch22-facts` D3).

(c) `launchQDecodeStep(m, s)` thực hiện bước của lab 22.2, dùng (a) cho embedding
và (b) cho lớp tuyến tính. Mỗi phép toán chỉ cần một lần gọi kernel cho cả batch,
không chờ giữa các lần gọi.

| Phép toán | Thành phần | Kích thước |
|---|---|---|
| `H = dequantised E[tokens]` | Bạn viết `launchEmbedQ` | `[batch x d]` |
| Mỗi lớp: `T = H W_l^T` | Bạn viết `launchQLinear` | `[batch x d]` |
| `T += b_l` | M0 `launchAddBias`, ghi tại chỗ | |
| `H += T` | M0 `launchAddResidual` | |
| `logits = H E^T` | Dùng lại `launchQLinear`. Trọng số đầu ra LM là E | `[batch x vocab]` |
| `probs = softmax(logits / temperature)` | M4 `launchSoftmaxRows` | `[batch x vocab]` |
| `tokens = argmax(logits)` | M4 `launchArgmaxRows`, ghi đè các token vừa đọc | `[batch]` |

Trọng số nằm trong bộ nhớ thiết bị dưới dạng lượng tử hóa. GEMV giải lượng tử hóa mã
ngay trong tích vô hướng. Ghi một bản ma trận đã giải lượng tử hóa sẽ truyền nhiều byte
hơn bước float32 gốc. Ở A1, PyTorch đo nhánh int8 tách riêng và thấy nó chậm hơn FP16.

Trên Metal, bước này dùng `embed_rows_q8_0` và `embed_rows_q4_0` trong `kernel.metal`
(`embed_rows_f32` đã có sẵn). `encodeEmbedQ`, `encodeQLinear` và `encodeQDecodeStep`
trong `launch.mm` đưa mọi lệnh dispatch vào compute encoder của bên gọi. Mỗi bước dùng
một command buffer.

## Phần mở rộng của khóa học

- **Định dạng.** Q8_0 và Q4_0 lấy từ llama.cpp (D1). Mỗi khối gồm 32 trọng số liền nhau
  dọc hàng và có một hệ số FP16. Mã Q8_0 chạy từ −127 đến 127. Mã Q4_0 từ 0 đến 15, có
  nghĩa `code - 8` trước khi nhân hệ số. Q8_0 dùng hai mảng mã và hệ số như lab X2.1,
  trong khi llama.cpp xen kẽ chúng trong khối 34 byte. Q4_0 dùng nguyên bố cục khối
  18 byte của llama.cpp. `../shared-g12/qformats.h` chứa các struct và quy tắc CPU.
- **Lượng tử hóa lúc nạp.** Trình kiểm thử lượng tử hóa mô hình float32 nhỏ của lab
  22.2 bằng các bộ lượng tử hóa `_ref` (`quantize_row_q8_0_ref`, `quantize_row_q4_0_ref`,
  D1), theo quy tắc tạo tệp mô hình khi không dùng ma trận tầm quan trọng. Không cần tải
  mô hình từ mạng.
- **Cặp định dạng.** Tất cả các lớp dùng cùng một định dạng, còn embedding và đầu ra LM
  dùng chung định dạng thứ hai. Các cặp là `(F32, F32)`, `(Q8_0, Q8_0)`, `(Q4_0, Q4_0)`
  và `(Q4_0, F32)`. Cặp cuối giữ đầu ra LM kích thước 32.000 × 4.096 ở float32 để đo
  phần thời gian tăng lên và phần sai số giảm đi.
- **Mô hình** theo lab 22.2. Nó có embedding, hai khối gồm lớp tuyến tính, bias và
  residual, đầu ra LM dùng chung trọng số embedding, và bộ lấy mẫu. Chương 20 triển
  khai attention riêng.

## M9 nối với bài nào?

Mô-đun X3 ở mốc M10 (lab X3.2) chạy bước giải mã kiểu Llama với lớp tuyến tính dạng
`LinearFn`, `(X, const float* W, Y, batch, in, out)`. Bước đó gọi bản tham chiếu
`launchQLinear` của lab này (và `encodeQLinear` trên Metal) qua
`labs/x3/lab2_tinyllama/provided/m9_linear`. Thành phần này liên kết mỗi con trỏ
trọng số float của mô hình với một `QMatrix`. Nhờ vậy cùng một bước chạy được với
Q8_0 và Q4_0, rồi đối chiếu với bản tham chiếu CPU dùng đúng các trọng số đó.
Lab X3.2 lấy lời giải tham chiếu thay vì tệp trong `work/` của bạn. Tệp
`provided/pieces.cmake` chỉ dùng lời giải nếu `launchQLinear` có chữ ký mà `qdecode.h`
khai báo.

## Các tệp

- `work/kernel.cu` (CUDA, HIP và trình giả lập). Bạn viết `embedRowsQ8_0Kernel`,
  `embedRowsQ4_0Kernel`, `launchEmbedQ`, `launchQLinear` và `launchQDecodeStep`.
  `embedRowsF32Kernel` và `halfToFloat` đã có sẵn.
- `work/kernel.metal` chứa `embed_rows_q8_0` và `embed_rows_q4_0` (`embed_rows_f32`
  có sẵn). Trong `work/launch.mm`, viết `encodeEmbedQ`, `encodeQLinear` và
  `encodeQDecodeStep`.
- Tệp có sẵn dùng nguyên. `qdecode.h` khai báo `QFormat`, `QMatrix`, `QDecodeModel`,
  `QPipelines` và các hàm thành phần. `DecodeState` lấy từ `decode.h` của lab 22.2.
  `provided/pieces.cmake` chép lời giải tham chiếu của lab 2.3 (M0), 10.3 (M4), 22.1
  (gather), X2.1 và X2.2 vào thư mục dựng như ở lab 22.2. `provided/step_timer.cu`
  dùng cặp sự kiện để đo một bước trên CUDA và HIP. Nếu thiếu lời giải X2.1 hoặc
  X2.2 hoặc chữ ký không khớp, `../shared-g12/qpieces.cmake` dựng GEMV thay thế có
  cùng kích thước. Các dòng đầu mỗi lượt chạy ghi rõ bản nào được dùng.
- `main.cpp` chứa kiểm thử, benchmark, bước tham chiếu CPU tính bằng double trên
  trọng số đã giải lượng tử hóa và bộ sinh mô hình nhỏ có tính xác định.

## Lệnh chạy

- Kiểm thử bằng `python3 labs/pmpp.py run X2.4 --backend emu`, sau đó dùng
  `python3 labs/pmpp.py run X2.4` trên GPU của bạn. Trình giả lập mất vài phút vì
  phải chạy mọi luồng của mọi kernel trong từng bước theo ba thứ tự thực thi trên cả
  bốn cặp định dạng.
- Đo hiệu năng bằng `python3 labs/pmpp.py run X2.4 --bench`.

## Các phép kiểm thử

- **Mô hình nhỏ.** d = 64, từ vựng 96 (cả hai là bội số của 32) và hai lớp. Trên trình
  giả lập, thử batch 1, 3, 8 trong ba bước. Trên GPU, thử batch 1 đến 8 trong bốn bước.
  Cả hai chạy mọi cặp định dạng.
- **Kiểm tra riêng embedding.** Với mỗi định dạng E, batch 7 gồm token 0, token
  `vocab - 1` và một token dùng hai lần. Mỗi hàng H phải khớp từng bit với hàng E đã
  giải lượng tử hóa trên CPU.
- **Sau mỗi bước và cho từng chuỗi.** So sánh H và logits với bước CPU tính bằng double
  trên trọng số đã giải lượng tử hóa. Dùng dung sai `1e-4 * (1 + mag)` từ lab 22.2.
  So sánh xác suất với softmax double của logits do bước của bạn tính, trong phạm vi
  `1e-20 + 1e-4 * p`. Token kế tiếp phải khớp argmax tham chiếu khi chênh lệch giữa hai
  logits tham chiếu cao nhất lớn hơn tổng dung sai của chúng. Đây là những trường hợp
  mà mọi triển khai đúng đều chọn cùng một token. Lượt chạy in số token được so sánh.
- **Bất biến theo batch.** Sau khi batch qua kiểm thử, đối chiếu từng bước của mỗi
  chuỗi trong batch lớn nhất với chính chuỗi đó khi chạy riêng.
- **Bảo toàn dữ liệu và vùng canh gác.** Trọng số ở mọi định dạng và bias giữ nguyên
  sau lượt chạy. H, T, logits, probs và tokens đều có vùng canh gác nằm ngay sau dữ
  liệu, còn đầu ra khởi tạo bằng NaN. Trọng số chỉ được cấp đúng kích thước, nên trên
  `emu` lượt đọc vượt mảng làm AddressSanitizer báo dòng vi phạm.
- **Kích thước mặc định trên GPU.** Ngoài mô hình nhỏ, thử d = 4096, hai lớp, từ vựng
  32.000 như lab 22.2, với một batch 8, hai bước và mọi cặp định dạng.
- **Backend đồng thời.** Lab không cần `race` vì mỗi luồng ghi phần tử riêng. Các
  thành phần đã được kiểm tra tranh chấp trong lab tương ứng.

## Dự đoán trước khi đo

1. Dự đoán mức tăng tốc của bước `(Q4_0, Q4_0)` so với bước `(F32, F32)` ở batch 1.
   Bắt đầu từ tỉ lệ byte trên cả bước, do mô phỏng X2.7 tính. Mỗi trọng số đọc một
   lần, nên mô hình dự đoán khoảng 7,1 lần khi dùng Q4_0 thay float32 (E1). Sau đó dự
   đoán cho `(Q4_0, F32)`, trường hợp giữ đầu ra LM kích thước 32.000 × 4.096 ở float32.
   Mô hình số byte cho 1,21. Hãy ghi lại mức tăng tốc thực tế bạn kỳ vọng ở mỗi cặp.
2. Trong 32 bước greedy từ các token đầu cố định, dự đoán bao nhiêu bước khớp với
   float32 khi dùng Q8_0 và khi dùng Q4_0.

Các yếu tố cần cân nhắc:

- GEMV lượng tử hóa thực hiện nhiều phép tính mỗi byte hơn gather float của lab 22.1.
  Nó tách mã, đọc hệ số và nhân hệ số. Cần đo để biết chi phí đó có được che dưới
  thời gian truyền dữ liệu không. Số đo đã công bố ở A1 thấp hơn đáng kể so với tỉ
  lệ byte.
- Kích hoạt, đầu ra, bias, softmax và argmax có kích thước như cũ. Trong batch 1,
  chúng nhỏ so với trọng số, nhưng tăng theo batch.
- Dự đoán 1,21 xuất phát từ lượng byte. Nếu đầu ra LM chiếm phần lớn số byte của bước
  và không có điểm nghẽn khác, nó cũng chiếm phần lớn thời gian.
- Mô hình nhỏ sinh ngẫu nhiên và không có attention. Token kế tiếp chỉ phụ thuộc
  token hiện tại. Tỉ lệ trùng token và sai số logits cho biết tác động làm tròn lên
  bộ trọng số này, chưa đo hiệu quả trên mô hình đã huấn luyện.

## Benchmark đo gì?

Benchmark chỉ chạy trên thiết bị thật. Nó dùng kích thước và seed mặc định của lab
22.2: d = 4096, hai lớp, từ vựng 32.000 và bảng embedding dùng chung với đầu ra LM.
Thiết bị giữ cả ba định dạng của mọi ma trận. Nếu chúng chiếm quá một phần tư bộ
nhớ mà thiết bị báo cáo, d được chia đôi nhiều lần cho đến khi đủ chỗ, rồi in kích
thước thực tế. Batch lần lượt là 1, 2, 4 và 8. Mỗi bước là một command buffer trên
Metal (`GPUEndTime - GPUStartTime`) hoặc một cặp sự kiện trên CUDA và HIP. Mỗi số là
kết quả tốt nhất sau nhiều lượt đo, có một lượt khởi động không tính giờ.

Hàng `qstep` có `format_layers`, `format_head`, `batch`, `seconds`, `tokens_per_s`
(`batch / seconds`), `weight_bytes` (mỗi bước đọc E một lần cho đầu ra LM, mọi W_l và
các bias), `weight_gb_per_s`, `speedup_vs_f32` (thời gian bước `(F32, F32)` cùng batch
chia thời gian bước hiện tại), `logits_rel_rms` (sau bước đầu, tính trên batch bằng
`sqrt(sum (l - l_f32)^2 / sum l_f32^2)`), `agree_steps` (số bước greedy liên tiếp kể
từ bước đầu mà mọi chuỗi chọn cùng token với float32, 32 nghĩa là khớp hết), và kích
thước mô hình. Trang lab tính thêm mức sử dụng băng thông dựa trên số đo lab 5.1.
Đây là kết quả trên máy đã chạy.

## Khả năng chuyển nền tảng

- **HIP.** Tệp `kernel.cu` của bạn chỉ dùng luồng, block và lời gọi kernel nên có thể
  biên dịch qua `pmpp/vendors/hip.h`. `halfToFloat` chuyển hệ số FP16 từ mẫu bit
  nên không cần header cho `__half`. Hai header `cuda_fp16.h` và `hip_fp16.h` khác
  nhau (infra B12). Các GEMV được gọi dùng mặt nạ lane đúng kiểu và độ rộng warp của
  thiết bị. Lab chưa biên dịch hoặc chạy kiểm chứng trên phần cứng AMD.
- **CUDA.** Cần một `reports/verify-*.md` từ máy CUDA ghi lab này vượt qua.
- **Metal.** `half` có sẵn trong MSL, nên kernel đọc hệ số với `as_type<half>` (C5).
  Khối Q4_0 trên Metal cũng dài 18 byte và căn 2 byte (C5).
