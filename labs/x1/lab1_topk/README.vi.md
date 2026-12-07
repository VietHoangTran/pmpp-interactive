# Lab X1.1: chọn top-k theo cơ số, đo cùng sắp xếp toàn bộ (cột mốc M5)

Lấy mẫu là phần mở rộng của khóa học (PLAN.md, mô-đun X1). Lab ghép các phần trong sách:
histogram bằng atomic trong bộ nhớ chia sẻ ở chương 9 (Hình 9.10, tr. 213–214), ý tưởng bắt đầu từ chữ số cao nhất ở
mục 14.9 (tr. 346), vote và tính hạng bằng popcount trong warp ở mục 12.3 (Hình 12.3, tr. 292–293) bên trong bộ lọc
ổn định ở mục 12.5 (tr. 297–298), và quét trong warp ở chương 11 (Hình 11.8, tr. 264).
Mục X1.4 giải thích thuật toán và minh họa từng bước. Các mục như (A3) hay (D2) bên dưới thuộc
`notes/today/ch14-facts.md`. Mục nào dùng nguồn khác sẽ có tên tệp đi kèm.

Viết một hàm trên host và hai kernel mà hàm đó gọi:

```cpp
void launchTopKRows(const float* logits, int* outIdx, float* outVal, unsigned int* scratch,
                    int rows, int cols, int k);
```

Với mỗi hàng của `logits`, một tensor float32 `[rows x cols]` lưu theo hàng và đặt batch trước, hãy ghi k logit
lớn nhất cùng chỉ số cột mà không cần sắp xếp cả hàng. Lab X1.3, nơi ghép bộ lấy mẫu hoàn chỉnh, dùng bản sao lời giải
tham chiếu của lab này làm bước top-k.

- Sửa `work/kernel.cu` (CUDA, cũng biên dịch cho HIP và trình giả lập): `topkThreshold`, `topkGather`,
  `launchTopKRows`. Sửa `work/kernel.metal` (`topk_threshold`, `topk_gather`) và `work/launch.mm`
  (`encodeTopKRows`, mã hóa cả hai kernel trong compute encoder được truyền vào).
- Các tệp đó đã có hàm warp của lab 12.4 (mặt nạ lane có kiểu, popcount và phép tìm bit 1 đầu tiên tương ứng với kiểu
  đó, `laneIdx`, `warpIdx`) và phép đổi logit thành khóa của lab 14.3 (`orderedKey`).
- Giữ nguyên phép sắp xếp của lab 14.3 làm mốc benchmark. Trên CUDA, HIP và trình giả lập, lab dùng
  `labs/x1/shared-g11/sortrows_g11.cu`, bản sao của `solution/kernel.cu` trong lab 14.3. Hai hàm `laneIdx` và
  `warpIdx` đã được đặt phạm vi static để tệp của bạn cũng có thể định nghĩa chúng.
  `app/src/chapters/x1/copies-g11.test.ts` đối chiếu phần còn lại. Trên Metal, lab dùng `solution/kernel.metal`
  và `launch.mm` gốc của lab 14.3.
- Kiểm thử: `python3 labs/pmpp.py run x1/lab1`. Bắt đầu với `--backend emu` (khoảng ba phút).
- Kiểm tra tranh chấp dữ liệu: `python3 labs/pmpp.py run x1/lab1 --backend race`.
- Đo: `python3 labs/pmpp.py run x1/lab1 --bench`, sau khi ghi dự đoán bên dưới.

## Đặc tả

- `rows >= 1`, `cols >= 1`, `k >= 1`, hỗ trợ mọi kích thước hợp lệ. Mọi logit hữu hạn, cho phép `-0.0` và `+0.0`.
- Đặt `kk = min(k, cols)`. Đầu ra của hàng `r` là `outIdx[r * k + j]` và `outVal[r * k + j]` với
  `j < kk`: chỉ số cột của `kk` logit lớn nhất theo **thứ tự cột tăng dần** và các logit tương ứng. Bước nhảy
  giữa các hàng đầu ra là `k`, kể cả khi `kk` nhỏ hơn.
- “Lớn nhất” xét theo khóa của lab 14.3. Lấy 32 bit `u` của float, đổi `-0.0`
  (`0x80000000`) thành `+0.0`, rồi đặt bit dấu nếu giá trị không âm hoặc đảo mọi bit nếu giá trị âm. Khi đọc dưới
  dạng số nguyên không dấu, thứ tự khóa khớp thứ tự logits và hai số 0 tương đương (tài liệu CUB, A3).
- Khi nhiều cột có cùng giá trị thứ `kk`, chọn các cột có chỉ số nhỏ hơn trước. Phép chọn CUDA theo cơ số của llama.cpp
  và `kernel_top_k` trên Metal cùng dùng quy tắc đó (D2). Hugging Face transformers giữ mọi token bằng ngưỡng,
  nên có thể trả nhiều hơn k (x1-facts D4).
- `outVal` chứa nguyên 32 bit của logit. Các ô `kk .. k-1` trên mỗi hàng, mọi chỗ sau `rows * k`, mọi phần tử sau
  `4 x rows` phần tử của `scratch`, và logits đầu vào đều giữ nguyên.
- Hàm khởi chạy chuyển logits cho kernel dưới dạng số nguyên không dấu như lab 14.3. Điều này giúp phép kiểm tra
  `-0.0` giữ nguyên ý nghĩa ở mọi chế độ toán học (C3).

## Thiết kế của khóa học

Một block 256 thread cho mỗi hàng, gồm hai kernel.

1. `topkThreshold` chạy tối đa bốn lượt trong một lần khởi chạy, mỗi lượt xét một byte của khóa, bắt đầu từ byte cao
   nhất. Đầu mỗi lượt, đặt histogram 256 ô trong bộ nhớ chia sẻ về 0. Duyệt hàng, để thread `t` đọc các cột
   `t, t + 256, ...`. Nếu phần byte đã xác định của một khóa khớp tiền tố tìm được, tăng ô đếm của byte hiện tại
   bằng atomic. Sau đó duyệt ô từ 255 trở xuống, cộng đến khi tổng đạt số khóa còn cần. Một warp xử lý
   `warpSize` ô mỗi lần qua quét tiền tố trong warp và ballot. Giữ khóa ở ô cao hơn và loại khóa ở ô thấp hơn.
   Nối byte của ô đạt ngưỡng vào tiền tố và trừ số khóa đã giữ ở phía trên khỏi số còn cần. Sau bốn lượt, tiền tố
   là `K*`, khóa lớn thứ `kk`. Nếu cần cả ô đạt ngưỡng thì tập kết quả đã xác định và kernel có thể dừng sớm
   (xem mô phỏng mục X1.4). Khi đó `K*` là tiền tố với các bit chưa chốt đặt về 0, tức khóa nhỏ nhất ô có thể chứa.
   Lượt gom giữ cả ô vì ta cần đủ mọi khóa trong ô. Dù dừng khi nào, kernel ghi vào `scratch` giá trị `K*`
   và số khóa bằng `K*` còn cần giữ.
2. `topkGather` chạy một lượt, mỗi vòng xét 256 cột. Phân loại khóa thành lớn hơn ngưỡng (`key > K*`), hòa
   (`key == K*`) hoặc bị loại. Giữ khóa hòa nếu số khóa hòa trước nó theo thứ tự cột còn dưới giới hạn.
   Vị trí ghi của khóa được giữ bằng số khóa được giữ trước nó. Hai hạng này đều tính từ ballot và popcount
   các lane đứng trước trong từng warp, tổng warp trong bộ nhớ chia sẻ và số đếm dồn từ vòng trước.
   Đây là phép lọc ổn định của lab 12.4 với giới hạn số lượt chọn khi hòa.

Hạng tính theo thứ tự cột, vì vậy đầu ra đã theo thứ tự cột sau lượt gom.

## Các phép thử

- Kích thước: hàng 1, 4 và 7, cột 1, 2, 31, 255, 256, 257, 1000, 4096, 32000, 50257 và 151936
  (kích thước từ vựng của GPT-2 và Qwen3, ch09-facts D7). Với mỗi kích thước, thử k = 1, 2, 40, 256, 1000, cols
  và cols + 5 (lớn hơn hàng) nếu k <= cols + 5. Trên `emu`, thử 1 hoặc 3 hàng, tới 4099 cột, với k = 1, 40,
  256 (từ 257 cột), 1000 (chỉ ở 4099 cột) và cols + 5. Dùng một batch theo số hàng mỗi trường hợp và luân phiên dữ
  liệu, vì mỗi trường hợp chạy theo ba lịch thread. Trên `race`, dùng 2 hàng và 1, 33, 257, 1000 hoặc 2100 cột
  với cùng các giá trị k và mọi kiểu dữ liệu.
- Trộn dữ liệu trong cùng batch để phát hiện kernel đọc hoặc ghi nhầm hàng:
  - logits phân phối đều trong [-12, 12] (65.536 mức nên nhiều giá trị hòa)
  - hàng có đỉnh rõ theo dạng softmax (xác suất dương)
  - mọi logit bằng nhau (đáp án là cột 0 .. kk-1)
  - đặt các giá trị hòa tại ngưỡng k ở cột 31 và 32, 63 và 64, 255 và 256, 0 và cols-1. Thử các dãy 40 giá trị bằng
    nhau qua ranh giới warp (12..51), qua ranh giới vòng đầu (236..275) và một vòng sau (2028..2067). Giữ 1, một
    nửa, hoặc chỉ bỏ một khóa hòa
  - đan xen `-0.0` và `+0.0` mỗi ba cột, với giá trị thứ k là 0
  - các khóa trùng 8, 16 và 24 bit cao, buộc chạy 2, 3 và 4 lượt. Trường hợp cuối chỉ có 256 giá trị khác nhau
  - khóa có mọi byte bằng 0x00 hoặc 0xFF, và giá trị có độ lớn gần `FLT_MAX` ở cả hai dấu, để ô đạt ngưỡng nằm ở
    hai đầu phép duyệt
  - toàn logit âm.
- So sánh chính xác: `outIdx` khớp kết quả tham chiếu. `outVal` khớp từng bit với logits ở các cột đó.
  Các ô sau `kk` giữ dấu canh của chương trình kiểm thử (-1 và mẫu bit NaN). 64 ô canh sau `outIdx`, `outVal`
  và `scratch` giữ nguyên. Logits đầu vào cũng giữ nguyên.
- Tham chiếu trong `main.cpp`: chạy `std::stable_sort` các chỉ số cột theo khóa giảm dần, lấy `kk` phần tử
  đầu rồi sắp xếp các chỉ số theo cột.
- Phép sắp xếp dùng làm mốc cũng được kiểm tra trên vài kích thước. Lấy k phần tử đầu của mỗi hàng rồi xếp theo cột
  phải cho cùng kết quả tham chiếu.

## Trước khi chạy benchmark

Ghi dự đoán (bài học hỏi ở `x1/labs/p-lab1-sort`): với 64 hàng, 151.936 logit mỗi hàng và k = 40,
phép chọn của bạn nhanh gấp mấy lần phép sắp xếp cả hàng của lab 14.3?

Mục X1.4 tính lưu lượng cho mỗi khóa. Bốn lượt sắp xếp đều đọc khóa 4 byte để đếm, rồi đọc và ghi cặp (khóa, chỉ số)
8 byte để phân tán, tổng cộng 80 byte mỗi khóa. Phép chọn đọc khóa bốn lần để đếm và một lần để gom, tổng 20 byte,
cộng 8 byte cho mỗi cặp giữ lại. Lưu lượng bằng khoảng một phần tư. Hãy dự đoán tỉ số thời gian cao hơn hay thấp
hơn 4 và giải thích. Cân nhắc ba điểm: sắp xếp phân tán kết quả vào 256 bucket nên các lượt ghi khó gộp (README của
lab 14.3), phép atomic trong các lượt sau của phép chọn đều dồn vào vài ô gần ngưỡng, và cả hai dùng một block
mỗi hàng. Với 64 hàng, cả hai dùng chưa hết thiết bị lớn. Với 1 hàng, chúng chỉ dùng một multiprocessor
(chương 10, mục 10.10).

Benchmark chạy 1, 8 và 64 hàng, mỗi hàng có 32.000 hoặc 151.936 cột, với k = 1, 40 và 1.024, trên logits phân
phối đều trong [-12, 12] với 2^24 mức. Báo cáo cho mỗi lượt gọi:

- Phép chọn của bạn (hai kernel), đo trên thiết bị. Lấy lượt tốt nhất trong 5 lượt, mỗi lượt lặp lời gọi tới khi
  đạt ít nhất 2 ms.
- Phép sắp xếp cả hàng của lab 14.3 (đổi khóa, bốn lượt, gom). Lấy lượt tốt nhất trong 5 lượt dài ít nhất 20 ms
  (lab 14.3 thấy các lượt ngắn hơn dao động). Top k chính là k phần tử đầu của hàng đã sắp xếp, nên việc chọn chúng
  không thêm chi phí xử lý.
- Một thread CPU chạy `std::partial_sort` cho các cặp (ID, logit) mỗi hàng, như top-k phía host của llama.cpp với
  k tối đa 128 (D3). Đo phía host bằng đồng hồ đơn điệu.
- Số hàng mỗi giây, byte mỗi khóa như trên và các tỉ số thời gian sắp xếp/phép chọn, CPU/phép chọn.

Mọi kết quả đo đều được kiểm tra trước khi báo cáo (do `std::partial_sort` không ổn định, kiểm tra theo giá trị).
Bỏ qua kích thước chiếm hơn một phần tư bộ nhớ mà thiết bị báo cáo. Các số báo cáo là số đo trên máy của bạn.

## Chạy trên các backend

- HIP: `kernel.cu` biên dịch qua `pmpp/vendors/hip.h`. Mặt nạ vote luôn là 64 bit trên AMD, và
  `__ballot_sync` cùng `__shfl_*_sync` nhận mặt nạ 64 bit (infra-facts B3). Mặt nạ lane có kiểu riêng và cần hàm
  popcount cùng hàm tìm bit 1 đầu tiên phù hợp (`__popcll`, `__ffsll`). Dùng `__popc` trên mặt nạ 64 bit chỉ
  đếm 32 lane thấp (ch12-facts B1). Warp rộng 64 duyệt 4 nhóm 64 ô, còn warp rộng 32 duyệt 8 nhóm. Chưa có xác nhận
  biên dịch và chạy trên phần cứng AMD.
- Metal: histogram có kiểu `threadgroup atomic_uint`, đọc bằng `atomic_load_explicit` (ch09-facts C1).
  `simd_ballot` trả vote 64 bit. Các bit trên chiều rộng SIMD-group không xác định (ch12-facts C2). Phép tính hạng
  `popcount(vote & lanes below)` bỏ qua các bit ấy. Lấy số đếm bằng `simd_sum` và che mặt nạ theo các lane hiện có
  trước khi tìm lane có bit 1 đầu tiên. Thread lấy cột từ `sg * width + lane`, vì phép quét chạy theo thứ tự SIMD-group,
  còn cách chia threadgroup thành SIMD-group do hệ triển khai quyết định (ch04-facts C2).
  `launch.mm` đọc chiều rộng từ pipeline (`threadExecutionWidth`) và chỉ dispatch khi 256 thread tạo thành các
  SIMD-group đầy đủ, và chiều rộng chia hết 256 ô.
- Hàm thư viện: CUDA có `cub::DeviceTopK` (đầu ra không bảo đảm thứ tự và không quy định xử lý hòa) và
  `DeviceBatchedTopK`. HIP có `rocprim::topk` mà chưa có lớp bọc hipCUB. Metal có MPSGraph `topK` mà không
  quy định thứ tự khi hòa (A7, B4, C1). M5 dùng bộ chọn riêng để bảo đảm thứ tự theo cột và ưu tiên cột nhỏ khi hòa.
- Bước kiểm tra front-end CUDA cần thư mục include shim do `labs/pmpp.py` truyền
  (`-I labs/common/include/pmpp/emu/shim`) cho `<cuda/atomic>`.
