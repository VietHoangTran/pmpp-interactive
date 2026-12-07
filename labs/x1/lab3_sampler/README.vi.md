# Lab X1.3: cột mốc M5, bộ lấy mẫu GPU theo batch

Lấy mẫu là phần mở rộng của khóa học (PLAN.md, mô-đun X1). Các kernel có sẵn gồm hình phạt của lab 9.3,
softmax và argmax của lab 10.3, phép chọn top-k của lab X1.1, sắp xếp của lab 14.3 và mặt nạ top-p của
lab 11.6. Bạn triển khai số ngẫu nhiên dựa trên bộ đếm cho từng hàng, hình phạt lặp, bước lấy mẫu cuối và
cách ghép chuỗi. Các mục như (A4) và (E2) bên dưới thuộc `notes/today/x1-facts.md`. Các nguồn khác có tên
tệp đi kèm.

```cpp
size_t sampleWorkspaceBytes(int rows, int vocab, int topK);
void launchSampleRows(const float* logits, const unsigned int* counts,
                      const unsigned long long* seeds, const unsigned long long* streams,
                      const unsigned long long* steps, int* tokens, float* uOut, void* workspace,
                      int rows, int vocab, int topK, float topP, float minP, float temperature,
                      float repeatPenalty, float frequencyPenalty, float presencePenalty);
```

Đầu vào là logits và số đếm token dạng `[rows x vocab]`. Đầu ra là một ID token cho mỗi hàng. Mỗi hàng
có seed, luồng và bước riêng. Token là hàm của ba giá trị đó và dữ liệu. Chạy lại trên bất kỳ backend nào
đều cho cùng token nếu lượt lấy mẫu nằm đủ xa ranh giới để sai số làm tròn không đổi kết quả (xem bên dưới).
Cột mốc M10 (lab X3.2) gọi hàm trên GPU nếu có lời giải của lab này.

- Sửa `work/kernel.cu` (CUDA, cũng biên dịch cho HIP và trình giả lập): `philox4x32_10`,
  `philoxKatKernel`, `uniformFromBits`, `applyRepetition`, `drawRows`, `sampleWorkspaceBytes`,
  `launchSampleRows`. Đã có sẵn các hàm khởi chạy `launchPhiloxKat`, `launchApplyRepetition`,
  `launchDrawRows` và `launchDrawRowsU` (đường kiểm thử, lấy u từ bộ đệm).
- Sửa `work/kernel.metal` (`philox4x32_10`, `philox_kat`, `uniform_from_bits`, `apply_repetition`,
  `draw_rows`) và `work/launch.mm` (`encodePhiloxKat`, `encodeApplyRepetition`, `encodeDrawRows`,
  `encodeSampleRows`).
- Các tệp trên đã có bước sao chép vào bộ đệm làm việc (`copyRows`, `copy_rows`, `encodeCopyRows`)
  và các hàm hỗ trợ thao tác trong warp.
- Dùng các bản sao có sẵn trong `labs/x1/shared-g11/` mà không sửa: lab 9.3 (`penalties_g11.cu`),
  lab 10.3 (`softmax_g11.cu`), lab 11.6 (`topp_g11.cu`), lab 14.3 (`sortrows_g11.cu`) và lab X1.1
  (`topk_g11.cu`, `.metal`, `_launch.mm`). Mỗi bản có tên riêng và hàm hỗ trợ phạm vi static để liên
  kết cùng chương trình. `app/src/chapters/x1/copies-g11.test.ts` đối chiếu phần còn lại với tệp gốc.
  Ngoài ra, `minp_g11.cu`, `.metal`, `_launch.mm` đếm ứng viên còn lại sau min-p trên hàng đã sắp xếp
  (xem bên dưới). Trên Metal, nạp các tệp `solution/kernel.metal` của những chương trước theo đường
  dẫn và liên kết các tệp `launch.mm` tương ứng. `sampler_metal.h` khai báo các hàm mã hóa, pipeline
  và bộ đệm làm việc.
- Kiểm thử: `python3 labs/pmpp.py run x1/lab3`. Bắt đầu với `--backend emu` (vài phút).
- Kiểm tra tranh chấp dữ liệu: `python3 labs/pmpp.py run x1/lab3 --backend race`.
- Đo: `python3 labs/pmpp.py run x1/lab3 --bench`, sau khi ghi dự đoán bên dưới.

## Chuỗi lấy mẫu

M5 dùng thứ tự mặc định của llama.cpp (D1): hình phạt, top-k, top-p, min-p, nhiệt độ rồi lấy mẫu.
Hugging Face transformers đặt nhiệt độ trước các bước cắt (D4). mlx-lm chạy top-p trước top-k (D8).

| Bước | Kernel | Ghi trên mỗi hàng |
|---|---|---|
| Sao chép | `copyRows` (có sẵn) | `vocab` logit float, vì logits của mã gọi chỉ đọc |
| Phạt lặp | Bạn viết | Với token đã xuất hiện, nhân logit `<= 0` với hệ số phạt, chia logit dương cho hệ số đó |
| Phạt tần suất và xuất hiện | Lab 9.3, `launchApplyPenalties` | `logit -= count * f + (count > 0) * p` |
| Greedy (`temperature <= 0`) | Lab 10.3, `launchArgmaxRows` | Token có logit lớn nhất, ưu tiên ID nhỏ nếu hòa, rồi kết thúc |
| Top-k | Lab X1.1, `launchTopKRows` | `K` cặp (cột, logit) theo thứ tự cột, ưu tiên cột nhỏ khi hòa |
| Sắp xếp | Lab 14.3, `launchSortRowsDesc` | `K` logit giảm dần, sắp xếp ổn định, cùng vị trí tương ứng |
| Softmax | Lab 10.3, `launchSoftmaxRows`, scale 1 | `K` xác suất |
| Top-p | Lab 11.6, `launchTopPMask` | `kept`: giữ vị trí `i` nếu `i == 0`, `p >= 1` hoặc tổng trước `i` nhỏ hơn `p` |
| Min-p và ghép kết quả | `launchMinPCombine` (có sẵn) | `n = max(1, min(kept, countMinP))`, với `countMinP` đếm logit đã sắp xếp ít nhất bằng logit đầu cộng `ln(minP)`. `minP <= 0` tắt bước lọc min-p |
| Lấy mẫu | Bạn viết | Token được chọn |

`K` bằng `topK`, hoặc bằng `vocab` nếu `topK <= 0` hay `topK >= vocab` (llama.cpp ghi “<= 0 để
dùng kích thước từ vựng”, D1). Trường hợp này chọn và sắp xếp cả hàng nên chậm hơn. Bộ đệm làm việc chứa
mọi kết quả trung gian: logits sau khi phạt (`rows x vocab` float), cột và logits của phép chọn và vùng
tạm của nó (`4 x rows` uint), logits đã sắp xếp và vị trí, vùng tạm của phép sắp xếp (`4 x rows x K`
uint), xác suất, tổng xác suất và cờ giữ của lab 11.6 (`rows x K` byte cho các cờ), các số đếm và `n`.
`sampleWorkspaceBytes` cho kích thước tính theo byte. Trên Metal, các hàm mã hóa cũ gắn mọi bộ đệm
tại offset 0, nên `sampler_metal.h` cấp một bộ đệm cho mỗi kết quả trung gian.

Mọi bước ưu tiên ID nhỏ nhất khi hòa. Phép chọn ưu tiên cột nhỏ và trả kết quả theo thứ tự cột.
Sắp xếp của lab 14.3 giữ ổn định. Argmax ưu tiên chỉ số nhỏ nhất.

## Các phần bạn triển khai

**Philox4x32-10** (A4) chạy mười vòng trên bộ đếm 128 bit và khóa 64 bit. Một vòng nhân từ 0 của bộ
đếm với `0xD2511F53`, và từ 2 với `0xCD9E8D57`. Mỗi phép nhân 32 × 32 cho tích đầy đủ 64 bit.
Ghép `(hi1 ^ w1 ^ k0, lo1, hi0 ^ w3 ^ k1, lo0)`. Giữa hai vòng, cộng `0x9E3779B9` và
`0xBB67AE85` vào khóa. Tính tích bằng phép nhân kiểu `unsigned long long` (Metal: `ulong`).
`__umulhi` có trên CUDA và HIP (A5, B3), và được trình giả lập cũng như công cụ kiểm tra front-end
chấp nhận. Cách tính tích dùng được trên Metal mà không cần intrinsic. Mã Random123 lưu hành theo
thông báo kiểu BSD (Copyright 2010-2011, D. E. Shaw Research), được giữ trong lời giải. Lab không
dùng các tệp tiêu đề cuRAND thuộc giấy phép NVIDIA. MSL không có hàm sinh số ngẫu nhiên (C1).

**Ánh xạ của M5:** bộ đếm = (bước thấp, bước cao, luồng thấp, luồng cao), khóa = (seed thấp, seed cao).
Lấy từ số 0. Theo cách đọc tệp tiêu đề cuRAND của khóa học, đó là `curand()` đầu tiên sau
`curand_init(seed, stream, 4 * step, &s)` (A3, chưa xác nhận trên thiết bị).

**u** = `(w >> 8) * 2^-24`. Số nguyên dưới 2^24 chuyển sang float chính xác, và nhân lũy thừa của hai
cũng chính xác. Vì vậy u là cùng số float trên mọi backend, ở mọi chế độ toán học, trong
`[0, 1 - 2^-24]` (E2). Phép đổi của cuRAND và rocRAND cho kết quả khác nhau với khoảng 0,4% đầu vào (B2),
một lý do M5 tự đổi bit sang float.

**Phạt lặp** (D2): với token có số đếm > 0, nhân logit `<= 0` với hệ số phạt và chia logit dương cho hệ
số đó. Chú thích llama.cpp giải thích rằng bài báo chỉ dùng phép chia, khiến token có logit âm lại tăng
khả năng được chọn.

**Lấy mẫu cuối**, một block mỗi hàng như kernel FlashInfer (A6). Tính trọng số
`w_i = exp((l_i - l_0) * invT)` trên `n` ứng viên (`l_0` lớn nhất, `invT = 1 / T` tính một lần
trên host). Reduce trong block để tính tổng và đặt đích `u * total`. Duyệt từng đoạn
`blockDim.x * 4` trọng số, mỗi thread nhận bốn trọng số liên tiếp và mang theo tổng đoạn trước.
Bỏ qua đoạn có tổng cộng dồn không vượt đích sau khi tính tổng đoạn. Trong đoạn vượt đích, vị trí thắng là
vị trí đầu tiên có trọng số dương và tổng bao hàm lớn hơn hẳn đích. Ballot tìm lane đầu tiên của mỗi warp
thỏa điều kiện. Warp có chỉ số nhỏ nhất trong số đó thắng. Nếu làm tròn khiến không vị trí nào thỏa,
ứng viên cuối có trọng số dương thắng (FlashInfer dùng cùng phương án dự phòng, A6).
Với u trong `[0, 1)`, phép “lớn hơn hẳn” luôn bỏ qua trọng số 0 (A2).

## Các lượt lấy mẫu phải khớp

Tham chiếu CPU trong `main.cpp` lấy mẫu mỗi hàng bằng độ chính xác kép sau khi tính hình phạt bằng float
theo thứ tự llama.cpp. Token chưa xuất hiện giữ nguyên từng bit của logit. Thiết bị chạy cùng chuỗi bằng
float, và chế độ toán mặc định của Metal có thể gộp phép toán, nhóm lại phép cộng hoặc làm tròn về 0
(C5, ch05-facts C7). Vì vậy khi CPU chọn sát ranh giới, thiết bị có thể chọn phía bên kia. Tham chiếu ghi
khoảng cách của từng quyết định tới điểm đổi kết quả. Phép thử chỉ bắt buộc token khớp ở các lượt **đủ xa
ranh giới**. Khóa học chọn dải khá rộng để kernel đúng không bị báo lỗi. Lượt trong dải được đếm và in,
không tính lỗi. Mỗi trường hợp cần hơn nửa số lượt đủ xa ranh giới, nếu không phép thử báo dữ liệu của
chính nó chưa phù hợp.

- Logit chịu phạt: giá trị token chưa xuất hiện chính xác trên mọi backend. Logit của token đã xuất hiện
  đi qua phép nhân hoặc chia và phép trừ, có thể làm tròn khác hoặc bị gộp. Dùng dải `e = 8 ulp` của độ lớn
  cao nhất liên quan.
- Top-k: kết quả có thể đổi nếu logit của một token được giữ trừ dải của nó nhỏ hơn hoặc bằng logit
  của một token bị loại cộng dải (ít nhất một token đã chịu phạt). Hai giá trị bằng nhau và cùng chưa bị
  phạt vẫn có kết quả xác định vì mọi backend ưu tiên ID nhỏ.
- Top-p và min-p đều đếm tiền tố. Một vị trí có thể đổi quyết định nếu tổng trước nó cách `p` không
  quá `2^-24 x (512 + K / 256)` (softmax float, reduce trong block và quét theo đoạn có mang tổng như
  lab 11.6), hoặc logit cách ngưỡng min-p không quá `2 ulp + e`. Chỉ đánh dấu lượt lấy mẫu không chắc
  chắn nếu quyết định đó có thể làm đổi `n`.
- Thứ tự: nếu dải của hai ứng viên liền kề chồng nhau thì thứ tự có thể đảo. Lượt rơi vào một trong hai
  ứng viên đó được đánh dấu không chắc chắn.
- Lấy mẫu: kết quả có thể đổi nếu `u x total` cách một ranh giới của tổng trọng số tích lũy không quá
  `total x (2^-14 + n x 2^-22) + 2 invT (e_0 + max e)`. Hạng tử tương đối bao phủ sai số `exp`
  float và phép quét theo đoạn. Phần còn lại bao phủ sai số của logits chịu phạt.

Các phép thử in số lượt rơi vào dải và lý do của lượt đầu tiên.

## Các phép thử

1. **Đáp án Philox đã biết trên thiết bị:** ba vector 10 vòng của Random123 (A4). Bộ đếm và khóa
   toàn bit 0 cho `6627e8d5 e169c58d bc57ac4c 9b00dbd8`. Toàn bit 1 cho
   `408f276d 41c83b0e a20bc7c6 6d5451fd`. Các chữ số của pi cho
   `d16cfe09 94fdcceb 5001e420 24126ea1`. Chương trình kiểm thử cũng kiểm tra Philox phía host.
2. **u khớp từng bit** cho 4.096 bộ (seed, luồng, bước) qua `drawRows` với một ứng viên mỗi hàng
   (64 trên `emu`, 32 trên `race`). Bắt đầu từ seed 0, luồng 0, bước 0, với từ 0 phải là
   `0x6627e8d5`. Có cả seed, luồng và bước lớn hơn 2^32.
3. **Riêng bước lấy mẫu** qua `launchDrawRowsU` với u đặt sẵn. Với trọng số bằng nhau
   (`exp(0) = 1` nên mọi tổng là số nguyên chính xác), dùng `u = m x 2^-24` và `u x n` biểu diễn chính
   xác. Kết quả phải là vị trí `floor(u x n)`, kể cả ở ranh giới những đoạn đầu (1023 và 1024 của hàng
   2.048 trọng số, 2047 và 2048 của hàng 4.096 trọng số). Với trọng số 0 (`exp(-1e4)` hụt xuống 0),
   không được chọn chúng khi u = 0, khi đích bằng tổng ở một vị trí và khi `u = 1 - 2^-24`. Thử hàng
   một ứng viên. Thử `u = 1`, giá trị nằm ngoài phép đổi, để ép đích bằng tổng như trường hợp làm tròn
   và kiểm tra dự phòng chọn trọng số dương cuối. Sau `n` có trọng số rất lớn để phát hiện đọc quá phạm
   vi. Vị trí được ánh xạ sang ID qua một hoán vị.
4. **Phạt lặp** trên 2 hàng, mỗi hàng 1.000 logit (300 trên `emu`), có cả hai dấu, số 0 mang cả hai
   dấu và số đếm từ 0 đến 3. Phạt 1,1 và 2,0 phải trong 2 ulp so với quy tắc của llama.cpp (số 0 vẫn
   là 0). Với hệ số 1 hoặc token chưa xuất hiện, logit khớp từng bit.
5. **Cả bộ lấy mẫu** đối chiếu CPU: 1, 3 và 8 hàng với từ vựng 1.000, 4.099, 32.000 và 151.936.
   Dùng mặc định llama.cpp (top-k 40, top-p 0,95, min-p 0,05, T 0,8) với hình phạt 1,1, 0,1, 0,1.
   Sau đó thử riêng top-k 1, top-k 0 (cả hàng), top-p 1, min-p 0, T 0 (greedy, ID thấp nhất), T 2 và
   tắt hình phạt. Mỗi trường hợp 64 seed × 4 bước, một luồng mỗi hàng. Logits có hai token chưa xuất hiện
   hòa ở phần đầu phân phối, hai dấu 0 trong các token đã xuất hiện và hai token chưa xuất hiện hòa tại
   cực đại ở hàng lẻ. Lượt đủ xa ranh giới phải khớp chính xác. u phải khớp từng bit và không được ghi
   khi T <= 0. Mọi token trả về phải là ID từ vựng. 64 ô canh sau `tokens`, `uOut` và (trên CUDA,
   HIP, trình giả lập) sau `sampleWorkspaceBytes` giữ nguyên. Logits và số đếm giữ nguyên. Trên `emu`,
   chạy 1 và 3 hàng, từ vựng 1.000 và 4.099, top-k tối đa 40 (bỏ trường hợp cả hàng), lấy mỗi trường
   hợp thứ tư theo (kích thước, cấu hình), 1 seed × 1 bước. Trên `race`, 2 hàng, từ vựng 300 và 1.000,
   mọi cấu hình, 2 seed × 2 bước. Vòng lặp nhỏ bên dưới dùng từ vựng 1.000 (300 trên `emu`).
6. **Vòng lặp giải mã thu nhỏ:** 4 hàng và 16 bước (trên `emu`: 2 hàng, 4 bước). Logits lấy từ bảng cố định.
   Số đếm giữ trên thiết bị bằng `appendTokens` của lab 9.3 sau mỗi bước, dùng mặc định llama.cpp với hình
   phạt. Trước hết CPU tìm một seed mà mọi lượt đều đủ xa ranh giới dọc theo chuỗi của chính nó. Chuỗi token
   của bạn phải khớp chuỗi đó.
7. **Mã băm token:** FNV-1a của các lượt đủ xa ranh giới trong một trường hợp cố định với mặc định, mỗi hàng
   1.000 logit. Trên GPU, trường hợp đầy đủ là 8 hàng × 16 seed × 8 bước (1.024 lượt). JSON ghi
   `tokens_digest` cùng `decisive_draws` và `draws`. Phần lõi gồm 2 hàng × 2 seed × 2 bước đầu (8 lượt),
   băm riêng thành `core_digest` với `core_draws`. Các trình giả lập chỉ chạy và ghi phần lõi vì chậm với
   trường hợp đầy đủ. Hai backend có cùng mã băm nghĩa là token khớp trên các lượt đó. Mã lõi dùng so tất cả
   backend. Mã đầy đủ dùng so các GPU.

## Trước khi chạy benchmark

Ghi hai dự đoán (bài học hỏi ở `x1/labs/p-lab3-cpu` và `x1/labs/p-lab3-batch`):

1. Ở batch 1 và 151.936 token với mặc định llama.cpp, thời gian một bước lấy mẫu trên GPU bằng bao nhiêu
   lần thời gian của một thread CPU? Tỉ số dưới 1 nghĩa là GPU nhanh hơn.
2. Một bước ở batch 64 mất thời gian gấp mấy lần batch 1?

Xét một block mỗi hàng (chương 10, mục 10.10: batch 1 chỉ dùng một multiprocessor), và các bước đọc cả từ
vựng. Sao chép và các hình phạt đọc và ghi mọi logit. Phép chọn đọc hàng tối đa năm lần. Sau top-k, mỗi
bước chỉ chạm 40 giá trị mỗi hàng.

Benchmark chạy 1, 8 và 64 hàng, từ vựng 32.000 và 151.936, dùng mặc định llama.cpp với các hình phạt,
và chạy đường cả hàng (top-k 0) với 1 hoặc 8 hàng, từ vựng 151.936. Báo cáo gồm:

- ms mỗi bước lấy mẫu cho `launchSampleRows` (trên Metal là `encodeSampleRows`) và số token mỗi giây
  (số hàng chia cho thời gian).
- Thời gian riêng từng bước: nhóm hình phạt (sao chép, lặp, tần suất và xuất hiện), phép chọn top-k,
  sắp xếp k giá trị, softmax, top-p, min-p cùng bước ghép kết quả, và lấy mẫu.
- Một thread CPU chạy cùng chuỗi bằng float (llama.cpp mặc định lấy mẫu trên host, D1, dùng
  `std::partial_sort` cho top-k, ch14-facts D3), và tỉ số GPU / CPU.

Lấy thời gian tốt nhất trong 5 lượt, mỗi lượt lặp lời gọi đến ít nhất 2 ms. Kết quả đo được đối chiếu
tham chiếu CPU trước khi báo cáo ở các lượt đủ xa ranh giới. Bỏ qua kích thước chiếm hơn một phần tư bộ nhớ
thiết bị báo cáo. Metal lấy thời gian GPU trong command buffer (`GPUEndTime - GPUStartTime`). CUDA và HIP
dùng thời gian thực phía host quanh các lần khởi chạy và một lần đồng bộ. CPU dùng đồng hồ đơn điệu trên
host. Đây là số đo trên máy của bạn.

## Chạy trên các backend

- HIP: `kernel.cu` biên dịch qua `pmpp/vendors/hip.h`. AMD luôn dùng mặt nạ lane 64 bit (infra-facts B3)
  và hàm tìm bit 1 đầu tiên tương ứng (`__ffsll`). Tích Philox 64 bit không cần intrinsic. hipRAND có cùng
  tên hàm như cuRAND, nhưng `hiprand_uniform` trên AMD đổi bit khác `curand_uniform` (B2). Philox và phép
  đổi riêng của M5 cho u giống nhau trên mọi backend, được kiểm tra bằng đáp án đã biết. Chưa xác nhận
  biên dịch và chạy trên phần cứng AMD.
- Metal: Philox MSL dùng tích `ulong` (Metal 2.2 trở lên, ch14-facts C3). `mulhi` cũng lấy được nửa cao
  (C4). `simd_ballot` trả vote 64 bit, với các bit trên chiều rộng SIMD-group không xác định (ch12-facts C2).
  Bước lấy mẫu che các bit không có lane trước khi dùng `ctz`. Vị trí lấy từ `sg * width + lane`
  (ch04-facts C2). `launch.mm` gắn bộ đệm thế chỗ nếu thiếu `uIn` hoặc `uOut`, rồi truyền cờ tương ứng.
  Vì mỗi kết quả trung gian có bộ đệm riêng, Metal không có vùng canh tương đương vùng sau bộ đệm làm việc CUDA.
- Bước kiểm tra front-end CUDA cần thư mục include shim do `labs/pmpp.py` truyền
  (`-I labs/common/include/pmpp/emu/shim`) cho các bản sao có `<cuda/atomic>`.
