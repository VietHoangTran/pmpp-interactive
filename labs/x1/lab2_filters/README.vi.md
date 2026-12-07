# Lab X1.2: ghép rồi hợp nhất top-p và min-p từ các lab trước (cột mốc M5)

Mô-đun X1 mở rộng sách sang lấy mẫu (PLAN.md). Các cơ sở trong sách gồm reduce hai giai đoạn ở chương 10 (Hình
10.13 và 10.16, tr. 240 và 243) và quét trong warp và block ở chương 11 (Hình 11.8 và 11.9, tr. 264). Lab 10.3,
11.6 và 14.3 xây dựng từ đó softmax, mặt nạ top-p và sắp xếp hàng. Thứ tự hai bộ lọc, quy tắc top-p và phép thử
min-p theo llama.cpp. Cách hợp nhất kernel, lập luận về tiền tố và cận sai số là phần của khóa học. Các mục như
(D1) bên dưới thuộc `notes/today/x1-facts.md`. Các nguồn khác có ghi tên tệp. Quy tắc từ mã llama.cpp đã được
đối chiếu ngày 20/11/2026.

Sau matmul cuối của mô hình, bộ lấy mẫu đổi một hàng logits thành một token. Top-p giữ tập nhỏ nhất gồm các
token có xác suất cao nhất sao cho tổng đạt p. Min-p giữ các token có xác suất ít nhất bằng min-p nhân xác suất
lớn nhất. Chuỗi mặc định của llama.cpp chạy top-p, min-p, nhiệt độ rồi lấy mẫu (D1). Lab này triển khai top-p
và min-p một lần bằng cách ghép các kernel đã có, rồi triển khai lại trong một kernel hợp nhất.

**Phần A: ghép các kernel.** Viết

```cpp
void launchFilterRows(const float* candLogits, int* sortedPos, float* sortedLogits,
                      float* sortedProbs, int* n, void* workspace,
                      int rows, int K, float topP, float minP);
```

từ `launchSortRowsDesc` của lab 14.3, `launchSoftmaxRows` của lab 10.3 và `launchTopPMask` của lab 11.6
(đã cung cấp lời giải tham chiếu), cộng với kernel bạn tự viết, `minPCount`, cùng hàm khởi chạy:

```cpp
void launchMinPCount(const float* sortedLogits, const int* keptTopP, int* n,
                     int rows, int K, float minP);
```

Kernel đếm ứng viên còn lại sau min-p trên từng hàng đã sắp xếp, rồi ghi `n` từ số đó và `keptTopP` của
lab 11.6. Benchmark cũng gọi hàm riêng để đo phần chuỗi sau sắp xếp.

**Phần B: hợp nhất.** Viết

```cpp
void launchFilterSortedFused(const float* sortedLogits, float* sortedProbs, int* n,
                             int rows, int K, float topP, float minP);
```

dùng một kernel `filterSortedFused` và một block 256 thread mỗi hàng. Bắt đầu từ hàng đã sắp xếp, kernel cho
cùng `sortedProbs` và `n` với hai lần đọc logits và một lần ghi xác suất.

## Tệp và lệnh chạy

- Sửa `work/kernel.cu` (CUDA, cũng được biên dịch cho HIP và trình giả lập): `minPCount`,
  `launchMinPCount`, `launchFilterRows`, `filterSortedFused`, `launchFilterSortedFused`.
  Sửa `work/kernel.metal` (`min_p_count`, `filter_sorted_fused`) và `work/launch.mm`
  (`encodeMinPCount`, `encodeFilterRows`, `encodeFilterSortedFused`). Dùng đúng tên đã quy định.
- `work/kernel.cu` đã có hàm tính tổng warp, quét warp và tính tổng block của chương 10 và 11 dưới dạng
  hàm `static`. Đặt các hàm hỗ trợ của bạn là `static` vì các bản sao cung cấp bên dưới cũng định nghĩa
  một số hàm cùng tên, và trình giả lập liên kết mọi tệp vào một chương trình.
- Dùng các tệp có sẵn trong `labs/x1/shared-g12/` mà không sửa: `sortrows_g12.cu`, `softmax_g12.cu` và
  `topp_g12.cu`. Chúng là bản sao lời giải tham chiếu của lab 14.3, 10.3 và 11.6 với tên tệp riêng. Các hàm
  `laneIdx`, `warpIdx` và `warpsInBlock` đã đặt `static` để liên kết vào cùng chương trình giả lập.
  `app/src/chapters/x1/copies-g12.test.ts` xác nhận phần còn lại khớp tệp gốc. Trên Metal, chương trình
  kiểm thử nạp `solution/kernel.metal` gốc từ từng thư mục lab và liên kết `solution/launch.mm` tương ứng.
- Kiểm thử: `python3 labs/pmpp.py run x1/lab2`. Bắt đầu với `--backend emu` (vài phút vì riêng bước sắp xếp
  của lab 14.3 đã cần hàng chục lượt quét block mỗi hàng).
- Kiểm tra tranh chấp dữ liệu: `python3 labs/pmpp.py run x1/lab2 --backend race`.
- Đo: `python3 labs/pmpp.py run x1/lab2 --bench`, sau khi ghi dự đoán bên dưới.

## Đặc tả

Mỗi hàng có K logit hữu hạn, `rows >= 1`, `K >= 1`. Tensor lưu theo hàng, batch đứng trước. Với mỗi hàng:

- **Chỉ phần A.** `sortedPos` chứa vị trí trong hàng theo logit giảm dần, ưu tiên vị trí nhỏ khi hòa (ổn định).
  `sortedLogits[i]` giữ nguyên 32 bit của `candLogits[sortedPos[i]]`.
- `sortedProbs` là softmax của hàng đã sắp xếp ở nhiệt độ 1:
  `exp(l_i - l_0) / sum_j exp(l_j - l_0)`, với `l_0` là logit đầu tiên và lớn nhất.
- `n = max(1, min(a, b))`, trong đó
  - `a`, top-p: số token `i` thỏa `i == 0`, hoặc `topP >= 1`, hoặc tổng xác suất trước `i`
    (`sortedProbs[0] + ... + sortedProbs[i-1]`) nhỏ hơn `topP`. Đây là số giữ của lab 11.6.
  - `b`, min-p: số token thỏa `sortedLogits[i] >= sortedLogits[0] + lnMinP`. Giá trị
    `lnMinP = logf(minP)` tính một lần trên host dưới dạng float. Giữ mọi token khi `minP <= 0`.
- Giữ nguyên các đầu vào và không ghi quá cuối bất kỳ đầu ra nào.

Lý do cho từng điều kiện:

- **Top-p giữ cả token đưa tổng đạt ngưỡng p.** Bộ lấy mẫu host và đồ thị của llama.cpp đều giữ những token
  có tổng xác suất trước nó nhỏ hơn p (`notes/today/ch11-facts.md` D2), đúng với “tập nhỏ nhất có tổng xác suất
  ít nhất bằng p” trong bài báo top-p (D9). Trường hợp `p >= 1` giữ tất cả vì llama.cpp trả về sớm ở đây
  và vì phép quét float có thể làm tròn tổng trước các token cuối thành 1. Xem README của lab 11.6 để biết thêm.
- **Min-p so logit với logit lớn nhất cộng logarit.** Min-p phía host của llama.cpp tính `max_logit + logf(p)`
  một lần và giữ `logit >= min_logit` (`ch12-facts.md` D3). Trong số học chính xác, phép thử đó tương đương
  `p_i >= minP * p_max` của bài báo min-p (D9). Phép so sánh `>=` giữ cả logit đúng ngưỡng. Tính `logf`
  một lần trên host cho cùng giá trị float trên mọi backend.
- **Top-p rồi min-p.** Đây là thứ tự mặc định của llama.cpp (D1). mlx-lm cùng dùng thứ tự đó (D8). Cả hai
  bước đều chạy trước nhiệt độ.
- **`n` lấy giá trị nhỏ hơn.** Cả hai bộ lọc giữ một tiền tố của hàng đã sắp xếp. Với top-p, tổng trước token
  tăng dần. Với min-p, logits giảm dần. Vì top-p luôn giữ logit lớn nhất nên ngưỡng min-p vẫn bằng ngưỡng trên
  cả hàng. Token qua cả hai khi nằm trong tiền tố ngắn hơn. Dùng `max(1, ...)` vì logit lớn nhất luôn qua top-p
  và qua min-p với `minP <= 1`. Khi `minP > 1`, không token nào qua min-p nhưng bộ lấy mẫu vẫn cần trả một token.
- **Sắp xếp ổn định** đưa logit bằng nhau theo vị trí tăng dần. Đó là quy tắc xử lý hòa ở ngưỡng top-p của lab
  11.6. mlx-lm giữ mọi token hòa với token ở ngưỡng (ch11-facts D3).

### Bộ đệm làm việc của phần A

`workspace` là một vùng do chương trình kiểm thử cấp phát, gồm các phần theo thứ tự:

| Phần | Kích thước | Dùng trong |
|---|---|---|
| Bộ đệm sắp xếp | `4 * rows * K` uint32 | lab 14.3 |
| `massBefore` | `rows * K` float32 | lab 11.6 |
| `keptTopP` | `rows` int32 | lab 11.6, sau đó dùng trong `minPCount` |
| `keep` | `rows * K` uint8 | lab 11.6 |

Tổng cộng `21 * rows * K + 4 * rows` byte. Đặt `keep` cuối để các phần cần căn chỉnh đứng trước nó.
Trên Metal, cấp bốn bộ đệm vì `encodeTopPMask` của lab 11.6 gắn mỗi bộ đệm tại offset 0.

## Thiết kế gợi ý cho phần B

Một block 256 thread trên mỗi hàng, như lab 11.6:

- Hàng đã sắp xếp nên cực đại ở phần tử 0, không cần một lượt tìm riêng.
- Lượt 1: tính tổng `exp(l - l_0)`. Mỗi thread cộng dồn các phần tử được giao trong hàng, rồi reduce
  hai giai đoạn như chương 10 bằng hàm `blockSum` đã cung cấp.
- Lượt 2: duyệt đoạn 1.024 token (4 token mỗi thread), mang tổng xác suất của các đoạn trước trong thanh ghi.
  Mỗi warp đọc lát logits theo truy cập gộp, tính từng xác suất, ghi vào `sortedProbs` và đưa vào bộ nhớ
  chia sẻ. Kiểm tra min-p khi logit còn trong thanh ghi. Mỗi lane quét bốn xác suất liên tiếp của nó trong
  thanh ghi, rồi block quét các tổng của các nhóm bốn (quét trong warp, sau đó warp 0 quét các tổng warp).
  Kiểm tra top-p bằng tổng trước từng token, gồm cả các đoạn trước, khi tổng ấy còn trong thanh ghi.
- Đếm hai quyết định trong mỗi thread, cộng số đếm bằng một phép reduce hai giai đoạn và giao một thread ghi `n`.
- Các mảng chia sẻ được dùng lại giữa phép reduce và phép quét, và giữa hai đoạn liên tiếp. Với mỗi mảng, tìm
  lần đọc cuối và lần ghi tiếp theo, rồi đặt hàng rào giữa chúng.

Trên Metal, `simd_sum`, `simd_prefix_exclusive_sum` và `simd_prefix_inclusive_sum` làm trong một lần gọi
điều mà vòng lặp shuffle thực hiện (`infra-facts.md` C2, ch11-facts C1).

## Các phép thử

Hai phần dùng cùng đầu vào: phần A nhận ứng viên, phần B nhận logits đã sắp xếp theo kết quả tham chiếu.

- Kích thước: số hàng 1, 3 và 7, với K = 1, 2, 31, 40, 255, 256, 257, 1.000, 1.024, 1.025, 4.096,
  32.000 và 151.936 (40 là top-k mặc định của llama.cpp, D1. 151.936 là kích thước từ vựng,
  `ch09-facts.md` D7). Trình giả lập chạy 1 và 3 hàng, K tới 4.099, một batch mỗi cấu hình. Backend race
  chạy 2 hàng với K = 1, 33, 257, 1.025 và 2.100. Hai backend này chỉ chạy phần A tại hai kích thước
  (K = 40 và 1.025, hoặc 33 và 1.025 cho race) trên hàng min-p đặt đúng ngưỡng và các hàng softmax với
  p = 0,9, min-p = 0,05, vì sắp xếp của lab 14.3 chiếm đa số thời gian. Trộn các loại hàng trong cùng batch
  để phát hiện lỗi đọc nhầm hàng.
- **Hàng chính xác, so trực tiếp.** Một nhóm `G = 2^j` logit bằng 0, phần còn lại bằng -1000, vị trí xáo trộn.
  Nếu `exp(0) = 1` và `exp(-1000) = 0`, mọi xác suất là `2^-j` hoặc 0 và mọi tổng riêng đều chính xác với bất
  kỳ thứ tự cộng nào. Hàm `exp` làm tròn đúng cho đúng hai giá trị đó. Cận vài ulp do hãng công bố
  (ch10-facts A11, C4) chưa đủ để bảo đảm chúng. Khi lab được xây dựng, Metal và các trình giả lập cho
  đúng kết quả trên. CUDA và HIP chưa được xác nhận.
  Với `p = (t + 1) / G`, tổng bao hàm tại token t đúng bằng p. Phải giữ token t và loại t + 1. Đặt t tại
  token 0, bên trong nhóm 4 của một lane (token 129), ở token cuối của đoạn đầu 1.024 phần tử (token 1.023),
  ở token đầu đoạn hai và bên trong đoạn này. `p = 0` và `1e-7` giữ một token. `p = 1` và `1.5`
  giữ mọi token, kể cả đuôi -1000.
- **Min-p đúng ngưỡng.** Dùng hàng có logit lớn nhất bằng 0, đặt một logit đúng bằng `logf(minP)`
  (0,05 và 0,1) như host tính và phải giữ nó. Đặt logit khác tại giá trị float liền dưới, phải loại nó.
  Dùng `p = 1`. Cộng 0 là phép toán chính xác với mọi chế độ làm tròn hoặc cách nhóm phép toán, nên số đếm
  chính xác trên mọi backend. `minP = 1` chỉ giữ các logit bằng giá trị lớn nhất.
- **Hàng softmax:** logits phân phối đều trong [-12, 12], có đỉnh rõ (một logit bằng 12, phần còn lại
  trong [-12, 0]) hoặc gần phẳng (trong [-1, 1]), với p = 0,5, 0,9 và 0,95, min-p = 0, 0,05 và 0,1.
  Hàng dài có nhiều giá trị hòa vì bộ sinh có 65.536 mức. `sortedProbs` phải nằm trong dải dung sai so
  với tham chiếu. `n` phải khớp nơi tổng trước từng token trong tham chiếu và khoảng cách từng logit tới
  ngưỡng min-p nằm ngoài dải tương ứng. Trong dải, chấp nhận hai kết quả ở hai phía ranh giới.
- Luôn kiểm tra: `sortedPos` là hoán vị theo thứ tự ổn định, `sortedLogits` giữ bit của ứng viên,
  `1 <= n <= K`, `n` ở phần B bằng phần A ngoài trường hợp dải cho phép hai lựa chọn. Đầu ra ban đầu
  chứa NaN hoặc -1 để phát hiện chỗ chưa ghi. 64 ô canh sau mỗi đầu ra và bộ đệm làm việc giữ nguyên.
  Các đầu vào cũng giữ nguyên.
- Kiểm thử riêng các lab 14.3, 10.3 và 11.6 được cung cấp, để phân biệt lỗi trong tệp có sẵn với lỗi
  trong phần bạn viết.

## Dải dung sai và cách tính

Tham chiếu tính ở độ chính xác kép từ logits float: tính xác suất và tổng tích lũy trước mỗi token.
So xác suất bằng `|got - ref| <= 1e-4 * ref`. Tổng xác suất (thông qua quyết định top-p) dùng cùng
dải tương đối của lab 11.6. Ở đây dải được suy lại cho xác suất do GPU tự tính.

Trường hợp xấu nhất với hàng dài nhất trong kiểm thử gồm 151.936 logits, 256 thread, đối số hàm mũ
trong [-24, 0] và mọi số hạng dương. Mỗi lần làm tròn sai tối đa `2^-24` nhân tổng riêng, và tổng
riêng không lớn hơn tổng cuối:

- `exp`: `expf` của CUDA có sai số trong 2 ulp (`ch10-facts.md` A11). `exp` nhanh của Metal trong
  `3 + floor(|2x|)` ulp (ch10-facts C4), tức 51 ulp hay khoảng `6.1e-6` tương đối tại x = -24.
  HIP công bố sai khác đo được (ch10-facts B4). Cận vượt ngoài các số đo ấy chưa được xác nhận.
- Đối số `l - l_0` làm tròn một lần: tối đa `24 * 2^-24`, tương đương khoảng `1.4e-6` tương đối trong `exp`.
- Tính tổng: mỗi thread cộng lần lượt tối đa 594 số hạng (593 lần làm tròn vì 0 + x chính xác), rồi qua hai
  tầng cây. Apple không công bố thứ tự của `simd_sum`, nên dự trù 63 lần làm tròn mỗi tầng. Tổng 719 lần,
  tương ứng `4.3e-5`.
- Một nghịch đảo và một phép nhân: `1.2e-7`.

Vì vậy sai số tương đối của một xác suất khoảng `5.1e-5` với `exp` nhanh của Metal (khoảng `3.7e-5`
với cây 5 + 3 mức và `expf` của CUDA). Tổng trước token cộng các xác suất dương nên chịu cùng sai số tương đối,
cộng với sai số làm tròn riêng của phép quét. Đếm 3 lần trong một nhóm của lane, 63 và 63 ở hai tầng
quét (dự trù thứ tự bất kỳ trên Metal), 148 lần mang tổng qua 149 đoạn dài 1.024 và 3 lần ghép các
phần, tức 280 lần làm tròn, tương đương `1.7e-5`. Tổng khoảng `6.8e-5`, trong mức `1e-4`.
Chuỗi ghép có cùng cận vì softmax của lab 10.3 và phép quét của lab 11.6 cộng theo các cấu trúc tương tự.
Mẫu số sai, quét nhầm dạng bao hàm hoặc thiếu phần cộng dồn gây lệch cả một xác suất trở lên.

Min-p có dải riêng trên hàng softmax. GPU cộng cùng hai giá trị float với host
(`l_0 + lnMinP`), nhưng trình biên dịch có quyền nhóm lại phép toán có thể so `l - l_0` với `lnMinP`,
cho kết quả khác ở bit cuối. Logit cách ngưỡng không quá `1e-6 * (|l_0| + |lnMinP|)` có thể được giữ hoặc loại.
Khi `l_0` bằng 0 (hàng chính xác và hàng có logit đúng ngưỡng), kiểm thử so trực tiếp.

Chỉ đòi `n` khớp chính xác ngoài dải vì phép quét float phụ thuộc cây cộng, có thể khác giữa kernel của bạn,
lab 11.6 và tham chiếu (ch11-facts A8, D4). Metal cũng có thể dùng chế độ làm tròn khác làm tròn gần nhất (C5).
Trong dải, cả hai kết quả đều được chấp nhận.

## Trước khi chạy benchmark

Ghi hai dự đoán (trang lab hỏi ở `x1/labs/p-lab2-fused` và `x1/labs/p-lab2-sort`):

1. **Với 64 hàng có 151.936 logit, kernel hợp nhất nhanh gấp mấy lần chuỗi ghép khi bỏ chi phí sắp xếp?**
   Tính lưu lượng mỗi token của hai thiết kế trước. Trong chuỗi ghép, softmax đọc logits ba lần rồi ghi xác
   suất. Lab 11.6 đọc xác suất rồi ghi tổng trước token và byte giữ. Min-p đọc logits một lần nữa. Kernel
   hợp nhất đọc logits hai lần và ghi xác suất một lần. Sau đó cân nhắc hai thiết kế có đạt cùng băng thông không.
2. **Sắp xếp chiếm bao nhiêu thời gian của cả chuỗi ghép với K = 151.936 và K = 40?** Dùng mô phỏng mục X1.5:
   lab 14.3 làm bao nhiêu việc mỗi hàng ở mỗi K, và các bộ lọc làm bao nhiêu?

Benchmark chạy 1 và 64 hàng, với K = 40, 1.024, 32.000 và 151.936, trên hàng dạng softmax với mặc định
của llama.cpp là top-p 0,95 và min-p 0,05 (D1). Benchmark đo riêng sắp xếp của lab 14.3, cả
`launchFilterRows` (gồm sắp xếp), chuỗi ghép sau sắp xếp (softmax, mặt nạ top-p và đếm min-p
trên cùng logits đã sắp xếp) và kernel hợp nhất trên logits đó, không tính lại chi phí sắp xếp.
Thời gian mỗi lượt gọi lấy từ kết quả tốt nhất trong 5 lượt đo, mỗi lượt lặp lời gọi đến ít nhất 2 ms.
Báo cáo mili giây mỗi lần gọi, GB/s theo số byte tối thiểu mỗi thiết kế phải di chuyển (29 byte mỗi token
khi ghép, 12 khi hợp nhất), tỉ lệ thời gian sắp xếp trong chuỗi ghép, và mức tăng tốc của kernel hợp nhất
so với chuỗi ghép sau sắp xếp. Kiểm tra mọi kết quả trước khi báo cáo. Các số là số đo trên máy bạn.

Với 1 hàng, mỗi bộ đệm tối đa 600 KB và các lượt đo lặp trên cùng bộ đệm. Dùng các kích thước 64 hàng để đánh giá băng thông.

## Chạy trên các backend

- HIP: mặt nạ lane có kiểu và `warpSize` giúp `kernel.cu` biên dịch qua `pmpp/vendors/hip.h`. Với warp rộng 64,
  block 256 thread có 4 warp. Chưa có xác nhận biên dịch và chạy trên phần cứng AMD.
- Metal: `launch.mm` đọc chiều rộng SIMD-group từ pipeline (`threadExecutionWidth`) và từ chối block
  256 thread nếu không tạo được các SIMD-group đầy đủ, hoặc nếu số SIMD-group vượt số lane trong một nhóm.
  Chế độ toán mặc định của Metal cho phép nhóm lại phép toán và có thể làm tròn về 0 (`ch05-facts.md` C7,
  x1-facts C5). Dải trên xét mọi thứ tự cộng trong một SIMD-group, còn hàng chính xác vẫn chính xác
  ở mọi thứ tự và cả hai chế độ làm tròn.
- Để giữ mọi token, min-p dùng ngưỡng `-FLT_MAX` thay cho `-INFINITY`. Metal không xác định hành vi của vô cực
  trong fast math (`ch10-facts.md` C3), còn `-FLT_MAX` nhỏ hơn hoặc bằng mọi logit hữu hạn trên mọi backend.
- Đặc tả chỉ nhận logits hữu hạn.

## Bước tiếp theo

Đây là bước top-p và min-p của cột mốc M5. Lab X1.3 ghép cùng bước từ bản sao các kernel trong bộ lấy mẫu
hoàn chỉnh. Sau đó bạn có thể thay chuỗi ghép bằng kernel hợp nhất của lab này và đo mức chênh cho cả bước
lấy mẫu. Lab X1.4 cho bạn tìm ba lỗi trong kernel hợp nhất vừa viết.
