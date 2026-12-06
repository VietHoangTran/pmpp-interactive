# Lab A.1. Sai số khi cộng tổng, thứ tự cộng, độ rộng bộ tích lũy và phép bù

Sách, mục A.6 (tr. 593–594). Cây giảm dùng bộ nhớ chia sẻ ở chương 10
(Hình 10.10, tr. 237), sau vòng lặp gộp công việc của Hình 10.20 (tr. 247).
Phụ lục A không có mã. Khóa học bổ sung các kernel, bộ tích lũy 16 bit,
vòng lặp bù, phép thử thiết bị, giới hạn sai số và các phép đo.

Mục A.6 nêu hai nhận xét có thể kiểm tra. Đổi thứ tự cộng số float có thể
đổi kết quả, nên cây giảm và vòng lặp có thể cho hai kết quả đều hợp lệ
(tr. 593). Sách còn nhắc phép cộng bù sai số Kahan như một cách vững hơn
đổi thứ tự, nhưng không mô tả thuật toán (tr. 594). Lab này cộng một mảng
float32 theo ba cách với ba kiểu bộ tích lũy. Ta đo sai số so với tổng
đối chiếu và chi phí của từng cách. Framework cũng phải chọn kiểu tích
lũy. PyTorch cộng half và bfloat16 bằng float trên mọi thiết bị. Theo cách
khóa học đọc kernel, `sum` của mảng float16 trong MLX trên Metal vẫn tích
lũy bằng float16 (appA-facts D1, D2).

## Phần bạn cần làm

Viết ba phép cộng tổng của `n` giá trị float32 dưới dạng template theo
kiểu tích lũy `AccT`. Mỗi phép cộng làm tròn về `AccT`, rồi kết quả cuối
được ghi vào `out[0]` dưới dạng float.

- **(a) `sumSerial`**. Một luồng cộng `x[0]`, `x[1]`, ... theo chỉ số.
  Đây là thứ tự tuần tự của vòng lặp CPU (tr. 593).
- **(b) `sumTree`**. Kết quả xác định, không dùng phép nguyên tử. Luồng t
  trong khối b cộng `coarse` phần tử `x[b*B*coarse + t + j*B]`, với j chạy
  từ 0 đến coarse − 1, theo thứ tự đó. B là kích thước khối. Bước nhảy
  giúp các lượt đọc trong một warp liền nhau. Sau đó khối gộp B tổng
  bằng cây của Hình 10.10, với bước nhảy B/2, ..., 2, 1 và một rào đồng
  bộ mỗi tầng. Luồng 0 ghi tổng của khối vào `partials[b]`. Lần khởi
  chạy thứ hai dùng cùng kernel với một khối, giảm `partials` vào `out[0]`.
- **(c) `sumKahan`**. Như (b), nhưng mỗi luồng cộng có bù sai số trong
  vòng lặp của mình. Cây vẫn cộng thường. Mã khởi đầu CUDA có sẵn bốn
  dòng của vòng lặp.

Mỗi phép cộng có một hàm khởi chạy. Hàm trả về false và không khởi chạy
nếu kích thước ngoài hợp đồng (n < 1, coarse < 1, hoặc kích thước khối
không phải lũy thừa của hai từ 1 đến 1024) hay bản dựng không có kernel
cho kiểu tích lũy đã chọn:

```cpp
bool launchSumSerial(const float* x, float* out, int n, Acc acc);
bool launchSumTree (const float* x, float* partials, float* out, int n, int coarse, int block, Acc acc);
bool launchSumKahan(const float* x, float* partials, float* out, int n, int coarse, int block, Acc acc);
```

Tệp `sumerror.h` định nghĩa `Acc` (`AccFloat`, `AccHalf`, `AccBfloat`).
Các kiểu tích lũy khả dụng:

| | float | half | bfloat16 |
|---|---|---|---|
| Metal | `float` | `half` | `bfloat` |
| CUDA | `float` | `__half` | `__nv_bfloat16` (compute capability từ 8.0, chương trình điều khiển kiểm tra) |
| HIP | `float` | `__half` | `__hip_bfloat16`, có tên `__nv_bfloat16` qua typedef trong `sumerror.h` |
| emu, race | `float` | không có | không có |

Trên CUDA và HIP, đặt các bản thể hiện 16 bit trong khối `#if PMPP_NARROW_ACC`
có sẵn. Trình giả lập và mã thay thế dùng cho phép kiểm front-end CUDA mô
phỏng `__half`, nhưng không mô phỏng `__nv_bfloat16`. Điều kiện
`PMPP_NARROW_ACC` trong `sumerror.h` loại cả hai nhánh 16 bit khỏi các bản
dựng đó, nên chỉ nvcc và hipcc biên dịch những khối này.

## Các tệp

- Sửa `work/kernel.cu`: `sumSerial`, `sumTree`, `sumKahan` và ba hàm
  khởi chạy. Đã có `addRn` và `subRn` cho vòng lặp bù.
- Sửa `work/kernel.metal`: `sum_serial`, `sum_tree`, `sum_kahan`. Chín
  bản thể hiện dạng `[[host_name("sum_tree_half")]]` ở cuối tệp đã có sẵn.
- Sửa `work/launch.mm`: `encodeSumSerial`, `encodeSumTree`, `encodeSumKahan`.
  Hai lượt của cây là hai lần dispatch trong cùng encoder được cung cấp,
  như lab 10.1.
- Tệp được cung cấp:
  - `main.cpp` chứa bộ dữ liệu, tổng đối chiếu CPU, mô hình CPU theo
    từng thứ tự cộng, giới hạn sai số, kiểm thử và benchmark.
  - `sumerror.h` chứa `Acc`, khai báo hàm khởi chạy và header kiểu 16 bit.
  - `fpformat.h` làm tròn FP32, FP16 và BF16 bằng phần mềm, theo cùng
    quy tắc với mô phỏng ở mục A.1 đến A.4 (`app/src/sim/minifloat.ts`).
  - `../shared/fpprobe.cu`, `../shared/fpprobe.metal` và
    `../shared/fpprobe_launch.mm` triển khai phép thử thiết bị.

## Lệnh chạy

Trình chạy nhận số lab `A.1` hoặc tiền tố thư mục `appA/lab1`. Các lệnh
bên dưới dùng tiền tố thứ hai. Báo cáo ghi mã `appA/lab1_sumerror`.

- Kiểm thử bằng `python3 labs/pmpp.py run appA/lab1 --backend emu` trước,
  rồi chạy `python3 labs/pmpp.py run appA/lab1`. Trình giả lập khởi chạy
  hơn một trăm lần cho mỗi bài kiểm thử theo ba thứ tự chạy luồng, nên
  có thể mất vài phút.
- Kiểm tra rào đồng bộ của cây bằng ThreadSanitizer:
  `python3 labs/pmpp.py run appA/lab1 --backend race`.
- Đo hiệu năng trên thiết bị thật:
  `python3 labs/pmpp.py run appA/lab1 --bench`.
- Để chạy lời giải tham chiếu, thêm `--solution`. Lệnh bắt đầu lại là
  `python3 labs/pmpp.py reset appA/lab1 --yes`.

## Phép thử thiết bị

Trước khi cộng tổng, chương trình điều khiển dùng một luồng để thử ba
phép tính (`../shared/fpprobe.*`). Nó đọc đầu vào từ bộ đệm để trình biên
dịch không thể tính sẵn kết quả (appA-facts E1).

- `1 + 0.75 ULP` cho float kế trên 1 nếu làm tròn gần nhất, và cho 1
  nếu làm tròn về số không. Metal cho phép cả hai (C2). CUDA mặc định
  làm tròn đến gần nhất (A9).
- `2^-126 * 0.5` cho số dưới chuẩn 2^-127 nếu giữ số dưới chuẩn FP32,
  hoặc 0 nếu đưa về 0. nvcc mặc định giữ chúng (A6), Metal có thể đưa
  về 0 (C2), và tài liệu dùng trong lab không nêu mặc định của HIP (B3).
- `(1 + 2^-12)^2 - (1 + 2^-11)` bằng đúng 2^-24 nếu chỉ làm tròn một
  lần qua FMA, và bằng 0 nếu làm tròn tích trước (A9).

Phép thử dùng tùy chọn biên dịch mặc định của từng nền tảng. Trên trình
giả lập, kết quả mô tả CPU và trình biên dịch của máy chủ.

## Cách kiểm thử đánh giá kết quả

**Tổng đối chiếu** là phép cộng bù Neumaier bằng double trên CPU, có
độ chính xác cao hơn nhiều (appA-facts E1). Sai số được so với tổng đó
và chuẩn hóa theo `S = sum of |x|`.

**Dữ liệu** được tạo từ hạt giống cố định rồi làm tròn về định dạng
tích lũy. Giá trị có độ lớn dưới số chuẩn nhỏ nhất của định dạng được
đưa về 0 vì Metal có thể bỏ số dưới chuẩn (C2).

- `ones` là toàn số 1. `ints` là các số nguyên từ −3 đến 3.
- `uniform` phân phối đều trong [0, 1).
- `mixed` dùng độ lớn từ 2^-14 đến 2^-2 với mỗi khoảng số mũ có xác suất
  bằng nhau. `mixed-asc` và `mixed-desc` dùng cùng giá trị đã sắp xếp.
  `cancel` dùng dữ liệu `mixed` với dấu ngẫu nhiên.
- `softmax` dùng `exp(l - max)` cho logit l phân phối đều trong [−9, 0],
  với một giá trị 1 ở vị trí ngẫu nhiên.
- `big-small` bắt đầu bằng 1 rồi thêm n − 1 bản sao của nửa ULP tại 1
  trong định dạng, tức 2^-24 với float.

**Kích thước.** emu dùng n = 1, 2, 33, 1000, 4097, coarse 1, 3, 8 và
khối 64, 256. race dùng n = 33 và 1000, coarse 1 và 3, khối 64. Thiết
bị thật dùng n = 1, 2, 31, 32, 33, 255, 256, 257, 1000, 4097, 100003
và 2^20, coarse 1, 2, 3, 8, 64, khối 64 và 256. Metal bỏ qua và in
thông báo nếu kích thước khối vượt `maxTotalThreadsPerThreadgroup` của
pipeline. Bộ đệm đầu ra và tổng từng phần được khởi tạo bằng NaN. Mỗi
ca khởi chạy hai lần trên cùng bộ đệm.

**Ca chính xác ở float.** `ones` và `ints` phải đúng trong mọi thứ tự.
Mỗi tổng từng phần là số nguyên có độ lớn không quá 3n, dưới 2^24,
nên không cần làm tròn phép cộng nào.

**Giới hạn sai số ở float và các định dạng hẹp trên Metal, CUDA, HIP.**
Khóa học dùng cách phân tích sai số tiến thông thường của phép cộng
tổng. Mỗi phần tử x đi qua d phép cộng được làm tròn trước khi góp
vào kết quả. Mỗi lần làm tròn nhân kết quả đi qua nó với (1 + e), với
|e| không quá u = 2^-p nếu làm tròn gần nhất. Giá trị p là 24 với float,
11 với half và 8 với bfloat16. Metal có thể làm tròn về số không (C2),
khi đó |e| nhỏ hơn 2u, nên kiểm thử dùng v = 2u cho mọi trường hợp.
Tích của d hệ số như vậy lệch 1 không quá `g(d) = d*v / (1 - d*v)`,
do đó:

`|result - reference| <= g(D) * S + a`, với D là d lớn nhất trong mọi phần tử.

Cộng vào số 0 ban đầu là chính xác, nên công thức có các số hạng
“− 1”. Đặt L = log2(block), blocks = ceil(n / (block*coarse)) và
c2 = ceil(blocks / block), là số phần tử mỗi luồng cộng ở lượt hai.

- Tuần tự: D = n − 1.
- Cây: D = (coarse − 1) + L + (c2 − 1) + L. Tính cả vòng lặp của
  luồng và cây ở hai lượt. Cả ba kiểu đều lưu tổng từng phần vào float
  một cách chính xác.
- Kahan: vòng lặp bù trên c phần tử có sai số khoảng 2u cộng một số
  hạng c*u^2. Kiểm thử cho phép `K(c) = 2v + 4*c*v^2` khi c > 1,
  hoặc 0 khi c = 1. Ghép bốn giai đoạn bằng
  `(1 + K(coarse)) * (1 + g(L)) * (1 + K(c2)) * (1 + g(L)) - 1`.
  Đây là ước lượng bậc nhất với biên rộng để kiểm thử.

`a` tính phần sai số khi tổng từng phần dưới chuẩn bị đưa về 0.
Giá trị là 2n cho tuần tự và cây, hoặc 4n cho Kahan, nhân với số
chuẩn nhỏ nhất của định dạng. Trong lab này chỉ dữ liệu FP16 có thể
gây ra trường hợp đó.

**Kiểm thử riêng cho Kahan ở float.** Với `big-small` và coarse 64,
luồng 0 của khối 0 cộng 1 rồi cộng 63 giá trị bằng nửa ULP của 1.
Vòng lặp thường mất hết các số nhỏ, tổng cộng khoảng 32 ULP. Vòng
lặp bù phải nằm trong 2 ULP so với đối chiếu. Ca này cho thấy trình
biên dịch có giữ phép bù hay không.

**Bộ tích lũy hẹp trên Metal và trên bản dựng CUDA, HIP có hỗ trợ.**
Kiểm thử `uniform`, `mixed` và `cancel`, bỏ qua ca có S đạt 65.504
(mức tối đa của half) để tổng từng phần FP16 luôn hữu hạn. Tiếp theo,
cộng 4.097 số 1 theo thứ tự tuần tự và theo cây phải khớp từng bit với
mô hình CPU ở cùng thứ tự, làm tròn gần nhất hoặc về số không. “CPU model”
trong `main.cpp` thực hiện cùng phép cộng, cùng thứ tự, rồi làm tròn
từng phép bằng `fpformat.h`. Kernel âm thầm tích lũy bằng float sẽ
trả về 4097 trong ca này.

Mã khởi đầu nguyên bản biên dịch được nhưng các kiểm thử cộng tổng
đều thất bại vì hàm khởi chạy trả về false. Bài tập yêu cầu bạn viết
kernel rồi đo kết quả, không phải tìm lỗi cài sẵn.

## Phạm vi kiểm thử

- **emu** chạy luồng lần lượt theo ba thứ tự với AddressSanitizer,
  giúp bắt sai chỉ số, đọc vượt n và thiếu rào đồng bộ. Bản dựng
  này không có tổng half hoặc bfloat16. Trình biên dịch của máy chủ
  mặc định giữ thứ tự nhóm phép cộng float (appA-facts B5), nên
  phép bù chạy đúng trên emu vẫn cần kiểm tra trên GPU.
- **race** chạy đồng thời các luồng của một khối dưới ThreadSanitizer.
  Cây cập nhật bộ nhớ chia sẻ giữa các rào đồng bộ. Rào đặt sai
  chỗ có thể được báo kèm dòng mã nguồn.
- **Metal** là nền tảng khả dụng ở đây kiểm thử kiểu hẹp và dùng
  trình biên dịch GPU. Nếu `kahan, float, big-small` thất bại trên
  Metal nhưng qua emu, hãy xét Metal cho phép trình biên dịch làm gì
  với `(t - sum) - y` theo mặc định trước khi mở gợi ý.
- **CUDA và HIP** chạy cùng bộ kiểm thử trên thiết bị thật. Tài
  liệu nvcc được đối chiếu không xác định rõ có nhóm lại phép cộng
  float hay không (appA-facts A13). Ca `big-small` kiểm tra hành vi đó.
- Kiểm tra khớp bit với toàn số 1 phát hiện việc dùng sai bộ tích
  lũy float, nhưng có thể bỏ sót lỗi thứ tự cộng. Cột `model` của
  benchmark so mọi bộ dữ liệu với mô hình CPU theo thứ tự bạn dùng.

<details>
<summary>Gợi ý khi Kahan chỉ thất bại trên Metal</summary>

Trong số học chính xác, `c = (t - sum) - y` bằng 0. Runtime của lab dùng
`MTLCompileOptions` mặc định. Tài liệu Metal mô tả chế độ mặc định là
fast hoặc relaxed. Cả hai cho phép trình biên dịch nhóm lại phép toán
dấu phẩy động, còn `safe` cấm việc đó (appA-facts C3, ch05-facts C7).
Đặc tả MSL lưu ý việc nhóm lại có thể đổi kết quả mã phụ thuộc vào làm
tròn, chẳng hạn (x + 2^52) − 2^52 (C2). Vòng lặp bù cũng phụ thuộc vào
làm tròn. Trên máy dùng để xây dựng lab, kernel bù chưa sửa vượt giới
hạn 2 ULP ở n = 1000 và coarse 64. Kết quả khớp từng bit với vòng lặp
thường trên trình giả lập vì phép bù đã bị bỏ.

Thêm một dòng ở phạm vi tệp trong `kernel.metal`:

```metal
#pragma METAL fp math_mode(safe)
```

Đặc tả cũng cho phép đặt pragma ở đầu một khối lệnh (C3). Ở phạm vi
tệp, pragma áp dụng cho mọi kernel trong tệp, nên benchmark so cây
với Kahan trong cùng chế độ.
</details>

## Dự đoán trước khi đo

Ghi các dự đoán trước khi chạy. Trang lab hỏi ba mục đầu theo mã trong
ngoặc.

1. Kernel tuần tự độ chính xác nửa trên thiết bị của bạn trả về gì
   khi cộng 65.536 giá trị phân phối đều (`appA/labs/p-lab1-half-loop`)?
   Mô hình mục A.6 làm tròn gần nhất và dừng ở 2048. Metal có thể
   làm tròn về số không (C2). Tính thử trường hợp đó rồi đối chiếu
   dòng chế độ làm tròn của phép thử. Mô phỏng ở A.2 cho thấy bước
   giữa các giá trị half ở mọi độ lớn.
2. Trên 2^24 giá trị float với cùng hệ số gộp, kernel Kahan tốn thời
   gian gấp bao nhiêu lần cây thường (`appA/labs/p-lab1-kahan-cost`)?
   Vòng lặp bù thực hiện bốn phép cộng hoặc trừ mỗi phần tử, còn
   vòng lặp thường thực hiện một. Cả hai đọc 4 byte mỗi phần tử.
3. Cây float thường lệch bao nhiêu ULP ở hệ số gộp 4096 trên 2^22
   giá trị float phân phối đều? Kahan có chính xác hơn không
   (`appA/labs/p-lab1-coarse`)?
4. Kernel tuần tự cho sai số nhỏ hơn với `mixed-asc` hay `mixed-desc`?
   Giải thích bằng lời khuyên sắp xếp trước của sách (tr. 594).
5. Thiết bị của bạn có giữ số dưới chuẩn FP32 và làm tròn gần nhất
   không? Dòng đầu của benchmark cho biết.

## Đọc kết quả

Benchmark in bốn bảng. Các hàng tương ứng được lưu trong `reports/runs`
với mã `appA/lab1_sumerror` để mục A.4, A.6 và trang lab đọc.

- **probe** ghi `rounding` (`nearest` hoặc `toward-zero`),
  `keeps_denormals` và `fuses_mul_add` với tùy chọn biên dịch mặc định.
- **accuracy** dùng n = 65.536, coarse 16, khối 256 (hoặc lũy thừa
  của hai lớn nhất mà mọi pipeline cây và Kahan trên Metal hỗ trợ).
  Mỗi phương pháp, kiểu tích lũy và bộ dữ liệu có một hàng với
  `result`, `reference`, `abs_err`, `rel_err` (so với S), `ulps`
  (theo định dạng tích lũy tại giá trị đối chiếu) và `model`. Giá trị
  `same` nghĩa là khớp từng bit với mô hình CPU của cùng thứ tự theo
  chế độ làm tròn đã thử. `differs` có thể do thứ tự khác, thiết bị
  đưa tổng dưới chuẩn về 0 trong khi mô hình giữ nó, hoặc trình biên
  dịch đổi cách nhóm phép cộng. Tràn được in là `inf` và lưu là `null`.
  Tổng đúng của 65.536 số 1 vượt giá trị half lớn nhất 65.504.
- **coarse** chạy cây và Kahan ở float trên 2^22 số float phân phối
  đều với coarse 1, 4, 16, 64, 256, 1024 và 4096. Cột `time ms` là
  lần chạy nhanh nhất. `GB/s` lấy 4 byte mỗi float đầu vào chia
  thời gian, tức số byte phép cộng phải đọc. Các cột còn lại là
  `rel err` và `ulps`. Hệ số gộp lớn làm giảm số khối. Hãy quan sát
  khi nào độ song song và độ chính xác bắt đầu giảm.
- **time** chạy tuần tự, cây và Kahan ở từng kiểu tích lũy trên dữ
  liệu phân phối đều, coarse 16. Cây và Kahan chạy trên 2^24 số
  float hoặc ít hơn nếu vượt một phần tám bộ nhớ thiết bị báo cáo.
  Dòng kết quả cho biết n thực tế. Phép cộng tuần tự chỉ chạy trên
  2^20 số float vì một luồng cộng 2^24 số có thể vượt thời hạn
  lệnh của GPU.

Trước mỗi bảng đo thời gian, benchmark chạy phép cộng cây float
không bấm giờ trong một phần tư giây để làm nóng thiết bị. Trong
bảng `coarse`, cây và Kahan chạy xen kẽ vì cùng lý do. Mỗi lần đo là
một lần gọi hàm khởi chạy hoặc encoder, gồm cả hai lượt. Benchmark
báo nhanh nhất trong vài lần sau một lượt chạy không bấm giờ. Các
số này là phép đo của máy và kích thước cụ thể. Benchmark không in
hay lưu giá trị kỳ vọng.

## Khác biệt giữa các nền tảng

- **CUDA**. NVIDIA ghi `__fadd_rn` và `__fsub_rn` không gộp thành
  FMA (appA-facts A9). Tài liệu không nói rõ chúng có ngăn nhóm
  lại phép cộng hay không (A13). `__half` và `__nv_bfloat16` dùng
  toán tử thường, mỗi `+` là một phép cộng làm tròn gần nhất,
  hòa chọn chẵn (A16). BF16 cần compute capability từ 8.0 (A2).
- **HIP**. Cùng nguồn đi qua `pmpp/vendors/hip.h`. HIP-Clang mặc
  định dùng `-fno-associative-math`, giữ phép bù trong bản dựng
  thường. Cờ `-ffast-math` có thể cho phép bỏ phép bù (B5).
  `__fadd_rn` có cùng tên (B4). Kiểu BF16 là `__hip_bfloat16`
  từ `<hip/hip_bf16.h>` (B1), được đổi tên trong `sumerror.h`.
- **Metal**. `half` và `bfloat` là kiểu có sẵn (`bfloat` có từ
  Metal 3.1, C1). Phép thử cho biết thiết bị có làm tròn về số
  không và đưa số dưới chuẩn về 0 hay không (C2). Metal không có
  `__fadd_rn`. Cách viết tương ứng nằm trong gợi ý trên.
- CUDA và HIP có thể tính đối chiếu double trên GPU. Metal không
  có `double` (C1). Lab dùng CPU để tính đối chiếu cho cả ba.

## Làm thêm

- **Cây có bù.** Giữ cặp (sum, c) qua cả cây. Mỗi tầng gộp
  hai cặp bằng TwoSum của các tổng rồi cộng cả hai phần bù.
  Cột Kahan của bảng `coarse` thay đổi ra sao ở coarse 1, khi
  mọi phép cộng diễn ra trong cây?
- **Bộ cộng cắt bỏ trong sách.** Bài tập 3 (tr. 599) hỏi sai số
  của bộ cộng làm tròn về số không. CUDA cung cấp `__fadd_rz`
  (appA-facts A9). Dùng nó viết tổng tuần tự và so sai số với
  `__fadd_rn`. Trên HIP, các dạng `_rz` cần
  `OCML_BASIC_ROUNDED_OPERATIONS` (B4). Metal không cho chọn chế
  độ làm tròn riêng cho từng phép toán (C2).
- **Cộng theo cặp trong thanh ghi.** `sum` của NumPy dùng cộng
  ghép cặp từng phần (appA-facts D4). Phép cộng CPU của PyTorch
  gộp theo nhóm từ 16 phần tử (D1), theo vị trí để ghép các tổng
  từng phần tương tự. Thực hiện phép cộng theo cặp trên `coarse`
  phần tử của mỗi luồng rồi so với Kahan ở bảng `coarse`.

## Trạng thái lời giải tham chiếu

Lời giải đã qua kiểm thử và benchmark trên Metal, kiểm tra trong trình
giả lập (`emu` và `race`), và kiểm tra front-end cho `kernel.cu` cùng
`../shared/fpprobe.cu`. CUDA và HIP chưa được kiểm chứng trên thiết
bị thật. Các nhánh FP16 và BF16 trong `kernel.cu` và `sumerror.h` cũng
chưa được biên dịch trong môi trường đã dùng để xác nhận lời giải.
