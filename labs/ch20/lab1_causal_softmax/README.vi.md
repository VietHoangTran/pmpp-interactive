# Lab 20.1: Mặt nạ nhân quả và softmax (mốc M6, phần một)

Sách: mục 20.3 (tr. 486–488), kernel gộp mặt nạ và softmax trong Hình 20.4 (tr. 487).
Các phép reduction dùng trong kernel lấy từ Lab 10.3 (mốc M4). Khóa học bổ sung
chiều lô, cách căn mặt nạ về góc dưới bên phải cho `nq < nk` và logsumexp `L`.
Các phần dưới giải thích lý do. Tham chiếu như (A1) hoặc (D5) trỏ đến
`notes/today/ch20-facts.md`.

Hãy viết giai đoạn giữa của attention tách kernel. Từ điểm số `S = Q K^T`,
tính `P = softmax(scale * S + M)` với mặt nạ nhân quả `M`, và tính logsumexp
của mỗi hàng.

```
launchCausalSoftmax(S, P, L, batch, nq, nk, scale)
```

| Tensor | Kích thước |
|---|---|
| `S` (đầu vào), `P` (đầu ra) | `[batch, nq, nk]` |
| `L` (đầu ra) | `[batch, nq]` |

Dữ liệu `float` được lưu theo hàng, chiều lô đứng đầu. `batch` đếm số cặp
(chuỗi, đầu attention), tức mỗi đầu attention của mỗi chuỗi là một phần tử của lô.

## Yêu cầu

- `1 <= nq <= nk`, `batch >= 1` và mọi điểm số đều hữu hạn.
- **Căn mặt nạ về góc dưới bên phải.** Hàng `r` thấy các cột `c <= r + (nk - nq)`.
  Khi `nq == nk`, quy tắc của sách áp dụng: chỉ số cột không vượt chỉ số hàng (tr. 484).
  Khi `nq == 1`, hàng duy nhất thấy mọi cột. Đây là một bước giải mã nên không
  cần che cột nào (Hình 20.6). FlashAttention (từ 2.1) và MLX dùng cách căn này.
  Khi `nq < nk`, `is_causal` của PyTorch căn về góc trên bên trái, khiến truy
  vấn một token chỉ thấy khóa 0 (A8, D4, D5).
- Gọi `m` là giá trị `scale * S` lớn nhất trên các cột nhìn thấy của một hàng,
  và `s = sum of exp(scale * S - m)` là tổng các số mũ trên các cột đó:
  - `P = exp(scale * S - m) / s` ở cột nhìn thấy và **đúng bằng 0** ở cột bị che.
  - `L = m + log(s)` là logsumexp của các điểm số nhìn thấy sau khi nhân hệ số.
- Không đọc điểm ở cột bị che. Bộ kiểm thử đặt chúng bằng 1e30 để xác nhận giá
  trị ở các cột này không ảnh hưởng kết quả.

Với cùng điểm số đầu vào, kernel FlashAttention của Lab 20.2 phải cho cùng `L`
để bộ kiểm thử đối chiếu được hai cách tính.

## Thiết kế (Hình 20.4)

- **Mỗi hàng dùng một khối 256 luồng.** Chiều x của lưới chọn hàng (qua
  `blockIdx.x` trong sách), chiều y chọn phần tử trong lô. Luồng `t` xử lý các
  cột `t, t + 256, t + 512, ...`. Đây là cách giao nhiều phần tử cho mỗi luồng
  mà vẫn gộp được truy cập bộ nhớ ở mỗi lượt (tr. 488).
- **Dùng mặt nạ làm cận vòng lặp.** Các vòng tìm max và tính tổng dừng ở cột
  nhìn thấy cuối cùng, tránh đọc mọi cột bị che. Vòng ghi đầu ra điền 0 cho các
  cột bị che. Thiết kế trong sách nhờ vậy không cần giá trị vô cực.
- **Duyệt phần nhìn thấy của hàng ba lượt.** Tìm max, tính tổng
  `exp(scale * S - m)`, rồi ghi P. Đặt một hàng rào giữa lượt tìm max và lượt
  tính tổng.
- **Các phép reduction đã được cung cấp.** `blockReduceMax` và `blockReduceSum`
  là reduction hai giai đoạn trên cả khối của Lab 10.3. Tệp mã ghi nguồn và giữ
  nguyên hai hàm. Chúng trả kết quả cho mọi luồng qua `scratch[0]`.

Bạn viết kernel có mặt nạ gồm ba lượt, hàng rào giữa hai reduction và phần ghi
`L`, rồi viết phần khởi chạy.

## Những điểm khác với sách

Lab sửa bốn điểm và chọn khác sách ở hai điểm:

1. **`gridDim.y` và `gridDim.z` mặc định bằng 1.** Sách ghi 0 ở tr. 487.
   CUDA và HIP đặt chiều lưới không dùng bằng 1 (A1). Ở đây chiều y thực tế
   được dùng để duyệt lô.
2. **Thay `NEG_INFINITY`.** Các header CUDA không định nghĩa tên này (A5).
   Dùng giá trị hữu hạn `-FLT_MAX` để khởi tạo max như Lab 10.3. Metal không
   định nghĩa hành vi của vô cực khi bật fast math (C5). Cả ba backend dùng
   cùng yêu cầu điểm số hữu hạn.
3. **Thay `cub::Max()` và `cub::Sum()`.** CCCL 3.0 đã bỏ hai functor này
   (infra A11). hipCUB dùng cách gọi khác (B1). Hai reduction của M4 thay
   `BlockReduce` và thao tác phát giá trị `max_or_sum` đến cả khối vì chúng
   đã trả kết quả cho mọi luồng.
4. **Dùng `L` thay `D`.** Sách ghi mẫu số `D` để “dùng lại khi huấn luyện”
   (tr. 488). Chỉ có `D` thì không thể dựng lại P vì chưa lưu max của hàng.
   Tương tự FlashAttention-2, lab lưu logsumexp `m + log(D)` (A7).

Kernel tự áp dụng `scale` để nhận S trực tiếp từ lớp tuyến tính M3. Hình 20.4
đọc S đã nhân hệ số. Sách cho phép đặt phép nhân ở cả hai vị trí (tr. 486).
Trong `kernel.cu`, các hàm `exp` và `log` được viết rõ là `expf` và `logf`
để dùng độ chính xác đơn (A5).

## Tệp

- `work/kernel.cu` (CUDA, cũng biên dịch cho HIP và hai trình giả lập) chứa
  `causalSoftmaxKernel` và `launchCausalSoftmax`. Các reduction cấp khối của
  M4 ở đầu tệp đã có sẵn. Làm các TODO theo thứ tự.
- `work/kernel.metal` chứa `causal_softmax`, cùng kernel đó nhưng dùng
  `simd_max`, `simd_sum` và bộ nhớ threadgroup. Các reduction Metal từ Lab
  10.3 đã có sẵn. Trong `work/launch.mm`, `encodeCausalSoftmax` kiểm tra
  pipeline, gắn đối số và xác định kích thước vùng nhớ tạm. Bạn viết phần
  điều phối kernel.
- `main.cpp` là trình điều khiển. Lời giải CPU và dung sai nằm trong
  `../shared-g11/unfused.hpp` (namespace `causal`) và dùng chung với phần
  đo hiệu năng của Lab 20.2.
- `../shared-g11/unfused.cmake` đưa lời giải tham chiếu `launchLinear` của
  Lab 15.6 (M3) và `launchGemm` của Lab 5.3 (M2) vào bản dựng dưới tên mới.
  Tệp này chỉ phục vụ đo hiệu năng. Nếu thiếu lời giải của một lab, các hàng
  tương ứng sẽ vắng mặt.

## Lệnh

- Kiểm thử: chạy `python3 labs/pmpp.py run 20.1 --backend emu` trước, sau đó
  dùng `--backend race` (xem bên dưới), rồi chạy `python3 labs/pmpp.py run 20.1`
  trên GPU.
- Đo hiệu năng: `python3 labs/pmpp.py run 20.1 --bench`.

## Bộ kiểm thử kiểm tra gì?

- **Kích thước `(nq, nk)`.** Các cặp (1, 1), (1, 2), (1, 4097), (7, 100),
  (31, 31), (32, 32), (33, 33), (255, 255), (256, 256), (257, 257), (1000, 1000)
  và (2048, 2048), mỗi cặp chạy với lô 1 và 3. Hàng 1 hoặc 2 cột để phần lớn
  luồng rảnh. Các số 255, 256, 257 nằm sát giới hạn một lượt của khối.
  Cặp (7, 100) có `nq < nk`. Hàng 4097 cột cần 17 lượt. `emu` chạy lô 1 và 2
  với `nk` tối đa 300. `race` chạy lô 1 với `nk` tối đa 100.
- **Dữ liệu.** Mỗi hàng dùng một cách sinh dữ liệu. Trong một lô có nhiều cách
  sinh để phát hiện kernel đọc nhầm hàng hoặc phần tử trong lô.
  - Điểm lấy đều trong [-8, 8].
  - Cùng dữ liệu đó cộng +90 hoặc −90. `exp(90)` vượt phạm vi float, nên nếu
    bỏ bước trừ max, kernel trả vô cực hoặc NaN.
  - Điểm lớn nhất nằm ở cột nhìn thấy cuối cùng để phát hiện cận vòng lặp lệch một.
  - Điểm 1e30 tại mọi cột bị che. Nếu kernel dùng chúng để tìm max hoặc tính
    tổng, cả hàng sẽ bằng 0 hoặc NaN.
  - Các điểm đều bằng nhau (P bằng `1 / visible`, với visible là số cột nhìn thấy).
- **Hệ số nhân** 1 và `1/sqrt(128)` (`emu` dùng giá trị thứ hai, `race`
  dùng giá trị thứ nhất).
- **Kiểm tra đầu ra.** P nằm trong dung sai và tổng mỗi hàng bằng 1 trong dung
  sai. P ở cột bị che bằng đúng 0. L nằm trong dung sai riêng. P và L được
  khởi tạo là NaN để phát hiện phần tử bị bỏ sót. 64 giá trị canh gác sau P
  và sau L phải còn nguyên.

## Dung sai và cách suy ra

CPU tính kết quả tham chiếu bằng double từ cùng điểm số float (`causal::refRow`).
Cách suy ra cận theo Lab 10.3 ở trường hợp xấu nhất của bộ kiểm thử: 4097 cột,
đối số hàm mũ thấp tới khoảng −17 khi hệ số nhân bằng 1.

**P tại cột nhìn thấy:** `|got - ref| <= 1e-20 + 5e-5 * ref`. Tổng hàng sai
khác 1 tối đa `5e-5`. Sai số tương đối của một phần tử P không vượt tổng sau:

- Hàm `exp` của chính phần tử. `expf` của CUDA sai tối đa 2 ulp (ch10-facts
  A11). `exp` chế độ precise của Metal sai tối đa 4 ulp, còn `exp` chế độ fast
  sai tối đa `3 + floor(|2x|)` ulp (ch10-facts C4), tức 37 ulp ở x = −17 hay
  khoảng 4,4e-6.
- Đối số của hàm mũ. `scale * S` được làm tròn một lần trước khi trừ `m`, tối đa
  nửa ulp của 98 ở hàng cộng +90. Sai số tuyệt đối 3,8e-6 trở thành sai số
  tương đối 3,8e-6 sau `exp`.
- Tổng `s`. Mỗi số hạng có hai sai số trên (tổng tối đa 8,2e-6), cộng thêm
  17 phép cộng trong một luồng và hai cây shuffle, mỗi cây 5 bước. Tổng cộng
  27 lần làm tròn với sai số 2^-24 cho khoảng 1,6e-6. Mọi số hạng đều dương.
- Một phép nghịch đảo và một phép nhân, khoảng 1,2e-7.

Tổng sai số vào khoảng 1,8e-5 trở xuống. Dung sai `5e-5` rộng hơn gấp đôi.
Bỏ trừ max, dùng sai hệ số, sai cận hoặc cộng cột bị che sẽ gây sai số lớn
hơn nhiều bậc. HIP công bố độ chênh đo được (ch10-facts B4). Các cận ngoài
phép đo đó chưa được xác minh. Số hạng dung sai tuyệt đối tránh đánh trượt
cả hàng chỉ vì GPU làm tròn xác suất dưới chuẩn về 0.

**L:** `|got - ref| <= 5e-5 + 2^-21 * |ref|`. `log(s)` biến sai số tương đối
của `s` (tối đa 1e-5 theo phân tích trên) thành sai số tuyệt đối cùng cỡ.
`log` cũng có sai số riêng mà các tệp ghi chú chưa có cận. Dung sai 5e-5 chừa
vài ulp đối với giá trị dưới 9, nhưng phần này chưa được xác minh.
`m` chỉ có sai số làm tròn của `scale * S` (sai số tương đối 2^-24).
Phép cộng cuối làm tròn thêm một lần (2^-24 tương đối). Cận `2^-21` lớn
gấp bốn lần tổng hai sai số đó.

Hãy viết `expf` và `logf`. Cận dùng sai số của `expf` nên không thay bằng `__expf`.

## Backend race

`emu` chạy từng luồng một, nên không thấy xung đột truy cập nếu giá trị tình
cờ vẫn đúng. `race` chạy đồng thời các luồng trong một khối dưới
ThreadSanitizer. Trường hợp cần kiểm tra đã xuất hiện ở Lab 10.3:
`blockReduceMax` và `blockReduceSum` dùng chung `scratch`. Mỗi luồng đọc max
từ `scratch[0]` ngay trước khi reduction tính tổng ghi lại `scratch[0]`.
Khi thiếu đồng bộ, warp nhanh có thể ghi đè max trước khi warp chậm đọc
xong. GPU có thể vẫn đạt mọi kiểm thử dù có lỗi. ThreadSanitizer chỉ ra cả
hai dòng liên quan. Một lượt không có báo cáo chưa đủ để kết luận mã đúng.

## Dự đoán trước khi đo

Phép đo chạy chuỗi attention tách kernel với 8 đầu, d = 128 và N = 1024,
2048, 4096. Mỗi đầu attention có một lượt khởi chạy ở mỗi giai đoạn:

1. `S = Q K^T`: M3, dùng `launchLinear` tham chiếu của Lab 15.6. Bố trí
   trọng số `(out, in)` trùng với bố trí `(n, d)` của K.
2. Softmax nhân quả của bạn với hệ số `1/sqrt(d)` và `nq = nk = N`.
3. `O = P V`: M2, dùng `launchGemm` tham chiếu của Lab 5.3.

Báo cáo in thời gian nhanh nhất trong 5 lượt đo của mỗi giai đoạn. Trong mỗi
lượt đo, giai đoạn được lặp đến khi tổng thời gian ít nhất 2 ms. Báo cáo còn
in tỷ phần thời gian softmax, GB/s của softmax tính theo lưu lượng tối thiểu
(đọc nửa nhìn thấy của S một lần, ghi P một lần) và số byte S, P chiếm.
Đầu ra của mỗi giai đoạn được kiểm tra trước khi báo thời gian. Nếu một kích
thước cần hơn một phần tư bộ nhớ thiết bị báo cáo, phép đo bỏ qua kích thước đó.

**Dự đoán `ch20/labs/p-lab1-share`.** Trước khi chạy, với N = 4096 và d = 128,
kernel mặt nạ và softmax của bạn sẽ chiếm bao nhiêu phần trăm thời gian của cả
ba giai đoạn?

Gợi ý: tích tạo S thực hiện `2 N^2 d` FLOP (M3 tính cả nửa S bị che).
Softmax chuyển khoảng `10 N^2` byte: đọc nửa nhìn thấy của S (`2 N^2` byte)
ba lần và ghi P (`4 N^2` byte) một lần. Chia lượng công việc của mỗi kernel
cho giới hạn tốc độ tương ứng, là trần tính toán hoặc băng thông đo ở Lab 5.1.
Tỷ lệ thời gian này quyết định tỷ phần. Nếu cả hai kernel đều chạm trần, thiết
bị có điểm gãy R FLOP/B sẽ mất thời gian tính tích bằng `2 d / (10 R)` lần
thời gian softmax. Tiếp theo hãy xét M3, M2 và softmax thực tế cách trần tương
ứng bao xa.

Các số liệu đo phản ánh thiết bị và kích thước đã chạy. Chúng không phải chỉ tiêu.

## Tính khả chuyển

- HIP: `kernel.cu` biên dịch qua `pmpp/vendors/hip.h`. Các reduction có sẵn
  dùng mặt nạ lane theo đúng kiểu và `warpSize`, nên wavefront rộng 64 cho
  4 warp trong khối 256 luồng. Chưa xác minh bằng cách biên dịch hoặc chạy
  trên phần cứng AMD.
- Metal: `launch.mm` lấy chiều rộng SIMD-group từ pipeline
  (`threadExecutionWidth`). Phần khởi chạy chỉ điều phối nếu 256 luồng tạo
  thành các SIMD-group trọn vẹn và số nhóm không vượt số lane của mỗi nhóm,
  vì giai đoạn hai dành một lane cho kết quả của mỗi nhóm.
- `expf` và `logf` đã được header mô phỏng của bộ kiểm tra frontend CUDA
  khai báo với độ chính xác đơn. Bản cũ từng khai báo các hàm này dưới
  `PMPP_CUDA_FRONTEND_CHECK` khi header chưa có chúng.
