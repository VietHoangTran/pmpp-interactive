# Lab X1.4: tìm ba lỗi trong kernel top-p và min-p hợp nhất

Mô-đun X1 và các lỗi trong lab là nội dung bổ sung của khóa học. Kernel xuất phát từ phần B của lab X1.2.
Các phần cấu thành là reduce hai giai đoạn (Hình 10.13 và 10.16, tr. 240 và 243) và quét trong warp
và block (Hình 11.8 và 11.9, tr. 264) của sách. Quy tắc theo llama.cpp (`notes/today/x1-facts.md`
D1, `ch11-facts.md` D2, `ch12-facts.md` D3). README của lab X1.2 trình bày đặc tả đầy đủ.
Với mỗi hàng gồm K logit đã sắp xếp giảm dần:

- `sortedProbs` là softmax của hàng ở nhiệt độ 1.
- `n = max(1, min(a, b))`, với `a` là số token có tổng xác suất trước nó nhỏ hơn `topP`
  (luôn giữ token 0 và giữ mọi token khi `topP >= 1`), còn `b` là số logit ít nhất bằng
  `logit[0] + logf(minP)` (giữ mọi token khi `minP <= 0`).

`work/kernel.cu` và `work/kernel.metal` chứa `filterSortedFused` và `filter_sorted_fused` theo thiết
kế gợi ý của lab X1.2. Mỗi hàng dùng một block 256 thread. Lượt 1 cộng `exp(l - l_0)` bằng phép tính
tổng block hai giai đoạn. Lượt 2 đi qua từng đoạn dài 1.024 token, mang tổng của các đoạn trước trong thanh
ghi. Nó ghi từng xác suất, kiểm tra min-p trên logit, kiểm tra top-p trên tổng xác suất trước token và
đếm cả hai. Một lần reduce chuyển hai số đếm thành `n`. Mảng chia sẻ `warpSums_s` (`simdSums_s`
trên Metal) giữ tổng cả block trước, rồi giữ từng tổng warp trong mỗi đoạn.

Kernel biên dịch được nhưng có **ba lỗi độc lập**. Hãy tìm và sửa cả ba.

- Sửa `work/kernel.cu` (`filterSortedFused`, hàm `launchFilterSortedFused` bên dưới đã đúng)
  và `work/kernel.metal` (`filter_sorted_fused`). Hàm `encodeFilterSortedFused` trong
  `work/launch.mm` đã đúng. Hai kernel có cùng ba lỗi.
- Giữ các chi tiết sau khi sửa lỗi: mặt nạ lane có kiểu và `warpSize` ở nơi sách dùng `0xffffffff`
  và 32 (HIP yêu cầu mặt nạ 64 bit và warp AMD có thể có 64 lane, `infra-facts.md` B3), ngưỡng
  `-FLT_MAX` giữ mọi token khi `minP <= 0` (`-INFINITY` không xác định trong fast math của Metal,
  `ch10-facts.md` C3), `logf(minP)` tính một lần ở host rồi truyền vào như llama.cpp, lấy cực đại từ
  hàng đã sắp xếp, mỗi warp đưa phần đoạn của nó vào bộ nhớ chia sẻ, giá trị quét loại trừ của lane đầu
  đặt về 0 sau shuffle, `max(1, ...)`, hai số đếm dùng chung một phép reduce và các hàm hỗ trợ
  để `static`.
- Kiểm thử: `python3 labs/pmpp.py run x1/lab4 --backend emu`, sau đó `--backend race`, rồi
  `python3 labs/pmpp.py run x1/lab4` cho GPU của bạn.

## Các phép thử

Dùng kiểm thử phần B của lab X1.2 với kích thước nhỏ hơn (chương trình kiểm thử dùng `main.cpp`
của lab X1.2):

- Trên GPU, dùng 1, 3 và 7 hàng, với K = 1, 31, 257, 1.000, 1.024, 1.025, 2.100, 4.096, 4.099 và 32.000.
  Mỗi batch chạy mười lần với đầu ra mới. Khi lỗi, báo cáo cho biết lần khởi chạy nào sai. Trình giả lập
  chạy 1 và 3 hàng với K = 1.000, 1.024, 1.025, 2.100 và 4.099. Backend race chạy 2 hàng với K = 33,
  1.025 và 2.100. Mọi backend đều chủ ý thử hàng dài hơn một đoạn 1.024.
- **Hàng chính xác**, so trực tiếp: `2^j` logit bằng 0 và phần còn lại bằng -1000. Xác suất là lũy thừa
  của 2 hoặc 0, và mọi tổng riêng chính xác với mọi thứ tự cộng, với điều kiện `exp(0)` đúng bằng 1
  và `exp(-1000)` đúng bằng 0 (xem README của lab X1.2). Đặt p bằng tổng bao hàm tại một token
  (token 0, bên trong nhóm bốn của một lane, token cuối đoạn đầu, token đầu đoạn hai hoặc bên trong
  đoạn hai). Phải giữ token đó và loại token kế. p = 0 giữ một token, p = 1 giữ tất cả. Phải giữ logit
  đặt đúng `0 + logf(minP)` và loại float ngay dưới ngưỡng.
- **Hàng softmax:** xác suất nằm trong sai số tương đối `1e-4` so với tham chiếu độ chính xác kép.
  `n` khớp tham chiếu ở nơi dải dung sai không cho phép lựa chọn (README lab X1.2 suy ra dải này).
- Đầu ra khởi tạo bằng NaN và -1. 64 ô canh sau mỗi đầu ra giữ nguyên.

## Dự đoán của bạn

Trước khi chạy, đọc `work/kernel.cu` và ghi các lỗi bạn tìm được qua mã. Với mỗi lỗi, dự đoán backend
nào báo nó (`emu`, `race`, GPU của bạn hoặc không backend nào) và giải thích. Trang lab hỏi một con
số ở `x1/labs/p-lab4-emu`: **trong ba lỗi, `emu` sẽ báo được mấy lỗi?** Sau đó chạy `emu`, `race`
và GPU, sửa từng lỗi một và điền bảng:

| Lỗi | Mô tả | `emu` | `race` | GPU của bạn |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |

## Cách kiểm tra

1. Chạy giả lập trước: `python3 labs/pmpp.py run x1/lab4 --backend emu`. Nó cho một thread chạy đến hàng
   rào, shuffle hoặc cuối chương trình, rồi chuyển sang thread kế, theo ba lịch cố định (xuôi, ngược
   và xáo trộn).
2. Sửa một lỗi rồi chạy lại. Những trường hợp thất bại sẽ đổi khi bạn sửa từng lỗi. Tìm điểm chung về
   K, kiểu hàng, p và gợi ý trong thông báo. Chương trình kiểm thử nêu một lỗi quen thuộc khi `n`
   trùng kết quả mà lỗi ấy sẽ tạo ra.
3. Đọc kết quả giả lập theo mô hình chạy:
   - **Sai số học** như tổng sai, so sánh sai hoặc cộng sai chỗ sẽ sai ở mọi lịch thread và trên mọi
     backend. Hàng chính xác biến lỗi thành số đếm sai mà không bị nhiễu bởi làm tròn.
   - **Bộ nhớ chia sẻ chưa có thread ghi** chứa các byte `0xCD`, điền mới với mỗi block.
   - Giới hạn của `emu`: nó chỉ giải quyết hàng rào hoặc shuffle khi không thread nào chạy tiếp được.
     Mỗi thread hoàn tất phần việc tới hàng rào hoặc shuffle kế tiếp trước khi bất kỳ thread nào bắt
     đầu phần sau. Lỗi cần một warp chạy trước warp khác cả một chặng sẽ bị che trong cả ba lịch đó.
4. `python3 labs/pmpp.py run x1/lab4 --backend race` chạy các thread giả lập đồng thời thật dưới
   ThreadSanitizer. Khi hai thread truy cập cùng vùng nhớ và không có đồng bộ xác định thứ tự,
   công cụ báo cả hai dòng nguồn dù giá trị cuối vẫn đúng. ThreadSanitizer báo mỗi cặp dòng một lần
   trên mỗi lượt chạy, nên trường hợp sau báo cáo đầu có thể vượt qua dù lỗi vẫn tồn tại.
5. Chạy trên GPU: `python3 labs/pmpp.py run x1/lab4`. Ghi lỗi nào bộc lộ và lỗi nào bị che.

## Đọc bảng kết quả

Đối chiếu kết quả GPU với các bảo đảm trong tài liệu hãng, vì thiết bị khác có thể thực thi theo
bất kỳ lịch nào trong các bảo đảm ấy:

- Các warp khác nhau chạy độc lập (NVIDIA, `ch04-facts.md` A9. Apple nêu các SIMD-group tiến triển
  độc lập khi không có hàng rào threadgroup, `infra-facts.md` C5). Warp đã đọc giá trị ở bộ nhớ
  chia sẻ có thể tiến sâu vào pha sau trong lúc warp khác còn chưa đọc giá trị đó.
- Đọc hoặc ghi cùng một địa chỉ mà không có hàng rào bộ nhớ hay đồng bộ gây hành vi không xác định
  (`ch10-facts.md` A1). Ghi sau đọc cũng có thể là tranh chấp. Softmax lab 10.3 đặt hàng rào giữa
  hai phép reduce block dùng chung mảng vì lý do đó. llama.cpp và PyTorch cũng đặt hàng rào tương tự
  (ch10-facts D1, D4).

Một trường hợp vượt qua mười lần trên GPU chỉ kiểm tra mười lịch của một thiết bị. Các lịch hợp lệ còn
lại vẫn có thể bộc lộ lỗi.

## Chạy trên các backend

- HIP: mặt nạ lane có kiểu và `warpSize` giúp `kernel.cu` biên dịch qua `pmpp/vendors/hip.h`.
  Với warp rộng 64, block 256 thread có 4 warp. Chưa xác nhận biên dịch và chạy trên phần cứng AMD.
- Metal: `launch.mm` đọc chiều rộng SIMD-group từ pipeline (`threadExecutionWidth`). Nó từ chối
  dispatch nếu 256 thread không chia hết thành các SIMD-group đầy đủ, hoặc số SIMD-group lớn hơn
  số lane trong một nhóm.

Lab này chỉ thực hiện kiểm thử.
