# Lab X2.3 · Tìm lỗi trong nhánh tính bằng số nguyên

Mô-đun X2 và các lỗi mẫu do khóa học xây dựng. Kernel dùng phép giảm trong warp bằng
shuffle từ chương 10 và cách trao đổi qua bộ nhớ chia sẻ với barrier từ chương 5. Nó
tính theo nhánh giải mã CUDA của llama.cpp đã đối chiếu ngày 2026-11-20. Các mục như
(D3) bên dưới nằm trong `notes/today/x2-facts.md`.

Khi giải mã trên CUDA và HIP, llama.cpp lượng tử hóa vector kích hoạt về Q8_1 trước khi
nhân với trọng số Q4_0. Mỗi khối gồm 32 mã int8, một hệ số `d` và giá trị tính trước
`s = d * sum of the codes`. Sau đó nó tính tích vô hướng nguyên trên từng khối 32
trọng số rồi nhân hệ số để được float một lần mỗi khối (D3).

```
Y[b][o] = sum over blocks k of row o of   d_w * (sumi * d_x - 8 * s_x)
sumi    = sum over the 32 positions j of code_w(j) * code_x(j)          (an exact integer)
```

Mã trọng số không dấu, chạy từ 0 đến 15 và có giá trị `(code - 8) * d_w`. Hạng `- 8`
được đưa ra khỏi vòng lặp qua `s`, một lần mỗi khối (E4). Byte j của Q4_0 chứa trọng
số j ở 4 bit thấp và j + 16 ở 4 bit cao (D1). Do đó, đặt mặt nạ `0x0F0F0F0F` lên
một từ 32 bit trả bốn trọng số liên tiếp. Dịch bằng `>> 4` rồi đặt mặt nạ trả bốn
trọng số cách thêm 16 vị trí.

`work/kernel.cu` và `work/kernel.metal` dùng cấu trúc GEMV của llama.cpp trên CUDA.
Mỗi hàng đầu ra dùng một block bốn warp. Các warp chia nhau các khối của hàng, tự giảm
bằng shuffle, trao tổng riêng qua bộ nhớ chia sẻ và để warp 0 tính nốt kết quả.
Mã biên dịch được và có **bốn lỗi độc lập**. Hãy tìm, sửa cả bốn rồi đo nhánh số nguyên
so với nhánh float ở lab X2.2.

- Sửa `work/kernel.cu` (`gemvQ4_0Q8_1Kernel`) và `work/kernel.metal`
  (`gemv_q4_0_q8_1`). Cả hai chứa cùng bốn lỗi.
- Các phần sau đã được triển khai đúng: các phép đổi FP16, `dot4_i8`, bộ lượng tử hóa
  (`launchQuantizeQ8_1`, `quantize_q8_1`), `launchGemvQ4_0Q8_1` và toàn bộ
  `work/launch.mm`. Các lượt nạp trọng số 16 bit đúng vì khối 18 byte chỉ căn 2 byte (A5).
  Lượt nạp kích hoạt 32 bit cũng đúng vì khối 36 byte giữ căn 4 byte, như
  `get_int_b4` của llama.cpp giả định. Đưa mã 4 bit không dấu vào tích vô hướng byte có dấu
  giữ nguyên giá trị 0 đến 15. Kiểu mặt nạ lane và `warpSize` cũng đúng.
- Kiểm thử bằng `python3 labs/pmpp.py run X2.3 --backend emu`, sau đó chạy với
  `--backend race`, rồi dùng `python3 labs/pmpp.py run X2.3` trên GPU của bạn.
- Đo hiệu năng bằng `python3 labs/pmpp.py run X2.3 --bench`.

## Dự đoán trước

Trước khi chạy, đọc `work/kernel.cu` và ghi lại các lỗi bạn thấy. Với mỗi lỗi, dự đoán
`emu`, `race` hay GPU sẽ phát hiện, và ở ca kiểm thử nào.

| Lỗi | Hiện tượng | `emu` | `race` | GPU của bạn |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |

`emu` chạy lần lượt từng luồng giữa các điểm đồng bộ và điền bộ nhớ chia sẻ bằng byte
`0xCD`. `race` chạy đồng thời dưới ThreadSanitizer và chỉ báo hai dòng xung đột
nếu lượt chạy thực sự gặp xung đột. Trên GPU, thứ tự chạy có thể che lỗi thiếu
barrier. Lỗi số học nguyên chỉ lộ ra với đầu vào đi tới trường hợp có lỗi.

## Cách làm

1. Chạy trình giả lập trước. Ba thứ tự thực thi có tính xác định giúp tái lập lỗi đồng bộ.
   AddressSanitizer nêu đúng dòng truy cập vượt giới hạn.
2. Sửa một lỗi rồi chạy lại. So sánh kích thước, loại dữ liệu và thứ tự luồng giữa các ca
   vẫn thất bại.
3. Với lỗi đồng bộ, `--backend race` chỉ ra lượt ghi và lượt đọc xung đột.
4. Chạy trên GPU của bạn và ghi lại lỗi nào lộ ra, lỗi nào bị che.

## Các phép kiểm thử

- Kích thước `(batch, in, out)` gồm `(1, 32, 1)` (một khối), `(1, 256, 3)`,
  `(2, 512, 5)` và `(8, 1024, 9)`. Trọng số được lượng tử hóa theo quy tắc Q4_0
  `_ref` của llama.cpp (`../shared-g12/qformats.h`), còn kích hoạt lấy đều trong [-1, 1].
- **Khối xấu nhất.** Mọi mã trọng số bằng 15, còn kích hoạt là một hằng dương, nên
  mọi mã Q8_1 bằng 127. Tổng nguyên mỗi khối bằng 15 × 127 × 32 = 60.960 (E3). Ca này
  được dựng để bắt một lỗi cụ thể.
- **So sánh j với j + 16.** Trong mọi khối, mã ở nửa thấp đều bằng 15 và nửa cao bằng 0,
  hoặc ngược lại. Ghép mã với sai kích hoạt sẽ cho kết quả sai.
- **Hệ số khối là lũy thừa của 2.** Với khối k, `d_w = 2^(k mod 8 - 9)` biểu diễn
  chính xác ở FP16. Các mã được sinh ngẫu nhiên.
- Bản tham chiếu chạy cùng nhánh số nguyên trên CPU: tính tổng khối chính xác rồi nhân
  hệ số bằng double, dùng đúng các khối Q8_1 do bộ lượng tử hóa cung cấp ghi ra. Các
  khối đó trước hết được đối chiếu với Q8_1 trên CPU. Mã có thể lệch 1 và hệ số có thể
  lệch một bước FP16, vì phép chia trên GPU có thể khác một ulp. Số học mặc định của
  Metal không tuân thủ IEEE nghiêm ngặt (ch05-facts C7). Dung sai là `1e-5 * (1 + mag)`,
  với `mag` là tổng `|d_w| (|sumi d_x| + 8 |s_x|)` trên các khối.
- Đầu ra khởi tạo bằng NaN, các byte của `Xq` bằng `0xEE`. Vùng canh gác 256 byte
  sau mỗi mảng và trọng số phải giữ nguyên.
- Mỗi ca in thêm độ chênh giữa nhánh số nguyên và nhánh float, tức giữa kết quả thật
  và tích của trọng số đã giải lượng tử hóa với kích hoạt float. Đây là thông tin
  về sai số do làm tròn kích hoạt về int8 và `s` về FP16 (D3).
- GEMV float Q4_0 dùng để so sánh cũng được kiểm thử. Nó là lời giải lab X2.2 hoặc
  kernel thay thế nếu không có lời giải. Dòng đầu của lượt chạy ghi rõ bản nào được dùng.

Thứ tự chạy trên GPU có thể làm lỗi đồng bộ không lộ ra. Ngày 2026-11-20, mọi ca trên
thiết bị Metal dùng để xây lab đều vượt qua khi chỉ cài lỗi đồng bộ. Kết quả trên
máy bạn có thể khác. Kernel chạy qua kiểm thử GPU vẫn có thể cần barrier.

## Dự đoán trước khi đo

Trên thiết bị của bạn, nhánh nào nhanh hơn khi giải mã một token, **tính cả lượt
lượng tử hóa**? So sánh (a) đổi kích hoạt sang Q8_1 rồi chạy GEMV số nguyên và (b) GEMV
float hợp nhất của lab X2.2, vốn giải lượng tử hóa trong tích vô hướng và đọc kích
hoạt float. Ở batch 8, kết quả thay đổi thế nào?

- CUDA có lệnh tích vô hướng bốn cặp byte `__dp4a` từ compute capability 6.1 (A2).
  `dot4_i8` của lab chỉ dùng lệnh đó khi được hỗ trợ. Bản HIP tính bốn tích trực tiếp
  vì thiếu `__dp4a` và các hàm dựng sẵn thay đổi theo đích (B1, B2). Metal thiếu lệnh tích
  vô hướng nguyên (C1). Trên Metal, llama.cpp giải mã bằng float (D4).
- Lượt lượng tử hóa đọc kích hoạt một lần và ghi một phần tư số byte ban đầu cộng với
  hệ số. Lưu lượng nhỏ so với trọng số nhưng cần gọi thêm một kernel.
- Cả hai nhánh đọc cùng số byte trọng số Q4_0, phần chiếm chủ yếu ở batch 1 (E1).

## Benchmark đo gì?

Benchmark chỉ chạy trên thiết bị thật. Kích thước `in -> out` là 4096 → 4096 và
14336 → 4096, các phép chiếu cỡ dùng khi giải mã. Batch là 1 và 8. Dùng khối Q4_0
ngẫu nhiên vì lượng công không phụ thuộc giá trị. Các lượt đo liên tiếp đọc những
bản sao trọng số khác nhau để tránh dùng lại bản trước từ bộ nhớ đệm. Tổng kích
thước bản sao khoảng 512 MB hoặc một phần tư bộ nhớ thiết bị báo cáo nếu nhỏ hơn.
Chương trình in tổng đó. Apple chưa công bố kích thước bộ nhớ đệm (infra-facts C13),
nên đây là cấu hình đo của lab. Mỗi số lấy kết quả tốt nhất trong ít nhất mười lượt
sau một lượt không tính giờ, với một command buffer (`GPUEndTime - GPUStartTime`)
trên Metal và một cặp sự kiện trên CUDA hoặc HIP.

Các hàng `qhunt` gồm `path` (`int8_q8_1` hoặc `float_q4_0`), `batch`, `in`, `out`,
`seconds_quantise`, `seconds_gemv`, `seconds_total` (lượng tử hóa và GEMV trong một
lượt, hoặc chỉ GEMV ở nhánh float), `weight_bytes`, `copies` và `source`. Bảng in
thêm số byte trọng số chia thời gian GEMV. Số đo phản ánh chính thiết bị đã chạy.

## Khả năng chuyển nền tảng

- **HIP.** Luồng, block, bộ nhớ chia sẻ, barrier và các shuffle `_sync` với mặt nạ
  kiểu hỗ trợ 64 bit được biên dịch qua `pmpp/vendors/hip.h`. `dot4_i8` tránh
  `__dp4a` vì HIP không có hàm này (B1). Shuffle của bộ lượng tử hóa đặt độ rộng 32.
  Với wavefront 64 lane, mỗi nửa là một nhóm riêng. Lab chưa biên dịch hoặc chạy kiểm
  chứng trên phần cứng AMD.
- **CUDA.** Cần một `reports/verify-*.md` từ máy CUDA ghi lab này vượt qua.
- **Metal.** Bộ lượng tử hóa cần nhóm SIMD có độ rộng là bội số của 32 để mỗi nhóm
  32 giá trị nằm trọn trong một nhóm SIMD. `encodeQuantizeQ8_1` từ chối dispatch nếu
  điều kiện này không đạt. Apple không công bố một độ rộng cố định (infra-facts C2, C5).
