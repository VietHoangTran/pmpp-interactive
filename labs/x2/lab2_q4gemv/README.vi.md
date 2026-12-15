# Lab X2.2 · GEMV 4 bit trên các khối Q4_0 của llama.cpp

Mô-đun X2 mở rộng mục A.5 của phụ lục A (trang 593) và phân tích cường độ tính toán ở
chương 15. Thông tin về nhà cung cấp và dự án được đối chiếu trong
`notes/today/x2-facts.md` ngày 2026-11-20.

Lab X2.1 giảm mỗi trọng số còn khoảng 1 byte với một bố cục dành riêng cho kernel.
Lab này giảm xuống 4,5 bit mỗi trọng số, theo bố cục Q4_0 của tệp GGUF mà llama.cpp
định nghĩa trong `ggml-common.h` (x2-facts D1).

```cpp
struct BlockQ4_0 { uint16_t d; uint8_t qs[16]; };   // 18 bytes per 32 weights
// d:     the FP16 bits of the block's scale
// qs[j]: code j in the low nibble, code j + 16 in the high nibble (not j and j + 1)
// w = (code - 8) * d,  codes 0..15
```

```
Y[b][j] = sum over k of X[b][k] * w[j][k]      1 <= batch <= 8, in % 32 == 0
```

W có kích thước `[out x in/32]` khối. Hàng j giữ trọng số của đầu ra j. X và Y dùng
float32, lưu theo hàng với chiều batch ở đầu.

- **Dùng quy tắc `_ref` của llama.cpp** (`quantize_row_q4_0_ref`).
  - Lấy giá trị có độ lớn lớn nhất, giữ nguyên dấu. Nếu hòa, lấy giá trị gặp trước.
  - `d = max / -8`. Cực trị có dấu rơi đúng vào mã 0, còn giá trị đối dấu bị chặn ở mã
    15. Vì thế d âm khi cực trị dương.
  - Tính mã bằng `min(15, (int8_t)(w / d + 8.5))` từ d dạng float rồi lưu FP16(d).
  - Khối toàn 0 lưu d = 0 / −8 = −0, có mẫu bit FP16 `0x8000`, và mọi mã đều bằng 8.

  Nhánh dùng ma trận tầm quan trọng của llama.cpp chọn d theo cách khác nhưng bố cục
  giống nhau (D1). Lab chỉ mô phỏng quy tắc tham chiếu.
- **Byte mỗi trọng số.** Q4_0 dùng 18 / 32 = 0,5625 byte, so với 4 byte của FP32 và 1,0625
  byte của Q8_0 (E1).

## Phần bạn triển khai

1. **`work/kernel.cu`: `gemvQ4_0Kernel` và `launchGemvQ4_0`.** Một warp cho mỗi đầu ra j,
   mỗi block bốn warp, như lab 22.1 và X2.1.
   - **Chọn cách phân công lane cho mỗi khối.** Một lane hoặc nhiều lane có thể cùng đọc
     một khối. Mô phỏng ở X2.4 minh họa đánh đổi. Cách chọn phải chạy với mọi độ rộng warp.
   - **Đọc `qs` theo byte hoặc từ 16 bit.** Tránh đọc bằng `int` hay `char4`. Khối 18 byte
     chỉ căn 2 byte, nên cứ cách một khối thì địa chỉ của `qs` có phần dư 2 khi chia cho
     4 (A5). llama.cpp dùng hai lượt nạp 16 bit (`get_int_b2`, A5).
   - **Dùng mặt nạ và phép dịch để tách mã.** Bốn bit thấp của byte t chứa trọng số t.
     Bốn bit cao chứa trọng số t + 16.
   - **Có thể đưa −8 ra ngoài vòng lặp để giảm số phép tính.** Với mỗi khối, tổng
     (q − 8) d x = d × (tổng q x − 8 × tổng x). Vòng lặp trong chỉ còn q và x (E4).
     Các kernel đã đối chiếu trong x2-facts đều dùng cách này. llama.cpp dùng trường `s`
     của Q8_1 trên CUDA (D3) và `sumy` trên Metal (D4), còn MLX dùng `sum` (D5).
2. **`work/kernel.metal`: `gemv_q4_0`.** Khai báo khối như llama.cpp trên Metal,
   `struct block_q4_0 { half d; uchar qs[16]; };` (C5). Trong **`work/launch.mm`**, viết
   phần dispatch của `encodeGemvQ4_0`.
3. Ghi dự đoán theo mục bên dưới rồi chạy benchmark.

## Các tệp

- `work/kernel.cu` dùng cho CUDA, HIP và các trình giả lập. Bạn viết `gemvQ4_0Kernel` và
  `launchGemvQ4_0`. Đã có `warpSum` (khai báo static vì tệp được liên kết với hai lời giải
  khác), `deviceWarpSize`, cùng `BlockQ4_0` và `halfBitsToFloat` từ
  `labs/x2/shared/qformat.h`.
- `work/kernel.metal`: bạn viết `gemv_q4_0`. Trong `work/launch.mm`, bạn viết phần
  dispatch của `encodeGemvQ4_0`.
- `provided/unfused.cu`, `provided/unfused.metal` và `provided/unfused_launch.mm` đã có
  sẵn cho benchmark. `launchGemvQ4_0Unfused` và `encodeGemvQ4_0Unfused` giải lượng tử hóa
  W vào ma trận float32 tạm do bên gọi cấp, rồi dùng phép gather của lab 22.1.
- `labs/x2/shared/qformat.h` và `qfixture.h` là các tệp đọc tham khảo. README của lab X2.1
  liệt kê chúng.
- `main.cpp` chứa trình kiểm thử, bộ lượng tử hóa CPU và bản tham chiếu giải lượng tử
  hóa. Bạn có thể dùng nguyên tệp này.
- `CMakeLists.txt` liên kết lời giải lab 22.1 (gather FP32), lời giải lab X2.1 (Q8_0, nếu
  có) và nhánh hai kernel đã cung cấp.

Giữ nguyên chữ ký hàm vì lab X2.4 liên kết với chúng.

```cpp
void launchGemvQ4_0(const float* X, const BlockQ4_0* W, float* Y, int batch, int in, int out);
// Metal: kernel gemv_q4_0, struct block_q4_0 { half d; uchar qs[16]; };
//        buffers X 0 (float4), W 1, Y 2, batch 3, in 4, out 5.
void encodeGemvQ4_0(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                    id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y,
                    uint32_t batch, uint32_t in, uint32_t out);
// Provided:
void launchGemvQ4_0Unfused(const float* X, const BlockQ4_0* W, float* Wf, float* Y,
                           int batch, int in, int out);      // Wf: out x in floats of scratch
void encodeGemvQ4_0Unfused(id<MTLComputeCommandEncoder>, id<MTLComputePipelineState> dequant,
                           id<MTLComputePipelineState> gather, id<MTLBuffer> X, id<MTLBuffer> W,
                           id<MTLBuffer> Wf, id<MTLBuffer> Y, uint32_t batch, uint32_t in, uint32_t out);
```

## Lệnh chạy

- Kiểm thử bằng `python3 labs/pmpp.py run X2.2 --backend emu`, sau đó dùng
  `python3 labs/pmpp.py run X2.2` cho GPU của bạn.
- Đo hiệu năng bằng `python3 labs/pmpp.py run X2.2 --bench` trên thiết bị thật.
- Thêm `--solution` để chạy lời giải tham chiếu. Để làm lại từ đầu, dùng
  `python3 labs/pmpp.py reset X2.2 --yes`.

## Các phép kiểm thử

- **Bộ lượng tử hóa CPU được kiểm tra trước** bằng các khối tính tay trong `qfixture.h`.
  - Một khối có cực trị âm, d = +1/8 (`0x3000`).
  - Một khối có cực trị dương, d = −1/4 (`0xB400`).
  - Một khối toàn số 0 (`0x8000` và các byte `0x88`).

  Kiểm thử đối chiếu mẫu bit hệ số, từng byte đã đóng gói và các giá trị sau giải lượng
  tử hóa. Kiểm thử mô phỏng trong bài học dùng cùng các khối này.
- **Kích thước (batch, in, out).** (1, 32, 1), (1, 64, 5), (2, 96, 7), (3, 256, 64),
  (8, 512, 130), (5, 4096, 3) và (1, 32 × 33, 3). Trường hợp cuối có 33 khối mỗi hàng.
  Cứ cách một hàng thì hàng bắt đầu bằng khối có chỉ số lẻ và địa chỉ dư 2 khi chia 4.
  Trên GPU còn thử (1, 4096, 4096), (8, 4096, 4096), (4, 14336, 4096), (1, 4096, 14336)
  và (8, 1024, 4099).
- **Trọng số.**
  - Độ lớn của mỗi khối là một lũy thừa của 2 từ 2^-12 đến 2^12.
  - Mỗi khối có đỉnh dương và đỉnh âm. Hai đỉnh luân phiên xuất hiện trước để kiểm tra cả
    hai dấu của d. Đỉnh đối dấu với cực trị bị chặn ở mã 15.
  - Mỗi hàng có một khối với 16 trọng số đầu dương và 16 trọng số cuối âm. Nếu coi hai
    mã trong một byte là hai trọng số liền kề, kết quả sẽ sai.
  - Khi out >= 3, hàng out / 2 toàn số 0. Khi mỗi hàng có ít nhất hai khối, khối cuối
    của hàng 0 cũng toàn số 0.
- **Kích thước chính xác, NaN và hai lần gọi như ở lab X2.1.** X và W được cấp đúng số
  byte, với W chiếm 18 byte mỗi khối. Y khởi tạo bằng NaN và có vùng giá trị canh gác
  nằm sau. Mỗi ca gọi kernel hai lần.
- **Đối chiếu kết quả.** So với `dequantize_row_q4_0` rồi tính tích vô hướng bằng double.
  Dung sai là 1e-4 × (1 + tổng |x w|) cho mỗi kết quả. Không yêu cầu khớp từng bit.
- **Kiểm tra cả mốc so sánh.** Nhánh hai kernel đã cung cấp được thử trên ba kích thước
  để benchmark so sánh các kernel cho kết quả đúng.

## Mỗi backend phát hiện được gì?

- **`emu`** phát hiện chỉ số sai, mã 4 bit ghép nhầm trọng số, hệ số của khối khác, thiếu
  phần bù −8, đọc vượt X hoặc W và lane bỏ qua phép giảm. Kernel không có cập nhật
  chung nên không cần bản dựng `race`.
- **Kiểm tra căn chỉnh bằng cách đọc mã.** CPU host cho phép lượt nạp 4 byte lệch căn
  chỉnh và AddressSanitizer không kiểm tra căn chỉnh. Vì vậy đọc `qs` bằng `int` có
  thể chạy qua `emu` dù trên GPU có hành vi không xác định ở các khối chẵn. `qs` của
  khối g bắt đầu ở byte 18g + 2 trong W, có phần dư 2 khi chia 4 nếu g chẵn (A5).
  Kích thước 33 khối làm các khối này nằm ở vị trí chẵn trong một số hàng và vị trí lẻ
  trong các hàng khác, nhưng thiết bị vẫn có thể tình cờ trả kết quả đúng. Hãy kiểm tra
  mọi lượt đọc trong khối đều rộng 1 hoặc 2 byte.
- **Metal** kiểm tra kết quả trên GPU của bạn và áp dụng cùng quy tắc căn chỉnh (C5).
- **Wavefront 64 lane cần đối chiếu từ mã.** Trình giả lập dùng warp rộng 32 lane.
  Hãy xác nhận ánh xạ lane sang khối lấy độ rộng từ `warpSize`.

## Khác biệt giữa các backend

- **Đọc một khối.** CUDA và HIP dùng hai lượt nạp 16 bit như `get_int_b2` của llama.cpp
  (A5). Trên Metal, llama.cpp ép kiểu con trỏ để đọc từ 16 bit (C5). Đặc tả MSL chưa
  mô tả phép ép kiểu con trỏ (infra-facts C7), nên lời giải tham chiếu đọc từng `uchar`.
- **Hệ số tỉ lệ.** CUDA và HIP giữ mẫu bit FP16 dưới dạng `uint16_t` và giải mã bằng
  `halfBitsToFloat`. Header của hai nhà cung cấp khác nhau (bảng trong x2-facts), còn
  cách đọc mẫu bit dùng được trên cả hai. Trình giả lập và stub front-end đã mô phỏng
  `__half`, nhưng lab không phụ thuộc vào kiểu đó. Metal đọc thẳng `half`.
- **Kiểu dữ liệu 4 bit.**
  - CUDA và HIP C++ chưa có kiểu số nguyên 4 bit (bảng A4).
  - MSL có `int4b_format` và `uint4b_format` (Metal 4.0 với SDK 26.4) cùng `unpack`
    (Metal 4.1). Đặc tả chưa nêu nửa byte nào đứng trước và họ GPU nào hỗ trợ (C2). Khi
    tra mã nguồn, nhóm khóa học chưa thấy llama.cpp hay MLX dùng chúng.
  - Mặt nạ và phép dịch bit dùng được trên các backend.
- **Tích vô hướng trong lab dùng float.** Nhánh CUDA và HIP của llama.cpp đổi kích hoạt
  sang int8 rồi đưa mã không dấu và byte có dấu vào `dp4a`. Trên HIP, hàm dựng sẵn phụ
  thuộc đích (B1, B2, D3). Metal thiếu tích vô hướng số nguyên (C1).
- **HIP** chưa được biên dịch hoặc chạy kiểm chứng trong lab này.

## Dự đoán trước khi đo

Hãy ghi lại hai dự đoán.

1. Kernel Q4_0 hợp nhất ở batch 1 trên lớp 4096 → 4096 nhanh hơn bao nhiêu?
   - So với F32, cận theo số byte là 4 / 0,5625 ≈ 7,11 lần.
   - So với Q8_0, cận là 1,0625 / 0,5625 ≈ 1,89 lần.

   Đây là các tỉ lệ theo byte. Kết quả thực tế phụ thuộc vào thiết bị.
2. Nhánh hai kernel nhanh bằng bao nhiêu lần F32? Mỗi trọng số đọc 0,5625 byte rồi ghi
   4 byte và đọc lại 4 byte. F32 chỉ đọc 4 byte. Theo mô hình, nhánh hai kernel đạt khoảng
   0,47 lần, tức chậm hơn dùng F32 trực tiếp (A1 trích nhận xét tương tự của PyTorch về
   int8 tách riêng). Hãy đối chiếu với thiết bị của bạn.

Ở batch 8, mọi định dạng dùng cùng số byte kích hoạt và nhiều hàng cùng chia sẻ phép
tách mã trên mỗi trọng số.

## Đọc kết quả

- **Lớp và batch** như lab X2.1. Các lớp 4096 → 4096, 4096 → 14336 và 14336 → 4096 chạy
  ở batch 1, 4 và 8. Hai kích thước cuối do lab chọn.
- **Kernel.**
  - `gather`: F32 từ lời giải lab 22.1.
  - `q8_0`: lời giải lab X2.1, nếu có.
  - `q4_0_unfused`: nhánh có sẵn.
  - `q4_0`: kernel của bạn.

  Các kernel chạy luân phiên, một vòng không tính giờ rồi năm vòng có tính giờ. Mỗi
  kernel lấy thời gian tốt nhất.
- **Các bản sao W.** Một lượt gửi lệnh được đo đi qua các bản sao của từng định dạng
  chiếm tổng cộng ít nhất 256 MB, như lab 22.1, để tránh tái sử dụng trọng số từ bộ nhớ
  đệm ở lượt kế tiếp. Nhánh hai kernel ghi rồi đọc một ma trận tạm dùng chung. Ma trận
  này không được nhân bản nên có thể hưởng lợi từ bộ nhớ đệm. Thời gian mỗi lần gọi đã
  tính cả giải lượng tử hóa và gather.
- **`W GB/s`** là số byte lưu của mỗi định dạng (Q4_0 dùng khối 18 byte) chia thời gian.
  Với nhánh hai kernel, chỉ số chưa tính lưu lượng vào ma trận tạm. Trang lab so sánh
  `W GB/s` với băng thông đo ở lab 5.1.
- **`vs F32` và `vs Q8_0`** là các tỉ số thời gian.
- **Các hàng báo cáo.** `qgemv` có `{kernel, format, batch, in, out, seconds, weight_bytes,
  weight_gb_per_s, speedup_vs_f32}`.

Đây là số đo trên thiết bị của bạn với những kích thước trên. Khi nhánh hợp nhất chưa
đạt 7,11 lần, hãy xét chi phí trên mỗi trọng số mà F32 không cần trả: tách mã, nhân hệ
số và xử lý −8. Xét thêm chi phí trên mỗi hàng X.

## Mở rộng

- **Prefill** (theo `mul_mm` của llama.cpp, x2-facts D4). Khi xử lý nhiều token, hãy giải
  lượng tử hóa một ô W vào bộ nhớ chia sẻ rồi chạy GEMM chia ô theo lab 15.6. Giải lượng
  tử hóa diễn ra trước phép nhân theo từng ô. Hãy so sánh với nhánh hai kernel ở batch 64.
- **Chia kích hoạt trước như kernel Metal** (D4, D5, D6). llama.cpp, MLX và PyTorch MPS đặt
  mặt nạ rồi giữ nguyên vị trí của các mã 4 bit, khiến mỗi mã được nhân với 1, 16, 256
  hoặc 4096. Chia trước kích hoạt tương ứng cho cùng lũy thừa của 2 sẽ bù đúng hệ số đó.
  Hãy thử trong `gemv_q4_0` và đo.
- **Q4_1 hoặc affine của MLX.** Thêm độ lệch theo khối, như `d q + m` của Q4_1 (D1) hoặc
  `s q + bias` của MLX (D5). Theo E4, phần bù cũng đưa ra ngoài vòng lặp qua tổng x.
