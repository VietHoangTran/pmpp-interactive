# Lab 20.4: Nối vào cache KV và giải mã một token (mốc M7)

Sách: mục 20.4 (tr. 488–492, Hình 20.5 đến 20.7) mô tả phép tính của một bước
giải mã. Mục 20.5 (tr. 493–504, PT 20.3 đến 20.6, Hình 20.10 đến 20.16) trình
bày softmax trực tuyến dùng làm nền. Mục 20.6 (tr. 506–507, PT 20.9) giải thích
vì sao bước này bị giới hạn bởi băng thông.

Với cache KV, một bước giải mã của một lớp attention nhận một token mới từ mỗi
chuỗi, gồm q, k và v của token đó (Hình 20.6). Nối k và v mới vào cache, rồi cho
q truy vấn mọi token đã lưu. Viết hai hàm host cho một lô:

```
launchKvAppend(k_new, v_new, Kc, Vc, pos, batch, max_seq, h_kv)
launchDecodeAttention(q, Kc, Vc, len, out, batch, h_q, h_kv, max_seq, scale)
```

| Tensor | Kích thước |
|---|---|
| `k_new`, `v_new` | `[batch, h_kv, 128]` |
| `Kc`, `Vc` (cache) | `[batch, max_seq, h_kv, 128]` |
| `q`, `out` | `[batch, h_q, 128]` |
| `pos`, `len` | `[batch]`, int32 |

Dữ liệu `float` lưu theo hàng, chiều lô đứng đầu, mỗi đầu rộng 128 (`HEAD_DIM`,
tức d trong sách). Lab dùng cách bố trí cache của mã Llama tham chiếu từ Meta,
cấp sẵn `max_seq` hàng mỗi chuỗi (`notes/today/ch20-facts.md`, D3).

- **Nối vào cache.** Chỉ ghi hàng `pos[b]` của chuỗi b vào cả hai cache.
  Đây là thao tác ghi theo chỉ số, giống cách `ggml_set_rows` của llama.cpp
  cập nhật cache (D3).
- **Giải mã.** Đầu truy vấn h của chuỗi b truy vấn `len[b]` hàng đầu của đầu
  K/V `h / (h_q / h_kv)`. Một kernel xử lý được MHA (`h_kv = h_q`), GQA
  và MQA (`h_kv = 1`). Tính `out = softmax(scale * q K^T) V` với
  `scale = 1/sqrt(128)`. **Không cần mặt nạ.** Truy vấn mới duy nhất được
  thấy mọi token trong cache. Hình 20.6 không dùng mặt nạ và mã của Meta chỉ
  tạo mặt nạ khi xử lý nhiều hơn một token (D3).

Yêu cầu: `0 <= pos[b] < max_seq`, `1 <= len[b] <= max_seq`, `h_q` là bội
của `h_kv` và mọi giá trị đều hữu hạn. Các chuỗi trong cùng lời gọi có thể
dài ngắn khác nhau.

## Thiết kế của lab

Sách không in mã của cache, thao tác nối hoặc kernel giải mã (tr. 492). Khóa
học dùng thiết kế sau. Kernel giải mã Metal của MLX, `sdpa_vector`, có cùng
cấu trúc (D4).

- **Một khối 256 luồng cho mỗi cặp (đầu, chuỗi)** trên lưới `(h_q, batch)`.
- **Các warp chia nhau khóa.** Warp logic w (trong 8 warp mỗi khối) lấy các
  khóa w, w + 8, w + 16, …
- **Các lane chia nhau chiều của đầu**, như Hình 20.10. Lane L giữ phần tử
  L, L + 32, L + 64, L + 96 của q. Khi 32 lane đọc một hàng khóa, mỗi lượt
  đọc phủ một dải liền nhau.
- **Điểm của khóa t** là tổng dạng butterfly trên cả warp của bốn tích mỗi
  lane (`__shfl_xor_sync`). Mọi lane nhận được tổng.
- **Mỗi warp theo dõi (m, D, O~) riêng:** max, mẫu số và đầu ra chưa chia
  D. Warp cập nhật sau từng khóa, tương tự Hình 20.13 đến 20.15 cập nhật
  sau mỗi ô lát. Tìm max mới, đổi thang D và O~ theo `e^(old max - new max)`,
  cộng `e^(s - new max)` vào D, rồi nhân hệ số đó với hàng V và cộng vào O~.
- **Cuối cùng 8 warp gộp kết quả qua bộ nhớ chia sẻ** bằng PT 20.4 và 20.6
  ở dạng chưa chuẩn hóa. Dùng trọng số `e^(m_w - m_all)` rồi chia một lần
  (Hình 20.16). Đây là cách “split-K” của FlashAttention-1 giữa các warp
  trong một khối (chú thích 7, tr. 498, ch20-facts A7). Flash-Decoding áp
  dụng cách tương tự giữa các khối luồng (A8).

**Metal** dùng cùng cấu trúc. `simd_sum` trả điểm cho mọi lane. Kết quả gộp
qua bộ nhớ threadgroup. Max đang giữ khởi tạo bằng một giá trị hữu hạn vì
fast math mặc định của Metal không định nghĩa hành vi cho giá trị vô cực (C5).

## Những điểm khác với sách

- Khởi tạo max đang giữ bằng `M_INIT = -FLT_MAX/2`. Header CUDA không định
  nghĩa `NEG_INFINITY` trong sách, và IEEE cho NaN khi tính `(-inf) - (-inf)`
  (A5). Warp chưa đọc khóa nào (khi `len[b] < 8`) vẫn tham gia gộp nên m
  của nó phải hữu hạn. llama.cpp khởi tạo bằng `-FLT_MAX/2`, còn MLX dùng
  `finite_min` vì lý do tương tự (A5, C5, D1, D4).
- Sách tính phần tử S bằng `cub::WarpReduce` rồi phát từ lane 0 (Hình 20.12).
  Cây butterfly trả tổng cho mọi lane trong một lượt (ch10-facts D1).
  Các functor `cub::Max()` và `cub::Sum()` trong sách đã bị loại bỏ (A2).
- `WARP_SIZE` trong sách là chiều rộng warp phần cứng. Lab dùng warp logic
  rộng 32 và luôn truyền chiều rộng `WARP_SIZE` cho shuffle. Trên AMD,
  hai warp logic dùng chung wavefront 64 lane mà không trộn dữ liệu (B2).
  Mặt nạ dùng kiểu `lane_mask_t`, rộng 64 bit trên HIP (B1).
- Trang 502 nói `D *= exp(last_m - m_i[ii])` ở Hình 20.14 tính số hạng
  `D_B` của PT 20.4. Dòng này đổi thang mẫu số cũ, tức số hạng `D_A`
  (xem mục “Unclear in the PDF” trong ghi chú).

## Tệp

- `work/kernel.cu` (CUDA, HIP và các trình giả lập) chứa `warpSumAll`,
  `kvAppendKernel`, `launchKvAppend`, `decodeAttentionKernel` và
  `launchDecodeAttention`. Làm các TODO theo thứ tự.
- `work/kernel.metal` chứa `kv_append` và `decode_attention`.
  Trong `work/launch.mm`, `encodeKvAppend` và `encodeDecodeAttention` đã
  gắn đối số. Bạn viết phần điều phối kernel.
- `main.cpp` là trình điều khiển và chứa lời giải CPU (`cpuDecodeAttention`
  và `cpuCausalAttention`, PT 20.1 với mặt nạ). Bộ kiểm thử nằm trong
  `../shared-g12/decode_test.hpp` và dùng chung với Lab 20.5.

## Lệnh

- Kiểm thử: chạy `python3 labs/pmpp.py run 20.4 --backend emu` trước, rồi
  dùng `--backend race`. Các warp gộp qua bộ nhớ chia sẻ, nên ThreadSanitizer
  có thể chỉ ra hai dòng mã xung đột khi thiếu hàng rào. Sau đó chạy
  `python3 labs/pmpp.py run 20.4` trên GPU.
- Đo hiệu năng: `python3 labs/pmpp.py run 20.4 --bench`.

## Bộ kiểm thử kiểm tra gì?

- **Nối cache.** Thử bốn kích thước, mỗi kích thước gọi hai lần trên các
  cache chứa đầy giá trị canh gác. Sau mỗi lần gọi, so từng bit của mọi
  phần tử trong cả hai cache. Các hàng `pos[b]` phải chứa hàng mới và mọi
  phần còn lại giữ giá trị canh gác. Thông báo nêu chuỗi, hàng, đầu và phần tử.
- **Giải mã.** Thử `(h_q, h_kv)` = (8, 8) MHA, (8, 2) GQA, (8, 1) MQA và
  (6, 2), trong đó g_q = 3 không phải lũy thừa của hai. Mỗi lời gọi chứa một
  đến bốn chuỗi với độ dài riêng. Trên GPU, các độ dài là 1, 2, 31, 33,
  100, 1000 và 4097. Trên `emu`, tối đa 33 và có thêm một trường hợp 200.
  Trên `race`, tối đa 40.
- Hai kiểu dữ liệu: khóa ngẫu nhiên và **max xuất hiện muộn**. Ở kiểu sau,
  khóa cuối mỗi chuỗi ghi điểm khoảng 6 với mọi truy vấn đọc nó. Các khóa
  còn lại ghi điểm gần 0. Max đang giữ tăng ở bước cuối, chỉ trong một
  warp. Khi gộp, trạng thái của các warp khác phải nhân khoảng e^-6.
  Các trình giả lập chỉ chạy kiểu max xuất hiện muộn.
- Hàng cache từ `len[b]` trở đi chứa NaN. Một lần đọc vào đó làm hỏng đầu
  ra. `out` khởi tạo bằng NaN và có một dải giá trị canh gác phía sau phải
  giữ nguyên.
- So kết quả với lời giải CPU bằng double. Dung sai là
  `3e-5 * (1 + |reference|)`. `main.cpp` giải thích vì sao dung sai đủ
  chặt để phát hiện việc bỏ sót một trong 4097 khóa.
- **Vòng lặp của mốc dự án.** Chạy 16 bước tự hồi quy với (8, 2) trên các
  chuỗi có độ dài lời nhắc khác nhau, một chuỗi bắt đầu rỗng. Mỗi bước
  nối cache và tính attention trong cùng một lượt gửi lệnh, ở
  `pos[b] = prompt[b] + step` và `len[b] = pos[b] + 1`. q, k, v là hàm cố
  định của đầu ra bước trước. Ở mỗi bước, đầu ra phải bằng **hàng cuối của
  attention nhân quả tính lại từ đầu** trên toàn bộ token đến lúc đó
  (PT 20.1, gồm mặt nạ). Đây là cách kiểm tra luận điểm ở mục 20.4 rằng
  dùng cache thì bước giải mã chỉ cần hàng mới. Cuối cùng cả hai cache
  phải chứa đúng lịch sử. Các hàng sau lịch sử phải vẫn là NaN.

## Dự đoán trước khi đo

Phép đo tính riêng thời gian kernel giải mã với `h_q = h_kv = 32`, đầu rộng
128 (một lớp MHA cỡ 7B, theo cấu hình của lab), `len` = 512, 2048, 8192,
32768 và lô 1 hoặc 8. Báo cáo in mili giây mỗi lần gọi và GB/s tính trên
số byte cache cần đọc mỗi lần, `2 x len x h_kv x 128 x 4` cho mỗi chuỗi.
Kích thước có cache lớn hơn nửa bộ nhớ thiết bị báo cáo sẽ bị bỏ qua và
được liệt kê. Phép đo cũng tính riêng thời gian nối cache.

**Dự đoán `ch20/labs/p-lab4-ms`.** Ghi lại trước khi chạy:

1. Dùng băng thông đo ở Lab 5.1 để tính thời gian một lần giải mã khi
   `len` = 8192, lô 1, 32 đầu rộng 128 ở FP32.
2. Dự đoán lô 8 với cùng độ dài có mất gấp 8 lần thời gian hay không.

Với câu 1, mỗi phần tử K 4 byte tham gia một phép nhân-cộng với q (2 FLOP).
Mỗi phần tử V cũng tham gia một phép nhân-cộng với một xác suất. FP32 vì
thế cho khoảng **0,5 FLOP/B**. PT 20.9 cho “xấp xỉ 1” khi đếm một phép
toán mỗi phần tử 1 byte. Tài liệu [13] tính 1 FLOP/B cho BF16 2 byte
(ch20-facts E4). Cách lập luận giống nhau, đơn vị khác nhau. Cường độ
này thấp hơn nhiều so với điểm gãy đo ở Lab 5.1, nên thời gian sẽ gần số
byte chia băng thông. Khi `len` bằng 8192, cache có dung lượng 256 MiB.

Với câu 2, mỗi chuỗi có cache riêng nên lô 8 đọc gấp 8 lần số byte
(Hình 20.17 cho thấy gom lô không tăng cường độ của attention). Lô 1
chỉ khởi chạy 32 khối trong khi lô 8 khởi chạy 256. Nếu kernel không có
đủ yêu cầu truy cập đang xử lý đồng thời thì không thể đạt băng thông
đỉnh. Các tác giả Flash-Decoding nêu vấn đề này ở lô nhỏ (A8).

Báo cáo in kết quả đo trên thiết bị của bạn. Trang bài học đặt GB/s giải
mã cạnh băng thông đo ở Lab 5.1.

## Mở rộng ngoài sách

- **Split-KV.** Khi ít chuỗi và ít đầu, Flash-Decoding (FlashAttention
  2.2) còn chia khóa giữa các khối luồng rồi gộp kết quả từng phần ở
  kernel thứ hai bằng PT 20.4 và 20.6. `flash_attn_with_kvcache` cung cấp
  tùy chọn `num_splits` (A8). `flash_attn_combine_results` của llama.cpp
  thực hiện phép gộp này (D1).
- **Đối chiếu với PyTorch.** `scaled_dot_product_attention(..., is_causal=True)`
  căn mặt nạ về góc trên bên trái khi truy vấn ngắn hơn chuỗi khóa, nên một
  truy vấn duy nhất chỉ thấy khóa 0. Với truy vấn một token, bỏ mặt nạ như
  lab này hoặc dùng biến thể căn về góc dưới bên phải (D5).
