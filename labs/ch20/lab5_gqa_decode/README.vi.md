# Lab 20.5: Giải mã truy vấn theo nhóm, mỗi hàng K/V chỉ nạp một lần

**Hoàn thành Lab 20.4 trước.** Mã khởi đầu của lab này (`kernel.cu` và
`kernel.metal`) dùng kernel tham chiếu xử lý từng đầu của Lab 20.4. Mở các
tệp này sẽ thấy lời giải của lab trước.

Sách: mục 20.7 (tr. 508–509, PT 20.12 và 20.13) trình bày MQA, GQA và cường
độ tính toán. Mục 20.5 (PT 20.4 và 20.6) trình bày phép gộp đã viết ở Lab 20.4.

Trong GQA, `g_q = h_q / h_kv` đầu truy vấn dùng chung mỗi đầu K/V. Kernel
của Lab 20.4 dùng một khối cho mỗi đầu truy vấn, nên g_q khối của cùng nhóm
đọc lại các hàng K và V giống nhau. Kernel yêu cầu lượng dữ liệu gấp g_q
lần số byte của cache. Hãy viết `launchDecodeAttentionGrouped` với đúng
các đối số và yêu cầu của `launchDecodeAttention` trong Lab 20.4, để mỗi
hàng K và V chỉ được đọc một lần và dùng cho cả g_q truy vấn. Đây cũng là
cách nhánh `gqa_ratio` của llama.cpp xử lý nhiều đầu Q trên một đầu K/V
đã nạp (`notes/today/ch20-facts.md`, D1).

`g_q` là số đầu truy vấn **trên mỗi đầu K/V**, đúng với PT 20.12 và 20.13
theo quy ước của tài liệu [13]. G trong bài báo GQA là “số nhóm”, bằng
`h_q / g_q`, tức số đầu K/V. Phần diễn giải trong sách lẫn hai ký hiệu
(xem E3 và mục “Unclear in the PDF” trong ghi chú).

Yêu cầu như Lab 20.4: `q`, `out` có kích thước `[batch, h_q, 128]`.
`Kc`, `Vc` có kích thước `[batch, max_seq, h_kv, 128]`. `len[b]` từ 1
đến `max_seq`. Không dùng mặt nạ. Thêm điều kiện `g_q <= 8`. Nếu nhóm
lớn hơn, in thông báo và không khởi chạy kernel.

## Thiết kế của lab

Sách không in kernel GQA. Lab nhóm lại các đầu trong thiết kế của Lab 20.4:

- **Một khối 256 luồng cho mỗi cặp (đầu K/V, chuỗi)** trên lưới
  `(h_kv, batch)`. Khối `kvh` phục vụ các đầu truy vấn từ `kvh * g_q`
  đến `kvh * g_q + g_q - 1`.
- **Các warp vẫn chia nhau khóa** (warp w nhận khóa w, w + 8, …) và
  **các lane vẫn chia nhau chiều của đầu** (4 giá trị mỗi lane). Với mỗi
  khóa, warp nạp hàng K và hàng V vào thanh ghi một lần, rồi tính g_q
  điểm số (g_q cây butterfly) và cập nhật softmax trực tuyến g_q lần.
- **Mỗi warp theo dõi g_q bộ trạng thái** (m, D, O~), mỗi đầu truy vấn một bộ.
- **Gộp một lần trên mỗi đầu truy vấn**, dùng lại cùng vùng đệm chia sẻ.
  Các warp ghi O~ của đầu g rồi đồng bộ, gộp theo PT 20.4 và 20.6 rồi ghi
  đầu ra của đầu g. Đồng bộ lần nữa trước khi đầu g + 1 ghi đè vùng đệm.
  Giữ cùng lúc O~ của cả tám đầu sẽ cần 32 KiB, bằng toàn bộ giới hạn
  threadgroup trên các dòng GPU trong bảng của Apple (C1).
- **Kích thước nhóm là hằng số biên dịch `GQ`.** Trong `kernel.cu`,
  kernel là template `decodeAttentionGroupedKernel<GQ>`. Hàm khởi chạy
  dùng `switch` trên `h_q / h_kv` để chọn bản phù hợp. Với Metal, trình
  điều khiển biên dịch `kernel.metal` một lần cho mỗi kích thước nhóm,
  dùng macro tiền xử lý `GQ` (một trong hai cách xác định kích thước
  lúc biên dịch theo tài liệu, C6). Mảng có kích thước `GQ` và vòng lặp
  có số lần lặp cố định giúp trình biên dịch giữ các trạng thái trong
  thanh ghi. Cấp mọi mảng đủ tám đầu rồi bỏ qua phần không dùng lúc chạy
  vẫn cho kết quả đúng. Tuy nhiên, bản tham chiếu đầu tiên thử cách này
  và đo được thời gian chậm hơn kernel từng đầu ngay cả khi `g_q = 1`.

**Metal** giữ cùng cấu trúc. `simd_sum` trả điểm số cho mọi lane, nên
mỗi lane phải gọi một lần trên mỗi đầu của nhóm. Max dùng giá trị khởi
tạo hữu hạn (C5), và trình điều khiển kiểm tra SIMD-group rộng 32 lane (C3).

## Những điểm khác với sách

Các điều chỉnh trong README của Lab 20.4 vẫn áp dụng: khởi tạo hữu hạn
`M_INIT` thay cho `NEG_INFINITY`, cây butterfly thay `cub::WarpReduce`,
warp logic 32 lane với chiều rộng 32 cho mọi shuffle và mặt nạ lane đúng
kiểu. “≈ g_q” ở PT 20.13 đếm phần tử 1 byte. Trong FP32, mỗi phần tử K và
V tốn 4 byte, nên cường độ là khoảng `g_q / 2` FLOP/B (0,5 như Lab 20.4
nhân g_q).

## Tệp

- `work/kernel.cu` chứa `decodeAttentionGroupedKernel<GQ>` và
  `launchDecodeAttentionGrouped`. Mã khởi đầu từ kernel tham chiếu từng
  đầu của Lab 20.4, đã là template theo `GQ`. Các TODO đánh dấu những
  phần cần nhóm lại: mảng chia sẻ (1), ánh xạ khối sang đầu (2), trạng thái
  mỗi warp (3), vòng lặp qua khóa (4), phép gộp (5) và phần khởi chạy (6).
- `work/kernel.metal` chứa `decode_attention_grouped` với cùng điểm khởi
  đầu. Trình điều khiển định nghĩa `GQ`. Trong `work/launch.mm`,
  `encodeDecodeAttentionGrouped` đã gắn đối số. Bạn viết kiểm tra kích
  thước và phần điều phối kernel.
- Lời giải tham chiếu của Lab 20.4 được chép vào thư mục bản dựng dưới tên
  mới (`provided/perhead.cmake`). Kernel từng đầu là mốc so sánh. Phần
  nối KV của lab đó dùng trong vòng lặp 16 bước. Kiểm thử đầu tiên chạy
  riêng lời giải tham chiếu để phát hiện lỗi của mã khóa học.
- `main.cpp` chứa trình điều khiển và tham chiếu CPU. Kiểm thử của Lab 20.4
  nằm trong `../shared-g12/decode_test.hpp`.

## Lệnh

- Kiểm thử: chạy `python3 labs/pmpp.py run 20.5 --backend emu` trước, rồi
  dùng `--backend race`. Các warp gộp qua bộ nhớ chia sẻ một lần mỗi đầu.
  Khi thiếu hàng rào, ThreadSanitizer chỉ ra hai dòng mã xung đột. Sau đó
  chạy `python3 labs/pmpp.py run 20.5` trên GPU.
- Đo hiệu năng: `python3 labs/pmpp.py run 20.5 --bench`.

## Bộ kiểm thử kiểm tra gì?

Dùng bộ kiểm thử giải mã của Lab 20.4 trên kernel của bạn. Các cấu hình
`(h_q, h_kv)` là (8, 8), (8, 4), (8, 2), (8, 1) và (6, 2), cho g_q
lần lượt 1, 2, 4, 8 và 3. Mỗi lời gọi có một đến bốn chuỗi, mỗi chuỗi có
độ dài riêng: 1, 2, 31, 33, 100, 1000, 4097 trên GPU, tối đa 33 và thêm
một trường hợp 200 trên `emu`, tối đa 40 trên `race`. Có khóa ngẫu
nhiên và khóa cho max xuất hiện muộn. Các hàng cache kernel không được
đọc chứa NaN. Có dải canh gác sau `out`, lời giải CPU bằng double và
dung sai của Lab 20.4. Sau đó chạy vòng lặp 16 bước, dùng thao tác nối
của Lab 20.4 và kernel của bạn trong cùng một lượt gửi lệnh.

Kiểm thử xác nhận kết quả tính. Kernel vẫn xử lý một đầu truy vấn mỗi khối
có thể đạt khi khởi chạy với lưới `(h_q, batch)`. Dùng phép đo hiệu năng
để đánh giá việc mỗi hàng chỉ đọc một lần.

## Dự đoán trước khi đo

Phép đo dùng `h_q = 32`, đầu rộng 128, `len` = 8192, lô 1 và 4,
`h_kv` = 32, 8, 4 (g_q lần lượt 1, 4, 8). Phép đo chạy luân phiên kernel
từng đầu của Lab 20.4 và kernel của bạn rồi in mili giây và GB/s của cả
hai. GB/s tính trên số byte cache **không lặp**, `2 x len x h_kv x 128 x 4`
mỗi chuỗi, ở cả hai kernel. Số cao hơn nghĩa là đọc xong cùng cache trong
thời gian ngắn hơn. Cột `blocks` là số khối theo cách tổ chức của mỗi
kernel: `batch x h_q` cho bản từng đầu và `batch x h_kv` cho bản theo nhóm.

**Dự đoán `ch20/labs/p-lab5-speedup`.** Trước khi chạy, hãy ghi kernel theo
nhóm của bạn sẽ nhanh gấp bao nhiêu lần kernel từng đầu khi `h_kv = 8`
(g_q = 4), lô 1.

Cân nhắc các yếu tố sau trước khi đo:

- **Số byte yêu cầu đọc.** Kernel từng đầu yêu cầu gấp g_q lần lượng byte
  cache không lặp. Kernel của bạn chỉ yêu cầu mỗi byte một lần. PT 20.13
  cho cường độ tăng khoảng g_q lần.
- **Cache phần cứng.** g_q khối xử lý các đầu cùng nhóm đọc cùng hàng.
  Nếu các khối chạy gần cùng lúc, cache giữa lõi tính toán và DRAM có
  thể phục vụ các lượt đọc lặp. Khi đó số byte đọc ở DRAM nhỏ hơn nhiều
  so với g_q lần. CUDA cho phép khối “chạy theo bất kỳ thứ tự nào”
  (`notes/today/ch04-facts.md`, A5). Đặc tả Apple không nêu thứ tự
  threadgroup (`ch12-facts.md`, C4). Hãy đo để biết các lượt đọc chồng lấp
  đến mức nào.
- **Số khối đang xử lý đồng thời.** Với lô 1 và `h_kv = 8`, kernel theo
  nhóm khởi chạy 8 khối, trong khi kernel từng đầu khởi chạy 32. Để đạt
  băng thông tối đa, cần nhiều yêu cầu đọc đồng thời. Nếu mỗi đầu chỉ có
  một truy vấn và lô nhỏ, ít khối có thể không tạo đủ yêu cầu. Đó là lý do
  Flash-Decoding chia khóa của một đầu cho nhiều khối (A8).

Các số in ra là phép đo trên thiết bị của bạn. Trang bài học đặt tỷ lệ đo
được cạnh hệ số tăng cường độ xấp xỉ g_q theo PT 20.13.

## Mở rộng ngoài sách

- **Chia khóa cho nhiều khối.** Cấp nhiều khối cho mỗi cặp (đầu K/V, chuỗi),
  mỗi khối xử lý một đoạn khóa. Sau đó gộp các bộ (m, D, O~) trong kernel
  thứ hai bằng PT 20.4 và 20.6. Như vậy có thể tăng lại số khối đã giảm
  khi nhóm đầu. Flash-Decoding làm vậy qua `num_splits` trong
  `flash_attn_with_kvcache` (A8). llama.cpp gộp các phần bằng
  `flash_attn_combine_results` (D1). MLX chuyển sang kernel hai lượt với
  GQA từ 4096 khóa (từ 1024 trên các thiết bị lớn hơn, D4).
- **Các thư viện nhận K/V có ít đầu hơn Q.** FlashAttention ánh xạ đầu
  truy vấn sang đầu K/V giống lab này (A8). MLX yêu cầu giữ nguyên K,
  V, không lặp đầu trước để khớp chiều q (D4). Lặp các đầu K/V thành
  tensor có kích thước MHA, như `repeat_kv` trong mã tham chiếu của Meta
  (D3), tốn thêm đúng phần dữ liệu mà lab này giảm được.
