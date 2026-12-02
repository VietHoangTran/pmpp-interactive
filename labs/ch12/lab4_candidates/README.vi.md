# Lab 12.4: nén danh sách ứng viên (một phần của mốc M5)

Sách: lọc ổn định (mục 12.5, Hình 12.7 và 12.8, trang 297–298) và biểu quyết
cấp warp với tổng tiền tố nhị phân (mục 12.3, Hình 12.3, trang 292–293). Việc mang
cặp (cột, giá trị), dùng một khối mỗi hàng và áp dụng vào lấy mẫu là phần dự án
bổ sung. Các mã tham chiếu như (C4) và (D2) nằm trong `notes/today/ch12-facts.md`.

Bộ lấy mẫu chỉ giữ một số token (top-k, top-p, min-p) cần danh sách token đạt ngưỡng
ở mỗi hàng logit. Hãy tạo các danh sách đó. Cho tensor logit float32 kích thước
`[rows x cols]`, lưu theo hàng, chiều lô đứng trước, và mỗi hàng có một ngưỡng:

- `launchCompactCandidates(logits, threshold, outIdx, outVal, counts, rows, cols)`
  ghi các cặp (cột, logit) thỏa `logit >= threshold[r]` của mỗi hàng r theo thứ tự
  cột tăng dần vào `outIdx[r * cols + 0 ..)` và `outVal[r * cols + 0 ..)`.
  Ghi số cặp vào `counts[r]`.

Mỗi hàng dùng một khối 256 luồng. Khối duyệt hàng qua các vòng `blockDim.x` cột,
mỗi luồng một cột mỗi vòng, nên mỗi vòng đọc một dải liền nhau với truy cập gộp.
Trong một vòng, mỗi luồng tính vị trí của cặp nó giữ từ ba số: số cặp giữ trong
các vòng trước, số cặp giữ bởi các warp trước ở vòng này, và số cặp giữ bởi các
làn có chỉ số nhỏ hơn trong cùng warp. Số cuối đến từ biểu quyết và tổng tiền tố
nhị phân ở Hình 12.3. Số giữa đến từ quét tổng warp trong bộ nhớ dùng chung.
Số đầu là bộ đếm tích lũy mỗi luồng duy trì. Không dùng phép nguyên tử toàn cục
hay chờ giữa các khối. Có thể gom các cặp của một vòng vào bộ nhớ dùng chung trước
khi ghi như Hình 12.9.

- Sửa `work/kernel.cu` (CUDA, cũng dùng để build cho HIP và các trình giả lập)
  và `work/kernel.metal` cùng `work/launch.mm` (Metal). Giữ nguyên tên.
  Trình chạy gọi `launchCompactCandidates`, kernel Metal là `compact_candidates`
  và hàm mã hóa là `encodeCompactCandidates`.
- Mã cấp sẵn để đối chiếu, giữ nguyên: `provided/rowwise_serial.cu`,
  `rowwise_serial.metal` và `rowwise_serial.mm` (`launchCompactSerial`,
  `compact_serial`, `encodeCompactSerial`). Mỗi luồng xử lý một hàng bằng vòng lặp
  min-p của llama.cpp trên máy chủ (D3).
- Kiểm thử: `python3 labs/pmpp.py run 12.4`. Bắt đầu với `--backend emu`.
- Tìm tranh chấp: `python3 labs/pmpp.py run 12.4 --backend race` (xem mục “Nền tảng race”).
- Đo: `python3 labs/pmpp.py run 12.4 --bench`.

## Vì sao mỗi hàng dùng một khối, không dùng phép nguyên tử?

- **Thứ tự.** Lọc không ổn định trong sách (Hình 12.2 đến 12.6) lấy vị trí đầu ra
  từ bộ đếm nguyên tử. Thứ tự khóa được giữ phụ thuộc luồng nào đến trước (ch09 A3).
  Bộ lấy mẫu duyệt ứng viên theo thứ tự hoặc dùng cột để phân xử đồng hạng cần kết
  quả như nhau mỗi lần. Vì thế lab yêu cầu lọc ổn định: vị trí mỗi cặp là số cặp
  giữ lại đứng trước nó (mục 12.5). PyTorch tránh phép nguyên tử trong `torch.topk`
  vì cùng lý do (D4).
- **Chờ.** Phép lọc ổn định trong sách quét toàn lưới (`gridExclusiveScan`,
  Hình 12.8), trong đó khối chờ các khối đứng trước. CUDA công bố khi nào cách chờ
  này an toàn (A10). AMD không công bố bảo đảm tiến triển giữa các workgroup (B6)
  và Apple cũng vậy với các threadgroup (C4). Dùng một khối mỗi hàng thì không cần
  chờ vì số đếm tích lũy của hàng nằm trong khối. Đây là cấu trúc top-k Metal của
  llama.cpp (mỗi hàng một nhóm luồng, D2) và phù hợp bố cục lô × từ vựng.
- **Tính xác định và tính ổn định.** Top-k Metal của llama.cpp luôn cho cùng một
  thứ tự, nhưng đó là thứ tự ưu tiên làn (lane-major) thay vì thứ tự cột (theo cách
  dự án đọc mã, D2). Ca kiểm thử ở đây yêu cầu thứ tự cột.

## Yêu cầu đầu vào và đầu ra

- `rows >= 1`, `cols >= 1`, với mọi giá trị, kể cả khi không là bội số của 32 hay 256.
- Mọi logit và ngưỡng đều hữu hạn. NaN và vô cực nằm ngoài phạm vi kiểm thử như
  ở mục cuối của lab 10.3.
- Mỗi hàng có `cols` ô trong `outIdx` và `outVal`, đủ khi mọi cột đều đạt ngưỡng.
  Giữ nguyên các ô từ `counts[r]` trở đi vì bên gọi có thể lưu dữ liệu ở đó.
- `outIdx` có kiểu `int`, `outVal` có kiểu `float`, `counts` có kiểu `unsigned int`.

## Chương trình kiểm thử kiểm tra gì?

- Kích thước: 1, 4 và 7 hàng kết hợp với số cột 1, 2, 31, 32, 33, 255, 256, 257,
  1000, 4096, 32000, 50257 và 128256 (ba giá trị cuối cỡ từ vựng). Trình giả lập
  dùng 1 và 3 hàng với tối đa 4099 cột. Nền tảng race dùng 2 hàng với tối đa 1000 cột.
- Logit phân bố đều trong [-12, 12]. Mỗi hàng trong lô có ngưỡng riêng, nên kernel
  đọc ngưỡng nhầm hàng sẽ giữ sai số cặp:
  - ngay trên giá trị lớn nhất của hàng (bỏ tất cả), bằng giá trị lớn nhất (chỉ
    giữ các cực đại), ngay dưới giá trị nhỏ nhất (giữ tất cả);
  - các phân vị tính trên CPU để giữ khoảng 1, 10 và 50 phần trăm;
  - min-p 0.1 tính trên máy chủ như llama.cpp, `max + ln 0.1` (D3);
  - các giá trị đặt đúng bằng ngưỡng ở cặp cột (1, 2), (31, 32), (63, 64),
    (255, 256) và (0, cols - 1). Các cặp nằm ở làn liền nhau, qua ranh giới warp
    32 và 64 làn, qua ranh giới vòng và ở hai đầu. Chúng bắt trường hợp dùng
    `>` thay cho `>=` và lỗi lệch một tại mỗi ranh giới;
  - một hàng chỉ giữ phần tử trong vòng cuối gồm tối đa 256 cột. Ca này bắt vòng
    lặp bỏ qua lượt cuối không đủ cột và trường hợp ghi số đếm từ nhầm vòng.
- Với mỗi hàng: `counts[r]` chính xác, `outIdx[0 .. counts[r])` bằng danh sách
  tăng nghiêm ngặt trên CPU, `outVal` bằng từng bit với logit ở các cột đó, và mọi ô
  từ `counts[r]` trở đi giữ nguyên (chỉ số -1, còn các bit giá trị được kiểm tra
  trên máy chủ). Không ghi quá cuối bất kỳ đầu ra nào.
- Mã cấp sẵn để đối chiếu cũng được kiểm thử, để lỗi trong tệp đó xuất hiện ở đây.

So sánh chính xác, không dùng sai số cho phép. Các lab khác của khóa thường tránh
cách này trên Metal, vì chế độ toán mặc định không tuân IEEE nghiêm ngặt
(ch05-facts C7). Ở đây không làm số học trên giá trị. Ngưỡng tính ở máy chủ, kernel
chỉ so sánh hai số thực hữu hạn rồi chép một số. Các chế độ toán nới lỏng phép toán
và cách xử lý NaN, INF và số 0 có dấu. Theo cách dự án đọc C7, so sánh và sao chép
ở đây không vướng các điểm đó, nên kiểm tra bằng nhau chính xác là phù hợp.

## Nền tảng race

`emu` chạy từng luồng một và không thấy tranh chấp nếu kết quả tình cờ đúng.
`race` chạy các luồng của khối cùng lúc dưới ThreadSanitizer. Ca lab nhắm tới là
khi mảng dùng chung lưu tổng warp của một vòng cũng được tái sử dụng ở vòng kế.
Warp xong sớm có thể ghi tổng mới khi warp chậm hơn vẫn đang cộng tổng vòng này,
nên cần bảo đảm thứ tự giữa hai lượt truy cập. Trên GPU, lỗi đó có thể qua mọi ca
kiểm thử vì nó phụ thuộc lịch chạy. Khi xây lab, lời giải bị bỏ bảo đảm thứ tự vẫn
qua mọi ca `emu`, còn `race` báo lỗi.

## Mốc dự án: mô-đun X1 ghép phần này thế nào?

Lab tạo danh sách ứng viên cho ngưỡng được cung cấp. Bộ lấy mẫu quyết định ngưỡng:

- **Min-p.** Giá trị lớn nhất của hàng `m` từ lab 10.3 cho ngưỡng `m + ln p`.
  Token đạt nếu `exp(logit - m) >= p`, tức xác suất của nó ít nhất bằng p lần
  xác suất lớn nhất. llama.cpp tính trực tiếp `max_logit + logf(p)` trên logit,
  nên không cần softmax để lọc (D3).
- **Top-k.** Ngưỡng là logit lớn thứ k, lấy từ phép chọn (mô-đun X1, mục X1.4:
  chọn theo cơ số, đo đối chiếu với phép sắp xếp ở Chương 14). Mọi phần tử bằng
  ngưỡng đều được giữ theo thứ tự cột, nên `counts[r]` có thể lớn hơn k. Để giữ
  đúng k theo quy tắc “cột nhỏ hơn thắng” của llama.cpp (D1), bỏ số cặp dư có giá
  trị bằng ngưỡng từ cuối danh sách. Các cặp đồng hạng theo thứ tự cột, nên những
  cặp bị bỏ có cột lớn nhất. Không cắt thẳng danh sách tại k vì cặp trên ngưỡng
  có thể đứng sau một cặp đồng hạng.
- **Top-p** (phần dự án bổ sung). Sau khi sắp ứng viên theo logit (Chương 14),
  quét xác suất (Chương 11) để tìm điểm tổng xác suất tích lũy đạt p. Phần giữ lại
  là tiền tố của danh sách đã sắp xếp.
- **Danh sách kèm số đếm và mặt nạ.** Bộ lấy mẫu xây bằng đồ thị tính toán (các bộ
  lấy mẫu backend của llama.cpp, mlx-lm) giữ cả hàng rồi đặt phần tử bị loại thành
  âm vô cực (D3, D6). MLX giải thích rằng hỗ trợ thao tác có kích thước đầu ra phụ
  thuộc dữ liệu đầu vào còn hạn chế (D6). Kernel viết tay có thể trả về danh sách
  và số đếm như lab này.

## Trước khi đo

Ghi hai dự đoán. Bài học hỏi qua `ch12/labs/p-lab4-batch1` và
`ch12/labs/p-lab4-fraction`:

1. Khi có 1 hàng 128.256 cột với tỷ lệ giữ 1%, thời gian bản cấp sẵn dùng một
   luồng mỗi hàng chia cho thời gian bản dùng một khối mỗi hàng bằng bao nhiêu?
2. Khi có 64 hàng, thời gian của bản dùng một khối mỗi hàng ở tỷ lệ giữ 50%
   chia cho thời gian ở tỷ lệ giữ 1% bằng bao nhiêu?

Nhận xét ở mục 10.10 vẫn đúng. Với lô cỡ 1, cách một khối mỗi hàng chỉ dùng một
khối trên GPU chứa được nhiều khối. Hãy xét khi tăng tỷ lệ giữ từ 1% lên 50% thì
số byte ghi hay số vòng thay đổi.

Benchmark đo số hàng 1, 8 và 64 kết hợp với 32.000 và 128.256 cột. Ngưỡng lấy từ
các phân vị trên CPU giữ 0.1, 1, 10 và 50 phần trăm. Đo kernel của bạn (“block”)
và bản đối chiếu (“serial”). Thời gian mỗi lần gọi lấy từ lượt nhanh nhất trong
5 lượt đo, mỗi lượt lặp đến khi kéo dài ít nhất 2 ms. GB/s tính lưu lượng tối
thiểu: 4 byte mỗi logit đọc, 8 byte mỗi cặp giữ được ghi và 4 byte cho số đếm của
mỗi hàng. Số hàng mỗi giây bằng số hàng chia cho thời gian mỗi lần gọi. Mọi kết quả
được kiểm tra trước khi báo số đo. Đây là số đo trên máy bạn.

## NaN và vô cực

Nằm ngoài phạm vi kiểm thử theo lý do trong lab 10.3. Với fast math của Metal,
hành vi của NaN và vô cực không xác định (ch10-facts C3), và Apple mô tả chế độ toán
mặc định theo ba cách (ch05-facts C7). Trên CPU với phép so sánh IEEE, `>=` không
bao giờ giữ logit NaN, và ngưỡng NaN bỏ mọi phần tử. Với fast math, GPU có thể cho
kết quả khác. Logit bị che thành âm vô cực sẽ trở lại ở Chương 20.

## Khả năng chạy trên nhiều nền tảng

- HIP: `kernel.cu` build qua `pmpp/vendors/hip.h`. Biểu quyết dùng
  `__ballot_sync` với mặt nạ có kiểu riêng, rộng 64 bit trên HIP (infra-facts B3).
  Phép đếm bit 1 phải khớp kiểu. `__popc` nhận 32 bit nên trên wavefront rộng
  64 làn chỉ đếm làn 0 đến 31 mà không báo lỗi. `__popcll` đếm cả 64 (B1).
  Mặt nạ các làn có chỉ số nhỏ hơn là `((lane_mask_t)1 << lane) - 1`, tránh
  `1 << lane` vì có hành vi không xác định với làn sau 31 (A3, B1). llama.cpp
  tránh lỗi này bằng cách xóa bản mẫu đếm bit cho mọi kiểu khác (D1). Mã chưa
  được xác minh bằng biên dịch hoặc chạy trên thiết bị AMD.
- `__activemask()` trong nhánh ở Hình 12.3: NVIDIA công bố rằng lệnh không cho
  biết làn nào đi vào nhánh (A1). Header của AMD nói phía họ cho biết được (B1).
  Apple không nêu (C3). Ở đây mọi làn biểu quyết trong luồng điều khiển đồng nhất,
  nơi ba nền tảng thống nhất.
- Metal: `simd_ballot` trả về `simd_vote` 64 bit bất kể độ rộng nhóm SIMD.
  Trên phần cứng ít hơn 64 làn, các bit trên không xác định (C2). Hạng,
  `popcount(vote & lanesBelow)`, không đọc các bit đó, nhưng tính tổng nhóm SIMD
  thì có, nên dùng `simd_sum(keep ? 1u : 0u)` (C1, C2).
  `simd_prefix_exclusive_sum` tính hạng trong một lần gọi (C1).
- Metal: `launch.mm` đọc độ rộng nhóm SIMD từ pipeline (`threadExecutionWidth`),
  kiểm tra 256 luồng chia tròn nhóm SIMD và số nhóm không quá số làn (ch11-facts
  C2, điều kiện để một nhóm SIMD quét các tổng), rồi đặt kích thước mảng tổng
  trong bộ nhớ nhóm luồng từ độ rộng đó, theo bội số của 16 byte (ch05-facts C8).
