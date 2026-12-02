# Lab 11.3 — Tìm lỗi tranh chấp trong phép quét

Sách: tranh chấp mà hàng rào thứ hai của Kogge–Stone ngăn được (mục 11.2, trang
257–258), phụ thuộc thật và phụ thuộc giả (mục 11.3, trang 258–259), phép quét
warp và khối (mục 11.4, Hình 11.8 và 11.9, trang 264), và phép quét gộp việc
chia ô trong thanh ghi (mục 11.6 và 11.7, Hình 11.12 và 11.13, trang 268 và
271). Khóa học chủ động đặt các lỗi trong lab. Các ký hiệu như (D4) dưới đây
trỏ đến `notes/today/ch11-facts.md`.

`work/kernel.cu` và `work/kernel.metal` chứa phép quét theo hàng **loại trừ
phần tử hiện tại**, có cấu trúc như cách llama.cpp, MLX và PyTorch xử lý các
lô hàng (D1, D3, D4). `out[r][j]` là tổng `in[r][0..j-1]`, còn `out[r][0]` là 0.

- Mỗi hàng do một khối xử lý. Khối đi qua hàng theo từng đoạn gồm
  `COARSE_FACTOR * blockDim.x` phần tử (4 phần tử mỗi luồng), mang theo tổng
  các đoạn đã xử lý.
- Mỗi warp đọc phần của nó trong đoạn theo cách hợp nhất vào bộ nhớ dùng chung.
  Sau đó mỗi làn đọc lại 4 phần tử liền nhau và quét nối tiếp trong thanh ghi.
  Trung chuyển qua bộ nhớ dùng chung là cách của sách, dùng cho cả đoạn ở Hình
  11.12 và 11.13. Việc chia trung chuyển theo warp là của khóa học. llama.cpp
  và MLX cho mỗi luồng đọc đoạn của mình trực tiếp (D1, D3).
- Tổng đoạn riêng của các làn được quét bằng vòng shuffle Hình 11.8. Làn cuối
  của mỗi warp ghi tổng warp vào `warpSums_s`. Warp 0 quét các tổng đó (Hình
  11.9). Mọi đoạn dùng lại cùng mảng `warpSums_s`.
- Mỗi làn cộng phần đứng trước đoạn riêng của nó, sau đó warp ghi phần của
  mình theo cách hợp nhất.

Mã biên dịch được và có **ba lỗi độc lập**. Hãy tìm và sửa cả ba.

- Sửa `work/kernel.cu` (`ExclusiveRowScanKernel`), giữ hàm khởi chạy
  `launchExclusiveRowScan(in, out, rows, cols, block)` bên dưới. Sửa
  `work/kernel.metal` (`exclusive_row_scan`). `work/launch.mm`
  (`encodeExclusiveRowScan`) đã đúng. Cả hai kernel có cùng ba lỗi.
- Giữ các chi tiết sau: kiểu của mặt nạ làn và `warpSize` thay cho
  `0xffffffff` và 32 trong sách (HIP từ chối mặt nạ 32 bit và warp AMD có
  thể có 64 làn, B1), kiểm tra biên ngoài mã Hình 11.12 và 11.13, trung
  chuyển riêng phần của từng warp, lấy tổng làn trước bằng shuffle, và
  truyền chỉ số làn vào hàm phụ trợ Metal vì hàm đó không thể đọc thuộc
  tính luồng hay khai báo bộ nhớ nhóm luồng (C2).
- Kiểm thử với `python3 labs/pmpp.py run 11.3 --backend emu`, rồi
  `--backend race`, cuối cùng `python3 labs/pmpp.py run 11.3` cho GPU.

## Bộ kiểm thử kiểm tra gì

- Khối 64 và 256 luồng, với 1 và 3 hàng, mỗi hàng có 1, 33, 1000, 4097
  hoặc 32000 cột. Với 64 luồng, đoạn có 256 phần tử nên 1000 cột thành
  4 đoạn, 32000 cột thành 125. Trình giả lập chạy đến 4097 cột. Backend
  `race` chạy 2 hàng với 1, 33 và 1000 cột, dùng khối 64 luồng.
- Ba loại hàng trộn trong cùng lô để phát hiện đọc nhầm hàng: toàn số 1
  (khi đó `out[r][j] = j`), số nguyên từ -3 đến 3 và giá trị phân bố đều
  trong [-1, 1].
- Hàng toàn 1 và hàng số nguyên được so chính xác. Mọi tổng từng phần là
  số nguyên nhỏ hơn nhiều so với 2^24 nên float biểu diễn chính xác.
  Thứ tự cộng không đổi kết quả, và chênh lệch cho thấy lỗi trong kernel.
- `out[r][0]` phải bằng đúng 0, phần tử trung hòa của phép cộng.
- Đầu ra bắt đầu bằng NaN để phát hiện phần tử bị bỏ ghi. 64 giá trị canh
  gác sau cuối mảng phải giữ nguyên.
- Trên thiết bị, mỗi ca chạy 10 lần với dữ liệu mới. Khi có lỗi, báo cáo
  cho biết số lần khởi chạy cho kết quả sai.

## Dự đoán

Trước khi chạy, hãy đọc `work/kernel.cu` và ghi lại những lỗi phát hiện được.
Với mỗi lỗi, ghi xem GPU sẽ cho thấy giá trị sai hay chỉ trình giả lập phát
hiện được, và vì sao. Trang lab hỏi một con số (`ch11/labs/p-lab3-gpu`):
**Nếu chỉ chạy trên GPU của bạn, bao nhiêu trong ba lỗi sẽ làm kiểm thử thất
bại?** Sau đó chạy `emu`, `race` và GPU, sửa từng lỗi một và điền bảng:

| Lỗi | `emu` | `race` | GPU của bạn |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

## Cách làm

1. Chạy trình giả lập trước: `python3 labs/pmpp.py run 11.3 --backend emu`.
   Nó chạy một luồng đến hàng rào, shuffle hoặc điểm kết thúc, rồi chuyển
   sang luồng tiếp theo, theo ba thứ tự cố định.
2. Sửa một chỗ rồi chạy lại. Kiểu thất bại sẽ thay đổi. So các ca thành
   công và thất bại theo kích thước khối, số đoạn, kiểu hàng và cột đầu tiên
   xuất hiện kết quả sai.
3. Nhận biết dấu hiệu trên trình giả lập:
   - **Bộ nhớ dùng chung chưa ai ghi** chứa các byte `0xCD`, được điền lại
     cho mỗi khối. Đọc dưới dạng float cho giá trị khoảng -4.3e8.
   - **Giá trị đúng bằng gấp đôi kết quả phải có**, hoặc lệch đúng tổng
     đoạn riêng của một luồng, gợi ý lỗi phép tính. Lỗi đó lặp lại bất kể
     thứ tự luồng và backend.
   - Giới hạn của `emu`: nó chỉ giải quyết hàng rào hay shuffle khi không
     còn luồng nào chạy tiếp được. Mọi luồng hoàn thành phần việc đến hàng
     rào hoặc shuffle tiếp theo trước khi có luồng bắt đầu phần sau đó.
     Lỗi chỉ lộ ra khi một warp nhanh đi trước warp chậm cả một chặng sẽ
     bị che ở đây.
4. `python3 labs/pmpp.py run 11.3 --backend race` chạy các luồng giả lập
   thực sự đồng thời dưới ThreadSanitizer. Khi hai luồng chạm cùng vùng
   nhớ mà thiếu thứ tự cần thiết, công cụ báo hai dòng mã dù giá trị đầu ra
   có sai hay không. ThreadSanitizer chỉ báo mỗi cặp dòng một lần trong
   mỗi lần chạy, nên ca sau báo cáo đầu tiên vẫn có thể qua dù lỗi còn đó.
5. Chạy trên GPU với `python3 labs/pmpp.py run 11.3`. Ghi lại lỗi nào lộ ra
   và lỗi nào bị che.

## Đọc bảng kết quả

Đối chiếu kết quả GPU với tài liệu nhà cung cấp để biết thiết bị khác được
phép thực thi theo những cách nào:

- Shuffle-up giữ nguyên giá trị của `delta` làn thấp nhất trên CUDA, HIP
  và Metal (A3, B1, C1). Mỗi làn dùng được giá trị nhận về hay không tùy
  vị trí của làn trong warp.
- Các làn cùng warp: NVIDIA lưu ý luồng có thể phân nhánh và hội tụ lại ở
  cấp nhỏ hơn warp, nên giả định các làn chạy đồng nhịp không hợp lệ.
  Hãng yêu cầu `__syncwarp()` để áp đặt thứ tự bộ nhớ giữa các luồng
  tham gia (`notes/today/ch04-facts.md` A10). AMD mô tả các làn chạy đồng
  nhịp (Chương 4, B5). Apple cung cấp `simdgroup_barrier` làm hàng rào
  thực thi và bộ nhớ (`infra-facts.md` C4). Mã vẫn có tranh chấp dữ liệu
  nếu chỉ tình cờ qua kiểm thử nhờ các làn chạy đồng nhịp.
- Các warp khác nhau chạy độc lập (NVIDIA, Chương 4 A9). Với Apple, nhóm
  SIMD tiến triển độc lập khi không có hàng rào nhóm luồng (hạ tầng C5).
  Một warp đã xử lý xong đoạn có thể tiến tới bất kỳ chỗ nào của đoạn sau.
- Đọc hoặc ghi cùng địa chỉ bộ nhớ khi thiếu hàng rào bộ nhớ hay đồng bộ
  dẫn đến hành vi không xác định (`ch10-facts.md` A1). Ghi sau đọc cũng
  có thể tạo tranh chấp. Hàng rào thứ hai của Hình 11.3 chỉ để áp đặt thứ
  tự đó (trang 257–258). Chú thích trong phép quét MPS của PyTorch cũng nêu
  một hàng rào cần cho các phép quét dài chạy qua nhiều vòng (D4).

Một ca chạy đúng 10 lần trên GPU cho bạn thấy 10 lịch thực thi trên một
thiết bị. Muốn kết luận kernel đúng, cần kiểm tra những lịch khác mà đặc
tả cho phép.

## Sai số cho phép với các hàng phân bố đều

Hàng số nguyên phải khớp chính xác. Hàng phân bố đều được so với
`|got - ref| <= 2 * depth * 2^-24 * (|x_0| + ... + |x_{j-1}|) + 1e-6`,
trong đó `ref` là tổng tính ở độ chính xác double (vòng lặp Hình 11.1 đổi
thành phép quét loại trừ) và `depth = chunks per row + 16`. Đây là dung
sai của lab 11.1 (`1e-6` nhân tổng độ lớn rồi cộng `1e-6` trong một đoạn
tối đa 1024), với thành phần tương đối tăng theo tổng mang sang: khoảng
`2e-6` cho một đoạn và `1.7e-5` cho 125 đoạn.

Giới hạn tăng vì mỗi đầu ra cộng các đầu vào theo một cây, và mỗi phép
cộng có sai số làm tròn tương đối tối đa `2^-24`. Một đầu vào tới kết quả
qua tối đa 3 phép trong đoạn riêng của làn, 6 trong quét warp (độ rộng
tối đa 64), 5 khi quét các tổng warp, một mỗi đoạn trong tổng mang sang
và 3 để ghép các phần, tối đa `chunks + 17`. Phép đầu của đoạn riêng
(`0 + x`) chính xác. Vì vậy sai số xấp xỉ không vượt
`depth * 2^-24` nhân tổng độ lớn. Hệ số 2 chừa dư cho sai số làm tròn
khi tính chính giới hạn. Lỗi trong lab làm kết quả lệch cả giá trị phần
tử, lớn hơn nhiều bậc.

## Tính di động

- HIP: mặt nạ có kiểu riêng cùng `warpSize` cho phép biên dịch
  `kernel.cu` qua `pmpp/vendors/hip.h`. Khi warp rộng 64, khối 64 luồng
  chỉ có một warp. Lỗi số học cần warp thứ hai chỉ lộ ở cấu hình 256
  luồng. Chưa xác minh bằng cách biên dịch hay chạy trên phần cứng AMD.
- Metal: `launch.mm` đọc độ rộng nhóm SIMD từ pipeline
  (`threadExecutionWidth`). Nó từ chối nhóm luồng có số luồng không
  chia hết cho độ rộng đó, hoặc có nhiều nhóm SIMD hơn số làn mỗi nhóm.

Lab 11.6 dùng bản đã sửa để xây dựng kernel top-p.

Lab này không có phép đo hiệu năng.
