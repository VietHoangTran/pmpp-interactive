# Lab 6.5 — Đệm kép với bộ phát hiện tranh chấp

Bài dựa trên mục 6.7 (tr. 146–147), áp dụng cho kernel chia ô ở mục 5.4
(Hình 5.9, tr. 108) mà bạn đã viết ở Lab 5.2.

Hai tệp `work/kernel.cu` và `work/kernel.metal` chứa phép nhân ma trận chia ô
của Lab 5.2 sau khi bỏ hàng rào thứ hai. Mã biên dịch được nhưng cho kết quả sai.
Hãy sửa để mỗi pha chỉ dùng **một hàng rào**. Cấp hai ô cho mỗi toán hạng, luân
phiên giữa hai cặp ô qua các pha và đặt hàng rào duy nhất sau bước nạp. Tính tích
vô hướng xong thì chuyển thẳng sang pha tiếp theo. Như ở Lab 5.2, ma trận vuông
có chiều rộng là bội số của `TILE_WIDTH`.

- Sửa `work/kernel.cu` (hàm `doubleBufferedMatmulKernel`) và `work/kernel.metal`
  (hàm `double_buffered_matmul`). Hai hàm khởi chạy đã đúng từ Lab 5.2:
  `launchDoubleBufferedMatmul` trong `kernel.cu` và `encodeDoubleBufferedMatmul`
  trong `work/launch.mm`. Đệm kép chỉ cần sửa kernel.
- Thư mục `provided/` chứa kernel hai hàng rào của Lab 5.2 cho CUDA và Metal,
  đã đổi tên để dùng làm mốc benchmark. Giữ nguyên các tệp trong thư mục này.
- Cấu hình biên dịch định nghĩa `TILE_WIDTH` là 16 theo mặc định. Benchmark còn
  biên dịch bản 8 và 32 cho CUDA và HIP. Metal dùng 16, và có thể dùng 32 khi
  chạy trên thiết bị hỗ trợ nhóm luồng 32 × 32. Hãy dùng `TILE_WIDTH` trong mã.

## Các bước thực hiện

1. **Trước khi sửa**, chạy mã khởi đầu trên nền tảng `race`:

       python3 labs/pmpp.py run 6.5 --backend race

   Các luồng mô phỏng chạy đồng thời dưới sự giám sát của ThreadSanitizer. Báo cáo
   chỉ ra hai dòng của `work/kernel.cu`: dòng ghi vào ô và dòng nhân–cộng đọc các
   ô. Viết lại bằng lời của bạn luồng nào làm gì, theo thứ tự nào thì báo cáo đó
   có thể xuất hiện, và đây là loại phụ thuộc nào trong hai loại ở mục 6.7.
   `python3 labs/pmpp.py doctor` cho biết trình biên dịch của bạn có dựng được
   nền tảng `race` hay không.
2. Chạy `python3 labs/pmpp.py run 6.5 --backend emu`. Mã khởi đầu vượt qua ở chiều
   rộng 16 và thất bại ở 32 và 64 với cả ba thứ tự chạy luồng. Giải thích trường
   hợp chiều rộng 16 trước khi tiếp tục.
3. Sửa `work/kernel.cu`. Chạy `--backend race` và `--backend emu` cho đến khi cả
   hai không còn báo lỗi.
4. Áp dụng thay đổi tương tự cho `work/kernel.metal`, rồi chạy
   `python3 labs/pmpp.py run 6.5` trên mọi nền tảng bạn có. Trên GPU, mỗi ca chạy
   10 lần với cùng dữ liệu vào, và đầu ra được điền lại bằng NaN trước mỗi lần.
   Nếu có lỗi, báo cáo ghi số lần cho kết quả sai.
5. Trả lời TODO 4 trong chú thích. Vì sao một luồng chạy trước không thể ghi đè
   một ô mà luồng bên cạnh còn đọc, kể cả khi dùng lại cặp ô đó sau hai pha?

Vòng lặp Lab 5.2 ghi trước và đọc sau, nên hàng rào thứ hai bảo vệ phụ thuộc giả
(ghi sau đọc). Vòng lặp minh họa trong sách (tr. 146) đọc trước, nên hàng rào thứ
nhất bảo vệ phụ thuộc này. Sách đổi chỗ hai con trỏ cuối mỗi lượt (tr. 147).
Chọn cặp ô theo số thứ tự pha cũng tạo ra cùng cách luân phiên.

## Những lỗi kiểm thử phát hiện được

Các trường hợp sau đã được kiểm tra riêng trên bộ mô phỏng (giá trị sai với mọi
thứ tự chạy), nền tảng `race` (có báo cáo ThreadSanitizer và kết quả sai) và Metal:

- **Mã khởi đầu** dùng một cặp ô và đã bỏ hàng rào thứ hai. Luồng tính xong tích
  vô hướng nạp dữ liệu pha sau đè lên ô mà luồng bên cạnh chưa đọc xong (ghi sau
  đọc). Bộ mô phỏng phát hiện lỗi từ hai pha trở lên. Khi chỉ có một pha, không
  có pha sau để ghi đè.
- **Dùng hai cặp ô rồi bỏ cả hai hàng rào.** Luồng đọc ô mà luồng bên cạnh chưa
  ghi (đọc sau ghi). Lỗi có thể xảy ra ngay khi chỉ có một pha.
- **Đặt hàng rào sau bước tính tích vô hướng thay vì sau bước nạp.** Vẫn xảy ra
  lỗi đọc sau ghi. Luồng có thể đọc trước khi các luồng bên cạnh nạp xong.
- **Đọc cặp `(ph + 1) & 1` khi tính tích vô hướng.** Đây là cặp mà các pha khác
  nạp. Pha hiện tại phải đọc cặp mà chính nó đã nạp.

Trên GPU, vài lần chạy có thể tình cờ cho kết quả đúng với một số lỗi này.
Các bộ mô phỏng đã phát hiện được chúng.

## Ý nghĩa của một lần chạy sạch

Nền tảng `race` kiểm tra những thứ tự thực sự xảy ra. ThreadSanitizer chỉ báo
mỗi cặp dòng nguồn một lần trong một lượt chạy. Bộ mô phỏng dùng ba thứ tự được
chọn để dễ bộc lộ lỗi. Mười lần khởi chạy trên GPU chỉ thử được mười thứ tự. Dù
kernel vượt qua tất cả, hãy dùng lập luận ở TODO 4 để chứng minh kernel đúng.

## Trước khi đo hiệu năng

    python3 labs/pmpp.py run 6.5 --bench

Lệnh luân phiên đo kernel hai hàng rào có sẵn và kernel của bạn trên cùng các ma
trận, với từng kích thước ô mà nền tảng hỗ trợ. CUDA và HIP biên dịch các chương
trình riêng cho 8, 16 và 32. Metal chạy với 16 và thêm 32 nếu thiết bị hỗ trợ.
Chiều rộng ma trận tăng từ 512 đến tối đa 4096, hoặc dừng khi kernel hai hàng
rào mất hơn 50 ms. Benchmark chỉ chạy trên thiết bị thật.

Ghi dự đoán trước khi đo. **Với T = 16, mỗi pha dùng một hàng rào thay vì hai sẽ
tăng tốc bao nhiêu?** Nêu một con số và lý do. Hãy cân nhắc số hàng rào của một
pha so với T phép nhân–cộng mỗi luồng thực hiện trong pha đó, và chi phí gấp đôi
bộ nhớ chia sẻ mỗi khối. Chương 5 đã cho thấy chi phí bộ nhớ có thể làm giảm mức
chiếm dụng.

Sau đó đối chiếu với mã thực tế. Kernel Metal GEMM của MLX giữ hai hàng rào mỗi
bước K, giống phiên bản ban đầu trong sách (`notes/today/ch06-facts.md`, D3).
Kết quả đo của bạn phản ánh thiết bị và kernel đang thử.

## Ngoài nội dung sách

Các thông tin sau lấy từ `notes/today/ch06-facts.md`.

- Vòng lặp hai bộ đệm chỉ cần hàng rào cấp khối, nên cùng tệp `.cu` có thể biên
  dịch cho HIP (B8). Metal dùng
  `threadgroup_barrier(mem_flags::mem_threadgroup)` một lần mỗi pha (C7).
- Hai cặp ô `float` 32 × 32 cần 16 KiB, gấp đôi Lab 5.2. Mã điều phối đối
  chiếu lượng bộ nhớ kernel cần với giới hạn thiết bị báo. CUDA và HIP dùng
  `sharedMemPerBlock`. Metal đối chiếu bộ nhớ nhóm luồng của pipeline với
  `maxThreadgroupMemoryLength`.
- Tài liệu NVIDIA chủ yếu trình bày đệm kép cùng sao chép bất đồng bộ. Trong lúc
  các luồng tính trên bộ đệm này, ô tiếp theo được nạp vào bộ đệm kia (A16).
  Chương 15 sẽ áp dụng cách đó. Tài liệu AMD ghi nhận sao chép bất đồng bộ vào
  LDS qua hàm nội tại của trình biên dịch cho CDNA 3 và 4 (B8). Metal chưa công
  bố cơ chế tương tự cho bộ nhớ nhóm luồng (C7), nên bài dùng cách nạp đồng bộ
  trên Metal.
