# Lab 6.3 · Tạo xung đột bank rồi loại bỏ bằng đệm

Tham khảo sách §6.4 (trang 139–141) và Bài tập 5 (trang 155), cùng §6.1
(trang 129–130, Hình 6.4) về đổi hướng truy cập qua bộ nhớ chia sẻ.

Ví dụ mục 6.4 xét một warp ghi dọc cột của ô chia sẻ 32 × 32. Mọi lane
vào bank 0, nên phần cứng phục vụ lần lượt. Một cột đệm không dùng làm
mỗi hàng lệch một bank và bỏ xung đột (trang 140). Sách đưa hai khai báo
mảng. Trong lab, bạn viết kernel chuyển vị để thực hiện việc đổi hướng
truy cập, rồi đo lợi ích của đệm trên thiết bị của bạn.

**Phần bạn làm** là viết `tiledTransposeKernel(in, out, rows, cols, pitch)` và
`launchTiledTranspose`. Đầu vào `in` có kích thước hàng × cột, đầu ra `out`
có kích thước cột × hàng. Cả hai lưu theo hàng và hỗ trợ mọi kích thước.

- Dùng một khối `TILE_WIDTH x TILE_WIDTH` mỗi ô. Mảng chia sẻ khai báo sẵn
  có chỗ cho `TILE_WIDTH + 1` từ mỗi hàng. Phần tử (r, c) của ô nằm tại
  `tile[r * pitch + c]`.
- Đọc ô đầu vào theo hàng để luồng lân cận đọc các địa chỉ lân cận
  (gộp truy cập, mục 6.1). Dùng một hàng rào. Ghi ô đầu ra theo hàng,
  nghĩa là từng luồng đọc giá trị từ ô chia sẻ dọc theo cột. Lượt đọc cột
  gây xung đột khi bước hàng là bội số của số bank.
- Kiểm tra biên khi ô không đầy và bảo đảm mọi luồng đều tới hàng rào.
- `pitch` là đối số khi chạy. Chương trình gọi với `pitch = TILE_WIDTH`
  cho bản không đệm và `pitch = TILE_WIDTH + 1` cho bản có đệm. Cùng
  một kernel dùng được cho cả hai.

## Tệp

- Với CUDA, HIP hoặc trình giả lập, sửa `tiledTransposeKernel` và
  `launchTiledTranspose` trong `work/kernel.cu`. Hệ thống biên dịch định
  nghĩa `TILE_WIDTH` là 16 và cũng dựng bản 32 để đo. Hãy dùng hằng đã có.
- Với Metal, sửa `work/kernel.metal` (`tiled_transpose`) và
  `work/launch.mm` (`encodeTiledTranspose`). Metal nhận độ rộng ô khi
  chạy, dùng 16 và dùng 32 nếu pipeline chấp nhận 1024 luồng mỗi threadgroup.
- Giữ nguyên hai công cụ có sẵn trong `provided/bank_probe.cu`,
  `provided/bank_probe.metal`, `provided/copy.cu`, `provided/copy.metal`
  và `provided/bank_probe_launch.mm`.

## Lệnh

- Kiểm thử bằng `python3 labs/pmpp.py run 6.3 --backend emu`, rồi
  `python3 labs/pmpp.py run 6.3`.
- Dùng `python3 labs/pmpp.py run 6.3 --backend race` để kiểm tra tranh chấp.
  Trình giả lập chạy đồng thời các luồng với ThreadSanitizer, chỉ cho ô
  rộng 16. Báo cáo chỉ hai dòng liên quan khi thiếu hoặc đặt sai hàng rào.
  Báo cáo sạch là bằng chứng từ một lần chạy.
- Đo trên GPU bằng `python3 labs/pmpp.py run 6.3 --bench`.

## Kiểm thử

Phép chuyển vị chạy với 1 × 1, 7 × 5, 16 × 16, 17 × 33, 64 × 48, 100 × 1,
1 × 100 và thêm 1000 × 1000, 513 × 2049 trên GPU. Mỗi kích thước thử cả
hai bước hàng. `out` được điền NaN để phát hiện phần tử không được ghi.
Phép chuyển vị chỉ di chuyển dữ liệu, nên chương trình so kết quả chính
xác. Trên trình giả lập, thiếu hàng rào sẽ làm hỏng ít nhất một trong ba
thứ tự luồng. AddressSanitizer dừng ở lượt truy cập ngoài `in` hoặc `out`
và chỉ dòng mã.

Hai bước hàng cho cùng đầu ra nên kiểm thử tính đúng đắn không phân biệt
được. Phép đo có thể cho thấy khác biệt nếu bố cục ảnh hưởng thiết bị.
Trước các bài kiểm thử, chương trình kiểm tra nhanh kernel sao chép và
kernel thăm dò ở bước nhảy 1, nơi giá trị đầu ra đã biết.

## Hai công cụ đo

- **Thăm dò bank.** Một khối đúng một warp, tức `warpSize` lane trên CUDA
  và HIP, hoặc `threadExecutionWidth` của pipeline kernel trên Metal.
  Lane `l` lặp đọc và ghi từ `(l * stride) & 1023` của mảng chia sẻ
  1024 float, theo mảng và chỉ số trong Bài tập 5. Mỗi bước phụ thuộc bước
  trước. Phép đo chạy bước nhảy 1, 2, 4, 7, 8, 12, 16, 24, 31, 32 và 33,
  rồi báo thời gian một lượt truy cập cấp warp (đọc hoặc ghi) và tỷ lệ
  so với bước nhảy 1. Đây là chuỗi truy cập phụ thuộc của một warp.
  Mỗi số đo gồm độ trễ của lượt truy cập và chi phí vòng lặp. Chú thích
  trong `provided/bank_probe.cu` giải thích cách giữ trình biên dịch khỏi
  loại bỏ các lượt truy cập.
- **Sao chép.** Kernel đọc và ghi cùng lượng byte như phép chuyển vị,
  nhưng không có vùng chia sẻ hay bước đổi hướng. Nếu đã gần tốc độ sao
  chép, tối ưu bố cục chuyển vị chỉ còn ít dư địa.

Trình giả lập chạy kernel thăm dò để kiểm tra đầu ra. Nó không mô phỏng
bank hay thời gian.

## Tự làm Bài tập 5 trước

Với bước nhảy 32, 31, 24, 16, 12, 8 và 7, hãy xác định mỗi lane trong
warp 32 lane vào bank nào và có bao nhiêu lane dùng mỗi bank, theo bố
cục 32 bank rộng 4 byte của sách (trang 139). Sau đó tìm quy tắc tính
cho mọi bước nhảy mà không cần liệt kê từng lane. Các dòng số đo có cùng
thứ tự để bạn đối chiếu.

## Dự đoán trước khi đo

1. Thăm dò ở bước nhảy 32 mất thời gian mỗi truy cập gấp bao nhiêu lần
   bước nhảy 1? Mô hình NVIDIA cho 32 lượt so với một. Phép đo còn gồm
   độ trễ và chi phí vòng lặp, nên hãy dự đoán tác động thực sự. AMD và
   Apple có thể khác quy tắc NVIDIA.
2. Dự đoán thời gian chuyển vị ở bước hàng T chia cho thời gian ở T + 1,
   với T = 16 và T = 32. Khi T = 16, tự tính xung đột đọc cột ở bước hàng
   16 và 17. Một warp 32 luồng phủ hai hàng của khối rộng 16.

## Tài liệu của nhà cung cấp

Đối chiếu số đo với `notes/today/ch06-facts.md` và
`notes/today/infra-facts.md`.

- NVIDIA có 32 bank rộng 4 byte. Yêu cầu có xung đột được tách thành đủ
  lượt không xung đột. Đọc cùng một từ 32 bit không xung đột. Ô có đệm
  là ví dụ của NVIDIA (A6, A12, infra A10). Nsight Compute đếm xung đột
  trong `l1tex__data_bank_conflicts_pipe_lsu.sum` (A12).
- AMD có 32 bank (CDNA 1 đến 3) hoặc 64 bank (CDNA 4, RDNA 2 đến 4), mỗi
  bank rộng 4 byte, và phục vụ 16 lane mỗi chu kỳ. Lượt truy cập của
  wavefront 64 lane mất nhiều chu kỳ cả khi không xung đột. Hướng dẫn AMD
  dùng cùng cách đệm 32 × 33 (B4, infra B10). Theo phép tính của bài, với
  64 lane ở bước nhảy 32, các lane 32 đến 63 quay lại các từ của lane 0
  đến 31. AMD mô tả trường hợp nhiều luồng đọc cùng một địa chỉ không gây
  xung đột. Hãy lưu ý điều đó khi đọc dòng số đo này.
- Apple không công bố cấu trúc bank cho bộ nhớ threadgroup (C2, infra
  C13). Hãng khuyên các luồng kề nhau trong nhóm quad truy cập phần tử
  kề nhau và tránh nhiều luồng đọc một địa chỉ. Hãy dùng thăm dò để đo
  trên Metal.

## Đọc kết quả

- `SIMD width` là độ rộng warp kernel thăm dò dùng và nguồn của nó.
- Thăm dò bank in một dòng mỗi bước nhảy với thời gian, nano giây mỗi
  lượt truy cập cấp warp, và tỷ lệ so với bước nhảy 1. Số lượt lặp tăng
  đến khi bước nhảy 1 mất hơn 10 ms.
- Sao chép tăng cạnh ma trận từ 1024 đến khi lâu hơn 5 ms, tối đa 8192,
  và giữ hai ma trận trong một phần tư dung lượng thiết bị báo.
- Chuyển vị in một dòng cho mỗi độ rộng ô và bước hàng, với GB/s tính
  theo 8 byte mỗi phần tử (một đọc và một ghi). `vs copy` là thời gian
  sao chép chia thời gian chuyển vị.
- Với CUDA và HIP, `--bench` cũng chạy bản biên dịch riêng có
  `TILE_WIDTH` bằng 32. Thăm dò và sao chép chỉ đo một lần ở bản 16.

Các số liệu là kết quả đo trên thiết bị của bạn.

## Thử thêm

Phép nhân ma trận lượng tử hóa CUDA của llama.cpp đệm mỗi khối trong bộ
nhớ chia sẻ thêm 16 byte để tránh xung đột bank, và kiểm tra đệm bằng
`static_assert` (tài liệu Chương 6, D1). MLX đệm ô GEMM Metal 16 byte và
sắp ô theo bố cục toán hạng, kết hợp đổi hướng với đệm (D3). Vì sao kernel
chuyển 16 byte mỗi lượt lại đệm 16 byte thay vì một từ?
