# Lab 7.1 — Ba cách lưu và truyền bộ lọc hằng

Bài dựa trên mục 7.2 đến 7.4 (tr. 164–172), gồm Hình 7.7 (tr. 166), Hình 7.9
(tr. 170) và phương án truyền theo giá trị ở tr. 172.

Kernel tích chập cơ bản đọc một trọng số bộ lọc và một phần tử đầu vào từ bộ
nhớ toàn cục cho mỗi phép nhân–cộng, nên mô hình sách cho 0,25 FLOP/B (tr. 167).
Mọi luồng đọc cùng các trọng số theo cùng thứ tự. Mục 7.4 đưa bộ lọc vào bộ
nhớ hằng, để cache hằng trả cùng giá trị cho các lane trong warp đọc chung
địa chỉ. Cường độ mô hình tăng gấp đôi lên 0,5 FLOP/B (tr. 171). Cách thứ ba
gom trọng số vào một struct và truyền theo giá trị khi khởi chạy (tr. 172).
Hãy viết cả ba bản và đo xem tốc độ trên thiết bị của bạn tăng bao nhiêu.

**Phần bạn thực hiện** gồm ba kernel và các hàm khởi chạy. Cả ba phải cho cùng
kết quả: mỗi luồng tính một đầu ra, điền 0 cho ô ảo, giữ nguyên thứ tự bộ lọc
theo công thức sách (tr. 162), nhận bán kính từ 0 đến 7 lúc chạy và chặn các
luồng vượt mép ảnh. PyTorch `F.conv2d(x, w, padding=r)` cho cùng kết quả.

1. Viết `convBasicKernel` và `launchConvBasic(N, F, P, r, width, height)` theo
   Hình 7.7, với `F` là con trỏ thiết bị. Bản in dùng chỉ số hai chiều trên
   hai con trỏ `F` và `P`, nên không biên dịch được. Chuyển cả hai sang chỉ
   số phẳng. Thêm kiểm tra biên đầu ra để kernel đúng cả khi lưới rộng hơn ảnh.
2. Viết `F_c`, `convConstKernel` và
   `launchConvConst(N, F_h, P, r, width, height)` theo Hình 7.9. Khai báo
   `F_c` là mảng phẳng trong bộ nhớ hằng, đủ chỗ cho bộ lọc lớn nhất. Bộ lọc
   `F_h` nằm trong bộ nhớ host. Hàm bao chép `(2r+1)^2` trọng số vào `F_c`
   bằng `cudaMemcpyToSymbol` rồi khởi chạy kernel.
3. Viết `convByValueKernel` và `launchConvByValue(N, F_h, P, r, width, height)`
   theo phương án ở tr. 172. Điền dữ liệu vào `struct Filter` 904 byte có
   sẵn trên host rồi truyền theo giá trị dưới dạng đối số `const Filter`.

Giữ khai báo `__constant__`, kernel và lời gọi sao chép trong `kernel.cu`.
Sách nêu rằng kernel ở tệp khác cần khai báo `extern` (tr. 169). Trong chế
độ biên dịch toàn chương trình mặc định của nvcc, cách đó gây lỗi nếu chưa
biên dịch mọi phần bằng `-rdc=true` (HIP dùng `-fgpu-rdc`). CUDA còn có từ
khóa `__grid_constant__` cho tham số kiểu struct. Bài dùng cú pháp thường
vì chưa tìm thấy mô tả tương ứng trong tài liệu HIP.

Trên Metal, mảng `constant` ở phạm vi chương trình phải được khởi tạo trong
mã shader. Ba cách trên trở thành ba dạng đối số kernel.

| Bản | CUDA | Metal |
|---|---|---|
| Cơ bản | `const float* F` | `device const float* F`, bộ đệm |
| Hằng | `__constant__ float F_c[...]` và `cudaMemcpyToSymbol` | `constant float* F`, bộ đệm trong vùng địa chỉ hằng |
| Theo giá trị | `const Filter f`, truyền theo giá trị | `constant Filter& f`, nhận dữ liệu qua `setBytes` (dưới 4 KB) |

## Tệp cần sửa

- `work/kernel.cu` dùng cho CUDA, HIP và bộ mô phỏng. Cấu hình biên dịch đặt
  `TILE_WIDTH` là 16. Khối có `TILE_WIDTH × TILE_WIDTH` luồng. Dùng hằng này
  trong mã.
- `work/kernel.metal` gồm `conv_basic`, `conv_const` và `conv_by_value`.
  `work/launch.mm` gồm `encodeConvBasic`, `encodeConvConst` và
  `encodeConvByValue`. Mã điều phối truyền 16 qua đối số `tileWidth`.
- Giữ các dòng `// @part basic`, `// @part const` và `// @part byvalue`.
  Bài học dùng chúng để hiển thị từng phần.
- `main.cpp` chứa kiểm thử, bản CPU tham chiếu và benchmark.

## Lệnh thực hành

- Kiểm thử trước bằng `python3 labs/pmpp.py run 7.1 --backend emu`, sau đó
  chạy `python3 labs/pmpp.py run 7.1` trên những nền tảng có sẵn.
- Đo trên thiết bị thật bằng `python3 labs/pmpp.py run 7.1 --bench`.
- Khôi phục mã khởi đầu bằng `python3 labs/pmpp.py reset 7.1 --yes` khi muốn
  làm lại từ đầu.

## Kiểm thử làm gì?

Mỗi kernel đều được thử với:

- Ảnh 7 × 7 và bộ lọc 5 × 5 của sách (Hình 7.4). Hai đầu ra tính trong sách
  là `P[2][2]` = 321 và `P[1][0]` = 112 (tr. 163–164). Mọi đầu ra khác
  phải khớp với bản tham chiếu.
- Ảnh và bộ lọc ngẫu nhiên ở bán kính 0, 1, 2, 3 và 7. GPU chạy kích thước
  1 × 1, 5 × 9, 16 × 16, 33 × 17, 100 × 61 và 257 × 129 (rộng × cao).
  Bộ mô phỏng chạy 1 × 1, 5 × 9, 7 × 7 và 33 × 17. Bộ lọc ngẫu nhiên không
  đối xứng, nên lật bộ lọc hoặc đọc `F[fCol][fRow]` sẽ sai dù vượt qua ví
  dụ đối xứng của sách. Với bán kính 7 trên ảnh 5 × 9, phần lớn lượt đọc
  rơi vào ô ảo.

`P` được điền NaN trước để phát hiện đầu ra chưa ghi. Bản CPU tính tích chập
trực tiếp với tổng kiểu double. Sai số cho phép của từng đầu ra tỷ lệ với tổng
`|f * x|` qua các hệ số, vì Metal mặc định không dùng số học IEEE nghiêm ngặt.

Trên bộ mô phỏng, AddressSanitizer chỉ rõ dòng đọc ngoài `N` khi thiếu kiểm
tra ô ảo hoặc dòng ghi ngoài `P` khi thiếu kiểm tra biên đầu ra. Trên GPU,
các lỗi tương tự có thể chỉ biểu hiện qua kết quả sai.

## Dự đoán trước khi đo

1. Với r = 2 và bộ lọc 5 × 5, bạn dự đoán kernel bộ nhớ hằng nhanh gấp bao
   nhiêu lần bản cơ bản trên thiết bị của mình? Mô hình tăng từ 0,25 lên
   0,5 FLOP/B, tức gấp hai. Điều đó chỉ chuyển thành gấp hai tốc độ khi
   cả hai đều bị giới hạn bởi băng thông và các lượt đọc khác không được
   cache phục vụ. Mô hình tính mỗi lượt đọc `N` vào DRAM, dù các luồng kề
   nhau đọc gần như cùng phần tử (tr. 168).
2. Trên Metal, bản struct qua `setBytes` có nhanh hơn bộ đệm hằng không?
   Apple chưa công bố cache hằng. Trong một bài nói năm 2016, Apple mô tả
   vùng địa chỉ `constant` cho dữ liệu chỉ đọc tái sử dụng nhiều. Trình
   biên dịch có thể nạp trước vào thanh ghi dữ liệu đọc trong phạm vi biết
   trước, như struct cỡ cố định truyền qua tham chiếu. Bài nói về GPU iPhone
   thời điểm đó, và tài liệu không cho biết Mac của bạn có làm tương tự không.

## Đọc kết quả benchmark

Với mỗi bán kính 1, 2, 3, 5 và 7, ảnh tăng từ 2048 × 2048 đến khi bản cơ bản
mất hơn 50 ms, tối đa 8192 × 8192 và trong một phần tư dung lượng nhớ do thiết
bị báo. Cả ba kernel sau đó chạy trên cùng ảnh và cùng bộ lọc ngẫu nhiên.
Benchmark giữ kết quả tốt nhất trong số lần chạy `--reps` (mặc định 5). Mỗi
dòng báo thời gian, GFLOP/s, mức tăng tốc so với bản cơ bản và cường độ theo
mô hình sách. GFLOP/s tính `2 × width × height × m²` phép toán mỗi lần với
`m = 2r + 1`, kể cả lượt rơi vào ô ảo như sách tính (tr. 167).

Trên Metal, dòng đầu báo `threadExecutionWidth` và
`maxTotalThreadsPerThreadgroup` của pipeline `conv_const`.

Để tính trần mô hình, dùng băng thông Lab 5.1 đo trên cùng thiết bị. Nhân băng
thông với 0,25 cho bản cơ bản và 0,5 cho hai bản còn lại để ra GFLOP/s. Nếu
kernel vượt xa trần tính được, một phần lượt đọc được phục vụ mà không tới
DRAM. Hãy dùng số đo trên thiết bị của mình để đối chiếu giả định.

## Tùy chọn trên CUDA, tìm vị trí của bộ lọc

`-Xptxas=-v` yêu cầu ptxas liệt kê số thanh ghi, bộ nhớ chia sẻ và bộ nhớ
hằng mỗi kernel dùng, theo CUDA Best Practices Guide.

```sh
nvcc -c -Xptxas=-v -DTILE_WIDTH=16 labs/ch07/lab1_constconv/work/kernel.cu -o /dev/null
```

Tìm 900 byte của `F_c` ở `convConstKernel` và xem phần nào của `Filter`
904 byte xuất hiện ở `convByValueKernel`. NVIDIA mô tả tham số kernel đi
qua bộ nhớ hằng. Từ CUDA 12.1, giới hạn là 32.764 byte trên GPU Volta trở
lên. Ghi chú gốc chưa chạy lệnh này do máy đó không có bộ công cụ CUDA.

## Tài liệu của nhà cung cấp

Đối chiếu với số đo của bạn và `notes/today/ch07-facts.md`.

- NVIDIA lưu đệm bộ nhớ hằng. Nếu mọi lane trong warp đọc cùng địa chỉ,
  tốc độ có thể tương đương truy cập thanh ghi. Các địa chỉ khác nhau trong
  một warp được phục vụ lần lượt (A3). Chỉ số lọc giống nhau ở mọi luồng nên
  rất phù hợp. Tham số kernel đi qua bộ nhớ hằng (A4).
- AMD giữ cú pháp `__constant__` và ánh xạ `cudaMemcpyToSymbol` thành
  `hipMemcpyToSymbol` lúc biên dịch. Cache vô hướng hỗ trợ khi các lane
  trong wavefront đọc cùng địa chỉ. Các tài liệu đã đối chiếu không nêu
  kích thước bộ nhớ hằng hay giới hạn đối số kernel (B1, B2).
- Apple chưa công bố quy tắc cache hằng hoặc giới hạn kích thước bộ đệm
  hằng. `setBytes` nhận dữ liệu dưới 4 KB (C1, C2).

## Các thay đổi so với mã trong sách

- Hình 7.7 dùng hai chỉ số với `float* F` và `float* P` và thiếu kiểu
  của `inRow`, `inCol`. Lab sửa các dòng đó và thêm kiểm tra biên đầu ra.
- Hình 7.9 khai báo `F[2*FILTER_RADIUS+1][2*FILTER_RADIUS+1]` với bán kính
  cố định lúc biên dịch. Lab dùng `F_c` phẳng đủ chỗ cho bán kính 7, nên
  một bản biên dịch phục vụ mọi bán kính.
- Sách mô tả `cudaMemcpyToSymbol` như lời báo cho môi trường chạy rằng
  dữ liệu không đổi trong kernel. Theo NVIDIA, đây là lệnh sao chép tới
  ký hiệu thiết bị. Chính `__constant__` làm `F_c` chỉ đọc trong kernel (A2).

## Đọc thêm mã thực tế

`conv2d_kernel` của llama.cpp trên CUDA nhận các kích thước bằng đối số
`const conv_params`. Kernel Metal nhận tham chiếu tới struct `constant`
có dữ liệu do `setBytes` truyền vào. Mã CUDA của llama.cpp và các kernel
CUDA gốc của PyTorch không dùng `__constant__`. llama.cpp đặt bảng tra
lượng tử hóa trong bộ nhớ toàn cục trên CUDA và vùng `constant` trên Metal
(D4). Các luồng tra bảng theo giá trị lượng tử riêng. Dựa trên quy tắc cache
hằng của NVIDIA và AMD, hãy giải thích vì sao kiểu tra này kém phù hợp hơn
đọc chung hệ số bộ lọc.
