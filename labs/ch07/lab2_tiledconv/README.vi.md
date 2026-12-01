# Lab 7.2 — Tích chập chia ô có vùng biên

Bài dựa trên mục 7.5 và 7.6 (tr. 172–179), Hình 7.12 và 7.15.

Tính tích chập hai chiều trên ảnh float rộng `width`, cao `height`, lưu theo
hàng. Dùng bộ lọc `(2r+1) × (2r+1)`, giữ nguyên thứ tự hệ số và coi ô ảo
là 0. Cả hai kernel chia ô đều đọc bộ lọc từ bộ nhớ hằng.

1. **Phần A, viết kernel nạp cả vùng biên** (Hình 7.12). Khối có kích thước
   ô đầu vào, với `IN_TILE_DIM × IN_TILE_DIM` luồng. Mỗi luồng nạp một phần
   tử, ghi 0 cho ô ảo rồi qua một hàng rào. Khi tính, vòng ngoài dày
   `FILTER_RADIUS` luồng không có đầu ra. Các luồng còn lại mỗi luồng tính
   một phần tử trong ô `OUT_TILE_DIM × OUT_TILE_DIM`, với
   `OUT_TILE_DIM = IN_TILE_DIM - 2r`. Viết `convTiledHaloKernel` và
   `launchHalo` để chọn khối và lưới.
2. **Phần B, sửa kernel đọc vùng biên qua cache** (Hình 7.15). Bộ nhớ chia
   sẻ giữ ô cùng kích thước với ô đầu ra. Lượt đọc ra ngoài ô đi qua bộ nhớ
   toàn cục, nơi sách dự đoán các khối lân cận đã đưa dữ liệu vào cache L2.
   `convCachedKernel` biên dịch được nhưng có **hai lỗi**, trong đó một lỗi
   xuất hiện trong sách.

Bán kính là tham số template `template <int FILTER_RADIUS>`, nên số lượt
lặp qua bộ lọc cố định. Một câu lệnh switch có sẵn chọn bản biên dịch theo
bán kính 1 đến 7 mà mã điều phối yêu cầu, giống cách `ssm_conv` của llama.cpp
chọn độ rộng bộ lọc (`notes/today/ch07-facts.md`, D3). `IN_TILE_DIM` và
`TILE_DIM` đều bằng `TILE_WIDTH` của bản dựng.

- Sửa `work/kernel.cu` (phần A gồm `convTiledHaloKernel` và `launchHalo`,
  phần B là `convCachedKernel`), `work/kernel.metal` (`conv_tiled_halo` và
  `conv_tiled_cached`, có cùng hai lỗi) và `work/launch.mm`
  (`encodeConvTiledHalo`). Hai phần bắt đầu tại `// @part halo` và
  `// @part cached`. Giữ nguyên `main.cpp`, `../shared/` và các hàm có
  sẵn sau `// @part provided`.
- Bản dựng định nghĩa `TILE_WIDTH` là 32 mặc định và có thêm bản 8, 16 cho
  benchmark. Metal biên dịch 8, 16 và 32 lúc chạy, truyền `TILE_WIDTH` và
  `FILTER_RADIUS` bằng macro vì hằng hàm không dùng để đặt kích thước mảng
  threadgroup (C3). Chỉ thử kích thước có số luồng `tile × tile` trong giới
  hạn `maxTotalThreadsPerThreadgroup` của pipeline. Mã điều phối báo trường
  hợp bỏ qua và lý do. Trên HIP, khối 32 × 32 có thể bị từ chối (B6) và
  kiểm thử sẽ báo. Dùng `TILE_WIDTH` trong mã.
- Kiểm thử bằng `python3 labs/pmpp.py run 7.2`, bắt đầu với `--backend emu`.
- Đo trên thiết bị thật bằng `python3 labs/pmpp.py run 7.2 --bench`.

## Kiểm thử làm gì?

Cả hai kernel được so với bản CPU dùng ô ảo bằng 0, giữ thứ tự bộ lọc và
cộng dồn kiểu double. Sai số cho phép của mỗi đầu ra tỷ lệ với tổng `|f * x|`
vì Metal mặc định không dùng số học IEEE nghiêm ngặt. Trước mỗi lần chạy,
`P` được điền NaN để phát hiện đầu ra chưa ghi. Khi chạy thiết bị thật, vùng
canh sau `P` phải giữ nguyên.

- Bản `const` có sẵn làm mốc benchmark được thử trên ảnh 33 × 17 với bán
  kính 1 đến 7 (1 đến 3 trên bộ mô phỏng). Bản đó vượt qua ngay từ đầu.
- Ví dụ 7 × 7 trong sách với bộ lọc 5 × 5 (Hình 7.4, r = 2) kiểm tra toàn
  bộ đầu ra, gồm `P[2][2] = 321` và `P[1][0] = 112` (tr. 163–164).
- Dữ liệu và bộ lọc ngẫu nhiên (không đối xứng), với mọi bán kính từ 1 đến
  `min(7, (tile - 2) / 2)` để cạnh ô đầu ra của kernel vùng biên ít nhất là 2.
  GPU thử 1 × 1, 7 × 7, 30 × 30, 33 × 17, 100 × 61, 257 × 129 và
  1000 × 999 (rộng × cao). Bộ mô phỏng thử bán kính 1 đến 3 với 1 × 1,
  7 × 7, 13 × 9, 33 × 17 và 40 × 31. Phần lớn chiều rộng và chiều cao
  không chia hết cho kích thước ô, nên có ô vượt mép phải hoặc mép dưới.

## Phần A, các điểm cần làm đúng

- `threadIdx`, `blockIdx` và thuộc tính vị trí Metal là không dấu. Biểu thức
  `threadIdx.x - FILTER_RADIUS` cũng không dấu. Với luồng 0 và bán kính 2,
  kết quả là một số dương rất lớn thay vì −2. Chép chỉ số sang `int` trước
  khi trừ.
- **Mọi luồng phải tới hàng rào.** Luồng vòng ngoài không tính đầu ra nhưng
  nạp vùng biên mà luồng bên trong sẽ đọc. Đặt điều kiện chặn pha tính sau
  hàng rào và không `return` trước đó. NVIDIA và Apple cho biết hàng rào
  chỉ đợi luồng chưa thoát, và bộ mô phỏng làm theo quy tắc này. Thoát sớm
  có thể chạy tiếp nhưng để lại phần tử vùng biên chưa được nạp
  (`notes/today/ch04-facts.md`, A6 và C3).
- **Ghi 0 vào các ô ảo.** Vòng lặp tính không kiểm tra biên vì các ô ảo đã
  được tạo trước. Phần bộ nhớ chia sẻ chưa ghi giữ giá trị cũ. Bộ mô phỏng
  điền từng byte `0xCD` vào mỗi khối nên lỗi này luôn lộ ra. Trên GPU, giá
  trị chưa khởi tạo có thể tình cờ bằng 0. Hãy thử cả trên `emu`.
- Thiếu hàng rào làm bộ mô phỏng thất bại với cả ba thứ tự chạy. Với thứ tự
  tăng dần, luồng `(r, r)` tính xong trước khi các luồng sau nạp dữ liệu.

## Phần B, sửa lỗi

Dùng cách làm ở Lab 5.4.

1. Chạy `python3 labs/pmpp.py run 7.2 --backend emu` trước. AddressSanitizer
   dừng ở lần truy cập vượt biên đầu tiên và ghi dòng mã. Các ca phía sau
   không chạy. Kiểm thử phần A chạy trước và cho kết quả sai cho đến khi
   bạn viết xong phần A, nhưng không làm dừng toàn bộ lượt chạy.
2. Sửa từng lỗi rồi chạy lại. Quan sát các ca thất bại thay đổi.
3. Chạy trên GPU và ghi lỗi nào hiện ra cùng biểu hiện của nó.

Mỗi lỗi có thể gây thất bại riêng. Một lỗi làm sai gần như khắp ảnh. Lỗi kia
chỉ làm sai đầu ra gần mép phải, trong các ô vượt ra ngoài (không xảy ra với
ô rộng 8 trên ảnh rộng 1000 vì vừa đúng 125 ô). Ở hàng cuối, lỗi đó đọc quá
cuối `N`.

**Còn một điểm mà các ca kiểm thử không phát hiện.** Điều kiện trong ô của mã
khởi đầu lấy từ sách: `threadIdx.x - FILTER_RADIUS + fCol >= 0 && ... < TILE_DIM`.
Vế trái là biểu thức không dấu nên `>= 0` luôn đúng. Kernel tình cờ vẫn đúng
vì tọa độ bên trái ô quay thành số lớn hơn bốn tỷ và vế `< TILE_DIM` loại nó
(`notes/today/ch07-facts.md`, A8, đã đối chiếu bằng biên dịch). Hãy sửa bằng
chỉ số kiểu `int`, vì lần sửa sau có thể bỏ cận trên hoặc thay cận trên rồi
làm kernel sai âm thầm. Clang báo phép so sánh luôn đúng với cờ
`-Wtautological-unsigned-zero-compare`. Bản dựng mặc định không bật cờ này.

## Những điểm khác mã trong sách

- **Hình 7.15, dòng 21.** Lượt đọc bộ nhớ chia sẻ thiếu `- FILTER_RADIUS` dù
  phép kiểm tra liền trước có dùng phép trừ đó (`notes/ch07.md`, phần ghi
  chú về bản PDF).
- **Các phép kiểm tra `>= 0` trên số không dấu** ở Hình 7.15 như trên.
- **`F_c` và `F`.** Hình 7.12 và 7.15 khai báo `F_c` rồi đọc `F`. Lab dùng
  `F_c` xuyên suốt dưới dạng mảng phẳng chứa tối đa 15 × 15 số float. Chỉ số
  là `fRow * (2*FILTER_RADIUS+1) + fCol`. `N_s` có kiểu phần tử, số 0 viết
  `0.0f` và `N` là `const`.
- **Bán kính** là tham số template do switch chọn để có nhiều phiên bản.
- **Mã khởi chạy.** Sách không in mã host. Lab bổ sung `launchHalo` và cung
  cấp `launchCached`. Hình 7.12 dùng khối vuông cạnh `IN_TILE_DIM` và một
  khối mỗi ô đầu ra theo phép tính chỉ số của sách.
- **Ký hiệu hằng ở `kernel.cu`** cùng kernel và lời gọi `cudaMemcpyToSymbol`.
  Khai báo `extern __constant__` ở tệp khác đòi hỏi mã thiết bị có thể định
  vị lại trên CUDA và HIP (A1, B3).

## Thí nghiệm

Khi mọi kiểm thử đạt, ghi hai dự đoán trước khi chạy `--bench`.

1. Công thức mục 7.5 (tr. 176) cho ô đầu vào 32 × 32, bộ lọc 5 × 5
   (`t = 28`, `m = 5`) là 5,42 FLOP/B. Kernel bộ nhớ hằng đọc mọi đầu vào
   từ bộ nhớ toàn cục đạt 0,5 FLOP/B (tr. 171). Vậy kernel chia ô yêu cầu
   lưu lượng toàn cục chỉ bằng khoảng 1/10,8. Trên thiết bị của bạn, nó sẽ
   nhanh hơn bản bộ nhớ hằng bao nhiêu lần?
2. Với ô 32 và r = 2, kernel đọc biên qua cache có nhanh hơn kernel nạp vùng
   biên không? Ghi tỷ lệ GFLOP/s của `tiled_cached` chia cho `tiled_halo`.

Hệ số 10,8 áp dụng cho byte mà kernel yêu cầu. Cache có thể đã phục vụ
nhiều lượt đọc lân cận của kernel bộ nhớ hằng (tr. 168). Khi lưu lượng
giảm, nút thắt có thể chuyển chỗ, nên mức tăng tốc đo được có thể khác
nhiều so với 10,8. Kernel mục 7.6 kỳ vọng lượt đọc vùng biên trúng cache.
Benchmark cho biết kỳ vọng có đúng trên GPU của bạn hay không
(`notes/today/ch07-facts.md`, C4 cho Apple và B5 cho AMD).

`--bench` tăng gấp đôi cạnh ảnh vuông từ 2048 cho đến khi kernel bộ nhớ hằng
có sẵn ở r = 2 mất hơn 50 ms, tối đa 8192 × 8192. `N` và `P` nằm trong
một phần tám dung lượng nhớ thiết bị báo và không quá 2 GiB. Với mỗi chiều
rộng ô (CUDA và HIP dùng bản dựng t8, t16 và mặc định qua
`pmpp.py run 7.2 --bench`; Metal dùng 8, 16 và 32) và r trong {1, 2, 3, 5, 7}
sao cho cạnh ô đầu ra của halo ít nhất là 2, lệnh kiểm tra mỗi kernel trên
ảnh 100 × 61 rồi đo. Lấy lần nhanh nhất trong ít nhất năm lần chạy và lặp
đến khi tổng thời gian khoảng một phần tư giây. Kernel sai kiểm thử được
ghi nhận và bỏ qua khi đo.

- `const` là mốc có sẵn (`../shared/conv_const.*`), theo Hình 7.9. Mỗi luồng
  tính một đầu ra, bộ lọc nằm trong bộ nhớ hằng, bán kính cố định giống hai
  kernel của bạn, và mọi bản dựng dùng khối 16 × 16.
- `out` là cạnh ô đầu ra, bằng `tile - 2r` cho `tiled_halo` và `tile`
  cho `tiled_cached`.
- GFLOP/s tính `2 * m^2` phép toán mỗi đầu ra, kể cả lượt ở ô ảo (tr. 167).
- `x const` là thời gian bản bộ nhớ hằng chia cho thời gian kernel này.
- `model` là FLOP/B theo mục 7.5 cho kernel nạp vùng biên với `t = out`.
  `ratio` là `model` chia 0,5, tức hệ số giảm byte theo công thức. Mục
  7.5 đặt nó cạnh `x const` đo được.
- Trên CUDA và HIP, thời gian của cả ba kernel đều tính lời gọi
  `cudaMemcpyToSymbol` có sẵn để chép bộ lọc, tối đa 900 byte.

Các con số benchmark là phép đo trên thiết bị của bạn.
