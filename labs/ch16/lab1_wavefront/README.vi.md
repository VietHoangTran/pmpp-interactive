# Lab 16.1 – Mặt sóng chia ô vuông và ô sau biến đổi trượt

Đọc Mục 16.6 (trang 384–389, Hình 16.8 đến 16.12), Mục 16.7 (trang 389–396,
Hình 16.15 đến 16.20) và bài tập trang 386.

Bảng là ma trận điểm Smith-Waterman. Mảng `H` có (L_seq + 1) × (L_seq + 1) phần tử nguyên,
lưu theo hàng, với hàng 0 và cột 0 bằng 0. Dãy `a` ứng với hàng, dãy `b` ứng với cột:

    H[r][q] = max(0, H[r-1][q-1] + s, H[r][q-1] + SW_GAP, H[r-1][q] + SW_GAP)
    s = SW_MATCH if a[r-1] == b[q-1], else SW_MISMATCH

Tệp `sw.h` dùng giá trị ví dụ trong sách (+3, −3 và mức phạt khoảng trống 2, lưu thành −2,
trang 382). Cấu trúc chạy của lab không phụ thuộc các giá trị cụ thể. Mỗi ô cần ô trên, ô trái và
ô chéo trên trái, nên các ô cùng một đường chéo phụ tạo thành mặt sóng. Chúng có thể chạy
đồng thời khi hai đường chéo phụ trước đó đã xong.

Lab cung cấp bản tham chiếu CPU (trong `main.cpp`) và bản cơ sở trong `../shared/`. Bản
cơ sở khởi chạy một lần mỗi đường chéo phụ, một luồng mỗi ô. Mọi đầu vào đọc từ bộ nhớ
toàn cục. Cách này cần 2 L_seq − 1 lượt (trang 384, sách để phần mã làm bài tập). Bạn sẽ
viết hai bản chia ô để giảm số lượt.

## Phần 1 – Ô vuông (Mục 16.6)

Mỗi khối W luồng phụ trách một ô W × W trong bộ nhớ dùng chung. Mỗi *mặt sóng*,
tức một đường chéo phụ của các ô chia, dùng một lượt khởi chạy. Tổng cộng cần
2T − 1 lượt với T = ceil(L_seq / W) ô mỗi cạnh.

- `max4`, `sqLoadN`, `sqLoadW`, `sqLoadNW` theo Hình 16.10 với bước hàng.
  Phần tử (row, col) là `swTile[row * stride + col]`, với `stride = W + pad`.
- `swSquareKernel(H, a, b, L, d, firstRow, stride)` dùng L = L_seq + 1. Hàng của
  ô chia là `firstRow + blockIdx.x`, còn cột bằng `d` trừ hàng. Trong vòng lặp tính,
  chỉ số luồng là hàng bên trong ô. Có 2W − 1 bước. Một luồng chỉ tính nếu phần tử
  nằm cả trong ô chia lẫn trong bảng. Mọi luồng phải qua một lệnh `__syncthreads()`
  sau mỗi bước, đặt bên ngoài điều kiện kiểm tra biên.
- `sqStoreTile` dùng chỉ số luồng làm cột trong ô chia. Mỗi hàng vì vậy được ghi
  thành một đoạn liền nhau trong `H` để hợp nhất truy cập (trang 389).
- `launchSwSquare(H, a, b, Lseq, W, pad)` khởi chạy đúng số ô mỗi mặt sóng (bài tập
  trang 386). Sách luôn khởi chạy T khối rồi cho khối dư thoát. Mỗi khối có W luồng
  và bộ nhớ dùng chung động chứa `W * stride` phần tử nguyên.

## Phần 2 – Ô sau biến đổi trượt (Mục 16.7)

Dịch mỗi hàng của ô sang trái thêm một cột so với hàng phía trên (biến đổi trượt hệ số
m = −1, Hình 16.14). Mỗi bước bên trong ô tính trọn một đường chéo phụ W phần tử.
Một ô chỉ cần W bước so với 2W − 1 trước đó. Mỗi hàng ô chia giờ phải đi sau hàng
trên hai cột ô chia, nên có 3T − 1 mặt sóng và các biên bảng tạo ra ô khuyết.

- `hyInitTile` điền 0 vào ô rồi đồng bộ (Hình 16.19). Phần tử ngoài bảng không được
  tính nhưng vị trí ứng với chúng vẫn có thể được đọc làm láng giềng.
- `hyLoadN`, `hyLoadW`, `hyLoadNW` theo Hình 16.17. Ô chia được lưu dạng vuông,
  phần tử của bước `q_tile` nằm ở cột `q_tile`. Vị trí các láng giềng vì thế đổi.
  Sách suy ra địa chỉ của ô trên và để bạn tự tính hai ô còn lại (trang 394).
- `hyStoreTile` theo Hình 16.18, có tính phần dịch hàng và bỏ qua mọi phần tử ngoài bảng.
- `swHyperKernel` theo Hình 16.16, dùng cùng tham số với kernel ô vuông.
- `launchSwHyper` khởi chạy đúng các ô của từng mặt sóng trong 3T − 1 mặt sóng.

Tính mọi chỉ số bằng `int`. Biểu thức `const int tile_col = d - blockIdx.x` trong
sách trừ các giá trị không dấu và trông chờ phép đổi sang `int` tạo được số âm.
C++17 để trình biên dịch quyết định trường hợp này (`notes/today/ch16-facts.md` A3).

## Metal

Tệp `kernel.metal` có `sw_square` và `sw_hyper`. Ô chia là tham số kernel
`threadgroup int* swTile [[threadgroup(0)]]`, truyền cho các hàm `static inline`
cùng tên với bản CUDA. Hàm trợ giúp MSL không tự khai báo được bộ nhớ nhóm luồng
(ch16-facts C3). Điểm đồng bộ dùng `threadgroup_barrier(mem_flags::mem_threadgroup)`.

Trong `launch.mm`, `encodeSwSquare` và `encodeSwHyper` ghi một lệnh dispatch
mỗi mặt sóng vào encoder được truyền vào. Gọi `setBytes` với `SwParams` của mặt sóng,
rồi gọi `setThreadgroupMemoryLength` với kích thước là bội 16 byte (ch05-facts C8),
cuối cùng gửi các nhóm luồng. Encoder chạy dispatch theo thứ tự và các bộ đệm được theo
dõi xung đột truy cập. Vì thế mỗi mặt sóng thấy kết quả của các mặt sóng trước
(ch02-facts C9). Đây là cách Metal thực hiện đồng bộ giữa các mặt sóng.

## Các tệp

- `work/kernel.cu` gồm các hàm trợ giúp, `swSquareKernel`, `swHyperKernel`,
  `launchSwSquare`, `launchSwHyper`.
- `work/kernel.metal` gồm `sw_square`, `sw_hyper` và các hàm trợ giúp.
- `work/launch.mm` gồm `encodeSwSquare`, `encodeSwHyper`.
- Tệp chỉ đọc gồm `main.cpp` (kiểm thử, phép đo, bản tham chiếu CPU), `sw.h`,
  `CMakeLists.txt`, `../shared/baseline.cu`, `../shared/baseline.metal`,
  `../shared/baseline_launch.mm`.

## Các lệnh

Chạy trình giả lập trước, rồi dùng ThreadSanitizer với các luồng đồng thời, chạy các nền tảng
có sẵn và đo hiệu năng trên thiết bị thật.

    python3 labs/pmpp.py run 16.1 --backend emu     # start here
    python3 labs/pmpp.py run 16.1 --backend race    # threads at the same time, under ThreadSanitizer
    python3 labs/pmpp.py run 16.1                   # every backend found
    python3 labs/pmpp.py run 16.1 --bench           # also benchmark (real devices only)

## Phạm vi kiểm thử

Mọi ô trong bảng, kể cả hàng 0 và cột 0, phải khớp chính xác bản CPU.
Vùng 256 số nguyên cấp ngay sau bảng phải giữ nguyên. Trước mỗi lượt, phần trong bảng
được điền 1234567 để báo ô «chưa được ghi» nếu không luồng nào ghi nó.
Kiểm thử chạy cả hai kernel với pad bằng 0 và 1, cùng bản cơ sở.

| Nền tảng | L_seq | W |
|---|---|---|
| emu | 1, 2, 7, 8, 9, 31, 33, 50 | 3, 4, 5, 8, 16 |
| race | 9, 20 | 4, 8 |
| metal, cuda, hip | 1, 31, 32, 33, 100, 1000, 2049 | 8, 16, 32, 64 |

Trên thiết bị thật, nếu W cần nhiều luồng hay bộ nhớ dùng chung mỗi nhóm hơn giới hạn
thiết bị báo, lab bỏ qua cấu hình đó và hiện thông báo.

Mỗi chiều dài có các cặp dãy sinh ngẫu nhiên từ 4 ký hiệu với ba hạt giống, một cặp
giống nhau, một cặp không có ký hiệu nào khớp nên bảng toàn 0, và một cặp hay khớp ở cột
đầu tiên (`b[0]` là ký hiệu xuất hiện nhiều nhất của `a`). Ca cuối dành cho kernel
biến đổi trượt. Biên trái cắt qua ô chia và một ô ở cột 1 cần đọc vị trí mà không luồng
nào tính. Trình giả lập điền byte `0xCD` vào bộ nhớ dùng chung chưa bị ghi, tạo số nguyên
âm lớn. Phép lấy max với 0 che phần lớn lỗi. Chỉ chỗ ô cột 1 đáng ra lấy điểm khớp cao hơn
mới làm lộ việc thiếu `hyInitTile`. Ca cuối tạo đúng tình huống này. Trên GPU, giá trị
của vị trí chưa ghi không được bảo đảm, nên một số lượt hoặc mọi lượt đều có thể qua dù
còn lỗi. Dùng trình giả lập để kiểm tra trường hợp này. Với ba độ dài lớn nhất, trình giả
lập chỉ thử ba đầu vào (ngẫu nhiên với hạt giống 1, giống nhau, cột đầu), vì phải mô phỏng
mọi điểm đồng bộ của từng luồng.

Từng lỗi sau, khi đưa riêng vào một lời giải đúng, làm bài kiểm thử `emu` thất bại:

- Bỏ điểm đồng bộ trong vòng lặp (một trong hai kernel).
- Dùng `<` thay cho `<=` ở cột cuối của các ô trượt.
- Bỏ lời gọi `hyInitTile`.
- Bỏ `q >= 1` khỏi điều kiện tính của kernel ô trượt.
- `sqLoadNW` thiếu trường hợp `q_tile == 0`.
- Tính thiếu một khối trên mỗi mặt sóng (một trong hai kernel).
- Dùng `stride = W + 1` nhưng chỉ cấp bộ nhớ dùng chung cho `W * W` số nguyên.

Đưa điểm đồng bộ vào trong điều kiện kiểm tra biên cũng gây lỗi ở cả hai kernel, với
cả ba thứ tự luồng. AddressSanitizer dừng và chỉ dòng lỗi khi thiếu `q >= 1`, thiếu
`q_tile == 0` hoặc cấp thiếu bộ nhớ dùng chung. Các lỗi còn lại làm sai ô trong bảng.

## Trước khi đo hiệu năng

Phép đo tăng gấp đôi L_seq từ 1024 tới khi kernel ô vuông với W = 32 mất ít nhất 20 ms
hoặc L_seq đạt 8192. Sau đó đo bản cơ sở và cả hai kernel tại W = 8, 16, 32 và 64 nếu
thiết bị cho phép, với pad bằng 0 và 1. Mỗi dòng ghi số lượt, thời gian tốt nhất và GCUPS
(số lần cập nhật ô mỗi giây chia 1e9). Các dòng cuối ghi ba tỷ lệ bên dưới bằng số đo.
Hãy chạy ít nhất hai lần để xem chênh lệch có lặp lại không. Ghi ba dự đoán trước khi chạy.

1. **Ô vuông ở W = 32 nhanh gấp bao nhiêu lần bản cơ sở?** Số lượt giảm từ
   2 L_seq − 1 còn 2T − 1, và đầu vào láng giềng có thể lấy từ bộ nhớ dùng chung.
   Một mặt sóng có tối đa T ô chia, mỗi ô một khối W luồng. Mỗi bước trong ô chỉ
   tính từ 1 đến W ô nhỏ, trung bình khoảng W/2 (Công thức 16.3).
2. **Thời gian ô trượt chia thời gian ô vuông, cùng W = 32 và chưa đệm.** Số bước
   giảm từ 2W − 1 xuống W và mỗi luồng bận ở mọi bước của ô đầy đủ (Công thức 16.4).
   Số lượt tăng từ 2T − 1 lên 3T − 1, số ô tối đa mỗi mặt sóng giảm từ T xuống
   khoảng T/2 + 1, và xuất hiện thêm ô khuyết ở biên (ch16-facts E2). Mỗi bước
   ghi và đọc dọc một cột lưu, hai luồng liền nhau cách W số nguyên.
3. **Thời gian ô trượt có một từ đệm mỗi hàng chia cho thời gian chưa đệm, ở W = 32.**
   Theo mô hình NVIDIA với 32 bank, mỗi bank 4 byte, cột chưa đệm xung đột 31 đến
   32 chiều ở W = 32. Một từ đệm mỗi hàng loại bỏ xung đột (ch16-facts E1, tính theo
   mô hình này). AMD có 32 hoặc 64 bank tùy kiến trúc (B3). Apple chưa công bố mô hình
   bank cho bộ nhớ nhóm luồng (infra-facts C13), nên kết quả trên Metal đến từ phép đo.

Cuối cùng, dự đoán đệm làm kernel **ô vuông** nhanh hay chậm hơn. Truy cập theo đường chéo
phụ cách W − 1 số nguyên giữa hai luồng liền nhau. Mô hình NVIDIA cho thấy bố cục chưa đệm
không xung đột. Một từ đệm mỗi hàng làm bước thành W, gây xung đột lên tới 32 chiều tại
W = 32 (E1). Sách chỉ thêm đệm cho ô sau biến đổi trượt.

## Các điểm khác với sách

- Mọi phép tính chỉ số dùng `int` như trên.
- Mỗi lượt dùng `firstRow` để khởi chạy đúng số ô trên mặt sóng (bài tập trang 386).
- Đệm thêm một từ mỗi hàng thông qua `stride`. Macro `pad()` trong sách chèn một
  từ sau mỗi `NUM_BANKS` số nguyên. Chỉ khi W bằng số bank thì cách đó mới đệm đúng
  một từ mỗi hàng. Với W = 64 trên NVIDIA, macro để lại xung đột 2 chiều, còn đệm một
  từ mỗi hàng xử lý được (`notes/ch16.md`, phần các điểm chưa rõ trong bản PDF,
  ch16-facts E1).
- Bản ghi ô trượt kiểm tra `q >= 1`. Hình 16.18 chỉ kiểm tra `q < L` với `L`
  không dấu, nên `q` âm thành số dương lớn và bị loại. Với `L` kiểu `int`,
  phép ghi sẽ tràn sang hàng trên.
- Dùng một hằng số phạt khoảng trống. Sách dùng hai tên cùng giá trị và đổi cách ghép tên
  giữa Công thức 16.2 với Hình 16.6 và kernel (`notes/ch16.md`, phần các điểm chưa rõ
  trong bản PDF). Khi hai giá trị bằng nhau, kết quả giữ nguyên.
- Mã trong sách thiếu định nghĩa `MATCH`, `MISMATCH`, `DELETION`, `INSERTION` và
  kiểu dãy `T`. Lab dùng hằng số trong `sw.h` và kiểu `int`.

## Ngoài nội dung sách

- Bài tập 6 thay `max4` bằng intrinsic DPX `__vimax3_s32_relu(nw + s, w + gap,
  n + gap)`, cho cùng giá trị với mọi đầu vào. Hàm chỉ có trên CUDA. Bảng tính năng NVIDIA
  liệt kê phần cứng thực hiện trực tiếp ở năng lực tính toán 9.0 và 10.x và dùng nhiều lệnh
  trên kiến trúc khác. Mã nguồn CCCL của NVIDIA ghi nhận lỗi biên dịch chuỗi lệnh phụ thuộc
  trước CUDA 13.4 (ch16-facts A2). HIP chưa có hàm DPX (B2). Dạng gần nhất trên Metal
  là `max(max3(a, b, c), 0)` (Metal 2.1 trở đi, C2). Lab chưa kiểm thử biến thể này.
  Nếu thử, giữ `max4` làm đường dự phòng và đối chiếu kết quả hai cách.
