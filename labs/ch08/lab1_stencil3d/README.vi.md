# Lab 8.1 — Stencil 3D cơ bản và stencil tiến dọc z bằng thanh ghi

Trong sách, xem mục 8.2 đến 8.6 (trang 187–198), Hình 8.6, Hình 8.12 và bài tập 1b
(trang 198). Lab cung cấp hai kernel để so sánh, tương ứng với Hình 8.8 và 8.10.

Mỗi lượt quét dùng stencil 7 điểm trên lưới N × N × N gồm các số float, lưu theo hàng
với x thay đổi nhanh nhất. Mỗi điểm trong lòng lưới của `out` nhận tổng có trọng số
của điểm tương ứng trong `in` và sáu điểm lân cận dọc theo x, y, z. Điểm biên giữ giá
trị đầu vào. Trình chạy chép `in` sang `out` trước mỗi lần gọi kernel, còn kernel của
bạn chỉ ghi các điểm trong lòng lưới. Xem trọng số và vị trí tương ứng trong `stencil.h`.

Viết hai kernel bằng CUDA và Metal.

1. **Cơ bản** (Hình 8.6). Viết `stencilBasicKernel` và `launchStencilBasic`. Giao
   mỗi điểm lưới cho một luồng, đọc mọi toán hạng từ bộ nhớ toàn cục và dùng khối
   8 × 8 × 8 (bài tập 1b).
2. **Chia ô bằng thanh ghi** (Hình 8.12). Viết `stencilRegTiledKernel` và
   `launchStencilRegTiled`. Khối gồm TILE_WIDTH × TILE_WIDTH luồng, tương ứng một mặt
   phẳng x-y của ô đầu vào. Khối tiến dọc z qua `depth` mặt đầu ra, bắt đầu từ
   `blockIdx.z * depth`. Mỗi luồng giữ giá trị trước, hiện tại và kế tiếp của chính
   mình trong thanh ghi. Mặt hiện tại cũng có một bản sao trong mảng chia sẻ vì các
   luồng lân cận đọc nó. Lưới có `ceil(N / (TILE_WIDTH - 2))` khối theo mỗi trục x,
   y và `ceil(N / depth)` khối theo z.

- Sửa `work/kernel.cu` (cả hai kernel và hai hàm gọi), `work/kernel.metal`
  (`stencil_basic`, `stencil_regtile`) và `work/launch.mm` (`encodeStencilBasic`,
  `encodeStencilRegTiled`). Giữ nguyên `stencil.h`, `main.cpp` và `../shared/`.
- Bản dựng định nghĩa `TILE_WIDTH` mặc định là 32. Phép đo còn dùng bản dựng cạnh
  16 và 8. Metal biên dịch các cạnh 8, 16, 32 lúc chạy. Cấu hình 32 chỉ được kiểm
  thử nếu `maxTotalThreadsPerThreadgroup` của pipeline đạt ít nhất 1024. Nếu thấp
  hơn, trình chạy in giới hạn và báo bỏ qua T = 32. Hãy dùng `TILE_WIDTH` trong mã.
- Kiểm thử bằng `python3 labs/pmpp.py run 8.1`. Bắt đầu với `--backend emu`. Trình
  giả lập cần vài phút cho lab này. Với N = 63, mỗi lần gọi có vài trăm nghìn luồng
  chạy lần lượt theo ba thứ tự. Nó thử lưới nhỏ trước, nên hãy sửa các lỗi thấy ở
  N = 3, 4 và 5 trước khi chờ N = 63.
- Kiểm tra tranh chấp bằng `python3 labs/pmpp.py run 8.1 --backend race`. Các luồng
  trong khối chạy đồng thời dưới ThreadSanitizer (N = 3, 4, 5 và 34, T = 32). Kernel
  của bạn dùng chung `inCurr_s` và bảo vệ nó bằng hai hàng rào. Nếu thiếu hoặc đặt
  sai hàng rào, báo cáo chỉ hai dòng mã có lượt truy cập chưa được đồng bộ, ngay
  cả khi lần chạy tình cờ trả số đúng. Lần chạy sạch cung cấp bằng chứng từ các
  trường hợp đã thử.
- Đo bằng `python3 labs/pmpp.py run 8.1 --bench` trên thiết bị thật.

## Những điểm khác với mã in trong sách

- **c3 và c4.** Hình 8.6 và 8.8 nhân điểm y−1 với c3 và điểm y+1 với c4. Hình 8.10
  và 8.12 in ngược lại. Lab dùng cách ghép đầu tiên ở mọi kernel (`stencil.h`).
  Bảy trọng số trong bộ kiểm thử đều khác nhau, nên cách ghép trong Hình 8.12 sẽ
  không qua kiểm thử.
- **`inNext_s`.** Dòng cuối trong Hình 8.12 ghi `inNext_s` vào mặt phẳng chia sẻ.
  Trong kernel đó, giá trị cần ghi là thanh ghi `inNext`.
- **Độ sâu dải.** Dải trong sách sâu `OUT_TILE_DIM` mặt phẳng. Ở đây độ sâu là đối
  số `depth` để phép đo so sánh được các dải khác nhau. Khi
  `depth = TILE_WIDTH - 2`, kernel của bạn trùng cấu hình sách.
- `in` có kiểu `const` và bảy trọng số được gom thành một đối số truyền theo giá
  trị. Đoạn mã in trong sách dùng `c0` đến `c6` mà không khai báo.

## Giữ mọi luồng đến hai hàng rào

Mọi luồng trong khối phải đến cả hai hàng rào ở mỗi lần lặp theo z. Luồng nằm ở
rìa khối hoặc trên biên lưới không tính đầu ra, nhưng vẫn nạp phần tử vành biên
cho các luồng lân cận đọc. Đặt điều kiện quanh lượt nạp và lượt ghi. Tránh
`return` trước các hàng rào trong vòng lặp.

Trình giả lập không báo chỉ vì có luồng thoát sớm. Hướng dẫn NVIDIA cho biết
hàng rào đợi mọi luồng chưa thoát. Apple cũng nêu quy tắc này cho Apple silicon,
và trình giả lập mô phỏng đúng quy tắc đó. Nó phát hiện hậu quả, chẳng hạn một
giá trị vành biên bị thiếu vì luồng phụ trách đã thoát. AMD chưa công bố cách xử
lý này. Quy tắc dùng được trên các backend là cho mọi luồng trong khối thực thi
mọi hàng rào (`notes/today/ch04-facts.md`, A6 và C3).

## Đọc báo lỗi

- *Những điểm đó vẫn giữ đầu vào vì chưa có lượt ghi.* Kernel không ghi các điểm
  trong lòng lưới này, hoặc kernel chưa được chạy.
- *N điểm biên bị thay đổi.* Một lượt ghi đã ra ngoài phần trong, thường do thiếu
  điều kiện kiểm tra hoặc kiểm tra sai.
- *Kernel ghi quá cuối `out`.* Trình chạy đặt vùng canh gác sau `out` và kiểm tra
  vùng này sau mỗi lần gọi kernel.
- Trên trình giả lập, thiếu hàng rào thường làm sai giá trị trong hầu hết trường
  hợp ở cả ba thứ tự luồng. Một thứ tự thuận lợi có thể che lỗi trên lưới nhỏ, nên
  hãy đọc cả ba kết quả. AddressSanitizer dừng ở lượt đọc hoặc ghi vượt biên đầu
  tiên và chỉ dòng mã, chẳng hạn nạp mặt `i + 1` khi nó đã vượt lưới. Các kiểm thử
  phía sau lần dừng đó chưa chạy.

## Thí nghiệm

Thực hiện sau khi mọi kiểm thử đã qua. Trước khi chạy `--bench`, hãy ghi ba dự đoán.

1. Theo mô hình sách, kernel cơ bản yêu cầu 32 byte mỗi đầu ra (bảy lượt nạp 4 byte
   và một lượt ghi), tương ứng 0,41 FLOP/B (trang 189). Với T = 32 và dải 30 mặt
   phẳng như trong sách, kernel chia ô bằng thanh ghi nạp 32 × 32 × 32 phần tử
   và ghi 30 × 30 × 30 phần tử mỗi khối, tương ứng 1,47 FLOP/B. Trang 195 in 1,52.
   Con số 1,52 là giới hạn khi dải sâu vô hạn, chỉ còn vành biên trong x-y. Đây là
   cách tính của khóa học vì sách không ghi cách đếm (`notes/today/ch08-facts.md`,
   E2). Các dải sâu hơn bên dưới giúp kiểm tra giới hạn đó. **Số byte giảm khoảng
   3,6 lần.** Bạn dự đoán kernel sẽ nhanh gấp bao nhiêu lần trên GPU của mình?
2. Kernel có sẵn dùng ba mặt phẳng chia sẻ (Hình 8.10) truyền cùng lượng dữ liệu
   toàn cục với kernel của bạn (trang 198). Kernel của bạn chuyển hai mặt sang
   thanh ghi. Bạn dự đoán nó nhanh gấp bao nhiêu lần?
3. Độ sâu nào sẽ nhanh nhất: T − 2 theo sách, 8, 16, 64 hay một dải cho cả cột?

Như ở Chương 5, cache đã phục vụ nhiều lượt đọc điểm lân cận của kernel cơ bản.
Hệ số của mô hình cho biết lượng dữ liệu kernel yêu cầu giảm bao nhiêu. Mức tăng
tốc đo được có thể thấp hơn ở nơi cache đã phục vụ các lượt đọc đó. Hệ số 3,6
áp dụng cho số byte được yêu cầu.

Với `--bench`, trình chạy tăng N đến khi kernel cơ bản chạy đủ lâu để đo. Tổng
dung lượng `in` và `out` không vượt 2 GiB hoặc một phần tám bộ nhớ mà thiết bị
báo, tùy mức nào thấp hơn. Trình chạy đo mọi kernel trên cùng lưới, lấy lần
nhanh nhất trong ít nhất 5 lượt và lặp đến khi tổng thời gian khoảng một phần
tư giây, vì thời gian từng lượt quét ngắn có thể dao động nhiều. Sau đó, kết quả
được đối chiếu với CPU. Chỉ kernel có đầu ra đúng mới được tính thời gian. Mỗi
dòng ghi mili giây, số điểm trong lòng lưới mỗi giây và “GB/s at 8 B/point”.
Chỉ số này giả định một lượt nạp và một lượt ghi 4 byte mỗi điểm theo mức lý
tưởng 13/8 FLOP/B. Lượng dữ liệu thực tế kernel yêu cầu có thể khác. Hệ số tăng
tốc lấy kernel cơ bản làm mốc, và với kernel dùng thanh ghi còn so với kernel
ba mặt phẳng có cùng chiều rộng ô.

Các độ sâu là T − 2 (theo sách), 8, 16, 64 và N, trong đó N được ghi là “1 slab”.
Lưới có `ceil(N / depth)` dải và dải 0 bắt đầu ở mặt phẳng biên 0. Vì thế chỉ
độ sâu N đặt cả cột vào một dải. Với N − 1 hoặc N − 2, trình chạy tạo dải thứ
hai có nhiều nhất một mặt đầu ra cần tính. Các dòng “limits” ghi số luồng mỗi
khối trên thiết bị của bạn cho kernel lập phương và kernel chia ô bằng thanh
ghi ở mỗi chiều rộng ô. Metal dùng `maxTotalThreadsPerThreadgroup` theo từng
pipeline đã biên dịch, còn CUDA và HIP dùng `maxThreadsPerBlock`.

Trên CUDA, khối 32 × 32 cho phép tối đa 64 thanh ghi mỗi luồng. Vượt mức đó sẽ
làm lần gọi kernel thất bại (`notes/today/ch08-facts.md`, A4). Nếu T = 32 báo
“too many resources requested”, hãy kiểm tra số thanh ghi mà
`nvcc --resource-usage` báo cho kernel.
