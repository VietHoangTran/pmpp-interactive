# Lab 15.3 — Hợp nhất ghi với bốn ô con 4 × 4 và float4

Theo Mục 15.5 (tr. 360–361), Hình 15.10 và Bài tập 3, 2 (tr. 370). Sách minh họa
bố cục và giao phần viết mã làm bài tập. Bước 3 trong 5 bước xây dựng mốc M3.

Trong Lab 15.1 và 15.2, mỗi luồng ghi một vùng 8 × 8 nên địa chỉ của các luồng kề
nhau trong cùng một lệnh ghi cách 8 số float. `work/` chứa lời giải Lab 15.2 đã đổi
tên và chuyển thành hàm mẫu theo độ rộng warp `W`. Ánh xạ lại các luồng theo Mục 15.5.
Ghi mỗi hàng của một ô con bằng một lệnh `float4`.

Cách bố trí với warp gồm W luồng (sách dùng W = 32).

- W lane xếp thành 8 hàng lane, mỗi hàng có `LC = W / 8` lane.
- Ô cấp warp chia thành 2 × 2 góc phần tư, mỗi góc có 32 hàng và `4 * LC` cột. Một
  lane phụ trách một ô con 4 × 4 tại cùng vị trí trong từng góc, tạo thành ô logic
  8 × 8 của lane đó.
- Ô cấp warp vì thế có 64 hàng và `8 * LC` cột. Theo chiều ngang ô cấp khối có
  `128 / (8 * LC)` warp.

Với W = 32, khối có 8 warp xếp 2 × 4, mỗi ô cấp warp là 64 × 32, mỗi góc phần tư
32 × 16 và lane xếp 8 × 4. Với W = 64 (AMD CDNA), cùng quy tắc cho 4 wavefront xếp
2 × 2, mỗi ô 64 × 64 và mỗi góc phần tư 32 × 32 (`notes/today/ch15-facts.md` B1).
Trước khi viết mã, hãy tính tay tọa độ của lane 5 trong warp 6 khi W = 32. Với W = 64
chỉ có wavefront 0 đến 3. Hãy tính lane 5 của wavefront 3 để so hai ô cùng bắt đầu ở
hàng 64, cột 64.

## Tệp cần dùng

- Trong `work/kernel.cu`, điền phần ánh xạ (TODO 1), `mm` duyệt bốn ô con (TODO 2),
  `writeTile` với lệnh ghi `float4` (TODO 3), và `launchGemmRemap` (TODO 4). Hàm
  khởi chạy đọc độ rộng warp của thiết bị một lần rồi gọi `launchGemmRemapWidth`.
  Hàm `launchGemmRemapWidth` đã có sẵn để khởi chạy phiên bản cho một độ rộng cụ thể.
  Kiểm thử gọi cả hai độ rộng và truy vấn độ chiếm dụng của chương trình đo cũng dùng
  cả hai phiên bản, nên mã khởi đầu tạo sẵn chúng.
- Làm tương tự bằng Metal trong `work/kernel.metal` (`gemm_remap`) và
  `work/launch.mm` (`encodeGemmRemap`). Mã máy chủ biên dịch kernel với
  `SIMD_WIDTH` đã được định nghĩa. Gắn C lần thứ hai dưới dạng `device float4*`
  để ghi theo vectơ, như Lab 6.2.

Hãy dùng tham số độ rộng warp trong kernel. Trên HIP, giá trị này tùy thiết bị và
không thể được giả định là hằng số lúc biên dịch phía máy chủ. AMD khuyên máy chủ chọn
phiên bản hàm mẫu như lab này (B1).

## Lệnh chạy

    python3 labs/pmpp.py run 15.3 --backend emu
    python3 labs/pmpp.py run 15.3
    python3 labs/pmpp.py run 15.3 --bench

## Kiểm thử những gì?

Mỗi ca của Lab 15.1 chạy với cả W = 32 và W = 64 trên mọi nền tảng, gồm bộ giả lập.
Ánh xạ chỉ dùng phép tính chỉ số, nên tính đúng không phụ thuộc độ rộng phần cứng.
Trên CUDA và HIP, kiểm thử còn chạy lời gọi đọc độ rộng từ thiết bị. Trên Metal,
trình chạy dựng `SIMD_WIDTH` 32 và 64 cho kiểm thử, và dựng độ rộng pipeline báo cho
phép đo. Mã khởi đầu biên dịch được nhưng chưa vượt qua kiểm thử: `writeTile` chưa
ghi, nên C vẫn chứa NaN.

Các kích thước N = 1, 3, 7, 9, 131 và 511 cần nhánh ghi từng phần tử. Trên CPU, lệnh
ghi `float4` tại địa chỉ không căn theo 16 byte vẫn chạy được, nên bỏ kiểm tra căn
chỉnh vẫn có thể qua `emu`. Trên Metal, lỗi tương tự ghi sai phần tử vì chỉ số của
cách nhìn `float4` làm tròn xuống. Với phép ép kiểu con trỏ của sách trên CUDA,
blog kỹ thuật NVIDIA yêu cầu địa chỉ căn theo 16 byte (`notes/today/ch06-facts.md`
A11). `cudaMalloc` trả vùng nhớ căn theo ít nhất 256 byte (A3), nên N chia hết cho
4 là đủ. Trên HIP, C lấy từ `hipMalloc`. Tài liệu bộ nhớ AMD chưa nêu cách căn chỉnh
của hàm này (ch15-facts B8), nên quy tắc trên chưa được xác nhận cho HIP.

## Trước khi đo hiệu năng

Dự đoán **mức tăng tốc so với Lab 15.2 cho trường hợp K ngắn 4096 × 128 × 4096 và
cho 2048 × 2048 × 2048**. Cân nhắc các điểm sau.

- Mỗi phần tử đầu ra được ghi đúng một lần. Với K = 128, kernel nạp và nhân 16 cặp ô
  cho mỗi ô đầu ra. Với K = 2048, con số đó là 256. Hợp nhất ghi quan trọng hơn khi
  K ngắn.
- Ánh xạ lại hợp nhất các lượt ghi và loại bỏ xung đột 4 chiều khi đọc dải B, nhưng
  tăng xung đột đọc dải A từ 2 chiều lên 8 chiều với 32 bank. Tám hàng lane đọc các
  hàng `A_s` cách nhau bốn hàng, tức 32 từ nhớ (E1). Lab 15.4 thêm đệm để loại bỏ
  xung đột đó.
- Apple không công bố quy tắc hợp nhất truy cập trên Metal. Hãy dùng số đo để biết
  hiệu quả.

## Ngoài nội dung sách

- CUTLASS giải cùng bài toán theo cách khác. Thư viện giữ ánh xạ luồng tốt nhất cho
  tính toán, rồi đưa ô đầu ra qua bộ nhớ dùng chung trong một bước cuối riêng để ghi
  theo các dải hợp nhất (A12). Kernel Metal của llama.cpp làm tương tự với ô ở biên
  ma trận (D2).
- Metal ghi `float4` qua lần gắn C thứ hai, khai báo kiểu `device float4*` theo
  cách dùng vectơ trong tài liệu Apple (`notes/today/ch06-facts.md` C3).
