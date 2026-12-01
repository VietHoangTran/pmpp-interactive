# Lab 10.2 — Tìm lỗi trong phép rút gọn

Sách: mục 10.7 đến 10.9 (tr. 237–246), gồm `warp_reduce` (Hình 10.13), kernel
hai giai đoạn (Hình 10.16) và phép gộp giữa nhiều khối (Hình 10.18), mở rộng để
dùng cho độ dài bất kỳ theo bài tập 5 (tr. 250). Khóa học tạo các lỗi của lab
này, ngoại trừ một lỗi có sẵn trong mã in ở Hình 10.16.

`work/kernel.cu` và `work/kernel.metal` chứa kernel tính tổng cho độ dài `n`
bất kỳ. Mỗi khối có 128 luồng. Một luồng cộng hai phần tử, nên một khối bao phủ
256 phần tử. Mỗi warp rút gọn giá trị của mình bằng shuffle, warp 0 rút gọn các
tổng theo warp, rồi luồng 0 của mỗi khối cộng tổng của khối vào `*out`. Hàm khởi
chạy đã đặt `*out` về 0 trước đó. Mã biên dịch được và có **bốn lỗi độc lập**.
Hãy tìm và sửa cả bốn.

- Sửa `reduceAnyKernel` trong `work/kernel.cu` và `reduce_any` trong
  `work/kernel.metal`. Hàm `launchReduceAny(in, out, n)` bên dưới và
  `work/launch.mm` đã đúng. Hai kernel chứa cùng bốn lỗi.
- Kiểu riêng cho mặt nạ làn và vòng lặp shuffle bắt đầu ở `warpSize/2` là chủ ý.
  Sách dùng `0xffffffff` và `WARP_SIZE/2`, với `WARP_SIZE` bằng 32. HIP từ chối
  mặt nạ 32 bit và warp AMD có thể rộng 64 làn (`notes/today/ch10-facts.md` B1).
  Metal lấy độ rộng SIMD-group từ `[[threads_per_simdgroup]]` vì tài liệu Apple
  không ấn định giá trị.
- Chạy `python3 labs/pmpp.py run 10.2 --backend emu`, rồi thử với
  `--backend race`, sau đó chạy `python3 labs/pmpp.py run 10.2` trên GPU của bạn.

Trình chạy kiểm thử cả độ dài chia hết cho 256 và độ dài có dư. Trình giả lập
dùng tối đa 4097 phần tử. Mỗi ca chạy hai lần trên cùng bộ đệm đầu ra với dữ
liệu khác nhau. Dữ liệu là số nguyên từ 1 đến 8 và mọi tổng từng phần đều
nhỏ hơn 2^24, nên mọi thứ tự cộng đều cho cùng kết quả float chính xác.
Một tổng sai cho thấy lỗi trong mã.

## Dự đoán trước

Trước khi chạy, đọc `work/kernel.cu` và ghi lại những lỗi bạn tìm được.
Với từng lỗi, dự đoán GPU có cho tổng sai hay chỉ trình giả lập phát hiện được,
rồi nêu lý do. Trang bài lab hỏi một con số (`ch10/labs/p-lab2-gpu`).
Trong chín độ dài chạy trên GPU, có bao nhiêu độ dài mà kernel ban đầu sẽ cho
kết quả đúng ở cả 20 lần khởi chạy? Chạy lần lượt `emu`, `race` và GPU,
rồi điền vào bảng để đối chiếu với dự đoán.

| Lỗi | `emu` | `race` | GPU của bạn |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |

## Cách kiểm tra

1. Bắt đầu với `python3 labs/pmpp.py run 10.2 --backend emu`. Trình giả lập chạy
   một luồng cho tới khi gặp hàng rào, shuffle hoặc kết thúc, rồi chuyển sang
   luồng kế tiếp theo một trong ba thứ tự cố định. Do đó lỗi thiếu hàng rào
   xuất hiện trong mỗi lần chạy.
2. Sửa từng lỗi rồi chạy lại. Các ca thất bại sẽ thay đổi. Hãy đối chiếu những
   ca đạt và ca thất bại theo độ dài đầu vào và thứ tự luồng.
3. Nhận diện từng loại lỗi trên trình giả lập.
   - **Shuffle đọc từ làn không tham gia.** Trình giả lập trả về các byte
     `0xCD`, biểu diễn một số float âm có độ lớn cao. Thông báo ghi dòng chứa
     shuffle và làn được đọc.
   - **Đọc ngoài mảng.** Mỗi bộ đệm thiết bị và vùng `__shared__` của mỗi khối
     được cấp phát đúng kích thước trên heap. AddressSanitizer dừng ở lượt đọc
     sai đầu tiên. Xem `READ`, khung ngăn xếp đầu tiên (`kernel.cu:` và số dòng),
     cùng khoảng cách tính bằng byte từ địa chỉ đến cuối vùng hợp lệ. Các ca
     sau thời điểm dừng chưa được chạy.
   - **Bộ nhớ dùng chung chưa có luồng nào ghi.** Trình giả lập điền lại các
     byte `0xCD` ở mỗi khối. Phép đọc trả giá trị sai và phép chạy vẫn tiếp tục.
4. `python3 labs/pmpp.py run 10.2 --backend race` chạy các luồng giả lập và hai
   khối cùng lúc dưới ThreadSanitizer. Khi hai luồng truy cập cùng vùng nhớ mà
   thiếu đồng bộ, công cụ báo cả hai dòng mã dù kết quả tính tổng tình cờ đúng.
   Một lỗi mà `emu` bỏ sót xuất hiện ở đây. ThreadSanitizer chỉ báo mỗi cặp
   dòng một lần trong mỗi lần chạy, nên một ca sau thông báo đầu tiên có thể
   đạt dù lỗi còn tồn tại.
5. Sau đó chạy trên GPU bằng `python3 labs/pmpp.py run 10.2`. Mỗi ca khởi chạy
   20 lần (10 cặp). Với ca thất bại, trình chạy cho biết có bao nhiêu lần sai.
   Ghi lại các lỗi GPU để lộ và các lỗi GPU che lấp.

Nếu cách sửa cần phép nguyên tử, trên CUDA có thể dùng `cuda::atomic_ref` trong
sách (Hình 10.18, cần `#include <cuda/atomic>`) hoặc `atomicAdd` của API cũ.
Trên HIP dùng `atomicAdd` cũ vì `<cuda/atomic>` do libhipcxx cung cấp, còn bản
dựng HIP của khóa học ở đây không liên kết thư viện đó
(`notes/today/infra-facts.md` B2). Lời giải chọn hai nhánh bằng
`#if defined(__HIPCC__)`. Trên Metal, hàm nguyên tử chỉ nhận kiểu nguyên tử,
nên con trỏ phải được khai báo với kiểu tương ứng
(`notes/today/infra-facts.md` C1).

## Đọc bảng kết quả

Hãy đối chiếu kết quả GPU với tài liệu của nhà cung cấp để biết một thiết bị
khác được phép xử lý ra sao (`notes/today/ch10-facts.md` và `infra-facts.md`).

- Đọc từ làn không tham gia shuffle cho giá trị không xác định. NVIDIA nói giá
  trị truy xuất không xác định khi luồng đích không hoạt động (ch10 A3). Apple
  yêu cầu một luồng chỉ đọc từ luồng khác đang hoạt động trong SIMD-group
  (infra C2). Một thiết bị có thể tình cờ trả giá trị đúng trong mọi lần chạy.
- Bộ nhớ dùng chung hoặc bộ nhớ threadgroup ban đầu chứa dữ liệu còn lại từ
  trước. Không có bảo đảm các ô chứa 0.
- Khi thiếu hàng rào, các warp tiến độc lập với nhau, theo NVIDIA (ch04 A9) và
  Apple đối với SIMD-group (infra C5). Hàng rào còn bảo đảm thứ tự ghi của một
  warp trước khi warp khác đọc (ch10 A1).
- Hai luồng đọc và ghi cùng địa chỉ mà không đồng bộ gây tranh chấp dữ liệu.
  Theo NVIDIA, truy cập cùng địa chỉ khi thiếu hàng rào bộ nhớ hoặc đồng bộ
  dẫn tới hành vi không xác định (ch10 A1). Điều đó áp dụng cho cả hai khối và
  hai warp.

Một ca đạt 20 lần cho biết kết quả ở 20 lịch thực thi và cách một thiết bị
xử lý lượt đọc không xác định. Muốn kết luận kernel đúng, hãy kiểm tra mã
theo các điều kiện trong tài liệu.

Lab này tập trung tìm lỗi, nên không có phép đo hiệu năng.
