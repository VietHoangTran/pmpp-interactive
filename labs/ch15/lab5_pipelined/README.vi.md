# Lab 15.5 — Bộ đệm kép và đường ống phần mềm

Theo Mục 15.8 (tr. 364–368), Hình 15.12 đến 15.14. Bước 5 trong 5 bước xây dựng mốc
M3. Đây là bước cuối theo bố cục của sách, nên hàng `stage` của lab này là bước
cuối trong chuỗi bắt đầu từ Lab 5.3. Lab 15.6 triển khai lớp tuyến tính của mốc M3.

`work/` chứa lời giải Lab 15.4 đã đổi tên (`gemmPipelinedKernel`,
`launchGemmPipelined`, `launchGemmPipelinedWidth`, `gemm_pipelined`,
`encodeGemmPipelined`) và bỏ vòng lặp xử lý ô. Viết lại để vòng `tile` tính với
cặp `tile` đồng thời nạp cặp `tile + 1` vào bộ đệm thứ hai, với một điểm đồng bộ
mỗi vòng.

- Hai cặp ô dùng chung, `A_s[2][...]` và `B_s[2][...]` (TODO 1).
- Phần mở đầu nạp cặp 0 rồi đồng bộ. Vòng lặp có điều kiện `tile < numTiles - 1`
  gọi `mm` cho cặp `tile`, nạp cặp `tile + 1` vào bộ đệm kia rồi đồng bộ.
  Sau vòng lặp, gọi `mm` cho cặp cuối (TODO 2).

Hình 15.14 là sơ đồ. Hình lược đối số, bỏ khai báo bộ đệm và dùng kiểu con trỏ
khác với các ô một chiều ở Hình 15.3 (`notes/ch15.md`, “Unclear” 8). Sách đổi
con trỏ hiện tại và kế tiếp cuối mỗi vòng. Chọn bộ đệm theo tính chẵn lẻ
`tile & 1` như Lab 6.5 cho cùng kết quả. Hãy xác định `numTiles - 1` có giá trị
gì khi K bằng 0 (số đếm không dấu có thể tràn vòng) và bước cuối đọc bộ đệm nào.

## Tệp cần dùng

- Trong `work/kernel.cu` và `work/kernel.metal`, thêm bộ đệm kép và vòng lặp xử lý
  ô. Giữ nguyên `work/launch.mm` vì đường ống chỉ thay đổi kernel.

## Cách làm

1. Trước khi viết mã, hãy trả lời dựa trên Hình 15.12. Điểm đồng bộ nào trong hai
   điểm của Lab 15.4 bảo vệ phụ thuộc thật, điểm nào bảo vệ phụ thuộc giả? Vì sao
   một luồng chạy trước vẫn không thể ghi đè cặp ô mà luồng khác đang đọc, kể cả
   hai vòng sau?
2. Chạy `python3 labs/pmpp.py run 15.5 --backend emu`, sau đó thử `--backend race`
   rồi chạy các nền tảng còn lại.

## Kiểm thử những gì?

Dùng các ca Lab 15.4 với cả hai độ rộng. Trên GPU mỗi ca chạy 10 lần, điền lại NaN
vào C trước mỗi lần. Nếu thất bại, báo số lượt chạy cho kết quả sai.
`(128, 8, 128)` chỉ có một cặp ô nên thân vòng lặp chạy 0 lần.
`(128, 24, 128)` có ba cặp. `(5, 0, 9)` không có cặp nào và C phải toàn số 0.
Ca này có giới hạn 30 giây để phép thử báo lỗi tràn vòng kiểu không dấu thay vì
chạy nhiều giờ. Hai dạng sai đã được thử riêng. Dùng `numTiles` không dấu và bỏ
kiểm tra K bằng 0 gây quá thời hạn trên `emu` và Metal. Với kiểu có dấu mà vẫn bỏ
kiểm tra, bước cuối đọc các bộ đệm chưa được nạp. Ca đó thất bại trên `emu` (C có
dữ liệu rác) và tình cờ qua trên Metal vì các bộ đệm đều chứa số 0. Nền tảng race
chạy từng khối 256 luồng dưới ThreadSanitizer với `(128, 24, 128)` và `(130, 9, 131)`.

Bỏ riêng điểm đồng bộ trong vòng lặp cho các kết quả sau.

- Trên bộ giả lập, mọi ca có hơn một cặp ô thất bại ở cả ba thứ tự chạy. Ca một
  cặp vẫn qua vì thân vòng lặp không chạy.
- Trên nền tảng race, ThreadSanitizer báo tranh chấp giữa lệnh ghi trong
  `loadTile` và lệnh đọc trong `mm`, kèm cả hai dòng mã.
- Trên Metal, GPU duy nhất đã được dùng để kiểm tra trường hợp này, một số ca chỉ
  thất bại trong vài lượt của 10 lượt. Một số ca qua cả 10.

Mã khởi đầu biên dịch được nhưng C toàn số 0 khi chưa có vòng lặp, nên chưa qua kiểm thử.

## Trước khi đo hiệu năng

Dự đoán **mức tăng tốc so với Lab 15.4 ở kích thước 2048 × 2048 × 2048**. Xem hàng
`occupancy` (CUDA, HIP) hoặc `pipeline` (Metal) của Lab 15.4 trước. Nếu ít nhất
hai khối vừa trên một SM, lượt nạp của khối khác đã có thể chạy chồng lên phần
tính của khối hiện tại, nên lợi ích khi chạy chồng lấp trong khối giảm (tr. 364).
Cân nhắc thêm hai yếu tố.

- Trình biên dịch quyết định mức chồng lấp (tr. 367). Mã nguồn chỉ đưa lượt nạp
  cặp `tile + 1` và phần tính cặp `tile` vào cùng một vòng, bỏ điểm đồng bộ giữa
  chúng, để trình biên dịch có thể xen kẽ.
- Bộ nhớ dùng chung mỗi khối tăng gấp đôi, thành 17.408 byte với cột đệm
  (`notes/today/ch15-facts.md` E1). Điều này có thể làm giảm độ chiếm dụng khi bộ
  nhớ dùng chung là tài nguyên giới hạn.

Tiếp theo, thử nạp cặp `tile + 1` trước rồi mới gọi `mm` cho cặp `tile`. Thứ tự
này vẫn đúng và phép kiểm thử xác nhận được. Nó thay đổi chuỗi lệnh mà trình biên
dịch nhận. Hãy đo cả hai thứ tự, rồi đọc kết quả trong phạm vi thiết bị và trình
biên dịch của bạn.

## Ngoài nội dung sách

Theo `notes/today/ch15-facts.md`.

- CUDA từ compute capability 8.0 có thể sao chép từ bộ nhớ toàn cục vào bộ nhớ
  dùng chung mà bỏ qua thanh ghi (LDGSTS, `cp.async`). Hopper thêm TMA để nạp cả
  ô. `cuda::memcpy_async` có thể chọn lệnh khác. Tài liệu được đối chiếu chưa xác
  nhận nhận xét của sách rằng nvcc tự gộp lệnh nạp vectơ với lệnh ghi (A7, A8).
  Vòng lặp ở đây dùng lệnh thông thường để thực hiện ý tưởng tương tự.
- HIP chưa mô tả API sao chép bất đồng bộ vào LDS có thể dùng cho trường hợp này.
  Dùng phiên bản phần mềm của lab trên HIP (B5). Tài liệu Metal cũng chưa mô tả
  cách sao chép bất đồng bộ (`ch06-facts.md` C7).
- CUTLASS dùng hai bộ đệm ở hai cấp, cho ô dùng chung như lab này và cho các dải
  trong thanh ghi của từng luồng (A12).
- Trên Metal, thống kê pipeline của Xcode báo thời gian luồng chờ ở điểm đồng bộ
  (“Synchronization (barrier)”, C3). Dùng số đó để đo phần thời gian tiết kiệm được.
