# Lab 6.1 · Đo gộp truy cập trên thiết bị của bạn

Tham khảo sách §6.1 (trang 124–132), Hình 6.2 và 6.3 và nhận xét về lượt ghi
ở trang 130.

Viết ba kernel nhỏ chỉ khác địa chỉ mà từng luồng truy cập, rồi đo chi phí
từng mẫu trên thiết bị của bạn. Các kernel được viết để thử quy tắc của mục
6.1.

1. `stridedReadKernel`: luồng `i` chép `in[i * stride]` sang `out[i]` khi
   `i < n`. Lượt ghi luôn liền nhau. Lượt đọc chỉ liền nhau khi `stride = 1`.
2. `transposeReadRowsKernel`: `in` có kích thước hàng × cột, `out` có kích
   thước cột × hàng. Luồng có x là cột và y là hàng đọc `in[row * cols + col]`
   rồi ghi `out[col * rows + row]`.
3. `transposeWriteRowsKernel`: đổi cách gán luồng để các địa chỉ ghi vào
   `out` liền nhau, còn lượt đọc từ `in` đi theo bước nhảy.

Mỗi kernel có hàm khởi chạy bên cạnh: `launchStridedRead`,
`launchTransposeReadRows` và `launchTransposeWriteRows`. Hai phép chuyển vị
dùng khối 16 × 16 và làm tròn kích thước lưới lên để phủ ma trận. Kernel sao chép
trong `provided/copy.*` đọc và ghi liên tiếp. Băng thông của nó là mốc so sánh.

- Sửa `work/kernel.cu`, hoặc `work/kernel.metal` và `work/launch.mm` với
  Metal. Trên Metal, dùng `int` để đánh chỉ số mảng theo hướng dẫn MSL của Apple.
- Kiểm thử bằng `python3 labs/pmpp.py run 6.1`. Hãy bắt đầu với
  `--backend emu`. Đầu vào chứa đúng `n * stride` số float, nên
  AddressSanitizer chỉ dòng gây lượt đọc ngoài vùng cấp phát. Đầu ra được
  điền NaN trước mỗi lần chạy để phát hiện phần tử bị bỏ sót.
- Đo trên GPU bằng `python3 labs/pmpp.py run 6.1 --bench`. Phép đo chạy kernel
  sao chép, kernel đọc với bước nhảy từ 1 đến 64 trên đầu vào có 2^25 số float,
  và hai phép chuyển vị trên ma trận 4096 × 4096 (nhỏ hơn nếu thiết bị báo
  thiếu bộ nhớ). Chương trình cũng in độ rộng SIMD thiết bị báo.

Trước khi đo, hãy ghi lại hai dự đoán.

1. **Băng thông bước nhảy 2 bằng bao nhiêu phần trăm bước nhảy 1?** NVIDIA
   đếm theo sector 32 byte. Lượt đọc bước nhảy 2 dùng một nửa mỗi sector đã
   đọc. Số liệu của lab tính số byte kernel thực sự dùng, gồm đọc và ghi, mà
   lượt ghi luôn liền nhau. Nếu thời gian tỷ lệ với số byte thực sự chuyển,
   mô hình sector cho bao nhiêu phần trăm? Cache có thể thay đổi tỷ lệ thế nào?
   AMD dùng dòng cache 64 hoặc 128 byte. Apple không công bố quy tắc gộp hay
   kích thước dòng và sector, nên cần đo trên máy Mac.
2. **Phép chuyển vị nào nhanh hơn và nhanh hơn bao nhiêu?** So sánh đọc theo
   hàng (ghi theo bước nhảy) với ghi theo hàng (đọc theo bước nhảy). Sách nói
   ghi không gộp có thể tốn hơn đọc không gộp (trang 130). NVIDIA liên hệ chi phí
   tăng của lượt ghi rải rác với ECC trên GDDR. Một khối 16 × 16 đọc và ghi cùng
   256 phần tử theo cả hai cách. Liệu dữ liệu phía truy cập theo bước nhảy có
   còn ở trên chip khi các luồng khác trong khối dùng lại các dòng đó không?

Kết quả là số đo trên thiết bị của bạn. Thiết bị khác có thể cho kết quả khác.
