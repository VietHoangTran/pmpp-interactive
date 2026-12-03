# Lab 15.2 — Chia ô trong thanh ghi bằng cách đổi thứ tự vòng lặp

Theo Mục 15.4 (tr. 357–360), Hình 15.8 và 15.9. Bước 2 trong 5 bước xây dựng mốc M3.

`work/` chứa lời giải Lab 15.1 đã đổi tên (`gemmRegTileKernel`, `launchGemmRegTile`,
`gemm_regtile`, `encodeGemmRegTile`) và bỏ thân hàm `mm`. Viết lại `mm` theo Hình
15.9. Đưa vòng lặp theo chiều trong `i` ra ngoài cùng. Với mỗi `i`, chép 8 giá trị ở
cột `i` trong các hàng `A_s` mà luồng phụ trách vào `a_r[8]`, và 8 giá trị ở hàng
`i` trong các cột `B_s` mà luồng phụ trách vào `b_r[8]`. Cộng tích ngoài
`a_r[row] * b_r[col]` vào cả 64 phần tử của ô. Trải phẳng hoàn toàn cả năm vòng lặp
để trình biên dịch có thể giữ `a_r`, `b_r` và ô kết quả trong thanh ghi.

## Tệp cần dùng

- Sửa `mm` trong `work/kernel.cu` và `work/kernel.metal`. Giữ nguyên `work/launch.mm`
  vì chia ô trong thanh ghi chỉ thay đổi kernel.

## Lệnh chạy

    python3 labs/pmpp.py run 15.2 --backend emu
    python3 labs/pmpp.py run 15.2
    python3 labs/pmpp.py run 15.2 --bench

Các phép kiểm thử giống Lab 15.1 (xem hướng dẫn của lab đó). Mã khởi đầu biên dịch được
nhưng chưa vượt qua kiểm thử vì `mm` chưa cộng gì, nên mọi phần tử của C bằng 0.

## Trước khi đo hiệu năng

Hãy đếm trước. Với mỗi luồng trên mỗi cặp ô, Hình 15.6 đọc bộ nhớ dùng chung
8 × 8 × 8 × 2 = 1024 lần. Hình 15.9 đọc 8 × (8 + 8) = 128 lần, còn một phần tám.
Sau đó ghi **mức tăng tốc bạn dự đoán so với Lab 15.1 ở kích thước 2048 × 2048 × 2048**,
có tính đến các yếu tố sau.

- Trên thiết bị có 32 bank, mỗi bank rộng bốn byte, cách bố trí luồng này vẫn xung đột
  khi đọc dải: dải A xung đột 2 chiều và dải B xung đột 4 chiều (16 lane đọc các từ
  cách nhau 8). Phép tính dựa trên quy tắc bank được NVIDIA công bố
  (`notes/today/ch15-facts.md` E1).
- Mỗi luồng vẫn ghi vùng 8 × 8 bằng lệnh ghi từng phần tử. Địa chỉ ghi của hai luồng
  kề nhau vẫn cách 8 phần tử.
- Khi trải phẳng hoàn toàn Hình 15.6, trình biên dịch thấy mọi chỉ số là hằng số và
  có thể đã giữ các lượt đọc lặp trong thanh ghi. Đây là suy luận của bài học. Đổi
  thứ tự vòng lặp thể hiện việc tái sử dụng ngay trong mã. Hãy đo để xem trước đó
  trình biên dịch đã làm được đến đâu.
- Apple không công bố quy tắc bank hay số thanh ghi mỗi luồng trên Metal (C2, C3),
  nên cần đo để biết kết quả.

`--bench` thêm cột `15.1` cho lời giải Lab 15.1 (chép vào bản dựng lúc cấu hình),
cạnh lời giải Lab 5.3, kernel của bạn và thư viện nhà cung cấp.
