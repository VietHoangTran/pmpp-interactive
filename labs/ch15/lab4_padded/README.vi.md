# Lab 15.4 — Thêm phần đệm và nạp theo vectơ

Theo Mục 15.6 (tr. 361–363), Hình 15.11, Bài tập 1 (tr. 370) và phân tích lợi ích
của lượt nạp vectơ với độ chiếm dụng thấp ở Mục 15.7 (tr. 364). Bước 4 trong 5
bước xây dựng mốc M3.

`work/` chứa lời giải Lab 15.3 đã đổi tên (`gemmPaddedKernel`, `launchGemmPadded`,
`launchGemmPaddedWidth`, `gemm_padded`, `encodeGemmPadded`). Mảng `A_s` chưa có
đệm và hàm `loadTile` chưa có thân. Hãy thực hiện hai thay đổi.

1. **Thêm đệm.** Dùng kích thước dẫn `bK + 1` ở mọi phép tính chỉ số của `A_s`.
   Áp dụng cho khai báo, lệnh ghi dùng chung trong `loadTile`, bước hàng khi đọc
   các dải trong `mm`, và độ lệch đầu của luồng khi gọi `mm`. Sách nêu ba chỗ
   đầu và bỏ sót chỗ cuối (tr. 363, `notes/ch15.md`, “Unclear” 4). Thử giữ độ
   lệch cũ để xem phép kiểm thử nào thất bại.
2. **Nạp theo vectơ** (Bài tập 1). Mỗi ô của kernel có 1024 số float, tương đương
   256 `float4`. Khi đủ điều kiện, mỗi luồng nạp một `float4` trên mỗi ô. Hàng
   của ô A căn theo 16 byte khi K chia hết cho 4, tương tự hàng của ô B khi N chia
   hết cho 4. Trên CUDA, A và B lấy từ `cudaMalloc`, căn theo ít nhất 256 byte.
   Trên HIP, chúng lấy từ `hipMalloc`. Tài liệu AMD chưa nêu quy tắc căn chỉnh
   cho hàm này (ch15-facts B8), nên điều kiện trên chưa được xác nhận trên HIP.
   Bốn cột cũng phải nằm trong ma trận. Các trường hợp khác dùng nhánh nạp từng
   phần tử, điền 0 ngoài biên. Ghi vào bộ nhớ dùng chung từng số float. Mỗi hàng
   `A_s` đã đệm có 9 số float nên ghi `float4` có thể lệch căn chỉnh. NVIDIA
   cũng chưa công bố quy tắc bank cho truy cập dùng chung 128 bit
   (`notes/today/ch15-facts.md` A2).

Sách khai báo `A_s[bM*(bK + 1)]`. Đặt tên cho kích thước dẫn đã đệm bằng
`#define LDA_S (bK + 1)`, viết `A_s[bM * LDA_S]` rồi dùng cùng tên ở mọi phép
tính chỉ số của `A_s` để tránh dùng nhầm chiều rộng cũ.

## Tệp cần dùng

- Trong `work/kernel.cu`, sửa khai báo có đệm, mọi phép tính chỉ số của `A_s` và
  `loadTile`.
- Làm tương tự bằng Metal trong `work/kernel.metal` (`gemm_padded`) và
  `work/launch.mm` (`encodeGemmPadded`). Lệnh nạp vectơ dùng lần gắn thứ hai của
  A và B khai báo kiểu `device const float4*`, tương tự cách C đã dùng để ghi.

## Lệnh chạy

    python3 labs/pmpp.py run 15.4 --backend emu
    python3 labs/pmpp.py run 15.4
    python3 labs/pmpp.py run 15.4 --bench

## Kiểm thử những gì?

Chạy các kiểm thử Lab 15.3 ở cả hai độ rộng. Kích thước có K hoặc N không chia hết
cho 4 (1, 3, 7, 9, 129, 131, 511) đi qua nhánh nạp từng phần tử. Các trường hợp còn
lại dùng nhánh vectơ. Mã khởi đầu biên dịch được nhưng chưa qua kiểm thử vì `loadTile`
chưa ghi dữ liệu và `mm` nhân các giá trị sẵn có trong bộ nhớ dùng chung.

Kiểm thử phát hiện việc quên sửa độ lệch đầu. Nếu đã sửa khai báo và kích thước dẫn
nhưng vẫn dùng `&A_s[tRow * bK]`, mọi ca có ít nhất 5 hàng đều thất bại trên bộ giả
lập và Metal. Các ca có 1, 3 hoặc 4 hàng vẫn qua vì đều thuộc các luồng có ô con bắt
đầu ở hàng 0 của ô, nơi hai cách tính độ lệch trùng nhau. Chỉ thử ma trận nhỏ sẽ bỏ
sót lỗi này.

## Trước khi đo hiệu năng

Dự đoán **mức tăng tốc so với Lab 15.3 ở kích thước 2048 × 2048 × 2048**.

- Với 32 bank, bố cục Lab 15.3 chuyển từ xung đột 8 chiều khi đọc dải A sang không
  xung đột. Các hàng cách nhau bốn hàng giờ cách 36 từ nhớ, rơi vào các bank 0, 4,
  …, 28 (Hình 15.11, E1).
- Nạp vectơ giảm số lệnh nạp trên mỗi luồng, mỗi cặp ô từ 8 xuống 2. Theo sách, khi
  mỗi SM chạy ít luồng thì số yêu cầu bộ nhớ có thể chưa đủ để dùng hết băng thông.
  Mỗi yêu cầu rộng hơn giúp bù lại (tr. 364).
- Số đếm xung đột trên thiết bị AMD có 64 bank lấy từ mô hình của bài học. AMD chưa
  công bố cách chia một lượt truy cập 64 lane (B2).
- Apple không công bố bank của bộ nhớ nhóm luồng trên Metal (C2). Hiệu quả cần xác
  định bằng số đo.

## Ngoài nội dung sách

- Phép tính của bài học (E1) cho thấy kích thước dẫn lẻ loại bỏ xung đột đọc dải A
  với 32 bank. Với 64 bank, dùng kích thước dẫn không chia hết cho 4. MLX đệm các ô
  Metal thêm 16 byte. Tài liệu Apple chưa nêu quy tắc tương ứng (C2, D3).
