# Lab 6.4 — Đổi hướng khi nạp trọng số lớp tuyến tính theo bố cục framework (mốc M2)

Bài dựa trên kỹ thuật đổi hướng ở mục 6.1 và Hình 6.4 (tr. 129–130), cách chèn
đệm cho ô đã đổi hướng ở mục 6.4 (tr. 139–141) và bài tập 2 (tr. 155).

Lab 5.3 tính C = A B, với B lưu theo (k, l). Trong một lớp tuyến tính điển hình,
`nn.Linear` của PyTorch lưu trọng số theo (out_features, in_features) để tính
y = x W^T. `ggml_mul_mat` của llama.cpp dùng cùng bố cục. Nếu đọc theo ánh xạ
Lab 5.3, W^T tương ứng với N lưu theo cột trong sách (tr. 128). Các luồng kề
nhau sẽ đọc các số float cách nhau `in` phần tử.

Viết `linearKernel(X, W, Y, batch, in, out)` và `launchLinear` để tính
`Y[batch x out] = X[batch x in] * W^T`, trong đó W lưu theo hàng với kích
thước (out, in). Bắt đầu từ kernel Lab 5.3. Mã khởi đầu đã đổi sang các đối
số này, hỗ trợ mọi kích thước, kiểm tra biên mỗi lượt đọc và ghi, và điền 0
khi lượt đọc vượt biên. Cả hai thay đổi sau đều nằm ở ô W.

1. **Đổi hướng.** Nạp ô W sao cho các `threadIdx.x` kề nhau đọc các số float
   liền nhau trên một hàng W. Sau đó đặt từng giá trị vào vị trí mà vòng lặp
   tính tích sẽ đọc. Đây là bài tập 2 của sách áp dụng cho bố cục của dự án.
2. **Chèn đệm.** Lượt ghi sau khi đổi hướng đi dọc một cột của ô chia sẻ.
   Khai báo ô `[TILE_WIDTH][TILE_WIDTH + 1]` để các phần tử cùng cột không
   cùng rơi vào một bank.

**Bố cục dùng từ đây trở đi.** Dự án lưu trọng số theo hàng với kích thước
(out, in), giống `nn.Linear` và ggml. Tensor là `float` lưu theo hàng, với
chiều batch đứng đầu. Kernel nhận con trỏ thiết bị và kích thước tường minh.
Chương 15 dùng tiếp chữ ký `launchLinear(X, W, Y, batch, in, out)`.

- Sửa `work/kernel.cu` và `work/kernel.metal`. Tệp `work/launch.mm` đã hoàn chỉnh.
- `TILE_WIDTH` mặc định là 16. Benchmark còn biên dịch phiên bản 32 và Metal
  biên dịch cả 16 lẫn 32 lúc chạy. Hãy dùng `TILE_WIDTH` trong mã.
- Kiểm thử bằng `python3 labs/pmpp.py run 6.4`. Bắt đầu với `--backend emu`.
  Kiểm thử chỉ so sánh kết quả, nên bản cơ sở có lượt đọc không gộp vẫn vượt
  qua. Benchmark giúp đánh giá hiệu quả gộp truy cập. Trên NVIDIA, Nsight
  Compute đếm số sector mỗi yêu cầu.
- Đo bằng `python3 labs/pmpp.py run 6.4 --bench`. Lệnh so sánh kernel của bạn
  với bản cơ sở `provided/linear_baseline.*`, một kernel chia ô đọc đúng
  `W[Col * in + k]` nhưng truy cập không gộp. Hai bản chạy luân phiên trên
  lớp 1024 → 4096 của Lab 5.3 với batch từ 1 đến 1024. Lấy kết quả tốt nhất
  trong vài lần chạy của từng bản.

Trước khi đo, hãy dự đoán bản của bạn nhanh gấp bao nhiêu lần bản cơ sở ở
batch 256 và T = 16. Cân nhắc các yếu tố sau.

- NVIDIA đếm lưu lượng bằng sector 32 byte. Với T = 32, một warp đọc W chạm
  32 sector trong bản cơ sở và 4 sector sau khi đổi hướng, tức giảm tám lần.
  Với T = 16, một warp 32 luồng trải qua hai hàng của khối. Hãy tự tính trường hợp đó.
- Nạp W chỉ là một phần của mỗi pha. Bước nạp X, các hàng rào và vòng lặp tính
  tích giống nhau ở cả hai kernel.
- Đối chiếu mức tăng đo được ở Lab 5.2 với dự báo lưu lượng giảm T lần khi
  chia ô. Cache có thể phục vụ một phần lưu lượng mà mô hình tính. Trong bản
  cơ sở, những warp nào trong cùng khối cần các byte còn lại của sector mà
  một warp đã nạp?
- Trên Metal, Apple chưa công bố quy tắc gộp truy cập hay cách tổ chức bank của
  bộ nhớ nhóm luồng. Cách chia nhóm luồng thành các nhóm SIMD tùy triển khai.
  Hãy dùng phép đo trên thiết bị của bạn.

Sau đó bỏ cột đệm và chạy lại `--bench`. Cột đệm giúp được gì trên thiết bị
của bạn với T = 16 và T = 32? Phép tính bank ở mục 6.4 dự báo kết quả khác
nhau giữa hai kích thước trên NVIDIA. Hãy tính trước khi xem số đo.
