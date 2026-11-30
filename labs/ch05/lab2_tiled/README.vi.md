# Lab 5.2 · Viết kernel nhân ma trận chia ô

Tham khảo sách §5.4 (trang 108–112), Hình 5.9.

Viết phép nhân ma trận chia ô. Dùng hai ô trong bộ nhớ chia sẻ. Trong mỗi pha,
mỗi luồng nạp một phần tử M và một phần tử N, và khối dùng hai hàng rào đồng bộ.
Lab này dùng ma trận vuông có độ rộng là bội số của `TILE_WIDTH`. Lab 5.3 bỏ cả
hai ràng buộc.

- Sửa `work/kernel.cu`, hoặc `work/kernel.metal` và `work/launch.mm` với Metal.
- Hệ thống biên dịch định nghĩa `TILE_WIDTH`. Mặc định là 16. Phép đo cũng biên dịch
  các biến thể 8 và 32. Trên Metal, độ rộng từ 4 đến 32 được chọn khi chạy.
  Hãy dùng tham số đã có thay vì ghi cứng 16.
- Kiểm thử bằng `python3 labs/pmpp.py run 5.2`. Hãy bắt đầu với tùy chọn
  `--backend emu`.
- Đo hiệu năng bằng `python3 labs/pmpp.py run 5.2 --bench`. Phép đo đối chiếu
  với kernel cơ bản được cung cấp.

Trước khi đo, hãy ghi mức tăng tốc dự đoán ở T = 16 và độ rộng ô bạn cho là nhanh
nhất. Mô hình của bài cho thấy lưu lượng giảm T lần. Kết quả đo trên thiết bị sẽ
cho biết thời gian chạy thực sự giảm bao nhiêu.
