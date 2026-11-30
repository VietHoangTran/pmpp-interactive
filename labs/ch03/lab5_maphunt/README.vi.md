# Lab 3.5 · Tìm lỗi ánh xạ

Đọc mục 3.2 và 3.3 (trang 48–59). Kernel của lab kết hợp hai ý trong sách: ánh
xạ luồng vào dữ liệu 3D (trang 55) và vòng lặp có cắt biên với bộ đếm của
kernel làm mờ (Hình 3.8, trang 57), áp dụng trên một trục.

`work/` tính trung bình theo cửa sổ dọc trục chuỗi của tensor float
`[batch, seq, hidden]`:

    out[b][t][h] = trung bình in[b][s][h] với s từ t-r đến t+r, chỉ tính s hợp lệ

Dữ liệu lưu theo hàng và đặt batch ở chiều đầu tiên. Chiều hidden ứng với x,
seq ứng với y và batch ứng với z. Mỗi khối có 8 × 8 × 4 luồng. Mã biên dịch
được và có **bốn lỗi độc lập**. Hãy tìm và sửa cả bốn.

- Sửa `work/kernel.cu` (kernel `seqMeanKernel` và hàm khởi chạy
  `launchSeqMean`), cùng `work/kernel.metal` và `work/launch.mm`
  (`seq_mean`, `encodeSeqMean`). Tệp CUDA và cặp tệp Metal có cùng bốn lỗi.
- Kiểm thử bằng `python3 labs/pmpp.py run 3.5 --backend emu` rồi chạy
  `python3 labs/pmpp.py run 3.5`.

## Trước lần chạy đầu tiên

Ca đầu tiên là trường hợp cơ sở. Mỗi ca tiếp theo thay đổi một đặc điểm:

| Ca kiểm thử | batch | seq | hidden | r |
|---|---|---|---|---|
| `cube` | 4 | 16 | 16 | 0 |
| `wide` | 4 | 6 | 20 | 0 |
| `tall` | 4 | 20 | 6 | 0 |
| `odd batch` | 5 | 16 | 16 | 0 |
| `window` | 4 | 16 | 16 | 1 |

Đọc kernel và mã khởi chạy rồi ghi lại những ca bạn dự đoán sẽ thất bại. Chạy
và đối chiếu. Ca `cube` qua ngay cả khi vẫn còn cả bốn lỗi. Khi hai chiều
không gian bằng nhau, các kích thước chia hết cho kích thước khối tương ứng và
cửa sổ chỉ có một phần tử, phép kiểm thử này không phân biệt ánh xạ đúng với
ánh xạ ban đầu. Các ca `mixed` phía sau phối hợp nhiều kích thước và sẽ qua
khi đã sửa đủ bốn lỗi.

## Cách chẩn đoán

1. Bắt đầu với trình giả lập bằng `python3 labs/pmpp.py run 3.5 --backend emu`.
   Sửa từng lỗi rồi chạy lại. Quan sát báo cáo thay đổi giữa các lần chạy.
2. Nhận diện biểu hiện của mỗi loại lỗi:
   - **Truy cập ngoài tensor.** Buffer của trình giả lập vừa khít tensor nên
     AddressSanitizer dừng ở lần truy cập sai đầu tiên. Ở đầu báo cáo, xem
     `READ` hay `WRITE`, mục đầu tiên chỉ tới số dòng của `kernel.cu`, và
     địa chỉ nằm trước hoặc sau buffer bao nhiêu byte. Các ca sau chưa chạy.
   - **Truy cập nhầm phần tử bên trong tensor.** Địa chỉ vẫn hợp lệ nên
     AddressSanitizer không báo. Kết quả bị sai và báo cáo kiểm thử cho biết
     phần tử sai đầu tiên cùng số phần tử chưa được ghi.
   - **Lỗi trong mã host.** Mã khởi chạy là C++ thông thường để tính một vài
     số nguyên. Công cụ không tự báo lưới sai hình dạng. Lỗi lộ qua kết quả.
3. Mỗi ca chạy theo ba thứ tự luồng. Kernel đúng cho cùng kết quả ở cả ba vì
   mỗi phần tử có một luồng ghi. Nếu giá trị sai thay đổi theo thứ tự, kết quả
   phụ thuộc luồng nào ghi sau cùng, tức có hai luồng ghi cùng một phần tử.
   Lệnh `python3 labs/pmpp.py run 3.5 --backend race` chạy các luồng đồng
   thời dưới ThreadSanitizer, cho biết cặp luồng và dòng mã tương ứng.
   `python3 labs/pmpp.py doctor` cho biết trình biên dịch có tạo được backend
   `race` hay không.
4. Dựa vào kích thước. Xem ca thất bại khác `cube` theo chiều nào. Sự khác
   biệt đó làm lộ lỗi.
5. Chạy trên GPU bằng `python3 labs/pmpp.py run 3.5`. Lần chạy thường
   không chỉ ra dòng lỗi. Chương trình kiểm thử chèn phần tử canh biên trước
   và sau mỗi tensor, để lượt ghi lạc vào vùng nhớ nó quản lý được đếm.
   Với từng lỗi, hãy ghi lại biểu hiện: giá trị sai, phần tử chưa được ghi,
   hoặc chỉ ghi vào phần tử canh biên. Trong chương trình thật, lỗi cuối có
   thể ghi vào vùng nhớ kế sau tensor dù mọi kết quả đem đối chiếu vẫn đúng.

Lab này chỉ kiểm tra tính đúng.
