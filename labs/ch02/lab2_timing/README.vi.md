# Lab 2.2 — Thời gian tiêu tốn ở đâu?

Xem mục 2.3, trang 28 của sách. Việc chuyển tính toán sang thiết bị một cách «trong suốt» có thể tốn kém vì phải sao chép dữ liệu qua lại. Mã thực tế thường giữ dữ liệu lớn trên thiết bị. Phép đo và phần Metal là nội dung bổ sung của khóa học. [Bản tiếng Anh](README.md)

Hãy đo từng giai đoạn của lượt đi và về trong lab 2.1 để kiểm chứng nhận xét đó trên máy của bạn. Mã khởi đầu có sẵn bản `vecAdd` đã chạy được, lấy từ lời giải tham khảo của lab 2.1 và đổi tên. Bạn có thể dùng mã của mình. Mã ban đầu tính đúng tổng và chưa đo thời gian.

## CUDA, HIP và trình giả lập

Sửa `work/kernel.cu`.

- Hoàn thành `vecAddTimed(A_h, B_h, C_h, n, syncAfterLaunch, phase_s)`. Ghi số giây của năm giai đoạn vào `phase_s[0..4]` theo thứ tự cấp phát, chép dữ liệu sang thiết bị, chạy kernel, chép kết quả về và giải phóng bộ nhớ.
- Với `syncAfterLaunch != 0`, giai đoạn kernel kết thúc sau lời gọi `cudaDeviceSynchronize()` có kiểm tra lỗi. Với `syncAfterLaunch == 0`, đọc đồng hồ ngay sau lệnh khởi chạy mà không đồng bộ. Tổng phải đúng với cả hai chế độ. Sự chênh lệch giữa hai số đo là điều cần quan sát.
- `launchVecAdd` và kernel đã được cung cấp. Chương trình điều khiển tự đo `launchVecAdd` với lời gọi đồng bộ riêng, trên các mảng nó đã đưa lên thiết bị. Đây là phép đo khi dữ liệu đã nằm sẵn trên thiết bị.

Bạn quyết định chỗ đọc đồng hồ và chỗ đồng bộ. Tài liệu của các nhà cung cấp nêu hai điểm ảnh hưởng tới số đo (`notes/today/ch02-facts.md`, A3, A5 và B1).

- Lệnh khởi chạy trả về trước khi lưới chạy xong. Đặt đồng hồ quanh riêng câu lệnh sẽ chỉ đo thời gian giao lệnh khởi chạy.
- Sao chép hoặc giải phóng bộ nhớ có thể bao gồm thời gian chờ. NVIDIA gọi `cudaMemcpy` là đồng bộ trong phần lớn trường hợp sử dụng. Một ấn bản cũ của hướng dẫn ghi rằng các lượt chép nhỏ từ host sang thiết bị là bất đồng bộ. `cudaFree` có thể ngầm đồng bộ. `hipFree` luôn đồng bộ trước. Công việc còn đang chạy khi lời gọi bắt đầu sẽ được tính vào giai đoạn chứa lời gọi đó.

## Metal

Sửa `work/launch.mm`. Tệp `work/kernel.metal` đã hoàn chỉnh.

- Hoàn thành `vecAddTimed(device, queue, pipeline, A_h, B_h, C_h, n, phase_s)`. Ghi số giây của bốn giai đoạn phía host vào `phase_s[0..3]`: tạo buffer và chép các mảng host vào, ghi lệnh và commit, chờ, rồi chép kết quả ra. Ghi thời gian GPU do command buffer báo vào `phase_s[4]`, bằng `GPUEndTime - GPUStartTime`.
- Viết `vecAddResident(queue, pipeline, A, B, C, n)`. Hàm khởi chạy theo cùng cách trên các buffer ở chế độ shared storage mà chương trình điều khiển đã tạo và điền dữ liệu qua `contents`. Chương trình điều khiển đọc kết quả trực tiếp tại đó.
- Metal không có tham số `syncAfterLaunch`. Trên CUDA, lời gọi chép kết quả về có chặn và chờ kernel. Bỏ lời gọi đồng bộ sẽ chuyển thời gian chờ sang giai đoạn khác. Trên Metal, bạn phải chờ rõ ràng. Đọc `contents` trước khi lời gọi chờ trả về là lỗi thứ tự thực thi.

Giữ nguyên chương trình điều khiển trong `main.cpp`. Từ thư mục gốc, bắt đầu với trình giả lập rồi có thể thử các backend khác bằng cách bỏ `--backend emu`.

```sh
python3 labs/pmpp.py run 2.2 --backend emu
```

Chạy phép đo trên thiết bị thật.

```sh
python3 labs/pmpp.py run 2.2 --bench
```

## Kiểm thử kiểm tra được gì?

- Tổng đúng với cả hai giá trị `syncAfterLaunch`, kể cả khi số phần tử không chia hết cho kích thước khối.
- Mọi giai đoạn đều có số đo hữu hạn và không âm.
- Tổng thời gian các giai đoạn ít nhất bằng một nửa thời gian chương trình điều khiển tự đo cho cả lời gọi. Tổng đó không được lớn hơn thời gian của cả lời gọi, với dung sai 5% và 50 micro giây. Trên Metal, phép cộng chỉ tính bốn giai đoạn phía host. Thời gian GPU nằm trong thời gian chờ, nên được kiểm tra riêng: phải khác 0 và không được dài hơn cả lời gọi.
- `launchVecAdd` trên CUDA, HIP và trình giả lập, cùng `vecAddResident` trên Metal, cho đúng tổng trên các mảng do chương trình điều khiển quản lý.

Các kiểm thử này cũng chạy trên trình giả lập, nơi mọi lời gọi đều đồng bộ. Muốn thấy tác động của vị trí đặt lời gọi đồng bộ, hãy đo trên thiết bị thật.

## Trước khi đo

Ghi lại hai dự đoán.

1. Ở kích thước lớn nhất, kernel chiếm bao nhiêu phần trăm tổng thời gian từ đầu đến cuối?
2. Trên CUDA và HIP, khi bỏ đồng bộ, số đo giai đoạn kernel còn bao nhiêu phần trăm so với lúc đồng bộ? Giai đoạn nào tăng lên? Trên Metal, cách chạy với dữ liệu nằm sẵn trên thiết bị mất bao lâu so với tổng thời gian của cách chạy nhận mảng từ host?

Phép đo dùng ba kích thước, 2¹⁶, 2²⁰ và 2²⁴ phần tử, hoặc ít hơn nếu thiết bị báo không đủ bộ nhớ. Mỗi hàng lấy kết quả nhanh nhất trong vài lượt chạy sau một lượt làm nóng không tính giờ.

Trên CUDA và HIP, chương trình in năm giai đoạn hai lần, có và không có đồng bộ. Nó đặt thời gian kernel cạnh thời gian do chương trình điều khiển đo cho `launchVecAdd` trên dữ liệu nằm sẵn ở thiết bị. Nếu hai số lệch nhiều, có thể thiếu lời gọi đồng bộ hoặc đặt nó sai chỗ. Trên Metal, chương trình in bốn giai đoạn và thời gian GPU, sau đó in kết quả khi dữ liệu nằm sẵn cùng số byte được sao chép trong cách chạy đó. Cả hai đều in thời gian của vòng lặp CPU.

## Tình trạng lời giải tham khảo

Lời giải đã được xác nhận trên Metal, kiểm tra bằng trình giả lập và kiểm tra ở bước biên dịch front-end. Nó chưa được chạy trên thiết bị CUDA hoặc HIP. Vị trí đồng bộ trong `solution/kernel.cu` dựa trên các tài liệu dẫn ở trên và chưa được đo trên hai nền tảng đó.
