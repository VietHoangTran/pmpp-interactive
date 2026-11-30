# Lab 2.4 — Tìm lỗi trong hàm bao gần chạy đúng

Xem mục 2.4 đến 2.6, trang 28–39 của sách. Hình 2.10 trình bày kernel, Hình 2.13 trình bày hàm host, còn ô bên lề trang 32 nói về kiểm tra lỗi. Chương trình của lab là nội dung do khóa học bổ sung. [Bản tiếng Anh](README.md)

Thư mục `work/` chứa chương trình hoàn chỉnh có thể biên dịch. Hàm `scalePrefix` nhận mảng host gồm `n` số float, nhân `len` phần tử đầu với `s` trên thiết bị và giữ nguyên phần đệm từ chỉ số `len` đến trước `n`. Đây là dạng phép toán áp dụng lên vùng hợp lệ của một batch có đệm.

- `work/kernel.cu` cho CUDA, HIP và trình giả lập có **bốn lỗi độc lập**. Tệp chứa cả kernel `scalePrefixKernel` lẫn hàm host `scalePrefix`.
- `work/kernel.metal` và `work/launch.mm` cho Metal có **ba lỗi**. Kernel Metal được điều phối theo nguyên threadgroup như backend Metal của llama.cpp, nên tự tính chỉ số giống kernel CUDA.

Mỗi bài kiểm thử điền các giá trị từ 1 đến 2 vào mảng, gọi `scalePrefix` với `s = 3` rồi kiểm tra cả mảng. Phần đầu phải được nhân hệ số, còn phần đệm phải giữ nguyên từng bit. Các bài thử lần lượt dùng mảng có đệm, mảng không đệm, rồi với họ CUDA, một cấu hình mà thiết bị không thể chạy.

## Cách tìm lỗi

1. Từ thư mục gốc, chạy `python3 labs/pmpp.py run 2.4 --backend emu`. Trình giả lập chạy kernel dưới AddressSanitizer. Công cụ dừng ở lần truy cập đầu tiên vượt biên mảng thiết bị và chỉ dòng mã.
2. Sửa một lỗi rồi chạy lại. Kết quả sẽ thay đổi vì một lỗi có thể che khuất lỗi khác.
3. Chạy trên GPU bằng `python3 labs/pmpp.py run 2.4`. Ghi lỗi nào GPU tự báo và lỗi nào chỉ lộ khi kiểm thử đầu ra.

Trước khi chạy trên GPU, hãy ghi dự đoán. Trong số các lỗi, GPU sẽ tự báo bao nhiêu lỗi qua mã lỗi hoặc sự cố thực thi? Những trường hợp còn lại cho giá trị sai và chỉ được phát hiện khi đối chiếu với bản tham chiếu CPU. So sánh số dự đoán với kết quả mà trình giả lập báo.

Lab này không có phép đo hiệu năng.

## Sau khi tìm lỗi

Đọc phần này khi mọi bài kiểm thử đã đạt. Phần dưới nêu tên từng lỗi và mô tả hành vi của các backend.

- **Luồng có chỉ số từ `len` trở lên.** Nếu các luồng dư vẫn truy cập trong mảng, chúng nhân cả phần đệm. Mọi backend đều cho đầu ra sai ở trường hợp này. Khi `len` bằng `n` và không chia hết cho kích thước khối như với `n = 1000`, chúng ghi quá cuối mảng thiết bị. Trình giả lập dừng và chỉ dòng kernel. GPU có thể không báo lỗi (`notes/today/ch02-facts.md`, A6 và C5), nên bài thử đó có thể vẫn đạt trên GPU. Lỗi bị che khi số khối bị làm tròn xuống vì khi ấy không có luồng dư.
- **Không có khối nào.** Nếu làm tròn số khối xuống, đoạn đầu ngắn hơn một khối sẽ không tạo luồng nào. Trình giả lập từ chối cấu hình. Tài liệu HIP ghi nhận lỗi (B4), còn tài liệu NVIDIA chưa mô tả hành vi CUDA trong trường hợp này (A8). Trên Metal, lúc soạn lab, điều phối 0 threadgroup không chạy gì và không báo gì. Tệp ghi chú không có tuyên bố của Apple về trường hợp đó. Bộ kiểm thử chỉ chấp nhận kết quả đúng với mã trả về 0.
- **Truyền số phần tử vào tham số cần số byte.** Ba phần tư mảng không được chép lên thiết bị. Kernel sẽ thấy mẫu điền của trình giả lập, nội dung cũ trên CUDA vì `cudaMalloc` không xóa bộ nhớ (A2), hoặc số 0 trên Metal vì `newBufferWithLength` điền 0 (C2).
- **Bỏ qua kiểm tra ngay sau khởi chạy (chỉ họ CUDA).** Câu lệnh khởi chạy không trả về giá trị. Mẫu của NVIDIA và AMD đọc trạng thái lỗi ngay sau câu lệnh (A6 và B2). Trong trình giả lập, lời gọi `cudaDeviceSynchronize` sau đó không báo lệnh khởi chạy đã bị từ chối, nên bản bỏ kiểm tra trả 0 và thất bại ở bài thử cuối. Tài liệu CUDA và HIP đã đối chiếu không nói lời gọi đồng bộ có báo lại lỗi từ chối đó hay không, nên bài thử trên GPU có thể đạt dù lỗi còn đó. Lời gọi điều phối Metal không trả giá trị và không có trạng thái lỗi tương đương để đọc (C5). Vì vậy bản Metal có ba lỗi.

## Tình trạng lời giải tham khảo

Lời giải đã được xác nhận trên Metal, kiểm tra bằng trình giả lập và kiểm tra ở bước biên dịch front-end. Chưa có lượt chạy trên thiết bị CUDA hoặc HIP. Khi đưa từng lỗi trở lại lời giải một cách độc lập, cả bốn lỗi đều làm kiểm thử thất bại trên trình giả lập, còn ba lỗi Metal đều bị phát hiện trên Metal.
