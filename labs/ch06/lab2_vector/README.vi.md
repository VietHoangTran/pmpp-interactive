# Lab 6.2 · Đọc vectơ và xử lý đúng biên

Tham khảo sách §6.3 (trang 138–139), Hình 6.12, Bài tập 4 (trang 155) và
§6.5 (trang 141–143) về vòng lặp khi tăng lượng việc mỗi luồng.

Hình 6.12 viết lại phép cộng vectơ để mỗi luồng cộng bốn cặp số float. Mỗi
đầu vào dùng một lượt đọc 16 byte, và đầu ra dùng một lượt ghi 16 byte.
Hình chỉ khởi chạy một phần tư số luồng và để việc xử lý biên cho Bài tập 4.
Mã theo bản in đọc vượt cuối mảng khi n không chia hết cho 4. Mục 6.5 còn
dùng cùng kernel làm ví dụ tăng lượng việc mỗi luồng. Lab tách hai ý đó:
bạn viết hai kernel cùng giao cho mỗi luồng các phần tử `4i` đến `4i+3`,
rồi đo so với kernel một float mỗi luồng.

**Phần bạn làm**

- `vecAdd4Kernel` và `launchVecAdd4` xử lý bốn phần tử mỗi lệnh. Với nhóm
  đầy đủ, đọc một `float4` từ `x`, một từ `y` rồi ghi một `float4` vào
  `z`, dùng phép ép kiểu như trong sách. Nhóm cuối có 1 đến 3 phần tử thì
  xử lý từng float. Luồng có nhóm bắt đầu ngoài mảng không làm gì. Khởi
  chạy `ceil(ceil(n / 4) / 256)` khối, mỗi khối 256 luồng.
- `vecAddCoarseKernel` và `launchVecAddCoarse` xử lý bốn phần tử mỗi luồng
  và một float mỗi lượt truy cập. Đây là vòng lặp của mục 6.5 với hệ số 4.
  `iStart` bằng bốn lần chỉ số luồng toàn cục, vòng lặp chạy `c` từ 0 đến
  3 với `#pragma unroll`, và từng chỉ số phần tử được so với n.

## Tệp

- Với CUDA, HIP hoặc trình giả lập, sửa hai kernel và cấu hình khởi chạy
  trong `work/kernel.cu`.
- Với Metal, sửa `work/kernel.metal` (`vec_add4`, `vec_add_coarse`) và
  `work/launch.mm` (`encodeVecAdd4`, `encodeVecAddCoarse`). `vec_add4`
  khai báo ba buffer dưới dạng `float4` cho nhóm đầy đủ và nhận lại cùng
  ba buffer dưới dạng `float` cho phần dư. Vì vậy `encodeVecAdd4` gắn
  mỗi buffer hai lần ở hai chỉ số.
- Bản cơ sở một float mỗi luồng ở `provided/vecadd.cu`,
  `provided/vecadd.metal` và `provided/vecadd_launch.mm` được cung cấp sẵn.
  Hãy giữ nguyên các tệp đó.

## Lệnh

- Kiểm thử bằng `python3 labs/pmpp.py run 6.2 --backend emu`, rồi chạy
  `python3 labs/pmpp.py run 6.2`.
- Đo trên GPU bằng `python3 labs/pmpp.py run 6.2 --bench`.

## Kiểm thử bao phủ những gì?

Cả hai kernel chạy với n = 1, 2, 3, 4, 5, 7, 8, 9, 255, 256, 257, 1023,
1024 và 1025. Trên GPU, thử thêm 2^20, 2^20 + 3 và 10.000.001. Các trường
hợp này gồm mọi số dư của n khi chia cho 4, gồm một khối, nhiều khối và
khối cuối không đầy.

- Mỗi mảng chứa đúng n số float. Trên trình giả lập, AddressSanitizer chỉ
  dòng xảy ra lượt truy cập `float4` vượt cuối mảng. GPU có thể không báo
  lỗi đó, nên hãy bắt đầu với `emu`.
- `z` được điền NaN trước khi chạy để phát hiện phần tử bị bỏ sót. Thông báo
  cho biết phần tử thuộc nhóm đầy đủ hay nhóm cuối.
- Kết quả được so với bản tham chiếu CPU theo dung sai.
- Con trỏ trỏ tới đầu vùng cấp phát nên đã căn chỉnh 16 byte. Kiểm thử
  không truyền con trỏ lệch như `x + 1` vì trình giả lập không phân biệt
  truy cập `float4` lệch và đúng căn chỉnh.

## Căn chỉnh theo backend

Phép ép kiểu cần con trỏ căn chỉnh 16 byte. Xem tài liệu từng hãng trong
`notes/today/ch06-facts.md` và `notes/today/infra-facts.md`.

- CUDA: tài liệu tham chiếu không mô tả phép ép kiểu. Blog NVIDIA hướng
  dẫn cách này và yêu cầu con trỏ sau khi ép kiểu căn chỉnh theo kích
  thước vectơ (A11). `cudaMalloc` căn chỉnh ít nhất 256 byte (A3).
- HIP: tệp tiêu đề có `float4` cùng tên với CUDA, căn chỉnh 16 byte. Các
  trang AMD đã đối chiếu không mô tả phép ép kiểu (B5, infra B6).
- Metal: cách được ghi trong tài liệu là khai báo bộ đệm dạng
  `device const float4*` (C3, infra C7), như `vec_add4` dùng. Phép ép
  kiểu con trỏ biên dịch được và có trong MLX, llama.cpp, nhưng đặc tả
  không mô tả. Apple cũng nêu chỉ số `uint` có thể ngăn tạo lượt đọc
  vectơ, nên kernel Metal dùng `int` (C3). Tài liệu không nêu GPU thực
  thi bao nhiêu lượt truy cập cho một `float4`.

## Dự đoán trước khi đo

1. Dự đoán mức tăng tốc của `vec4` so với `scalar` ở kích thước lớn nhất
   phép đo chọn. Hai lượt đọc vectơ thay tám lượt đọc vô hướng, giảm 75%
   số lệnh đọc cho cùng dữ liệu (trang 139). Bản vô hướng đã gộp truy cập
   và đạt mức chiếm dụng tối đa (trang 138), chuyển 12 byte mỗi phép cộng.
   Mức giảm lệnh sẽ chuyển thành mức giảm thời gian bao nhiêu?
2. Dự đoán `coarse4` nhanh hơn, bằng hay chậm hơn `scalar`. Trước khi
   trả lời, áp dụng quy tắc mục 6.1 cho một lệnh đọc của mỗi kernel.
   Địa chỉ của hai luồng liền kề cách nhau bao xa? Đối chiếu Bài tập 1,
   trang 154–155.

## Đọc kết quả

Phép đo tăng n từ 2^22 cho tới khi bản cơ sở mất hơn 5 ms, tối đa 2^26,
và giữ ba mảng trong một phần tư dung lượng thiết bị báo. Nó in một
dòng cho mỗi kernel ở n đã chọn.

- `time ms` là thời gian thấp nhất trong năm lần chạy.
- `GB/s` là 12 byte mỗi phần tử chia thời gian. Đây là số byte phép cộng
  cần, nên có thể khác lượng byte hệ thống bộ nhớ thực sự chuyển.
- `vs scalar` là thời gian bản cơ sở chia thời gian kernel này.

Kết quả là số đo của ba kernel ở một kích thước trên máy bạn. Mục 6.3
đọc các dòng số đo này.

## Thử thêm

Kernel theo từng phần tử của PyTorch cho CUDA và ROCm áp dụng Bài tập 4
và còn kiểm tra căn chỉnh. `aten/src/ATen/native/cuda/MemoryAccess.cuh`
kiểm tra địa chỉ từng tensor khi chạy. `can_vectorize_up_to` trả về 8,
4, 2 hoặc 1 để chọn độ rộng vectơ, rồi dùng truy cập vô hướng nếu cần
(tài liệu Chương 6, D4). Backend CUDA và HIP của llama.cpp chép 16 byte
mỗi lần bằng phép ép kiểu tương tự và có hàm kiểm tra căn chỉnh tensor
(D1). Hãy thử suy nghĩ: `vecAdd4Kernel` cần thay đổi gì để chấp nhận
`x + 1`?
