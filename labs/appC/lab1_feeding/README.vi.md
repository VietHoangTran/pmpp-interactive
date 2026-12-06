# Lab C.1 — Ba cách cấp dữ liệu cho kernel

Sách: Phụ lục C, mục C.2 (tr. 624–625), C.3 (tr. 625), C.6 (tr. 626–627, Hình C.1)
và C.8 (tr. 628). Kernel thực hiện tra cứu embedding theo cách sách mô tả (chương 20, tr. 480).
Các lượt chạy, các cách triển khai Metal, phép thử và số đo do nhóm biên soạn bổ sung.
Phụ lục không đưa mã cho C.2 và không nêu số đo thời gian.

Phụ lục C trình bày những nơi dữ liệu kernel có thể nằm và con trỏ nào truy cập được dữ liệu đó
qua các thế hệ phần cứng. Lab này đặt dữ liệu của cùng một kernel ở ba nơi trên mỗi backend
và đo toàn bộ quy trình như trong Hình C.1. CPU tạo bảng, kernel đọc bảng, rồi CPU dùng kết quả.
Kernel đã có sẵn. Bạn viết phần chạy trên máy chủ.

## Kernel

`gatherAdd`: `out[r*cols + c] += table[ids[r]*cols + c]`. Hàng r của kết quả lấy hàng
`ids[r]` của bảng. Đây là thao tác tra embedding theo token, với mỗi hàng bảng là một vector
embedding và mỗi ID ứng với một token. Kernel chạy `passes` lần trên cùng dữ liệu, nên kết quả
bằng `passes` lần các hàng được lấy. Các lượt chạy mô phỏng việc kernel đọc đầu vào nhiều lần.

## Phần bạn thực hiện

Mỗi cách triển khai nhận một `FeedJob` (`feeding.h`), gồm số hàng `rows` và số cột `cols` của bảng,
`count` ID trong bộ nhớ máy chủ do chương trình điều phối sở hữu, số lượt `passes` và hai hàm gọi lại.
`produce` ghi bảng, giống `fread` trong Hình C.1. `consume` đọc kết quả, giống `use_data`.
Với mỗi cách triển khai:

1. Cấp phát bảng, các ID và kết quả trong loại bộ nhớ tương ứng.
2. Gọi `produce` đúng một lần để ghi bảng, rồi chép các ID vào.
3. Khởi tạo kết quả bằng 0.
4. Chạy kernel `passes` lần và bảo đảm lượt cuối đã hoàn tất.
5. Gọi `consume` đúng một lần với con trỏ mà CPU đọc được.
6. Giải phóng vùng nhớ đã cấp phát và trả về 0. Nếu thất bại, in nguyên nhân rồi trả về 1.

**CUDA, HIP và trình giả lập**, trong `work/kernel.cu`:

- `feedExplicit` theo mô hình đơn giản trong sách (tr. 623). `produce` ghi vào bộ nhớ
  `malloc`. Dùng `cudaMalloc` cho ba mảng, `cudaMemcpy` để chép bảng và các ID,
  `cudaMemset` cho kết quả. Chạy các lượt kernel rồi dùng `cudaMemcpy` chép kết quả về
  trước khi gọi `consume`.
- `feedMapped` dùng zero-copy (C.2), nay NVIDIA gọi là bộ nhớ ánh xạ. Dùng `cudaHostAlloc`
  với `cudaHostAllocMapped` cho cả ba mảng. `produce` ghi tại chỗ và kernel nhận cùng
  con trỏ. Đồng bộ, rồi gọi `consume` tại chỗ.
- `feedManaged` theo Hình C.1. Dùng `cudaMallocManaged` với `cudaMemAttachGlobal` cho
  cả ba mảng. Gọi `produce`, chạy các lượt kernel, gọi `cudaDeviceSynchronize` rồi gọi
  `consume`. Tất cả dùng cùng các con trỏ.

**Metal**, trong `work/launch.mm`:

- `feedPrivateCopy` sao chép tường minh. `produce` ghi bộ đệm chia sẻ trung gian. Một
  lệnh blit trong bộ đệm lệnh riêng chép dữ liệu vào bộ đệm riêng. Các lượt kernel chạy
  trên bộ đệm riêng. Một lệnh blit thứ hai chép kết quả vào bộ đệm chia sẻ để gọi `consume`.
- `feedNoCopy` dùng bộ nhớ máy chủ căn theo biên trang, làm tròn chiều dài lên bội số
  kích thước trang rồi bọc bằng `newBufferWithBytesNoCopy` (ch02-facts C2). llama.cpp dùng
  cách này để đưa trọng số mô hình ánh xạ từ tệp cho Metal (appC-facts D4).
- `feedShared` dùng `newBufferWithLength` với lưu trữ dùng chung. `produce` ghi qua
  `contents`.

## Các tệp

- Sửa `work/kernel.cu` và `work/launch.mm` bên dưới dòng `your code below`.
- Các phần được cung cấp sẵn:
  - Phía trên dòng đó có kernel `gatherAddKernel` và `launchGatherAdd` (mỗi lần chạy
    một lượt, 256 luồng mỗi khối), `encodeGatherAdd` (mã hóa một lượt vào bộ mã hóa
    tính toán đang mở), và `waitFor` (chờ bộ đệm lệnh, báo lỗi và cộng thời gian GPU
    cho sao chép hoặc kernel). Hai hàm khởi chạy đều ghi lại bảng đã nhận để kiểm thử.
  - `work/kernel.metal` chứa kernel Metal đã hoàn chỉnh.
  - `feeding.h` chứa cấu trúc công việc và các khai báo.
  - `main.cpp` là chương trình điều phối có bản tham chiếu CPU.
  - `../shared/probe.cu` chứa các phép đo CUDA và HIP.

## Lệnh chạy

- Kiểm thử: chạy `python3 labs/pmpp.py run appC/lab1_feeding --backend emu` trước, rồi
  chạy `python3 labs/pmpp.py run appC/lab1_feeding`. Có thể dùng số lab `C.1` thay cho
  đường dẫn thư mục.
- Đo hiệu năng: `python3 labs/pmpp.py run appC/lab1_feeding --bench` trên thiết bị thật.
- Chạy lời giải tham chiếu bằng cách thêm `--solution`.

## Những điểm lab khác với sách

- **Bộ nhớ ánh xạ hiện dùng chung một con trỏ.** Sách nói con trỏ từ `cudaHostAlloc`
  chưa thể truyền cho kernel và mã máy chủ phải lấy con trỏ khác bằng
  `cudaHostGetDevicePointer()` (tr. 624). Đó là hành vi thời CUDA 2.2. Mọi tiến trình
  CUDA 64 bit hiện có địa chỉ hợp nhất. NVIDIA ghi rằng thiết bị truy cập được bộ nhớ
  `cudaHostAlloc` qua cùng con trỏ, dù có cờ ánh xạ hay không, nên không cần
  `cudaHostGetDevicePointer()` cho vùng nhớ này (appC-facts A3, A5). Kiểm thử xác nhận
  kernel nhận đúng con trỏ mà `produce` đã dùng để ghi. Trình giả lập không có
  `cudaHostGetDevicePointer`, nên lệnh gọi này không biên dịch ở đó. Hãy giữ cờ ánh xạ,
  vì trên HIP cờ này tạo bộ nhớ có độ hạt mịn (B2).
- **Hai tên gọi cho cấp phát bộ nhớ ghim.** Sách dùng `cudaHostAlloc` ở đây và
  `cudaMallocHost` ở chương 23 mà chưa liên hệ hai hàm. Chúng cấp phát cùng loại bộ nhớ,
  một hàm nhận cờ và một hàm không. `cudaHostAllocDefault` “khiến cudaHostAlloc()
  mô phỏng cudaMallocHost()” (infra-facts A8).
- **Bản in Hình C.1** thiếu dấu chấm phẩy sau `cudaDeviceSynchronize()` và lược bỏ
  cấu hình khởi chạy. `feedManaged` có cả hai và kiểm tra từng lệnh gọi.
- **Hai nghĩa của “bộ nhớ hợp nhất”.** Trong sách, CUDA 6 quản lý một vùng các trang mà
  runtime di chuyển giữa hai bộ nhớ vật lý. Apple dùng một bộ nhớ vật lý chung, nơi
  các trang giữ nguyên chỗ (appC-facts, ghi chú thuật ngữ). Metal trên Apple silicon
  không có chế độ được quản lý (ch05-facts C6), nên cách thứ ba dùng bộ đệm chia sẻ.

## Kiểm thử kiểm tra gì

Các kích thước hàng × cột của mảng float gồm 1 × 1, 7 × 3, 64 × 33 và 130 × 17.
Thiết bị thật có thêm 4096 × 256. Có hai tập ID. Tập dày lấy mỗi hàng một lần theo thứ tự.
Tập thưa lấy một hàng trong tám, làm tròn lên, với hạt giống cố định và có thể lặp hàng.
Tập thưa luôn chứa hàng cuối để phát hiện lỗi lệch một. Mỗi trường hợp chạy một hoặc ba lượt.
Với từng cách triển khai và từng trường hợp:

1. Kết quả mà `consume` nhận bằng `passes` lần các hàng lấy từ bản tham chiếu CPU trong
   `main.cpp`, trong phạm vi sai số cho phép. Mọi giá trị đúng cũng phải là số nguyên chính xác,
   vì bảng chỉ chứa số nguyên và kernel chỉ cộng.
2. `produce` và `consume` đều được gọi đúng một lần với con trỏ khác null.
3. Kiểm tra cấu trúc. Với `feedMapped`, `feedManaged`, `feedNoCopy` và `feedShared`,
   bảng mà hàm khởi chạy ghi lại nằm trong vùng nhớ mà `produce` ghi. Hai bên dùng cùng
   con trỏ. Với `feedExplicit` và `feedPrivateCopy`, vùng nhớ phải khác vì đã có sao chép.
   Trên Metal, bộ đệm kernel đọc phải là bộ đệm riêng.
4. Với `feedNoCopy`, địa chỉ mà `produce` ghi qua phải là bội số của kích thước trang
   (`getpagesize()`).

Bản khởi đầu chưa sửa trả về -1 ở mọi hàm, nên tất cả trường hợp đều thất bại.

## Phạm vi của kiểm thử

- **Thiếu đồng bộ.** Trên trình giả lập, mọi lệnh đều đồng bộ và `cudaHostAlloc` cùng
  `cudaMallocManaged` chỉ cấp phát bộ nhớ máy chủ thông thường. Một bản `feedMapped`
  hoặc `feedManaged` thiếu `cudaDeviceSynchronize` trước `consume` vẫn qua kiểm thử
  ở đó, và tác động lên thời gian không bộc lộ. Trên thiết bị thật, Linux với Bộ nhớ hợp nhất
  đầy đủ có thể bị tranh chấp dữ liệu vì `consume` đọc khi GPU còn ghi. Với bộ nhớ được
  quản lý, hệ thống có `ConcurrentManagedAccess` bằng 0 gặp lỗi phân đoạn. Nhóm này gồm
  mọi hệ Windows và WSL (appC-facts A10).
- **Kết quả không bắt đầu bằng 0.** Một vùng vừa cấp phát trong trình giả lập chứa các byte
  được đọc như số float xấp xỉ −3 × 10⁻¹⁶. Khi cộng, giá trị này thường mất đi, trừ khi bảng chứa 0.
  Phép kiểm tra số nguyên ở bước 1 phát hiện lỗi nếu hàng được lấy có số 0, như trong các
  trường hợp 64 × 33 và 130 × 17. Trên Metal, `newBufferWithLength` xóa về 0 bộ nhớ
  cấp phát (ch02-facts C2), còn bộ nhớ từ `posix_memalign` có thể giữ dữ liệu cũ.
  Trên máy dùng để xây lab, bỏ `memset` khỏi `feedNoCopy` làm hỏng phần lớn trường hợp.
- **Đọc kết quả trước khi chờ trên Metal.** Trên máy dùng để xây lab, khi đó cách dùng
  bộ đệm chia sẻ trả về toàn số 0 và trượt mọi trường hợp. Metal chỉ quy định rằng chương trình
  phải bảo đảm thứ tự, không bảo đảm kết quả sẽ luôn là số 0 (ch05-facts C6).
- **Căn chỉnh trên Metal.** Trên cùng máy đó, `newBufferWithBytesNoCopy` chấp nhận bộ nhớ
  chưa căn theo biên trang và kết quả vẫn đúng. Tài liệu Apple yêu cầu căn trang (ch02-facts C2).
  Lỗi này được phát hiện ở bước kiểm thử 4.
- Kiểm thử chưa phát hiện rò rỉ bộ nhớ hay từng lệnh giải phóng có khớp với lệnh cấp phát
  tương ứng hay không. Trên trình giả lập, tất cả đều là `free`.
- Tốc độ được xác định bằng phép đo hiệu năng.

## Dự đoán trước khi đo

Dùng quy tắc hòa vốn ở C.2 để dự đoán. Nhóm biên soạn suy ra quy tắc này từ lời khuyên
của sách, rằng zero-copy phù hợp với dữ liệu kernel đọc “thỉnh thoảng và thưa thớt” (tr. 625).
Trên GPU rời, cách sao chép tường minh chuyển toàn bộ bảng qua đường kết nối một lần rồi đọc
bộ nhớ thiết bị. Cách ánh xạ chỉ truyền dữ liệu được truy cập, nhưng truyền lại sau mỗi lần
kernel đọc. Bộ nhớ thiết bị nhanh hơn đáng kể. Sách cho rằng băng thông đường kết nối
dưới một phần mười (tr. 625), và dòng phép thử đo cả hai trên máy bạn. Vì thế, cách ánh xạ
thường nhanh hơn khi tổng lượng kernel đọc nhỏ hơn khoảng một bảng. Phép đo in lượng này
dưới tên `touched`, bằng số byte đã đọc qua mọi lượt chia kích thước bảng. Giá trị là 1 với
`dense1`, 8 với `dense8` và 1/64 với `sparse1`.

Ghi dự đoán trước. Ba mục đầu xuất hiện trong bài học theo các ID trong ngoặc.

1. CUDA hoặc HIP, `sparse1`: thời gian sao chép tường minh chia thời gian dùng ánh xạ (`appC/labs/p-sparse`).
2. CUDA hoặc HIP, `dense8`: thời gian dùng ánh xạ chia thời gian sao chép tường minh (`appC/labs/p-repeat`).
3. Metal, `dense8`: thời gian chép vào bộ đệm riêng chia thời gian dùng bộ đệm chia sẻ.
   Dự đoán thêm xem dùng bộ đệm không sao chép có khác dùng bộ đệm chia sẻ hay không
   (`appC/labs/p-metal`). Trên Apple silicon, bộ nhớ CPU và GPU không bị ngăn bởi đường
   truyền liên bộ nhớ (appC-facts C2). Apple ghi rằng Metal “có thể áp dụng tối ưu bổ sung
   với tài nguyên riêng” và không nêu cụ thể.
4. Tra mô hình bộ nhớ được quản lý của máy bạn. Phép đo CUDA và HIP in mô hình trước
   các số đo, còn mục C.7 giải thích cả bốn. Hãy dự đoán `managed` giống cách nào.
   Với Bộ nhớ hợp nhất đầy đủ trên Linux, trang thường di chuyển tới bộ xử lý dùng nó,
   nên sau lượt đầu kết quả giống cách sao chép tường minh (A11). Windows và WSL
   chuyển theo lô khi GPU bắt đầu và chuyển ngược khi đồng bộ (A10). AMD thiếu XNACK
   giống bộ nhớ ánh xạ vì `hipMallocManaged` “hoạt động giống hipMallocHost” (B5).

## Đọc kết quả

Mỗi hàng của bảng có 256 số float, và số hàng được chọn để vừa một phần tám dung lượng
thiết bị báo cáo. CUDA và HIP dùng `totalGlobalMem`. Metal dùng giá trị nhỏ hơn của
`maxBufferLength` và `recommendedMaxWorkingSetSize`. Lab giới hạn bảng ở mức 256 MiB
để thời gian chạy ngắn. Các dòng đầu in số byte đã chọn và lý do.

- CUDA và HIP in mô hình bộ nhớ hợp nhất, gồm ba thuộc tính ở appC-facts A14 và tên
  mô hình ứng với chúng. Tiếp theo, phép thử dùng sự kiện để đo `cudaMemcpy` từ bộ nhớ
  ghim của máy chủ sang thiết bị và `cudaMemcpy` trong bộ nhớ thiết bị, cùng kích thước
  với bảng, rồi lấy số tốt nhất. Băng thông thiết bị tính cả byte đọc lẫn byte ghi.
  Tỷ lệ trên máy bạn là số để đối chiếu với mức “dưới 10%” trong sách. `feedExplicit`
  sao chép từ bộ nhớ `malloc`, vốn chưa được ghim, nên băng thông có thể thấp hơn
  số của phép thử (ch02-facts A16).
- Metal in địa chỉ CPU (`contents`) và địa chỉ GPU (`gpuAddress`, từ macOS 13)
  có bằng nhau hay không, với cả bộ đệm chia sẻ và bộ đệm không sao chép. Apple chưa nêu
  kết quả cho hai loại bộ đệm này. Đây là quan sát trên máy của bạn (appC-facts C3).
- Mỗi tải công việc và cách triển khai có một dòng. `seconds` đo toàn bộ lời gọi cấp dữ liệu,
  lấy kết quả tốt nhất sau một lời gọi khởi động không đo thời gian. Nó gồm cấp phát,
  `produce`, sao chép, các lượt kernel, đồng bộ, `consume` và giải phóng. Trên Metal,
  `GPU copy` và `GPU kernels` cộng `GPUEndTime - GPUStartTime` cho các bộ đệm lệnh chuyển
  tới `waitFor`, tương ứng với sao chép và kernel (ch05-facts C9).
- Thời gian đo bao gồm cấp phát vì hàm trong Hình C.1 cũng cấp phát. Bộ cấp phát máy chủ
  có thể trả lại bộ nhớ đã giữ giữa hai lần gọi, trong khi `newBufferWithLength` xóa về 0
  vùng nó cấp (ch02-facts C2). Chênh lệch giữa hai cách có thể đến từ cấp phát. Hãy xem
  các cột GPU trước khi kết luận về chi phí sao chép.
- Các dòng cuối tính các tỷ lệ đã dự đoán.

Phép đo kiểm tra kết quả của lần khởi động và lần gọi cuối. Kết quả sai sẽ được báo mà
không kèm thời gian. Các con số phản ánh máy của bạn với một kích thước bảng cụ thể.

## Các backend khác nhau ở đâu

- **CUDA**: bộ nhớ ánh xạ là bộ nhớ ghim của máy chủ. Hai bên dùng chung con trỏ nhờ địa chỉ
  hợp nhất, với mỗi lần truy cập đi qua đường kết nối (A3). Bộ nhớ được quản lý gây lỗi trang
  rồi di chuyển từng trang khi `ConcurrentManagedAccess` bằng 1 (A11) và di chuyển theo lô
  khi thuộc tính bằng 0 (A10).
- **HIP**: dùng các lệnh tương ứng qua `pmpp/vendors/hip.h`. `hipHostMalloc` với cờ ánh xạ
  tạo bộ nhớ có độ hạt mịn (B2). `hipMallocManaged` chỉ di chuyển trang khi bật XNACK
  (`HSA_XNACK=1`) và có trình điều khiển hỗ trợ HMM. Nếu thiếu các điều kiện đó, nó hoạt động
  như bộ nhớ ghim của máy chủ (B5). `cudaMallocManaged` và `cudaMemAttachGlobal` chuyển
  sang HIP qua hai định nghĩa tạm trong `feeding.h` cho tới khi tệp tiêu đề chung ánh xạ chúng.
  Phần này chưa chạy trên GPU AMD.
- **Metal**: một bộ nhớ dùng chung. Bộ đệm chia sẻ không cần sao chép (ch05-facts C6).
  Bộ đệm riêng không có địa chỉ CPU (ch02-facts C2). Bộ đệm không sao chép bọc bộ nhớ
  căn trang của bạn (C2). Tài liệu Apple silicon chưa mô tả chế độ được quản lý hay
  cơ chế di chuyển khi GPU gặp lỗi trang (appC-facts C5).

## Thử thêm

- `feedExplicit` chuyển qua bộ nhớ trung gian `malloc`. Thử dùng `cudaMallocHost`
  rồi so sánh băng thông sao chép với phép thử. Khi đã ghim bộ đệm, có còn cần vùng
  trung gian hay có thể để `produce` ghi thẳng bộ đệm ghim và sao chép từ đó?
- Nạp trước bảng vào thiết bị trong `feedManaged` trước lượt đầu. Từ CUDA 13, lệnh
  nhận `cudaMemLocation` (appC-facts A14). Tệp tiêu đề mặc định của HIP vẫn nhận thiết
  bị kiểu `int` (B6), nên dùng `#if`. Cả hai trình giả lập đều không có lệnh này.
  Hãy chạy phần thử thêm trên thiết bị thật.

## Tình trạng lời giải tham chiếu

Đã xác minh trên Metal bằng kiểm thử và đo hiệu năng. Đã kiểm tra trong trình giả lập và
kiểm tra cú pháp cho `kernel.cu` và `../shared/probe.cu`. Với phần truy vấn mô hình,
kiểm tra cú pháp chỉ xét nhánh trình giả lập. Các nhánh CUDA và HIP dùng thuộc tính
thiết bị chưa được khai báo trong tệp tiêu đề mô phỏng. Lời giải chưa được chạy để xác
minh trên CUDA hay HIP.
