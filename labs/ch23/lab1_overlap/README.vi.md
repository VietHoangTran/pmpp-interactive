# Lab 23.1: che thời gian sao chép bằng kernel

Mục 23.3 của sách (tr. 553–563) trình bày stream và tham số khởi chạy thứ tư (tr. 556),
`cudaStreamSynchronize` (tr. 559), `cudaMemcpyAsync` (tr. 560) và bộ nhớ ghim (tr. 562–563).
Sách chồng lấp trao đổi halo qua mạng với việc tính các hàng bên trong của stencil.
Khóa học xây dựng kernel, pipeline chia phần, phiên bản Metal và các phép đo. Pipeline
sao chép và chạy kernel dựa trên NVIDIA (Best Practices Guide 10.1.2,
`notes/today/ch23-facts.md` A7), còn mẫu Metal dựa trên Apple (C5).

Vòng chạy trong Chương 2 sao chép đầu vào sang thiết bị, chạy kernel rồi sao chép đầu ra về.
Các lõi GPU rảnh trong lúc liên kết sao chép, còn liên kết rảnh trong lúc các lõi tính.
Áp dụng cách của mục 23.3 trên một GPU bằng cách chia việc thành nhiều phần để sao chép
phần 2 trong khi kernel xử lý phần 1. Trong lab này, bạn viết pipeline rồi đo thời gian
mà thiết bị của bạn tiết kiệm được.

## Kernel

`polyKernel` tính `out[i] = p(in[i])`, với p là đa thức bậc `degree`, hệ số cố định
(0,5 ở lũy thừa chẵn và −0,25 ở lũy thừa lẻ). Quy tắc Horner dùng `degree` phép
nhân-cộng cho mỗi phần tử. Kernel mô phỏng một lớp tính từng phần tử có độ nặng điều chỉnh được.
Lab chọn bậc sao cho thời gian kernel gần bằng thời gian sao chép đầu vào, khi chồng lấp
có thể giảm nhiều thời gian nhất.

## Phần bạn viết

Quy tắc chung cho hai backend. Phần k là `[k*n/chunks, (k+1)*n/chunks)` theo phép
chia nguyên. Bỏ qua phần rỗng, có thể xuất hiện khi n nhỏ hơn `chunks`. Đánh số các
phần đưa vào hàng đợi theo thứ tự j = 0, 1, 2, ...

**CUDA, HIP và trình mô phỏng thiết bị**, trong `work/kernel.cu`, hàm `runStaged(job, streams, chunks, order)`.

1. Tạo `streams` stream bằng `cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)`.
2. Đưa phần j vào stream `j mod streams`. Gọi `cudaMemcpyAsync` để chép phần của `hostIn`
   sang `d_in`, gọi `launchPoly` tính từ `d_in` vào `d_out`, rồi gọi `cudaMemcpyAsync`
   chép phần của `d_out` về `hostOut`. Dùng cùng độ lệch ở mọi bước.
3. `Order::Depth` phát đủ lệnh cho từng phần (sao chép vào 0, kernel 0, sao chép ra 0,
   sao chép vào 1, ...). `Order::Breadth` phát mọi lệnh sao chép vào trước, rồi mọi kernel,
   rồi mọi lượt sao chép ra.
4. Đồng bộ mọi stream, hủy từng stream đúng một lần rồi trả 0. Nếu có lỗi CUDA, in lỗi
   và trả 1 bằng macro `CHECK`.

Trình điều khiển lab sở hữu `d_in`, `d_out` và các buffer host. Tùy bài kiểm tra, buffer
host dùng bộ nhớ ghim (`cudaMallocHost`) hoặc bộ nhớ heap có thể phân trang.

**Metal**, trong `work/launch.mm`, hàm `runInFlight(job, buffers, chunks)`. Dùng mẫu
chồng lấp công việc CPU và GPU của Apple (C5), với K = `buffers`.

1. Tạo K vị trí, mỗi vị trí gồm một cặp buffer chia sẻ đủ lớn cho phần dài nhất.
   Dùng hàm có sẵn `slotBuffer`.
2. Tạo một dispatch semaphore có giá trị ban đầu là K.
3. Với phần j, đợi semaphore. Nếu vị trí `j mod K` còn giữ phần cũ, dùng `waitFor` đợi
   bộ đệm lệnh của nó rồi chép đầu ra vào `hostOut`. Chép đầu vào từ `hostIn` vào vị trí.
   Mã hóa bằng `encodePoly` trong một bộ đệm lệnh riêng. Thêm hàm xử lý hoàn tất chỉ để
   báo semaphore rồi gửi bộ đệm lệnh.
4. Sau phần cuối, dùng `waitFor` với các vị trí còn đang xử lý, theo thứ tự cũ nhất
   trước, rồi rút kết quả.

Việc rút kết quả chạy trên luồng của bạn. Apple mô tả hàm xử lý hoàn tất được gọi ngay
sau khi GPU chạy xong lệnh (infra-facts C12). Các ghi chú nguồn không xác định luồng
chạy hàm đó. Lab làm giống mẫu của Apple, dùng hàm này để trả một lượt cho semaphore (C5).

## Các tệp

- Sửa bên dưới dòng `your code below` trong `work/kernel.cu` (`runStaged`) và
  `work/launch.mm` (`runInFlight`).
- Đã có sẵn phía trên dòng đó:
  - `kernel.cu` có `polyKernel` và `launchPoly(d_in, d_out, count, degree, stream)`.
    Kernel dùng 256 luồng mỗi khối. Hàm khởi chạy ghi lại mỗi lượt cho bài kiểm tra và
    từ chối số phần tử dưới 1. Lưới 0 khối là lỗi trên CUDA. Mọi backend từ chối trường
    hợp đó để kết quả kiểm tra nhất quán. Hàm `runSerial` là đường chạy tuần tự ở Chương 2.
  - `launch.mm` có `encodePoly(encoder, inBuf, inOffset, outBuf, outOffset, count, degree)`
    để ghi lại các buffer và từ chối phạm vi vượt cuối buffer. Hàm `waitFor` đợi, báo bộ đệm
    lệnh bị lỗi và cộng thời gian GPU. Hàm `runSerialMetal` chạy đường cơ sở trong một
    bộ đệm lệnh. Tệp cũng có `slotBuffer`.
- Các tệp cung cấp sẵn gồm `work/kernel.metal` (hoàn chỉnh), `overlap.h` (kiểu công việc,
  `Order` và mọi khai báo), `main.cpp` (trình điều khiển, kết quả CPU tham chiếu, hiệu chỉnh
  và phép đo), và `probe.cu` (số bộ máy sao chép, cấp phát ghim và phép đo từng phần
  trên CUDA và HIP).

## Lệnh chạy

- Kiểm tra bằng `python3 labs/pmpp.py run 23.1 --backend emu` trước, rồi
  `python3 labs/pmpp.py run 23.1`.
- Đo bằng `python3 labs/pmpp.py run 23.1 --bench` trên thiết bị thực.
- Thêm `--solution` để chạy lời giải tham khảo.

## Lab khác sách ở đâu

- **Stream không chặn.** Sách tạo stream bằng `cudaStreamCreate` (tr. 556) hoặc
  `cudaStreamDefault` với mức ưu tiên (tr. 558). Đó là các stream kiểu blocking. Công việc
  xếp vào stream mặc định kiểu cũ đợi các stream ấy rồi buộc chúng đợi lại (ch23-facts
  A3, A9). `runSerial` và các phép đo của trình điều khiển dùng stream mặc định, nên lab
  tạo stream với `cudaStreamNonBlocking`.
- **Mức ưu tiên.** Lab có một loại công việc. Ưu tiên là gợi ý lập lịch dành cho kernel,
  không áp dụng cho sao chép (A2), và ROCm mặc định bỏ qua ưu tiên (B2).
- **Event.** Sách dùng event vì ba kernel ở ba stream góp vào một chuẩn (tr. 559–560).
  Trong lab, ba thao tác của mỗi phần ở cùng stream và chạy theo thứ tự của stream đó.
- **Bộ nhớ ghim.** Sách nói `cudaMemcpyAsync()` cần bộ nhớ host được ghim (tr. 563).
  Theo tài liệu NVIDIA, lời gọi vẫn hoạt động với bộ nhớ có thể phân trang nhưng có
  thể chạy đồng bộ và mất chồng lấp (A6). Header HIP nêu hành vi tương tự (B4). Bài kiểm
  tra chạy cả hai loại bộ nhớ và phép đo cho biết chênh lệch.
- **Buffer chia sẻ trên Metal.** Trên Apple silicon, CPU và GPU truy cập cùng một buffer.
  Tài liệu không nêu bộ máy sao chép riêng (C4). Công việc cần che là thời gian CPU nạp
  đầu vào và rút kết quả từ buffer chia sẻ. Một luồng CPU làm cả hai, nên có hai làn:
  CPU nạp + rút và GPU chạy kernel. Cận dưới là thời gian của làn dài hơn, tức n nhân
  max(nạp + rút, kernel) với thời gian mỗi phần. Khi hai làn bằng nhau, trường hợp tốt nhất
  là một nửa thời gian tuần tự. Chi phí mỗi phần, thời gian đợi vị trí rảnh và việc dùng
  chung bộ nhớ làm giảm lợi ích đó. Các hàng `inflight` đo mức giảm thực tế.

## Bài kiểm tra làm gì?

Các kích thước n là 1, 7, 1.000, 4.099 và 65.536 số float. Thiết bị thực chạy thêm kích
thước của phép đo bên dưới. Dùng đa thức bậc 7 và đầu vào trong khoảng [−0,75, 0,75]
từ hạt giống cố định.

- **CUDA, HIP và trình mô phỏng thiết bị.** Các cặp (số stream, số phần) gồm (1, 1),
  (1, 4), (2, 2), (3, 5), (4, 16) và (8, 3). Với n = 7, thử thêm (2, 16) và (3, 16)
  để có phần rỗng xen phần đầy. Ở kích thước phép đo, thêm (4, 64). Thử cả hai thứ tự phát
  lệnh và cả bộ nhớ host ghim lẫn có thể phân trang. Trên trình mô phỏng thiết bị, hai
  loại dùng chung cách cấp phát.
- **Metal.** K = 1, 2, 3, 4 với số phần 1, 4, 2, 5, 16, 3, và thêm 64 ở kích thước
  phép đo.

Với mỗi ca:

1. `hostOut` khớp phép tính Horner trên CPU trong `main.cpp` trong sai số tương đối.
   Metal mặc định không dùng số học IEEE nghiêm ngặt. `hostOut` bắt đầu với NaN nên phần
   không được chép về vẫn hiện là NaN. `hostIn` giữ nguyên.
2. Với nhóm CUDA, dữ liệu ghi từ `launchPoly` cho biết mỗi phần tử được tính đúng một
   lần, mỗi phần không rỗng có một lượt khởi chạy đúng biên, đầu vào và đầu ra ở cùng độ lệch,
   không có lượt bị từ chối hoặc vào stream mặc định. Có `min(streams, non-empty chunks)`
   stream riêng, và các phần kề nhau dùng stream khác nhau khi `streams` từ 2 trở lên.
3. Với Metal, dữ liệu ghi từ `encodePoly` cho biết mỗi phần không rỗng có một lượt
   dispatch đúng kích thước, tối đa K buffer đầu vào, và các phần liền nhau dùng buffer
   khác khi K từ 2 trở lên. Mỗi bộ đệm lệnh có một `waitFor`. Phần j được mã hóa sau tối
   đa `max(0, j - K + 1)` lần đợi. Điều kiện cuối giữ đúng cách vận hành pipeline: nếu CPU
   đợi thêm dù vị trí đã rảnh, GPU có thể rảnh trong khi CPU nạp dữ liệu.
4. Trên trình mô phỏng thiết bị, AddressSanitizer chặn truy cập vượt mảng và chỉ ra dòng
   nguồn. Khi stream bị hủy hai lần, nó báo cả hai dòng. Quên hủy stream khiến ca kiểm
   tra thất bại vì số byte heap đang dùng sau lời gọi phải bằng trước đó. LeakSanitizer
   có thể báo khi tiến trình thoát, nhưng trên máy Mac dùng để xây lab, nó báo không hỗ
   trợ detect_leaks.

Các đường cơ sở được kiểm tra âm thầm. Báo cáo chỉ hiện ca nào thất bại. Mã khởi đầu
trả −1 từ `runStaged` và `runInFlight`, nên mọi ca đều thất bại trước khi điền lời giải.

## Giới hạn của bài kiểm tra

- **Thời gian trên trình mô phỏng thiết bị.** Lời gọi stream chạy đồng bộ và đã hoàn tất
  khi trả về. Vì thế `runStaged` thiếu `cudaStreamSynchronize` trước khi trả về, gọi
  `cudaDeviceSynchronize` sau mỗi phần, hoặc dùng buffer có thể phân trang đều qua kiểm
  tra. Khi sửa lời giải tham khảo theo từng cách trong hai cách đầu, mọi ca vẫn qua.
  Cách thứ hai và thứ ba chỉ thể hiện qua phép đo trên GPU. Cách đầu gây tranh chấp trên
  GPU vì lời gọi có thể trả về trong lúc dữ liệu còn đang được chép vào `hostOut`. Bắt
  được lỗi hay không tùy thời điểm.
- **Stream của thao tác sao chép.** Bản ghi chỉ lưu các lượt khởi chạy kernel. Nếu sao
  chép nằm ở stream khác kernel của cùng phần, GPU có thể gặp tranh chấp mà trình mô
  phỏng thiết bị không thấy.
- **Chiều sâu và chiều rộng.** Hai thứ tự phát cùng nhóm thao tác. Có thể thấy chênh
  lệch khi đo thời gian trên thiết bị.
- **Tính `k*n` bằng `int`.** Kích thước kiểm tra nhỏ nên không bị tràn. Ở kích thước
  phép đo, tích có thể tràn khi chia 64 phần. Vì thế thiết bị thực có một ca 64 phần.
- **Semaphore.** Đợi bộ đệm lệnh của vị trí buffer đã đủ để giữ tính đúng, nên
  `runInFlight` không có semaphore vẫn qua. Hãy giữ semaphore để điều tiết tốc độ theo
  cách Apple mô tả (C5), và giữ số lần đợi và báo cân bằng. Trên máy dùng để xây lab,
  giải phóng một dispatch semaphore có bộ đếm thấp hơn giá trị ban đầu khiến tiến trình dừng.

## Dự đoán trước khi đo

Dùng mô phỏng ở mục 23.3. Trên CUDA và HIP, trình điều khiển chọn bậc sao cho kernel mất
gần bằng thời gian sao chép vào. Bắt đầu bằng cấu hình ba công đoạn bằng nhau. Trên
Metal, nó chọn kernel mất gần bằng thời gian nạp + rút. Hãy ghi các dự đoán dưới đây.
Bài học lưu ba dự đoán đầu theo mã trong ngoặc.

1. CUDA hoặc HIP: thời gian tuần tự chia thời gian chia giai đoạn khi dùng 4 stream,
   16 phần, phát theo chiều sâu và dùng bộ nhớ ghim (`ch23/labs/p-staged`). Trên CUDA,
   đọc `asyncEngineCount` từ `python3 labs/pmpp.py doctor` hoặc các dòng đầu của phép đo
   và hàng `parts`, rồi đặt số bộ máy tương ứng trong mô phỏng. Trên HIP, trường này là
   hằng số nên không cho biết số bộ máy sao chép (B3).
2. Cùng tỉ số với buffer host có thể phân trang (`ch23/labs/p-pageable`).
3. Metal: thời gian dùng 1 buffer chia thời gian dùng 3 buffer đồng thời ở 16 phần. Chọn
   chế độ Metal và đặt kernel dài bằng nạp + rút (`ch23/labs/p-metal`). Dự đoán thêm
   mà không cần lưu: dùng 3 buffer sẽ gần một nửa thời gian tuần tự đến mức nào?
4. Dự đoán không lưu: phát theo chiều rộng có khác chiều sâu trên GPU của bạn không?
   Mô phỏng cho thấy có thể khác khi một bộ máy sao chép phục vụ thao tác theo thứ tự
   phát lệnh (E2). NVIDIA không công bố thứ tự đó và cũng không nêu các hàng đợi sao
   chép thay đổi nó ra sao (A7, A8).

Sau khi chạy, cấu hình thiết bị của bạn trong mô phỏng vẽ kết quả chia giai đoạn đã
đo được cạnh đường mô hình.

## Đọc kết quả

Kích thước lấy số phần tử float vừa trong một phần mười sáu bộ nhớ báo về. Dùng
`totalGlobalMem` trên CUDA và HIP. Trên Metal dùng giá trị nhỏ hơn giữa `maxBufferLength`
và `recommendedMaxWorkingSetSize`. Giới hạn trên là 64 Mi phần tử float, tức 256 MiB
mỗi mảng. Đây là tham số để giữ phép đo ngắn. Các dòng đầu in kích thước và cách chọn.

- **CUDA và HIP** in `asyncEngineCount` và `concurrentKernels`. Theo NVIDIA, với một
  bộ máy sao chép, hai chiều không chạy cùng lúc. Với hai bộ máy, hai chiều có thể
  chạy đồng thời (A7). Trên ROCm, `asyncEngineCount` là hằng số của runtime (B3).
- **Hiệu chỉnh.** Đo thời gian sao chép vào của toàn mảng từ bộ nhớ ghim bằng event,
  lấy lần nhanh nhất. Đo kernel ở bậc 1, 2, 4, ... đến khi mất gấp đôi thời gian sao
  chép, rồi thử một bậc giữa hai bậc cuối. Lab in và dùng bậc có thời gian gần với sao
  chép nhất cho mọi hàng. Trên Metal, lab so với nạp + rút vì CPU làm cả hai tuần tự
  trên một luồng, và đo kernel trong `runSerialMetal`, giống hàng `serial`. Ở bậc thấp,
  thời gian kernel có thể giữ nguyên vì chi phí đọc và ghi mảng chi phối (tỉ số của
  Chương 5). Nếu thời gian không tăng hoặc bậc thấp mất lâu hơn bậc cao, có thể chương
  trình khác dùng GPU hoặc CPU trên Metal. Hãy chạy lại trước khi so.
- **`parts`** đo riêng từng công đoạn trên toàn mảng. CUDA và HIP có `h2d_s`, `kernel_s`,
  `d2h_s`, `async_engines` và `concurrent_kernels`. Metal có `fill_s`, `kernel_s`
  (thời gian GPU của một bộ đệm lệnh ở đường chạy tuần tự) và `drain_s`.
- **`firsttouch`** (Metal) đo cấp phát buffer chia sẻ cùng kích thước với mảng và
  lần nạp đầu, rồi so với nạp buffer đã dùng. Trên máy xây lab, nạp lần đầu chậm hơn
  vài lần, chủ yếu do lần ghi đầu tiên vào mỗi trang. Vì vậy `slotBuffer` giữ các vị
  trí để dùng lại. Nếu cấp phát buffer mỗi lời gọi, các hàng sau chủ yếu đo lỗi trang.
- **`serial`** là đường cơ sở có sẵn. `host` bằng `pinned` hoặc `pageable` trên CUDA
  và HIP, và bằng `shared` trên Metal.
- **`staged`** (CUDA, HIP) chạy `streams` 1, 2, 3, 4, 8 với `chunks` 4, 16, 64 cho
  từng `order` và dùng bộ nhớ ghim. Có thêm hàng 4 stream, 16 phần, chiều sâu với bộ nhớ
  có thể phân trang.
- **`inflight`** (Metal) chạy `buffers` 1 đến 4 với `chunks` 4, 16, 64. Trường `gpu_s`
  cộng `GPUEndTime - GPUStartTime` của các bộ đệm lệnh đưa vào `waitFor` (ch05-facts C9).
  Trường `overlap_observed` cho biết CPU có mã hóa một phần ngay sau khi nạp nó, trong
  lúc GPU còn chạy bộ đệm lệnh của phần khác hay không. Cả hai đồng hồ dùng mach time.
  Dữ liệu phản ánh hành vi trên máy của bạn. Apple mô tả mẫu thực hiện.
- `seconds` là thời gian thực của cả lời gọi, có tính thời gian tạo stream. Lấy thời
  gian tốt nhất trong nhiều lần sau một lượt chạy khởi động không tính giờ. Kết quả
  của lượt khởi động và lượt cuối được đối chiếu với đường tuần tự, vốn đã đối chiếu
  với mẫu tính trên CPU. Hàng có kết quả sai được báo mà không ghi thời gian.
- Các dòng cuối in các tỉ số đã dự đoán.

Các giá trị đo được ứng với máy, kích thước mảng và bậc đa thức đã dùng.

## Khác biệt giữa các backend

- **CUDA** báo số bộ máy sao chép bằng `asyncEngineCount` (A7). Mặc định, stream ánh xạ
  vào 8 hàng đợi phần cứng (`CUDA_DEVICE_MAX_CONNECTIONS`). Nhiều stream hoạt động hơn
  số hàng đợi có thể khiến các stream độc lập phải đợi nhau (A8). Hãy xem các hàng 8 stream.
- **HIP** dùng cùng lời gọi qua `pmpp/vendors/hip.h` (`hipStreamCreateWithFlags`,
  `hipMemcpyAsync`, `hipHostMalloc`). Mặc định có tối đa 4 hàng đợi phần cứng mỗi thiết
  bị. Các stream phân luân phiên vào chúng (ch22-facts B1). Sao chép bất đồng bộ dùng
  bộ nhớ phân trang hoạt động đồng bộ (B4). Trường `asyncEngineCount` là hằng số (B3).
  Lab chưa được chạy trên phần cứng AMD.
- **Metal** dùng buffer chia sẻ, nên không cần sao chép host–thiết bị (C4). Cách Apple
  mô tả dùng nhiều buffer đồng thời với semaphore và hàm xử lý hoàn tất (C5). Mỗi hàng
  đợi mặc định chứa tối đa 64 bộ đệm lệnh chưa hoàn tất (C1). Lab giữ tối đa 4 bộ đệm
  lệnh chưa hoàn tất.

Trong PyTorch, `tensor.to("cuda", non_blocking=True)` dùng `cudaMemcpyAsync` (ch02-facts
D4). Ghi chú PyTorch nêu rằng lời gọi từ bộ nhớ có thể phân trang có thể giữ host
(appC-facts D1). Backend CUDA của llama.cpp tạo stream với `cudaStreamNonBlocking`
(ch23-facts D3).

## Thử thêm

- Thêm thứ tự thứ ba vào `runStaged`: sao chép vào phần j + 1 trước khi chạy kernel phần j.
  Thời gian đo trên GPU của bạn nằm ở đâu so với chiều sâu và chiều rộng?
- Đo lại các hàng 8 stream với `CUDA_DEVICE_MAX_CONNECTIONS=4` rồi với `=16` (A8).
- Trên Metal, chuyển việc rút sang hàm xử lý hoàn tất. Bạn cần biết gì về luồng chạy
  hàm đó trước khi xác nhận cách làm đúng?

## Trạng thái lời giải tham khảo

Đã qua kiểm tra và phép đo trên Metal, kiểm tra bằng trình mô phỏng thiết bị, và kiểm
tra frontend cho `kernel.cu` và `probe.cu`. Kiểm tra frontend chỉ thấy nhánh trình mô
phỏng thiết bị của `probeEngines`, do header thay thế dùng `cudaDeviceProp` không có
`asyncEngineCount`. Lời giải chưa được chạy trên CUDA hoặc HIP.
