# Lab 11.5 — Quét một lượt bằng tra ngược (họ CUDA, tùy chọn)

Sách: mục 11.9 (trang 276–282), Hình 11.16(b), 11.17 và 11.18.

Lab 11.4 nối các đoạn bằng nhiều kernel, chuyển 16 hoặc 12 byte mỗi phần tử
trong khi phép quét chỉ cần 8 (trang 272–276). Ở đây một kernel thực hiện
toàn bộ phép quét. Mỗi khối quét đoạn của mình. Luồng cuối của khối làm
trưởng, chờ khối đứng trước công bố tổng từ đầu mảng đến hết đoạn của
khối đó. Luồng trưởng công bố tổng tương ứng cho khối mình, rồi cả khối
cộng tổng trước vào các phần tử của nó. Đầu vào được nạp một lần và đầu
ra được ghi một lần.

Hai điều bảo đảm chờ an toàn trên CUDA:

- **Lấy chỉ số khối từ bộ đếm thay vì `blockIdx.x`** (trang 280). Luồng 0
  lấy chỉ số tiếp theo bằng phép tăng nguyên tử. Khối chỉ có thể chờ một
  khối đã bắt đầu. Theo quy tắc tiến triển của hướng dẫn lập trình NVIDIA,
  khối đã bắt đầu sẽ tiếp tục tiến triển, nên lần chờ kết thúc (Chương 11,
  mục A6 giải thích suy luận). Khối mang `blockIdx.x - 1` có thể chưa
  bắt đầu.
- **Cờ là biến nguyên tử phạm vi thiết bị, dùng release và acquire**
  (Hình 11.17). Luồng trưởng dùng thao tác ghi thường để lưu tổng tích
  lũy vào `partialSums[bid]`, rồi đặt `flags[bid]` bằng ghi release.
  Luồng trưởng kế tiếp đọc cờ bằng acquire, rồi mới đọc
  `partialSums[bid - 1]` bằng thao tác đọc thường. Đây là ví dụ
  truyền thông điệp của chính NVIDIA (Chương 11, mục A5).

**Lab này không có bản Metal.** Metal không công bố bảo đảm tiến triển
giữa các nhóm luồng. Khi được hỏi về chính kiểu quét nối chuỗi này, một kỹ
sư Apple gọi các giả định của nó là hành vi không xác định (Chương 11,
mục C5). Trên Metal, dùng phép quét toàn cục của lab 11.4.

**Phần bạn làm** trong `work/kernel.cu`:

- **Chỉ số khối động** ở đầu `SinglePassScanKernel` (Hình 11.18, dòng
  04–11). Một luồng lấy chỉ số từ `*blockCounter`, rồi chia sẻ cho cả khối.
- **`interBlockScan`** (Hình 11.17), với luồng cuối làm trưởng. Chờ bằng
  `cuda::atomic_ref<unsigned int, cuda::thread_scope_device>` và
  `load(cuda::memory_order_acquire)`. Để công bố, ghi thường vào
  `partialSums[bid]` rồi gọi `store(1, cuda::memory_order_release)`
  trên cờ. Trả tổng của các khối trước cho mọi luồng.
- **`launchSinglePassScan`**: đưa bộ đếm và cờ về 0 (`cudaMemset`)
  trước mỗi lần khởi chạy.

Phép quét cấp khối bên dưới (lab 11.1 và 11.2) và bước cộng tổng mang sang
trước khi ghi đều đã được cấp sẵn.

Các khác biệt với mã sách:

- Danh sách tham số Hình 11.18 thiếu dấu phẩy trước `unsigned int N` (trang 281).
- Hình 11.18 không dùng N. Mọi lượt nạp và ghi trong lab đều kiểm tra theo N.
- Hình 11.17 đọc cờ bằng `fetch_add(0, acquire)` và đặt cờ bằng
  `fetch_add(1, release)`. Ví dụ NVIDIA dùng `load` chỉ đọc và `store` chỉ
  ghi với cùng ràng buộc thứ tự (Chương 11, mục A5).
- Hình 11.17 khai báo `prevBlockPartialSum_s` trong hàm thiết bị. Ở đây
  kernel khai báo rồi truyền con trỏ, như mảng tổng warp của lab 11.1
  (Chương 11, mục B1, C2).
- Sách ngầm yêu cầu cờ bắt đầu ở 0 (trang 278) và nêu rõ bộ đếm khởi tạo
  bằng 0 (trang 280). Hàm khởi chạy đặt lại cả hai trước mỗi lần chạy.

## Tệp

- Sửa `work/kernel.cu` (CUDA, HIP và hai trình giả lập):
  `SinglePassScanKernel`, `interBlockScan` và `launchSinglePassScan`.
  Lab không có `kernel.metal` hay `launch.mm`.
- Tệp cấp sẵn: `../shared-g13/global_copy.cu` (sao chép đơn giản làm mốc
  băng thông).

## Lệnh chạy

- Kiểm thử với `python3 labs/pmpp.py run 11.5 --backend emu` rồi
  `python3 labs/pmpp.py run 11.5 --backend race`. Trên máy CUDA, chạy
  `python3 labs/pmpp.py run 11.5`.
- Đo bằng `python3 labs/pmpp.py run 11.5 --bench` trên thiết bị CUDA hoặc HIP.
- Thêm `--solution` để chạy lời giải tham khảo.

Khối chờ một cờ không ai đặt sẽ đợi mãi. Trên `emu` và `race`, lượt chạy
bị treo đến khi `pmpp.py` hết hạn sau 15 phút. Có thể nhấn Ctrl-C để dừng
sớm. Nguyên nhân thường là thiếu ghi release, chờ `flags[bid]` thay vì
`flags[bid - 1]`, hoặc để khối 0 chờ.

## Bộ kiểm thử kiểm tra gì

- Thiết bị thật: n nhận 1, 33, 1000, 4097, 100003 và 2^22, với khối 64
  và 256 luồng. `emu` chạy đến n = 4097 ở khối 64 và 256 luồng.
  `race` chạy n = 33, 1000 và 4097 với khối 64, tương ứng 1, 4 và 17
  khối, để có trường hợp ít nhất bốn khối cùng chạy.
- Dữ liệu và sai số cho phép như lab 11.4. Hàng toàn số 1 và giá trị
  nguyên từ -3 đến 3 phải khớp chính xác. Giá trị phân bố đều trong [-1, 1]
  được so với vòng lặp Hình 11.1 chạy ở độ chính xác double, với dung sai
  1e-5 nhân tổng |x| đến phần tử đang xét, cộng 1e-6.
- Mỗi ca chạy hai lần trên cùng bộ đệm. Trước lần đầu, mọi cờ đều đã
  đặt, `partialSums` và đầu ra đầy NaN, còn bộ đếm lớn hơn số khối
  một đơn vị, như dữ liệu từ công việc cũ. Lần hai dùng đầu vào mới
  và giữ những gì lần đầu để lại.
- Nếu không đưa cờ về 0, luồng trưởng có thể đọc `partialSums[bid - 1]`
  trước khi khối trước ghi.
- Nếu không đưa bộ đếm về 0, khối lấy chỉ số vượt khối cuối.
  `partialSums` và `flags` có đủ giá trị canh gác khác 0 theo sau để
  trường hợp này báo lỗi thay vì chờ mãi.
- Sau mỗi lần chạy, bộ đếm phải bằng số khối. Kernel không lấy chỉ số
  từ bộ đếm chỉ bị bắt ở phép kiểm tra này.

## Trình giả lập thấy được gì

Khi viết lab, các lỗi được đưa lần lượt vào lời giải tham khảo để kiểm tra:

- `race` báo cờ dùng relaxed. Khi đổi đọc acquire sang relaxed, đổi ghi
  release sang relaxed hoặc đổi cả hai, ThreadSanitizer báo tranh chấp
  giữa đọc `partialSums[bid - 1]` và ghi `partialSums[bid]` trong mỗi lần
  chạy. `emu` qua cả ba trường hợp.
- `race` báo hàm khởi chạy không xóa cờ qua tranh chấp trên `partialSums`.
  `emu` vẫn qua.
- Cả hai phát hiện hàm khởi chạy không đặt lại bộ đếm và kernel không
  lấy chỉ số từ bộ đếm.

Giới hạn của các trình giả lập:

- `emu` chạy từng khối lần lượt theo chỉ số. Tra ngược không phải chờ
  ở đây, và chỉ số động luôn bằng `blockIdx.x`.
- Cả hai bỏ qua phạm vi luồng. Cờ khai báo bằng `cuda::thread_scope_block`
  vẫn qua trên cả hai. Trên GPU, một khối khác đọc cờ nên có tranh chấp
  dữ liệu và hành vi không xác định (Chương 11, A5; Chương 9, A2).
- Cả hai không tạo được bế tắc khi chờ khối có `blockIdx.x - 1`.
  Kernel dùng `blockIdx.x` từng cho đầu ra đúng trên cả hai. Kiểm tra
  bộ đếm ở trên chỉ bắt được nếu kernel không đụng đến bộ đếm. Nếu
  kernel lấy một chỉ số rồi vẫn dùng `blockIdx.x`, mọi ca ở đây sẽ qua.
  Hãy đọc mã để kiểm tra. Mô phỏng mục 11.9 cho thấy bế tắc.
- Một lượt `race` sạch chỉ cho biết về các lịch mà ThreadSanitizer gặp.
  Vẫn cần xác minh kernel trên GPU.

## Khác biệt giữa các backend ngoài phạm vi sách

- **HIP**: libhipcxx (ROCm 10.1 trở lên) cung cấp `cuda::atomic_ref` với
  cùng cách viết CUDA. Nó chuyển thứ tự bộ nhớ xuống phép nguyên tử của
  AMD (Chương 11, mục B4; tài liệu hạ tầng B2). Bản HIP của khóa học
  liên kết libhipcxx khi ROCm cung cấp. Chưa có máy ROCm biên dịch bản
  này trong khóa học. AMD không công bố bảo đảm tiến triển giữa các
  nhóm công việc. rocPRIM của AMD chỉ lấy chỉ số khối từ bộ đếm nguyên
  tử trên một số kiến trúc và cần tạm nghỉ trong vòng chờ trên MI100
  đời đầu (Chương 11, B3). Xem là chưa xác minh trên HIP cho đến khi có
  `reports/verify-*.md` từ máy AMD ghi nhận chạy qua.
- **Metal**: dùng quét nhiều lượt như trên (Chương 11, C5).
- **Thư viện**: `DeviceScan` của CUB dùng tra ngược tách rời như bài
  tập 5 và mô tả thông lượng thường gần với memcpy (Chương 11, A1, A8).
  CUB lấy chỉ số ô từ `blockIdx.x`, dựa vào thứ tự khởi chạy mà hướng
  dẫn CUDA không cam kết (Chương 11, A6, theo cách đọc của khóa học).

## Dự đoán trước khi đo

Ghi lại dự đoán. Trang lab hỏi theo ID trong ngoặc.

- Với n = 2^26, kernel một lượt nhanh gấp mấy lần quét–quét–cộng của
  lab 11.4? Đếm byte cho tỷ lệ 2 (16 byte mỗi phần tử so với 8)
  (`ch11/labs/p-lab5-single`).
- Nó đạt bao nhiêu phần trăm thông lượng sao chép? Mỗi khối chờ khối
  trước, tạo chuỗi qua cả n/S khối (trang 279).

## Đọc kết quả

Phép đo quét n = 2^26 số float. n giảm nếu thiết bị báo dung lượng dưới
bốn lần mức 512 MB của đầu vào và đầu ra. Phép đo dùng khối 256 và 1024
luồng (S = 1024 và 4096), chạy sao chép rồi kernel một lượt, kiểm tra
phép quét trước khi báo cáo.

- `time ms` là thời gian tốt nhất trong năm lần chạy sau một lần làm
  nóng không tính giờ. Trên CUDA và HIP, đo thời gian phía máy chủ qua
  hàm khởi chạy rồi đồng bộ, nên tính cả hai lần `cudaMemset`.
- `GB/s` lấy 8 byte mỗi phần tử theo sách cho thiết kế một lượt chia
  cho thời gian.
- `of copy` lấy thời gian sao chép chia cho thời gian kernel.

Chạy phép đo lab 11.4 trên cùng thiết bị để so sánh. Trang lab đặt kết quả
hai lab cạnh nhau. Các con số phản ánh máy và kích thước đã đo. Hãy đo
nhiều lần. Nếu có chênh lệch, độ dao động cũng là một phần của kết quả.

## Làm thêm (thiết bị CUDA, chưa kiểm thử tại đây)

- **Tạm nghỉ giữa các lần kiểm tra cờ.** CUDA có `__nanosleep(ns)` cho
  dạng chờ này và CUB dùng nó trong tra ngược (Chương 11, A7). Hãy thêm
  một khoảng nghỉ ngắn trong vòng chờ rỗng rồi đo. HIP không công bố
  hàm tương ứng (Chương 11, B4). Trình giả lập và stub kiểm tra front
  end cũng không khai báo hàm, nên đặt nó sau
  `#if defined(PMPP_BACKEND_CUDA)`, macro mà bản dựng của khóa học chỉ
  định nghĩa cho backend CUDA.
- **Tra ngược tách rời** (bài tập 5, trang 279–280). Mỗi khối công bố
  tổng riêng trước bằng một trạng thái khác. Luồng trưởng lần ngược
  qua các khối chưa có tổng tích lũy, cộng từng tổng riêng đến khi gặp
  một khối đã có tổng tích lũy. Trình điều khiển chỉ kiểm tra đầu ra,
  bộ đếm và các giá trị canh gác, nên chấp nhận mọi giá trị cờ.
