# Lab 13.1: trộn hai mảng đã sắp xếp bằng cách chia phần theo co-rank

Sách: mục 13.2 đến 13.6 (trang 305–320), Hình 13.2, 13.5 và 13.9, cùng ý tưởng
của bài tập 3 (trang 328). Phần (b) có cấu trúc của CUB, rocPRIM và MLX, khác
Hình 13.11 đến 13.13 trong sách (`notes/today/ch13-facts.md` A7, B2, D1).

A và B là hai mảng cặp khóa–giá trị đã sắp xếp, `struct KV { int key; int val; }`
(trong `merge.h`). Ghi `total` đầu ra đầu tiên của phép trộn ổn định vào C và
chỉ dùng khóa để so sánh. Khi khóa bằng nhau, lấy phần tử A trước. Các phần tử
cùng mảng giữ thứ tự theo quy tắc trong sách (trang 304–305). Với `total = m + n`,
ta trộn toàn bộ. Giá trị `total` nhỏ hơn là phần dự án bổ sung cho trường hợp
trộn hai danh sách top-k, chỉ cần k đầu ra đầu tiên.

**Phần bạn viết**

- **(a) Kernel cơ bản** (Hình 13.2, 13.5 và 13.9 đã sửa).
  - `co_rank(k, A, m, B, n)`: trong k đầu ra đầu tiên, có bao nhiêu phần tử từ A.
    Tìm nhị phân trên `.key`, viết min và max bằng toán tử ba ngôi và kiểm tra
    biên trước khi đọc.
  - `merge_sequential`: phép trộn tuần tự hai giai đoạn, dùng `<=`.
  - `mergeBasicKernel`: mỗi luồng phụ trách `perThread` đầu ra liền nhau. Vị trí
    đầu `k_curr` và đầu của luồng kế `k_next` đều bị chặn ở `total`. Luồng có
    `k_curr >= total` thoát. Sau đó gọi `co_rank` hai lần và `merge_sequential`
    một lần.
  - `launchMergeBasic`: khối 128 luồng (`MERGE_BLOCK`), tính đủ số khối cho
    `total` đầu ra bằng phép chia nguyên làm tròn lên. Không khởi chạy khi
    `total` bằng 0.
- **(b) Đưa đầu vào qua bộ nhớ dùng chung**, mỗi khối một ô có `128 * perThread` đầu ra.
  - `partitionKernel` lưu `bounds[b] = co_rank(min(b * tile, total), A, m, B, n)`
    cho mọi biên ô `b = 0 .. numTiles`.
  - `mergeTiledKernel`: khối b lấy `A[bounds[b] .. bounds[b+1])` và dải B bổ sung
    cho đủ đầu ra của khối, tính bằng phép trừ. Nó chép cả hai vào một mảng
    `extern __shared__ KV tile[]`, để các luồng liền nhau chép phần tử liền nhau.
    Qua một lần `__syncthreads()`, mỗi luồng chạy `co_rank` trên bản sao dùng
    chung và `merge_sequential` từ bộ nhớ dùng chung ra C. Mọi luồng phải đến rào
    đồng bộ, nên không thoát sớm.
  - `launchMergeTiled`: khởi chạy hai lần, phân hoạch rồi trộn, với
    `tile * sizeof(KV)` byte bộ nhớ dùng chung cấp phát động.

## Các tệp

- Sửa `work/kernel.cu` (CUDA, HIP và hai trình giả lập): `co_rank`, `merge_sequential`,
  `mergeBasicKernel`, `partitionKernel`, `mergeTiledKernel`, `launchMergeBasic`,
  `launchMergeTiled`. `coRankKernel` và `launchCoRank` đã có sẵn để chương trình
  kiểm thử gọi riêng `co_rank` của bạn.
- Sửa `work/kernel.metal` (`co_rank`, `merge_sequential`, `merge_basic`,
  `merge_partition`, `merge_tiled`, còn `co_rank_test` đã có) và `work/launch.mm`
  (`encodeMergeBasic`, `encodeMergeTiled`, còn `encodeCoRank` đã có). Mỗi hàm
  mã hóa trả false mà không ghi lệnh nào nếu `maxTotalThreadsPerThreadgroup`
  của pipeline dưới 128, hoặc nếu ô của kernel chia ô vượt quá
  `maxThreadgroupMemoryLength` của thiết bị. Trình chạy in các mục bị bỏ qua.
- Giữ nguyên `merge.h` và `main.cpp`.

Trên Metal, `co_rank` và `merge_sequential` đọc bộ nhớ thiết bị ở `merge_basic`,
và bộ nhớ nhóm luồng ở `merge_tiled`. Các vùng địa chỉ của Metal tách biệt và
mỗi con trỏ chỉ rõ một vùng, nên không thể dùng chung một hàm phụ `const KV*`
như trên CUDA. Mã khởi đầu dùng mẫu theo kiểu con trỏ cho mỗi hàm phụ, giống
sắp xếp trộn của PyTorch MPS. MLX viết hai bản nạp chồng (ch13-facts C3). Đặc tả
MSL cũng không nói lại quy tắc C++ rằng `&&` bỏ qua toán hạng phải khi vế trái
sai (ch13-facts C2). Vì vậy trên Metal, kiểm tra biên trước rồi đọc bên trong
`if`.

`encodeMergeTiled` đặt hai lượt điều phối vào cùng encoder. Runtime mở encoder
mặc định chạy tuần tự, còn các bộ đệm do thiết bị tạo được theo dõi phụ thuộc.
Vì thế phép trộn bắt đầu sau khi phép phân hoạch ghi xong `bounds`
(`notes/today/ch02-facts.md` C9). `setThreadgroupMemoryLength` cần kích thước
là bội số của 16 byte (ch05-facts C8). `tile * 8` luôn thỏa.

## Lệnh

- Kiểm thử: chạy `python3 labs/pmpp.py run 13.1 --backend emu` trước, sau đó
  `python3 labs/pmpp.py run 13.1`.
- Kiểm tra ô dùng chung của kernel chia ô: `python3 labs/pmpp.py run 13.1 --backend race`.
- Đo trên thiết bị thật: `python3 labs/pmpp.py run 13.1 --bench`.
- Chạy lời giải tham khảo: thêm `--solution`.

## Chương trình kiểm thử kiểm tra gì?

Mọi phép so sánh đều đòi bằng nhau chính xác. Phép trộn chỉ sao chép phần tử,
nên không cần sai số cho phép.

1. **Riêng `co_rank`**, qua kernel cấp sẵn. Với ví dụ xuyên suốt của sách (khóa
   A = 1 7 8 9 10, B = 7 10 10 12), thử mọi k từ 0 đến 9. Giá trị mong đợi lấy
   từ `std::merge`. Sau đó thử mọi k trên các cặp mảng ngẫu nhiên dài từ 0
   đến 40, khóa từ 0 đến 3 để có nhiều phần tử bằng khóa.
2. **Cả hai phép trộn** chạy trên ví dụ xuyên suốt và các kích thước: (0, 0),
   không được khởi chạy hay lỗi; (0, 37); (37, 0); (1, 1) với khóa bằng nhau;
   (100, 100) với mọi khóa bằng nhau; (64, 64) với mọi khóa A nhỏ hơn B và
   ngược lại; (1000, 7); (7, 1000); (300, 257) và (4093, 3001) ngẫu nhiên,
   mỗi cặp chạy một lần với khóa trong [0, 8) và một lần với khóa khác nhau.
   Thiết bị thật chạy thêm (2^20, 2^20) và (3.000.000, 100.000). Mỗi trường hợp
   thử `perThread` 1, 3 và 8 (thiết bị thêm 16), và thử `total` bằng m + n,
   (m + n) / 2, 17, 1, giữ các giá trị không vượt m + n.

A[i] mang giá trị i, còn B[j] mang giá trị 1.000.000.000 + j. Mỗi đầu ra vì thế
cho biết nguồn. Mốc đối chiếu là `std::merge` chỉ so khóa. Chuẩn C++ bảo đảm
nó ổn định và ưu tiên dãy đầu (ch13-facts A6). Khớp chính xác `C[0 .. total)`
cũng kiểm tra tính ổn định. Ban đầu C được điền dấu `{INT_MIN, -1}` và dài hơn
m + n đúng 64 phần tử. Chương trình báo cả đầu ra bị bỏ trống và lượt ghi từ
`C[total]` trở đi.

Mỗi nền tảng có thể bắt lỗi nào?

- `emu` chạy từng luồng theo ba thứ tự cố định, điền dữ liệu rác vào bộ nhớ
  dùng chung của mỗi khối, và dừng ở lượt đọc hoặc ghi ngoài phạm vi đầu tiên
  kèm dòng nguồn (AddressSanitizer). Đọc `A[-1]` hoặc `B[n]` làm nó dừng ngay.
  Thiếu rào đồng bộ cho đầu ra rác.
- `race` chỉ chạy kernel chia ô ở kích thước nhỏ: ví dụ xuyên suốt và (300, 257)
  ở `perThread` 4 và 2 (2 và 3 khối 128 luồng). Các luồng chạy đồng thời dưới
  ThreadSanitizer. Thiếu rào sẽ bị báo là tranh chấp dữ liệu trên ô.
- Thiết bị thật chạy cùng các phép kiểm tra ở kích thước lớn hơn. Lab không dò
  biên của từng lượt đọc trên thiết bị thật, nên sai kiểm tra biên chỉ lộ khi
  đổi kết quả hoặc thiết bị báo lỗi.

## Đọc lỗi

- *co_rank(k=6) returned 4, expected 5 (ties go to A)*: phép tìm cho kết quả
  như khi ưu tiên B ở mọi k của ca này. Gợi ý chỉ hiện trong trường hợp đó.
  Xem điều kiện nào trong hai điều kiện cho phép khóa bằng nhau.
- *C[6] came from B[1]; a stable merge takes A[4] first (both have key 10)*:
  đúng khóa, sai thứ tự. `co_rank` hoặc `merge_sequential` phân xử đồng hạng
  sai chiều.
- *C[k] was never written*: luồng phụ trách đầu ra đó không chạy hoặc ghi
  ít đầu ra hơn phần được giao. Đếm số luồng cấu hình khởi chạy tạo ra.
- *C[k] was written, but only the first total = T outputs may be*: có chỗ
  chặn theo m + n trong khi nên chặn theo `total`.
- *C[k] holds {key -842150451, ...}, which is no input element*: đã đọc vùng
  bộ nhớ dùng chung mà chưa luồng nào ghi. Trình giả lập điền byte 0xCD vào đó.
- *AddressSanitizer: heap-buffer-overflow ... in co_rank*: đã đọc vượt một
  đầu của A hoặc B, thường do kiểm tra biên đặt sau lượt đọc cần bảo vệ.

## Khác biệt so với sách

- **Chia nguyên làm tròn lên** (ch13-facts A4). Dòng 03 Hình 13.9 tính số
  đầu ra mỗi luồng bằng `ceil((m+n)/(blockDim.x*gridDim.x))`. Hai toán hạng
  là số nguyên, nên phép chia đã bỏ phần lẻ và `ceil` không thay đổi kết quả.
  Một số đầu ra bị bỏ trống. Ở đây số đầu ra mỗi luồng là đối số. Hàm gọi tính
  lưới bằng `(total + per*128 - 1) / (per*128)`.
- **`__device__`** trên `co_rank` và `merge_sequential`. Đoạn mã trong sách
  không có từ khóa này. Trên CUDA và HIP, hàm không có từ khóa chỉ gọi được
  từ máy chủ (ch13-facts, “Already settled”).
- **`k_curr`**. Sách chỉ chặn `k_next` và dựa vào cấu hình khởi chạy cho các
  luồng quá cuối. Ở đây, luồng có vị trí đầu ra đầu tiên từ `total` trở đi thoát.
- **Cặp KV** thay cho `int` để kiểm tra tính ổn định, và đầu vào dùng `const`.
- **`total`**, tối đa m + n (phần dự án bổ sung).
- **Tải đúng phần cần dùng**. Kernel chia ô ở mục 13.6 tải một ô đầy từ A và
  một ô đầy từ B ở mỗi vòng, rồi chỉ dùng một nửa lượng tải (trang 318). Lab
  tính co-rank của từng khối trước trong một lượt khởi chạy riêng. Hình 13.11
  làm bước đó bằng luồng 0 và hai rào. Mỗi khối chỉ tải đúng các phần tử sẽ
  dùng, theo phương án ở trang 316 và ý tưởng bài tập 3. Mỗi khối một ô, nên
  không cần vòng while hay theo dõi `A_consumed`.
- **Bộ đệm vòng** (mục 13.7) không cần ở đây vì tải đúng phần cần dùng không để lại phần dư.
- Trên Metal, dùng mẫu theo kiểu con trỏ và kiểm tra biên rõ ràng như trên.

## Ngoài sách

- Các thư viện gọi `co_rank` là “merge path” (CUB, rocPRIM) hoặc “merge partition”
  (MLX, PyTorch MPS) (ch13-facts A1). Phần (b) theo thiết kế của chúng: phân hoạch,
  rồi tải đúng phần cần vào bộ nhớ dùng chung (A7, B2, D1). Phép trộn MPS của
  PyTorch bỏ lượt phân hoạch. Mỗi luồng tự tính ranh giới khối trong thanh ghi.
  Bình luận viết “cùng kết quả, không cần rào đồng bộ” (D2).
- Tài liệu ghi `cub::DeviceMerge` không ổn định và `thrust::merge` ổn định.
  Backend CUDA của Thrust gọi CUB (A7). Nếu cần tính ổn định, hãy xem bảo đảm
  trong tài liệu thư viện.
- Chế độ `total < m + n` giống cách backend Metal của llama.cpp tính top-k với
  hàng ngắn. Nó giữ top k của mỗi khối rồi trộn từng cặp danh sách bằng kernel
  có cấu trúc Hình 13.9 và dừng ở `top_k` (D3). Danh sách top-k sắp từ lớn đến
  nhỏ, nên cần đổi dấu khóa hoặc đảo phép so sánh. Mô-đun X1 dùng chọn theo cơ
  số cho top-k (mục X1.4), nên không phụ thuộc chế độ này.

## Thí nghiệm

Khi tất cả ca kiểm thử đã đạt, hãy ghi hai số trước khi chạy `--bench`.
Trang lab lưu hai dự đoán cho bạn.

1. Với kernel cơ bản, `perThread` 8 nhanh hơn hay chậm hơn `perThread` 1 bao
   nhiêu lần? Ở 1, mỗi đầu ra cần hai lần tìm có độ sâu log2, nhưng các luồng
   kề nhau ghi vào địa chỉ kề nhau. Ở 8, chi phí một lần tìm được chia cho 8
   đầu ra, nhưng mỗi bước trộn, các luồng trong warp (nhóm SIMD trên Metal)
   truy cập địa chỉ cách nhau 8 phần tử.
2. Ở `perThread` 8, kernel chia ô nhanh gấp bao nhiêu lần kernel cơ bản?

Sau đó chạy `python3 labs/pmpp.py run 13.1 --bench` để đối chiếu. Mô hình bài
học đếm truy cập và bỏ qua cache. Mỗi luồng của kernel cơ bản duyệt dải của nó
theo thứ tự, nên cache có thể hấp thụ nhiều truy cập rời rạc. Hai tỷ lệ phụ
thuộc phép đo.

Cách `--bench` đo: dùng khóa ngẫu nhiên đều, kiểu số nguyên 31 bit, sắp xếp với
m = n. Tăng m từ 2^20 cho đến khi kernel cơ bản ở `perThread` 8 mất ít nhất
20 ms, mỗi đầu vào đạt 2^23 phần tử, hoặc các mảng sắp vượt một phần tư bộ nhớ
thiết bị báo. Chạy với `total = m + n`. Đo kernel cơ bản ở `perThread` 1, 2, 4,
8 và 16, và kernel chia ô ở 4, 8 và 16. Lấy lượt nhanh nhất trong 5 lượt sau khi
làm nóng, kiểm tra từng kết quả với CPU rồi in thời gian và GB/s. GB/s tính theo
`2 x total x 8 bytes / time`, tức lưu lượng tối thiểu khi mỗi phần tử được đọc
và ghi một lần. Lưu lượng thực có thể lớn hơn. Thời gian bản chia ô gồm cả lượt
phân hoạch. So sánh GB/s với số đo băng thông ở lab 5.1 trên cùng thiết bị.
Hàng thiết bị không chạy được sẽ in trạng thái bỏ qua kèm lý do.
