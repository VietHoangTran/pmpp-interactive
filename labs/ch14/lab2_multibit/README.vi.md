# Lab 14.2: radix sort nhiều bit có sắp xếp cục bộ

Sách: mục 14.6 đến 14.8 (trang 339–345, Hình 14.8, 14.9, 14.12 và 14.13) và bài tập 1,
2 và 3 (trang 347). Sách không in mã cho các bài này. Các hình minh họa thiết kế. Các mục
ghi ngắn như (A4) hoặc (C4) bên dưới nằm trong `notes/today/ch14-facts.md`.

Mốc so sánh là phần B của Lab 14.1, đã được cung cấp trong `labs/ch14/shared-g11/`. Bạn có
thể bắt đầu ở đây vì Lab 14.1 là tùy chọn.

Viết một radix sort LSD ổn định cho các cặp (khóa, giá trị), làm cả ba bài tập cùng lúc:
sắp cục bộ trong bộ nhớ dùng chung (bài 1), cơ số r bit (bài 2), và c khóa mỗi luồng
(bài 3). r từ 1 đến 8 và c từ 1 đến 8, đều chọn khi chạy. Mỗi khối có 256 luồng và
phụ trách một ô gồm 256c cặp liền nhau. Ô cuối có thể thiếu cặp và phần đệm không được
đếm hay ghi.

Một lượt trên chữ số `(key >> shift) & (2^r - 1)` gồm ba lần khởi chạy như ở mục 14.6:

1. `radixLocalSort(keysIn, valsIn, keysLocal, valsLocal, table, localStarts, n, shift,
   radixBits, keysPerThread)`. Tải ô vào bộ nhớ dùng chung bằng truy cập hợp nhất.
   Sắp theo chữ số bằng r phép phân hoạch ổn định một bit, bắt đầu từ bit thấp nhất của
   chữ số (trang 342). Mỗi phép phân hoạch dùng quét loại trừ cấp khối. Mỗi luồng đếm
   số bit 1 trong c khóa của mình. Quét 256 số đếm luồng để biết số bit 1 phía trước
   (quét–quét–cộng của Chương 11 bên trong một khối). Hai công thức Hình 14.6, áp dụng
   trong ô, cho mỗi cặp vị trí mới. Ghi ô đã sắp về cùng vị trí ô, ghi 2^r kích thước
   nhóm của khối vào bảng theo thứ tự chữ số `table[d * numBlocks + block]` (Hình 14.9
   và 14.12, số đếm của mọi khối cho chữ số 0, rồi chữ số 1, ...), và ghi điểm bắt đầu
   của từng nhóm trong ô vào `localStarts[block * 2^r + d]`.
2. `launchExclusiveScan(table, 2^r * numBlocks, scratch)` có sẵn: tính điểm bắt đầu
   toàn cục của mọi nhóm cục bộ.
3. `radixScatterLocal(keysLocal, valsLocal, keysOut, valsOut, tableScanned, localStarts, n,
   shift, radixBits, keysPerThread)`: cặp ở vị trí p trong ô, có chữ số d, đi đến
   `tableScanned[d * numBlocks + block] + (p - localStarts[block * 2^r + d])`. Các luồng
   liền nhau lấy các vị trí ô liền nhau, nên trong cùng một nhóm chúng ghi địa chỉ
   liên tiếp. Đó là hợp nhất truy cập mà mục 14.6 hướng tới.

`launchRadixSortMulti(keys, vals, tmpKeys, tmpVals, table, localStarts, scanScratch, n,
radixBits, keysPerThread)` chạy ceil(32 / r) lượt và để kết quả trong `keys`/`vals`.
Khi r không chia hết 32 (r = 3, 5, 6, 7), lượt cuối chỉ xử lý các bit còn lại. Dịch
32 bit trở lên có hành vi không xác định trong C++, nên phải giảm độ rộng chữ số cuối
cùng, thay vì chỉ đổi mặt nạ. Các kernel nhận `keysPerThread` làm tham số cuối vì
mọi kích thước phụ thuộc nó.

## Tệp cần làm

- Sửa `work/kernel.cu` (CUDA, HIP và hai trình giả lập): `radixLocalSort`,
  `radixScatterLocal`, `launchRadixSortMulti`. Quét cấp khối trong bộ nhớ dùng chung với
  các hàng rào. Quét bằng lệnh xáo giữa các làn của warp cần mặt nạ làn, và trên HIP mặt
  nạ phải là số nguyên 64 bit cho mọi đích biên dịch (`notes/today/infra-facts.md` B3).
  Cách dùng bộ nhớ dùng chung không cần mặt nạ. Không giả định độ rộng warp.
- Sửa `work/kernel.metal` (`radix_local_sort`, `radix_scatter_local`; chữ ký đã có).
  Quét cấp khối có thể dùng `simd_prefix_exclusive_sum` và `simd_sum` trong từng
  SIMD-group (infra-facts C2), với một ô bộ nhớ nhóm luồng chứa tổng của mỗi SIMD-group.
  Tài liệu không ấn định độ rộng SIMD-group (infra-facts C5). `launch.mm` đọc từ
  `threadExecutionWidth` của pipeline và kernel nhận qua `[[threads_per_simdgroup]]`.
  Cách quét này cộng các tổng luồng theo thứ tự (SIMD-group, làn), trong khi cách chia
  nhóm luồng thành các SIMD-group tùy cách triển khai (`notes/today/ch04-facts.md` C2).
  Do đó khi phân hoạch, giao vị trí trong ô theo hạng của luồng theo thứ tự này,
  `sg * width + lane`, thay cho `thread_position_in_threadgroup`. Lượt tải và ghi hợp
  nhất vẫn có thể dùng vị trí luồng.
- Sửa `work/launch.mm` (`encodeRadixSortMulti`): đưa mọi lượt, gồm phép quét có sẵn, vào
  một bộ mã hóa tính toán tuần tự được truyền vào (`notes/today/ch02-facts.md` C9). Bộ nhớ
  nhóm luồng gồm ô (256c × 8 byte) ở `[[threadgroup(0)]]`, tổng SIMD-group ở
  `[[threadgroup(1)]]` và vùng kernel tự khai báo (`staticThreadgroupMemoryLength`).
  Các độ dài phải là bội của 16 byte và tổng phải vừa `maxThreadgroupMemoryLength`
  (`notes/today/ch05-facts.md` C1, C3, C8). Nếu vượt giới hạn, trả về false trước khi
  mã hóa bất kỳ lệnh nào.
- Tệp có sẵn, không sửa: `labs/ch14/shared-g11/scan.*` (phép quét Lab 14.1) và
  `onebit_global.cu`, `onebit_global.metal`, `onebit_global_launch.mm`. Đây là thiết kế
  Lab 14.1: một bit mỗi lượt, quét n + 1 bit và ghi từng khóa trực tiếp vào vị trí toàn
  cục. Dùng nó làm mốc so sánh cho nhận định ở mục 14.6.

## Lệnh chạy

- Kiểm thử: chạy `python3 labs/pmpp.py run 14.2 --backend emu` trước (mất vài phút vì
  mọi luồng GPU chạy trên CPU), rồi `python3 labs/pmpp.py run 14.2`.
- Kiểm tra tranh chấp bộ nhớ dùng chung: `python3 labs/pmpp.py run 14.2 --backend race`.
  Mỗi lần tách ghi lại ô. Nếu thiếu hàng rào, một luồng có thể đọc khi ô mới ghi một phần.
  Dự án cài lỗi vào bản sao lời giải ngày 2026-11-20 bằng cách bỏ `__syncthreads()` ở cuối
  vòng lặp tách và thu được:
  - `emu`: r = 1 đạt vì hàng rào của bước 3 che chỗ hở. r = 2, c = 1 sai thứ tự ở lần
    chạy lịch luồng đầu tiên, sau đó AddressSanitizer báo heap-buffer-overflow ở lệnh
    ghi ô `vals_s[dst] = ...`.
  - `race` (chạy lại 2026-11-21 sau khi sửa hàng rào dùng hai token, bốn lần, mỗi lần
    dừng trong chưa đầy một phút): r = 1 đạt, còn r = 2 với c = 1 hoặc c = 2 thất bại.
    Mỗi lần chạy đều chỉ ra cặp thao tác khi thiếu hàng rào, gồm một lượt ghi ô ở một
    phép tách (`vals_s[dst] = ...` hoặc `keys_s[dst]`) và một lượt đọc ô ở đầu phép tách
    kế (`myVals[k] = vals_s[p]`). Một số lần còn báo tái dùng bộ đệm quét `scan_s` qua
    các phép tách và tranh chấp ghi–ghi ở `start_s` của bước 3. Sau đó ThreadSanitizer
    dừng với SEGV ở `keys_s[dst] = ...` do chỉ số sai. Backend race không có kiểm tra
    biên. Khi mới cài lỗi, bản race dùng chung một token ThreadSanitizer cho mọi
    `__syncthreads()` của một khối và chỉ báo tranh chấp ở `start_s`. Giờ backend luân
    phiên hai token theo hàng rào (`labs/ch14/snippets/README.md`, kernel wrap). Một lần
    chạy race sạch vẫn chưa chứng minh đủ hàng rào. Hãy chạy `emu` trước.
- Đo hiệu năng: `python3 labs/pmpp.py run 14.2 --bench` (chỉ thiết bị thật).
- Dùng lời giải tham khảo: thêm `--solution`.

## Kiểm thử kiểm tra gì

- Kiểm tra mốc so sánh có sẵn để phát hiện lỗi của chính tệp được cung cấp.
- Trên GPU, thử mọi r thuộc 1, 2, 3, 4, 5, 8 (3 và 5 không chia hết 32) với mọi c thuộc
  1, 2, 4, tại n = 1, 255, 256, 257, 1000, 4097, 65537 và 2^20. Tám mẫu khóa:
  ngẫu nhiên toàn dải, 0..15 (nhiều khóa trùng), tất cả bằng nhau, đã sắp, đảo ngược,
  lũy thừa của hai, mọi khóa có cùng byte thấp (các lượt đầu đưa khóa mỗi khối vào một
  nhóm nên bảng chủ yếu là 0), và khóa dưới 256 (mọi chữ số trên bit 7 là 0).
- Trình giả lập CPU phải chạy mọi luồng của mọi khối trong tối đa 96 lần khởi chạy mỗi
  phép sắp. Mỗi cặp (r, c) với c thuộc 1, 2 (trừ cấu hình chậm nhất r = 1, c = 2)
  chạy tại n = 1, 257 và 1000, luân phiên các mẫu khóa theo cấu hình. Ngoài ra chạy mọi
  mẫu tại r = 4, c = 2, n = 600 (hai ô), hai kích thước quanh một ô tại r = 5, hai mẫu
  nhiều số 0 tại r = 8, c = 2, và riêng emu chạy n = 4097 tại r = 8, c = 1 vì bảng
  4352 ô cần quét qua nhiều ô dữ liệu.
- Khóa phải khớp `std::stable_sort`. Các giá trị là vị trí đầu vào và phải khớp chính xác
  hoán vị của nó. Vị trí trong nhóm khóa bằng nhau phải tăng dần.
- Trước mỗi lần chạy, trình chạy ghi 0xCDCDCDCD vào cả bảng, `localStarts`, vùng tạm quét,
  bộ đệm tạm và 64 ô bảo vệ sau cuối mỗi mảng cặp. Kiểm thử thất bại nếu một số đếm nhóm
  không được ghi trong lượt này hoặc nếu ghi vào phần đệm.
- Cấu hình vượt giới hạn thiết bị (bộ nhớ nhóm luồng hoặc bộ nhớ dùng chung) được in là
  đã bỏ qua, kèm lý do. Không tính cấu hình đó là đạt.

## Trước khi đo hiệu năng

Ghi ba dự đoán mà các trang yêu cầu:

1. Tại r = 1, c = 1, sắp cục bộ có nhanh hơn phương án ghi trực tiếp có sẵn không và
   nhanh hơn bao nhiêu lần? (`ch14/14.6/p-local-gain`, mục 14.6)
2. Giá trị nào trong r = 1, 2, 4, 6 và 8 nhanh nhất tại c = 1?
   (`ch14/14.7/p-best-r`, mục 14.7)
3. Với 2^22 cặp, cấu hình tốt nhất nhanh gấp bao nhiêu lần so với `std::stable_sort`
   trên một luồng CPU? (`ch14/labs/p-lab2-cpu`)

Mô phỏng ở mục 14.7 và 14.8 cho biết kết quả mô hình. Hãy tự đếm:

- **Số lượt**: ceil(32 / r). Mỗi lượt đọc và ghi mọi cặp hai lần (sắp cục bộ rồi ghi theo
  đích), tức 32 byte mỗi cặp mỗi lượt. Mốc so sánh di chuyển khoảng 44 byte mỗi cặp
  mỗi lượt (theo phép đếm Lab 14.1), nhưng ghi tối đa hai dải mỗi warp và có 32 lượt.
- **Dải ghi mỗi warp khi ghi theo đích**: với 2^r nhóm, khóa của một warp nằm trong tối
  đa min(2^r, độ rộng warp) dải địa chỉ riêng (A10). Sắp cục bộ đưa các khóa của một
  nhóm lại gần nhau trong ô, nên độ dài dải bằng số khóa của nhóm trong ô, khoảng
  256c / 2^r khóa với khóa ngẫu nhiên.
- **Kích thước bảng**: 2^r × ceil(n / 256c) ô, được ghi, quét và đọc ở mọi lượt. Tại
  r = 8, c = 1, số ô bằng số khóa.
- **Bộ nhớ dùng chung**: 256c × 8 byte cho ô cộng các mảng quét và nhóm. Với c = 8,
  riêng ô đã dùng 16 KiB. Giới hạn tùy thiết bị của bạn (`python3 labs/pmpp.py
  doctor`).

Phép đo bắt đầu tại n = 2^22 và nhân đôi n khi mốc so sánh vẫn dưới 20 ms, trong phạm vi
một phần tám bộ nhớ thiết bị. Phép đo chạy mốc so sánh (`onebit_global`), bản của bạn
(`local`) ở r = 1, 2, 4, 6, 8 với c = 1 và ở c = 1, 2, 4, 8 với r = 4 hoặc r = 8,
bỏ qua các cấu hình ngoài khả năng thiết bị. Cũng đo `std::stable_sort` với cùng các cặp
trên một luồng CPU, dùng `std::chrono` (đo phía máy chủ). Mỗi hàng lấy nhanh nhất trong
5 lần sau lượt khởi động, dùng khóa ngẫu nhiên toàn dải. Mọi kết quả đo được kiểm tra
trước khi báo. Trên Metal, dùng thời gian thiết bị của bộ đệm lệnh. Trên CUDA và HIP,
dùng đồng hồ máy chủ quanh các lần khởi chạy và đồng bộ cuối. “Counted GB/s” là lưu
lượng tính từ 32 byte mỗi cặp mỗi lượt chia thời gian, bỏ qua bảng và quét. Các con số
là phép đo trên máy bạn, không phải mục tiêu hiệu năng.

## Chạy trên các nền tảng

- HIP: bản tham khảo quét trong bộ nhớ dùng chung, không cần hàm nội tại warp hay mặt nạ
  làn. `extern __shared__` giữ nguyên cách viết (`notes/today/ch05-facts.md` B4). Chưa xác
  nhận qua biên dịch hoặc chạy trên phần cứng AMD ở đây.
- Metal: phép tổng tiền tố SIMD-group cần họ GPU Apple7, có trên mọi máy Mac dùng Apple
  silicon (infra-facts C2). Kernel không giả định độ rộng SIMD-group. Khi vị trí phải
  theo thứ tự quét, sắp cục bộ xếp hạng luồng theo SIMD-group và làn vì cách chia nhóm
  luồng thành SIMD-group tùy cách triển khai (ch04-facts C2). Phép quét có sẵn
  (`shared-g11/scan.metal`) cũng làm vậy. Tài liệu Metal không bảo đảm tiến độ giữa các
  nhóm luồng (C4), nên mỗi lượt dùng ba lệnh thực thi riêng thay cho sắp xếp một lượt
  dùng nhìn lùi.
- Các thư viện chọn gì (A4): CUB radix sort dùng chữ số 8 bit trong đường một lượt
  (Onesweep) và 7 bit trong đường nhiều lượt cho khóa rộng hơn một byte, kèm số khóa mỗi
  luồng tùy kiến trúc. rocPRIM dùng 8 bit trong 374 trên 384 cấu hình Onesweep đã tinh
  chỉnh (B3). Radix sort MPS của PyTorch dùng 8 bit với khóa 16 và 32 bit (D6). Đây là
  thông số tinh chỉnh riêng cho kernel của họ.
