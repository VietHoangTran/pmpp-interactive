# Lab 14.1: hai cách sắp xếp đầu tiên, chẵn–lẻ và radix một bit

Sách: mục 14.2 (trang 331–333, Hình 14.2) và mục 14.5 (trang 336–339, Hình 14.6 và
14.7). Các mục ghi ngắn như (A9) hoặc (C4) bên dưới nằm trong `notes/today/ch14-facts.md`.

Viết hai thuật toán sắp khóa không dấu 32 bit theo cách xây dựng trong chương, rồi đo thời gian
của chúng với nhau và với một luồng CPU.

**Phần A: sắp xếp chẵn–lẻ (Hình 14.2).**

- `oddEvenStep(data, hasChanged, n, isOddStep)`: luồng t phụ trách cặp (i, i + 1) với
  i = 2t ở bước chẵn và 2t + 1 ở bước lẻ. Luồng sắp cặp và nếu có đổi chỗ thì
  đặt `*hasChanged` thành 1 bằng lệnh ghi nguyên tử (`atomicExch(hasChanged, 1u)`, hoặc
  `cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(*hasChanged).store(1u,
  cuda::memory_order_relaxed)`). Thoát ngay khi n < 2 hoặc khi cặp vượt quá cuối dãy.
- `launchOddEvenSort(data, flag, n)`: vòng lặp máy chủ mà sách mô tả nhưng không in.
  Luân phiên bước chẵn và bước lẻ, bắt đầu bằng bước chẵn. Xóa cờ, chạy một bước chẵn và
  bước lẻ tiếp theo, rồi đọc cờ. Chỉ dừng khi cả cặp bước không đổi chỗ. Trả về số bước
  đã khởi chạy.

**Phần B: radix sort LSD một bit cho cặp (khóa, giá trị) (Hình 14.6 và 14.7).** Hình 14.7
dùng một kernel gọi `gridExclusiveScan` giữa lúc tách bit và di chuyển khóa.
Sách không định nghĩa hàm đó. Quét qua nhiều khối trong một kernel đòi hỏi các khối
chờ nhau, có thể dùng khởi chạy hợp tác trên CUDA và HIP. Tài liệu Metal không nêu cách
tương ứng (C4). Vì vậy mỗi lượt ở đây có ba lần khởi chạy:

- `radixExtractBits(keys, bits, n, bit)`: `bits[i]` = bit `bit` của `keys[i]`, và
  `bits[n] = 0`.
- `launchExclusiveScan(bits, n + 1, scratch)` được cung cấp. Sau đó `bits[i]` là số bit 1
  trước khóa i và `bits[n]` là tổng số bit 1.
- `radixScatter(keysIn, valsIn, keysOut, valsOut, onesBefore, n, bit)`: dùng hai công thức
  tính vị trí đích trong Hình 14.6. Giá trị đi cùng khóa.
- `launchRadixSortOneBit(keys, vals, tmpKeys, tmpVals, bits, scanScratch, n)`: 32 lượt,
  bắt đầu từ bit thấp nhất, đọc một cặp bộ đệm và ghi sang cặp còn lại. Các cặp đã sắp
  phải nằm trong `keys`/`vals` khi hoàn tất.

Các giá trị đi kèm là vị trí đầu vào của khóa. Trong Lab 14.3 chúng là ID token. Dùng vị trí
làm giá trị để kiểm tra trực tiếp tính ổn định: trong mỗi nhóm khóa bằng nhau, các vị trí
phải tăng dần.

## Năm điểm dễ sai trong sách

Đọc theo đúng câu chữ ở các chỗ này có thể dẫn đến chương trình sai hoặc dễ hỏng. Hãy tự
tìm cách sửa. Lời giải tham khảo ghi trong chú thích những chỗ khác với trang sách.

1. **Quét N + 1 ô** (`notes/ch14.md`, mục “Unclear in the PDF”, ý 4). Hình 14.7 đọc
   `bits[N]` làm tổng số bit 1. Ô đó chỉ tồn tại và chứa tổng nếu quét loại trừ N + 1 ô.
   Hình 14.6 vẽ N ô. Điều quan trọng là có thêm ô. Phép quét loại trừ không đưa giá trị
   đầu vào cuối vào bất kỳ kết quả nào. Vẫn ghi 0 vào đó để dãy quét gồm các bit rồi đến
   một ô không đóng góp.
2. **Lỗi “nhóm bit 0”** (ý 3). Ở trang 337, câu giới thiệu công thức thứ hai nói nó dành
   cho khóa thuộc nhóm bit 0. Công thức đó thực ra dành cho nhóm bit 1. Hãy dùng công thức
   theo nhãn trong hình.
3. **Quay vòng khi trừ `n - 1` không dấu.** Hình 14.2 kiểm tra `i < N - 1`. Khi N
   không dấu và N = 0, N - 1 quay vòng thành giá trị không dấu lớn nhất, khiến mọi luồng
   vượt qua kiểm tra. Trình chạy không khởi chạy kernel của bạn với n = 0 nên không có
   ca kiểm thử nào bắt được lỗi. Hãy viết phép kiểm tra không thể quay vòng.
4. **Quy tắc dừng** (ý 7). Sách nói chạy “cho đến khi không còn phần tử nào đổi chỗ”.
   Một bước yên chưa đủ: `[1, 3, 2, 4]` không đổi ở bước chẵn đầu nhưng chưa được sắp.
   Hai bước liên tiếp không đổi chỗ, gồm một chẵn và một lẻ theo thứ tự bất kỳ, cho thấy
   mọi cặp kề đã đúng thứ tự. Lab chỉ đọc cờ mỗi cặp chẵn–lẻ, nên chỉ nhận ra các cặp
   yên bắt đầu từ bước chẵn. Vì vậy có thể chạy thêm một bước (10 thay vì 9 với
   `[8, 1, 2, 3, 4, 5, 6, 7]`), đổi lại giảm một nửa số lượt đọc. Kiểm thử có cả bẫy
   và đầu vào với giá trị lớn nhất ở đầu.
5. **Tranh chấp cờ** (trang 333). Nhiều luồng có thể đặt `hasChanged` trong cùng bước.
   Sách gọi tranh chấp này vô hại vì tất cả ghi 1, rồi lưu ý rằng mô hình bộ nhớ C++
   vẫn coi đó là hành vi không xác định. Mô hình bộ nhớ NVIDIA cũng vậy (A9). Hãy ghi
   nguyên tử. Backend `race` báo lượt ghi thường là tranh chấp ghi–ghi và chỉ ra cả hai
   dòng mã. Backend `emu` không thấy lỗi đó vì không ngắt luồng giữa các điểm đồng bộ.

## Tệp cần làm

- Sửa `work/kernel.cu` (CUDA, HIP và hai trình giả lập): `oddEvenStep`, `launchOddEvenSort`,
  `radixExtractBits`, `radixScatter`, `launchRadixSortOneBit`.
- Sửa `work/kernel.metal` (`odd_even_step`, `radix_extract_bits`, `radix_scatter`; chữ ký
  đã có sẵn). Cờ có kiểu `device atomic_uint*`, đặt bằng
  `atomic_store_explicit(..., memory_order_relaxed)`. Hàm nguyên tử Metal chỉ nhận con trỏ
  kiểu nguyên tử (`notes/today/infra-facts.md` C1).
- Sửa `work/launch.mm`:
  - `runOddEvenSort(queue, step, data, flag, n)` gửi một bộ đệm lệnh cho mỗi cặp bước
    chẵn–lẻ, đợi hoàn tất rồi đọc cờ qua `flag.contents`. Bộ đệm dùng vùng nhớ chung giữa
    CPU và GPU không cần sao chép, nhưng CPU chỉ được đọc sau khi tác vụ GPU đã ghi nó
    hoàn tất (`notes/today/ch05-facts.md` C6, `waitUntilCompleted`, infra-facts C12).
    Trả về số bước hoặc -1 nếu bộ đệm lệnh lỗi.
  - `encodeRadixSortOneBit(enc, extract, scatter, keys, vals, tmpKeys, tmpVals, bits,
    scanScratch, n)` đưa cả 32 lượt, gồm các lệnh thực thi của phép quét có sẵn, vào
    một bộ mã hóa tính toán được truyền vào. Bộ mã hóa tạo bằng `computeCommandEncoder`
    thường chạy các lệnh đúng thứ tự và lệnh sau thấy dữ liệu lệnh trước ghi
    (`notes/today/ch02-facts.md` C9).
- Tệp có sẵn, không sửa: `labs/ch14/shared-g11/scan.cu`, `scan.metal`, `scan_launch.mm`
  (do dự án cung cấp). Quét loại trừ tại chỗ các số nguyên không dấu với số phần tử bất kỳ,
  theo cách ở mục 11.9 (quét–quét–cộng, Hình 11.14, trang 273–274): quét từng khối, quét
  đệ quy các tổng khối, rồi cộng. Không khối nào chờ khối khác. `scanScratchCount(count)`
  trả về kích thước vùng tạm để trình chạy cấp phát.

## Lệnh chạy

- Kiểm thử: chạy `python3 labs/pmpp.py run 14.1 --backend emu` trước (mất vài phút vì
  mọi luồng GPU chạy trên CPU), sau đó chạy `python3 labs/pmpp.py run 14.1`.
- Kiểm tra tranh chấp cờ: `python3 labs/pmpp.py run 14.1 --backend race`.
- Đo hiệu năng: `python3 labs/pmpp.py run 14.1 --bench` (chỉ thiết bị thật).
- Dùng lời giải tham khảo: thêm `--solution`.

## Kiểm thử kiểm tra gì

- Kiểm tra riêng phép quét có sẵn với phép quét loại trừ trên CPU để phát hiện lỗi ở tệp
  được cung cấp, nếu có.
- Chẵn–lẻ: n = 1 (kiểm tra cùng 2), 3, 4, 8, 33, 256 và 1000. Trình giả lập dừng ở 256,
  backend race dừng ở 64. Đầu vào gồm ngẫu nhiên, đảo ngược, đã sắp, tất cả bằng nhau,
  lớn nhất ở đầu (ca xấu nhất của sách, trang 333) và ca bẫy ở trên. Đầu ra phải được
  sắp và là hoán vị đầu vào. Số bước phải chẵn (đủ cặp), ít nhất 2 khi n từ 2 và không
  quá n + 2 làm tròn lên đủ cặp (n + 2 khi n chẵn, n + 3 khi n lẻ). Sắp xếp cần tối đa
  n bước, sau đó phải chạy hết cặp bước có lần đổi chỗ cuối cùng rồi chạy một cặp yên.
  Các ô bảo vệ sau cuối giữ 0, nên cặp vượt qua phần tử cuối sẽ đổi một khóa ra đó và
  bị phát hiện.
- Radix: n = 1 (kiểm tra cùng 2), 31, 32, 33, 1000, 4097, 2^16 và 2^20. Trình giả lập
  dừng ở 4097, backend race ở 1000. Khóa gồm ngẫu nhiên toàn dải (bit cao nhất bằng 1
  khoảng nửa số lần, khiến khóa có dấu hoặc vòng lặp dừng trước bit 31 thất bại), 0..15
  (nhiều khóa trùng), tất cả bằng nhau, đã sắp, đảo ngược, và lũy thừa của hai. Khóa phải
  khớp `std::stable_sort`, giá trị phải khớp chính xác hoán vị của nó. Trình giả lập chạy
  mọi mẫu ở n = 1000 và hai mẫu ở mỗi kích thước khác, vì phải chạy mọi luồng của mọi
  khối trong ít nhất 96 lần khởi chạy của một phép sắp.
- Trước mỗi lần chạy, trình chạy ghi 0xCDCDCDCD vào mọi ô của `bits`, vùng tạm quét, các
  bộ đệm tạm và 64 ô bảo vệ sau cuối mỗi mảng. Việc ghi quá n sẽ bị phát hiện. Trên
  trình giả lập, AddressSanitizer dừng lượt ghi vượt vùng cấp phát và chỉ ra dòng lỗi.

## Trước khi đo hiệu năng

Ghi hai dự đoán mà trang bài thực hành yêu cầu:

1. Với n = 4096, sắp xếp chẵn–lẻ của bạn chậm hơn radix một bit bao nhiêu lần?
   (`ch14/labs/p-lab1-oddeven`)
2. Với 2^22 cặp, radix một bit của bạn nhanh gấp bao nhiêu lần so với `std::stable_sort`
   trên một luồng CPU? (`ch14/labs/p-lab1-cpu`)

Giải thích trước bằng hai phép đếm:

- **Số lần khởi chạy và trao đổi với máy chủ mỗi phép sắp.** Chẵn–lẻ khởi chạy một kernel
  mỗi bước, khoảng n lần (tối đa n + 3). Máy chủ đọc cờ một lần mỗi cặp bước, tức khoảng
  n / 2 lượt trao đổi, mỗi lượt chờ GPU xong. Radix khởi chạy
  32 × (2 + số lần khởi chạy của phép quét) kernel và không chờ giữa chừng. Phép quét
  n + 1 ô cần 1 lần khởi chạy đến 1024 ô, 3 lần đến 1024 × 1024 ô, và 5 lần trên mức đó.
- **Số byte mỗi lượt.** Một bước chẵn–lẻ đọc mọi khóa và ghi những khóa đổi chỗ. Một lượt
  radix đọc khóa rồi ghi bit (8 byte mỗi cặp), quét n + 1 ô (khi nhiều hơn một ô dữ liệu
  cục bộ, phép quét có sẵn đọc và ghi hai lần: 16 byte), rồi đọc khóa, giá trị, bit và
  ghi khóa cùng giá trị (20 byte). Tính cả 32 lượt và so với O(n log n) phép so sánh và
  di chuyển của `std::stable_sort`.

Phép đo tính thời gian chẵn–lẻ với n = 1024 và 4096 (thời gian toàn bộ vòng lặp máy chủ,
gồm khởi chạy và đọc cờ), radix một bit với n = 1024, 4096, 2^16, 2^20 và 2^22, và
`std::stable_sort` trên cùng các cặp (khóa, vị trí), một luồng CPU và đo ở máy chủ bằng
`std::chrono`. Hàng radix dùng thời gian thiết bị của bộ đệm lệnh trên Metal, và thời gian
qua các lần khởi chạy cùng đồng bộ cuối trên CUDA và HIP. Cột “wall” luôn là thời gian
đồng hồ máy chủ. Cột “odd-even/radix” chia hai thời gian đó. Mỗi hàng lấy kết quả nhanh
nhất trong 5 lần sau lần khởi động, và mọi kết quả đo đều được kiểm tra trước khi báo.
Đây là số đo của máy bạn, không phải mục tiêu hiệu năng.

## Chạy trên các nền tảng

- HIP: `atomicExch` cùng tên và tham số (infra-facts B1). Các kernel không dùng hàm nội tại
  cấp warp nên không có mặt nạ làn. Chưa xác nhận qua biên dịch hoặc chạy trên phần cứng AMD ở đây.
- Metal: cờ có kiểu `device atomic_uint*` (infra-facts C1). Dùng một bộ đệm lệnh cho mỗi
  cặp bước và đọc cờ sau `waitUntilCompleted` (ch05-facts C6). Mọi lượt radix ở trong
  cùng bộ mã hóa tuần tự (ch02-facts C9). Mỗi lượt ba lần khởi chạy không cần bảo đảm
  tiến độ giữa các nhóm luồng, điều tài liệu Metal không nêu (C4).
- Sách (trang 347) khuyên dùng thuật toán thư viện, `cub::DeviceRadixSort` trên CUDA (ổn
  định, sắp cặp, giảm dần: A2) hoặc `hipcub::` trên HIP (B1). Metal không có thư viện
  sắp xếp cấp kernel (C1). Lab giúp hiểu mỗi lượt của thuật toán đó làm gì.
