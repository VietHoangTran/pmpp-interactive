# Lab 14.3: sắp ứng viên ổn định, giảm dần theo từng hàng (mốc M5 của dự án)

Sách: radix sort dưới dạng chuỗi phép phân hoạch ổn định (mục 14.4, trang 334–336), công
thức đích ở Hình 14.6 (trang 338) và kernel Hình 14.7 (trang 339), sắp xếp cục bộ trong
bộ nhớ dùng chung (14.6, trang 339–342), chữ số r bit tách thành r lượt cục bộ một bit
(14.7, trang 342–344), và nhiều khóa mỗi luồng (14.8, trang 344–345). Sách không in mã
cho 14.6 đến 14.8 vì đây là bài tập 1 đến 3 (trang 347). Lab cũng dùng lại histogram
bộ nhớ dùng chung của Chương 9 và phép quét cấp khối ở Chương 11. Dự án bổ sung khóa
dấu phẩy động, một khối mỗi hàng, độ lệch cập nhật theo nhóm và bước gom. Các mục ghi
ngắn như (A3) hoặc (C1) bên dưới nằm trong `notes/today/ch14-facts.md`.

Viết một hàm máy chủ và các kernel mà hàm này gọi:

```cpp
void launchSortRowsDesc(const float* probs, float* sortedProbs, int* sortedIdx,
                        unsigned int* scratch, int rows, int cols);
```

Với mỗi hàng của `probs`, tensor float32 kích thước `[rows x cols]` (lưu theo hàng,
chiều lô đi trước), `sortedIdx` nhận các chỉ số cột theo thứ tự giá trị giảm dần. Nếu
giá trị bằng nhau, chỉ số cột tăng dần. `sortedProbs` nhận các giá trị theo thứ tự đó.
`scratch` chứa `4 x rows x cols` số nguyên không dấu để bạn dùng. Đây là đầu vào cho
phép tính tổng tích lũy top-p ở mô-đun X1: sắp xếp rồi quét.

- Sửa `work/kernel.cu` (CUDA, cũng biên dịch cho HIP và các trình giả lập): `descKeys`,
  `sortRowsPass`, `gatherRows`, `launchSortRowsDesc`. Sửa `work/kernel.metal` (`desc_keys`,
  `sort_rows_pass`, `gather_rows`) và `work/launch.mm` (`encodeSortRowsDesc`, mã hóa toàn bộ
  phép sắp vào bộ mã hóa tính toán được truyền vào).
- Các tệp đã có phép quét cấp khối (quét–quét–cộng của Chương 11) và hàm phụ trợ.
- Kiểm thử: `python3 labs/pmpp.py run 14.3`. Bắt đầu với `--backend emu`, mất vài phút.
- Kiểm tra tranh chấp: `python3 labs/pmpp.py run 14.3 --backend race` (xem phần backend race phía dưới).
- Đo hiệu năng: `python3 labs/pmpp.py run 14.3 --bench`, sau khi ghi dự đoán bên dưới.

## Yêu cầu đầu vào và đầu ra

- `rows >= 1`, `cols >= 1`, với mọi giá trị, kể cả kích thước không chia hết cho 256
  hoặc kích thước ô bạn chọn.
- Chấp nhận mọi số dấu phẩy động: số âm, `-0.0` và `+0.0`, vô cực, `FLT_MAX`, số dưới
  chuẩn, NaN.
- Sắp tăng dần theo khóa sau. Lấy 32 bit `u` của số dấu phẩy động. Nếu `u` là `-0.0`
  (`0x80000000`), đổi thành `+0.0`. Tiếp đó đặt bit dấu cho giá trị không âm, đảo mọi
  bit của giá trị âm, rồi đảo toàn bộ khóa. Với số thông thường, cách đó cho thứ tự
  số giảm dần và coi hai số 0 bằng nhau. Với NaN, thứ tự dựa trên mẫu bit. `+NaN` đứng
  trước mọi giá trị (kể cả `+inf`), còn `-NaN` đứng sau mọi giá trị (kể cả `-inf`).
  Đây là phép biến đổi tài liệu CUB nêu cho khóa dấu phẩy động, gồm bước chuẩn hóa số 0
  và quy tắc NaN (A3, ví dụ mẫu bit ở E1).
- Ổn định: khóa bằng nhau giữ thứ tự cột tăng dần. Thứ tự giảm dần đến từ việc đảo bit
  khóa. Đảo ngược kết quả đã sắp tăng dần sẽ làm các cột có khóa bằng nhau ra theo thứ
  tự giảm dần (A3).
- `sortedProbs[r][p]` có đúng 32 bit của `probs[r][sortedIdx[r][p]]`. Không sửa `probs`
  và không ghi ra ngoài ba bộ đệm đầu ra.

### Vì sao xử lý trên mẫu bit

Kernel không thực hiện phép toán dấu phẩy động. Hàm khởi chạy truyền `probs` và
`sortedProbs` dưới dạng `unsigned int*` (ép kiểu trong CUDA, còn Metal gắn các bộ đệm
dưới dạng `device const uint*` và `device uint*`). Vì vậy phép kiểm tra `-0.0`, kiểm
tra dấu và sao chép đều là thao tác số nguyên. Điều này quan trọng trên Metal. Hai chế
độ toán mặc định được xét đều cho phép bỏ qua dấu của số 0, fast math không xác định
NaN và INF, và số dưới chuẩn có thể thành 0 trong phép tính (C3). Biểu thức dấu phẩy
động `x == 0.0f ? 0.0f : x` có thể bị viết lại khi tối ưu, trong khi phép kiểm tra
số nguyên giữ quy tắc về mẫu bit. Trên HIP, `__float_as_uint` có trong tệp tiêu đề nhưng
vắng trong tài liệu tham khảo toán học AMD (B6). Đọc qua kiểu không dấu không cần hàm
nội tại đổi cách đọc bit, nên dùng được trên các nền tảng. (CUDA có tài liệu về
`__float_as_uint`, A8.)

Đầu vào của mốc này là xác suất softmax, mọi giá trị ít nhất bằng `+0.0`, vì vậy nhánh
số âm không chạy (E1). Kiểm thử vẫn có số âm, cả hai số 0 và vô cực vì cùng kernel
cũng dùng để sắp logit.

## Thiết kế của dự án

Một khối 256 luồng cho mỗi hàng, cùng cấu hình với Lab 10.3. Ba kernel:

1. `descKeys`: tính khóa cho mỗi giá trị theo quy tắc trên, lấy cột làm chỉ số.
2. `sortRowsPass`, khởi chạy một lần mỗi chữ số r bit (bạn chọn r, gợi ý 8 để cần bốn
   lượt qua 32 bit, bắt đầu từ chữ số thấp nhất). Đọc một cặp bộ đệm khóa và chỉ số
   trong `scratch` rồi ghi sang cặp kia. Mỗi khối:
   - đếm chữ số của hàng bằng histogram 2^r nhóm trong bộ nhớ dùng chung, dùng phép
     nguyên tử (Chương 9);
   - quét loại trừ 2^r số đếm để tìm nơi từng nhóm bắt đầu trong hàng đầu ra;
   - duyệt hàng thành các ô 256c khóa, mỗi luồng c khóa. Sắp mỗi ô theo chữ số trong
     bộ nhớ dùng chung bằng r phép tách ổn định một bit, dùng công thức Hình 14.6 và
     phép quét cấp khối có sẵn. Ghi từng khóa theo độ lệch hiện tại của nhóm rồi tăng
     các độ lệch theo kích thước từng nhóm trong ô.
3. `gatherRows`: lấy `sortedIdx` từ bộ đệm chỉ số cuối, tạo `sortedProbs` bằng cách chép
   mẫu bit của `probs` tại các chỉ số đó.

Lượt sắp ổn định giữa các ô vì một khối duyệt chúng đúng thứ tự, còn độ lệch của nhóm
chỉ tăng. Khi hai khóa có cùng chữ số, khóa của ô sớm hơn luôn đến trước khóa của ô
muộn hơn. Độ lệch cập nhật thay cho bảng kích thước nhóm từng khối trong sách (Hình
14.9). Mỗi hàng chỉ có một khối cần xét. Cách này cũng bỏ phép quét toàn lưới mà Hình
14.7 gọi nhưng không định nghĩa (notes/ch14.md, mục “Unclear in the PDF”, ý 6) và tránh
đọc `bits[N]` ở ngay sau N ô trong hình (ý 4).

Trong một ô, các luồng kề nhau ghi các vị trí liền nhau của cùng nhóm. Đó là ghi hợp
nhất ở mục 14.6. Với 2^8 nhóm và vài nghìn khóa mỗi ô, dữ liệu ngẫu nhiên chỉ cho mỗi
nhóm vài khóa trong ô. Các lượt ghi còn xa mới hợp nhất hoàn toàn. Đó là chi phí của
cơ số lớn mà mục 14.7 nêu (và A10 tính theo đoạn).

## Kiểm thử kiểm tra gì

- Kích thước: số hàng 1, 3, 4 và 7, với số cột 1, 2, 31, 255, 256, 257, 1000, 4096,
  32000, 50257 và 151936 (hai số cuối là kích thước từ vựng GPT-2 và Qwen3-8B, ch09-facts
  D7). Trên `emu`, dùng số hàng 1 và 3 với số cột 1, 2, 31, 255, 256, 257, 1000 và
  4099. Mỗi cặp kích thước chạy một lô, luân phiên mẫu theo kích thước vì mỗi ca chạy
  với ba lịch luồng và mỗi lịch tốn hàng chục nghìn lượt chuyển luồng mỗi hàng.
  Trên `race`, dùng 2 hàng với 1, 31, 257, 1000 và 2100 cột (hai ô ngay cả khi tám khóa
  mỗi luồng), với mọi mẫu.
- Dữ liệu trộn trong một lô để bắt kernel đọc hoặc ghi nhầm hàng:
  - xác suất softmax của logit lấy đều trong [-12, 12];
  - tương tự nhưng cài các giá trị bằng nhau chính xác: cột 0 và cols-1 (cùng giá trị
    lớn nhất của hàng, tạo ba giá trị bằng nhau), cột 255 và 256, 5 và 261 (cách nhau
    một bước nhảy của luồng), và dải 40 giá trị bằng nhau bắc qua mọi bội số 256 từ
    512 đến 8192. Ô có 256c khóa. Với c nguyên từ 1 đến 32, một dải bắc qua ranh giới ô
    khi hàng dài hơn 256c + 20 cột;
  - mọi giá trị bằng nhau (kết quả là 0, 1, ..., cols-1);
  - one-hot (các số 0 phía sau số 1 vẫn phải theo thứ tự cột);
  - logit có `-0.0` và `+0.0` xen kẽ mỗi 11 cột, và nếu hàng đủ chỗ thì có hai giá trị
    mỗi loại `-inf`, `+inf`, `-FLT_MAX`, `FLT_MAX`, `FLT_MIN`, `-FLT_MIN` và bốn số
    dưới chuẩn thuộc cả hai dấu;
  - mẫu trên kèm tối đa bốn NaN, hai cho mỗi dấu, trong đó hai mẫu có payload.
- `sortedIdx` phải khớp chính xác bản tham chiếu (kiểm tra tính ổn định), `sortedProbs`
  phải khớp chính xác mẫu bit gom được, từng hàng đầu ra là một hoán vị. Không thay
  đổi 64 ô bảo vệ sau cuối `sortedProbs`, `sortedIdx` và `scratch`, hoặc đầu vào `probs`.
- Không dùng sai số cho phép. Phép sắp không làm phép tính trên giá trị và chỉ sao chép
  mẫu bit.
- Bản tham chiếu trong `main.cpp` dùng `std::stable_sort` trên chỉ số cột theo khóa
  nguyên. Không dùng `vDSP_vsorti` của Accelerate vì Apple ghi rõ hàm không ổn định
  (C2). Với hàng không có NaN, trình chạy còn đối chiếu bản tham chiếu với
  `std::stable_sort` dùng `>` trên số dấu phẩy động. Cách này xem hai số 0 bằng nhau
  và giữ thứ tự đầu vào (A11). Với NaN, phép `>` không tạo quan hệ thứ tự yếu nghiêm
  ngặt nên chỉ dùng khóa làm chuẩn đối chiếu.

## Backend race

`emu` chạy từng luồng một. Nếu kết quả tình cờ đúng, nó không phát hiện được hai luồng
chạm cùng bộ nhớ mà không có cơ chế sắp thứ tự. `race` chạy đồng thời các luồng của
khối dưới ThreadSanitizer và báo cặp truy cập, kèm hai dòng mã. Trong lab, cần đặt đúng
đồng bộ ở histogram (phép nguyên tử và hàng rào giữa xóa về 0, đếm và đọc), bộ đệm ô
(mỗi phép tách đọc rồi ghi lại), điểm bắt đầu nhóm trong ô và độ lệch cập nhật của
nhóm (lượt ghi theo đích đọc, sau đó tăng, rồi ô tiếp theo đọc).

## Hàm thư viện theo nền tảng

Sách khuyên dùng thuật toán thư viện khi phù hợp (trang 347). Thao tác ở đây là sắp ổn
định cặp (khóa, chỉ số) giảm dần theo từng hàng:

- CUDA: `cub::DeviceSegmentedRadixSort::SortPairsDescending` hoặc
  `cub::DeviceSegmentedSort::StableSortPairsDescending`. Biến thể
  thông thường `DeviceSegmentedSort::SortPairsDescending` được tài liệu ghi là không ổn
  định (A5). Giá trị đi kèm là chỉ số token, đúng dạng đầu ra của lab (A2).
- HIP: cùng tên dưới `hipcub::` trong cả hai bản hipCUB của ROCm 10.2 (B1). Trong hipCUB
  4.7.0, các hàm chạy radix sort phân đoạn của rocPRIM, và `StableSortPairsDescending`
  chỉ gọi `SortPairsDescending` (B1). Tài liệu rocPRIM ghi radix sort cấp thiết bị ổn
  định (B2).
- Metal: MSL không có hàm sắp xếp và không có thư viện sắp cấp kernel. Hàm MPSGraph
  `argSort(_:axis:descending:name:)` (macOS 13) sắp theo một trục, nhưng Apple không
  nêu tính ổn định hoặc thứ tự khóa bằng nhau (C1). Nếu xác suất bằng nhau phải ra theo
  chỉ số token tăng dần, bạn tự viết kernel như ở đây. Backend MPS của PyTorch có radix
  sort riêng bằng Metal, dùng thiết kế đếm, quét và ghi theo vị trí đích của chương,
  với chữ số 8 bit cho khóa 32 bit. Khóa của nó khác phép biến đổi ở lab: `-0.0` và `+0.0`
  vẫn khác nhau và NaN xuống cuối (D6, theo cách dự án đọc mã).

### Vì sao kernel này hữu ích cho llama.cpp trên HIP

Hàm `argsort` CUDA của llama.cpp sắp hàng ngắn bằng mạng bitonic trong bộ nhớ dùng chung,
và hàng dài bằng CUB. Bản biên dịch HIP không có nhánh CUB, trong khi nhánh bitonic cần
cả hàng trong bộ nhớ dùng chung sau khi đệm đến lũy thừa của hai. Một hàng 151,936 cột
thành 262,144 số nguyên, tức 1 MiB. Theo cách dự án đọc `supports_op`, phép `argsort`
cỡ từ vựng trên HIP vì vậy báo không được hỗ trợ và chuyển sang backend khác (D1).
Nhánh đó thiếu một cách sắp theo hàng mà bộ nhớ dùng chung không tăng theo chiều dài
hàng, như kernel này. Đây là phân tích mã nguồn và chưa được xác nhận bằng biên dịch
hoặc chạy trên phần cứng AMD ở đây.

## Trước khi đo hiệu năng

Ghi hai dự đoán mà bài học hỏi dưới mã `ch14/labs/p-lab3-batch1`:

1. Với lô 1 hàng và 151,936 cột, kernel nhanh gấp bao nhiêu lần so với
   `std::stable_sort` trên một luồng CPU? Số nhỏ hơn 1 nghĩa là chậm hơn.
2. Tỷ lệ đó tăng hay giảm ở lô 64 hàng?

Phần liên hệ ở mục 14.8 và mục 10.10 giải thích vì sao một khối mỗi hàng để phần lớn
thiết bị rảnh khi lô chỉ có một hàng.

Phép đo sắp xác suất softmax với số hàng 1, 8 và 64, số cột 32,000 và 151,936. Thời
gian mỗi lời gọi lấy nhanh nhất trong 5 lần đo trên thiết bị. Mỗi lần lặp cả phép sắp
(tính khóa, mọi lượt, gom) liên tiếp đến khi đủ ít nhất 20 ms, vì đo một lời gọi ngắn
có thể dao động tới gấp đôi. Kết quả báo số hàng mỗi giây và hàng triệu khóa mỗi giây.
Mốc so sánh là `std::stable_sort` dùng `>` lần lượt trên từng hàng, gồm cả bước gom,
trên một luồng CPU. Đo phía máy chủ bằng đồng hồ đơn điệu và lấy nhanh nhất trong 5
lần. Kiểm tra mọi kết quả trước khi báo và bỏ qua kích thước lớn hơn một phần tư bộ
nhớ thiết bị đã báo cáo. Các số là phép đo trên máy bạn, không phải mục tiêu hiệu năng.

## Chạy trên các nền tảng

- HIP: `kernel.cu` biên dịch qua `pmpp/vendors/hip.h`, dùng mặt nạ xáo đúng kiểu và
  `warpSize`. Với warp 64 làn, một khối 256 luồng có 4 warp. `<cuda/atomic>` trên HIP
  đến từ libhipcxx, thuộc ROCm từ 10.1 (infra-facts B2). Chưa xác nhận bằng biên dịch
  hoặc chạy trên phần cứng AMD ở đây.
- Metal: `launch.mm` đọc độ rộng SIMD-group từ pipeline (`threadExecutionWidth`), kiểm
  tra 256 luồng tạo thành các SIMD-group nguyên vẹn và số nhóm không vượt số làn.
  Hàm tính kích thước bộ nhớ quét mỗi SIMD-group theo độ rộng đó (bội số 16 byte,
  ch05-facts C8), và kiểm tra các mảng bộ nhớ nhóm luồng của kernel vừa giới hạn.
  Histogram nhóm luồng có kiểu `atomic_uint` (ch09-facts C1). Kernel xếp hạng các
  luồng theo SIMD-group và làn vì cách chia nhóm luồng tùy cách triển khai (ch04-facts
  C2), và quét chạy theo thứ tự đó. Mọi lệnh thực thi được đưa vào một bộ mã hóa tính
  toán. Bộ mã hóa mặc định chạy tuần tự và bộ đệm thiết bị được theo dõi phụ thuộc,
  nên mỗi lượt thấy lượt trước (ch02-facts C9).
- Kiểm tra bước biên dịch front-end CUDA cần thư mục tiêu đề giả lập do `labs/pmpp.py`
  truyền vào (`-I labs/common/include/pmpp/emu/shim`) để tìm `<cuda/atomic>`.
