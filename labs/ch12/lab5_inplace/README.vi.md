# Lab 12.5: lọc ổn định tại chỗ trong một lượt (tự chọn)

Sách: bài tập 2, 3 và 4 (trang 302), mục 12.7 (trang 300, Hình 12.11), cùng
cách cấp chỉ số khối động và nhìn lùi một bước ở Chương 11 (Hình 11.17 và 11.18,
trang 278–281). Mã tham chiếu như (A9) nằm trong `notes/today/ch12-facts.md`.

Lab này dành cho họ CUDA. Xem mục “Vì sao không có phiên bản Metal”.

Viết phép lọc ổn định của lab 12.3 (giữ khóa nếu `key < threshold`, giữ thứ tự
đầu vào) bằng một kernel chỉ đọc mỗi khóa một lần. Kernel phải chạy được tại
chỗ. Trình chạy thử cả `output == input` và trường hợp đầu ra là mảng riêng.

`stableFilterSinglePassKernel`, mỗi khối xử lý một phân đoạn `BLOCK_DIM * coarse` khóa:

1. Luồng 0 lấy chỉ số khối từ `*blockCounter` bằng `fetch_add` relaxed ở phạm vi
   thiết bị, rồi chia sẻ số đó trong bộ nhớ dùng chung. Khối dùng chỉ số này thay
   cho `blockIdx.x`.
2. Khối tải cả phân đoạn vào bộ nhớ dùng chung cấp phát động theo từng vòng có
   truy cập gộp. Qua rào đồng bộ, mọi lượt đọc đầu vào của khối đã xong.
3. Từng vòng, khối nén khóa giữ lại theo thứ tự vào đầu chính mảng dùng chung đó.
   Biểu quyết cho mỗi làn giữ khóa hạng trong warp. Quét tổng warp cho phần độ lệch
   còn lại, như bước ghi qua bộ đệm của lab 12.3. Khối giờ biết số khóa giữ lại.
4. Nhìn lùi một bước theo Hình 11.17: luồng 0 chờ `flags[bid - 1]` bật bằng
   acquire, đọc `inclusive[bid - 1]` là tổng khóa giữ ở mọi khối trước, ghi
   `inclusive[bid]` rồi bật `flags[bid]` bằng release. Sau đó đồng bộ cả khối.
5. Khối ghi khóa giữ lại từ độ lệch vừa tính. Các luồng liền nhau ghi các khóa
   liền nhau. Khối cuối ghi `*outputSize`.

`launchStableFilterSinglePass(input, output, n, threshold, outputSize, blockCounter, flags,
inclusive, coarse)` khởi chạy kernel. Trước mỗi lần gọi, trình chạy đặt
`*blockCounter` và các cờ về 0. Kernel không được ngầm giả định chúng tự về 0
nếu bên gọi bỏ bước đó. Bên gọi bảo đảm `n >= 1`. Nếu không có khóa thì không
có khối cuối ghi số đếm, và hàm gọi sẽ khởi chạy không khối nào, điều HIP từ
chối (`notes/today/ch02-facts.md` B4). Không dùng `__restrict__` vì `input`
và `output` có thể trỏ cùng mảng.

## Các tệp

- Sửa `work/kernel.cu` (CUDA, HIP và cả hai trình giả lập). Mặt nạ làn, `maskPopc`,
  các hàm phụ của làn và `spinPause()` có sẵn ở đầu tệp. Gọi `spinPause()` mỗi
  lần lặp khi chờ. Nó tạm nghỉ trên GPU (`__nanosleep` trên CUDA, ch11-facts A7,
  và `__builtin_amdgcn_s_sleep(1)` trên AMD, nơi rocPRIM phát hiện một số MI100
  đời đầu bị treo nếu chỉ quay vòng chờ, ch11-facts B3). Nó không làm gì trong
  trình giả lập.
- `BLOCK_DIM` bằng 256, riêng nền tảng race dùng 64 (xem bên dưới).

## Lệnh

- Kiểm tra logic: `python3 labs/pmpp.py run 12.5 --backend emu`.
- Kiểm tra thứ tự: `python3 labs/pmpp.py run 12.5 --backend race`.
- Trên thiết bị CUDA hoặc HIP: `python3 labs/pmpp.py run 12.5`. Thêm `--bench` để đo.
- Chạy lời giải tham khảo: thêm `--solution`.

Nếu một ca chạy quá 120 giây, trình chạy dừng và báo. Gần như chắc có khối chờ
một cờ không bao giờ bật, chẳng hạn do sai chỉ số, quên ghi cờ hoặc bỏ bộ đếm.
Trình chạy có giới hạn thời gian để không chờ mãi.

## Hai điều kiện để chạy đúng tại chỗ

Quy tắc mục 12.7 là chỉ ghi vào một ô sau khi đã đọc khóa cũ ở đó. Khóa chỉ dịch
về chỉ số nhỏ hơn, nên lượt ghi của một khối đi vào phân đoạn của chính nó hoặc
phân đoạn đứng trước. Trong khối, rào đồng bộ sau khi tải bảo đảm đọc xong rồi
mới ghi. Giữa các khối, sách lập luận theo chuỗi quét ở Hình 12.11. Với các
khối i < j, read(i) xảy ra trước scan(i), rồi scan(j), rồi write(j). Hai điều
kiện sau giúp chuỗi đó có hiệu lực trên phần cứng thật.

**1. Chuỗi phải bảo đảm thứ tự truy cập bộ nhớ (A9).** Ghi cờ phải dùng release,
đọc cờ dùng acquire, và mọi luồng phải đọc xong phân đoạn trước release. Rào
sau khi tải bảo đảm phần cuối. Kernel chọn lọc của CUB nêu đúng điều này trong
bình luận và đổi phép nhìn lùi từ relaxed sang acquire/release khi có thể lọc
tại chỗ (A9). Ở đây cờ còn bảo vệ mảng thường `inclusive[]`, nên cặp acquire và
release cần cả khi ghi ra mảng riêng. Đó là mẫu truyền thông điệp của NVIDIA
(ch11-facts A5). Khi chạy tại chỗ, cặp này còn bảo vệ các khóa.

**2. Việc chờ khối khác phải kết thúc được (A10).** Mô hình thực thi CUDA nêu
rằng nếu một luồng của khối đã tiến triển, mọi luồng của khối đó cuối cùng cũng
tiến triển. Khối lấy chỉ số b − 1 từ bộ đếm đã bắt đầu, nên khối chờ nó đang
chờ một khối có thể chạy đến khi xong. Nếu chờ `blockIdx.x - 1`, không có bảo
đảm rằng khối đó đã bắt đầu. Khi số khối vượt số chỗ thiết bị chứa cùng lúc,
chương trình có thể khóa chết. Do đó bước 1 dùng bộ đếm (lý do của sách ở
trang 280).

Trên HIP, AMD không công bố quy tắc tiến triển giữa các workgroup (B6,
ch11-facts B3). Hướng dẫn của AMD nói phần cứng hiện hành bắt đầu các khối theo
thứ tự tăng dần nhưng API không cam kết. rocPRIM từng cần xử lý riêng theo kiến
trúc cho cả thứ tự khối và vòng chờ. Dùng bộ đếm giúp tránh dựa vào thứ tự khởi
chạy. **HIP chưa được xác minh** cho đến khi có `reports/verify-*.md` từ máy AMD
cho thấy lab đạt.

## Vì sao không có phiên bản Metal

Apple không công bố bảo đảm tiến triển giữa các nhóm luồng (C4). Một kỹ sư
Apple trả lời trên diễn đàn nhà phát triển rằng chờ theo chuỗi trong phép quét
một lượt là hành vi không xác định (ch11-facts C5). Metal cũng không có rào
toàn lưới hay khởi chạy cooperative để thay thế. Thiết kế tại chỗ dựa trên
bảo đảm được công bố cho Metal dùng một nhóm luồng duyệt tuần tự vùng của nó
và chỉ dùng rào đồng bộ nội bộ, như kernel lab 12.4 làm cho mỗi hàng. Phép
lọc nhiều lượt điều phối của lab 12.3 chạy được trên nhiều nền tảng.

## Trình giả lập kiểm tra được gì?

- `emu` chạy từng khối theo thứ tự chỉ số, nên mỗi khối thấy cờ của khối
  trước đã bật. Bước nhìn lùi không phải chờ, và nguy cơ ghi đè tại chỗ
  không xuất hiện. Nó kiểm tra logic: chỉ số, phép nén, rào trong khối và
  biên mảng (với AddressSanitizer).
- `race` chạy bốn khối cùng lúc, mỗi khối 64 luồng hệ điều hành, dưới
  ThreadSanitizer. Phép nguyên tử và acquire, release đều thật. Một khối
  có thể đến bước nhìn lùi trước khi khối nó chờ hoàn tất. Truy cập
  `inclusive[]` hoặc khóa thiếu bảo đảm thứ tự có thể bị báo kèm cả hai dòng
  nguồn. Một lượt không báo lỗi chỉ bao quát lịch chạy thực tế của lượt đó.
- Các trình giả lập không cho số đo tốc độ GPU và chạy đạt ở đây chưa xác
  nhận kernel chạy được trên GPU. Xem hàng CUDA và HIP trong báo cáo của
  `./verify.sh` để xác minh.

### Thí nghiệm tự chọn: bỏ bảo đảm thứ tự

Khi kernel đã qua kiểm thử, đổi thao tác đọc và ghi cờ sang
`cuda::memory_order_relaxed` rồi chạy `python3 labs/pmpp.py run 12.5 --backend race`.
Trước đó, hãy dự đoán công cụ sẽ báo gì. Khi xây lab, ThreadSanitizer báo
cùng hai cặp tranh chấp ở cả bốn lần chạy. Một cặp là khối đọc
`inclusive[bid - 1]` và khối trước ghi ô đó. Cặp kia xuất hiện khi chạy tại
chỗ: một khối ghi khóa đầu ra, trong khi khối khác đọc khóa đầu vào vốn nằm
ở ô đó. Hầu hết kết quả vẫn đúng. Trên trình giả lập cũng như trên GPU, thiếu
bảo đảm thứ tự tạo ra nguy cơ có thể xuất hiện tùy lịch chạy. Hãy khôi phục
acquire và release sau thí nghiệm.

## Chương trình kiểm thử kiểm tra gì?

- Trên thiết bị: n = 1, 33, 257, 1000, 4099, 65537, 2^20 và 3 × 2^20 + 17.
  `emu` chạy đến 65537 (riêng 65537 chỉ giữ một nửa). `race` chạy 1, 33,
  257, 1000 và 2048.
- Hệ số gộp việc 1, 2 và 4. Mỗi ca chạy cả ngoài chỗ và tại chỗ.
- Tỷ lệ giữ 0, 0.5 và 1, cộng hai mẫu buộc khối ghi lên đầu vào của khối
  đứng trước: chỉ giữ khóa của khối 1 (tất cả đi vào ô của khối 0) và chỉ
  giữ khóa của các khối lẻ.
- Số đếm chính xác và `count` phần tử đầu bằng từng phần tử của phép lọc
  ổn định trên CPU. Khi ghi ra mảng riêng, mỗi ô từ số đếm trở đi phải còn
  dấu do trình chạy ghi. Khi lọc tại chỗ, phần sau số đếm không được quy
  định, như `remove_if` của Thrust (A8), nên không kiểm tra.

## Trước khi đo trên thiết bị CUDA hoặc HIP

Ghi một dự đoán (bài học hỏi qua `ch12/labs/p-lab5-singlepass`): ở hệ số gộp
việc 4, giữ một nửa khóa và ghi ra mảng riêng, thời gian phần B của lab 12.3 chia
cho thời gian kernel này bằng bao nhiêu?

Theo mô hình, quét một lượt đọc mỗi khóa một lần, dùng 4 + 4f byte mỗi khóa
với tỷ lệ giữ f (6 khi giữ một nửa). Phần B của lab 12.3 đọc hai lần, dùng
8 + 4f (10 khi giữ một nửa). Đổi lại, việc bàn giao trong chuỗi nhìn lùi
buộc mỗi khối chờ khối đứng trước. Chuỗi dài bằng số khối.

Benchmark đo n = 2^24 ở tỷ lệ giữ 0.01, 0.5 và 1 với hệ số gộp việc 1, 4 và 8,
cả khi ghi ra mảng riêng và tại chỗ. Trước mỗi lượt đo, khôi phục khóa ban
đầu và đặt cờ về 0. Thời gian khôi phục không được tính. Các hàng
`singlepass` cho thời gian tốt nhất trong 5 lần và GB/s theo lưu lượng tối
thiểu `4n + 4 x kept` byte. Trang lab đặt chúng cạnh các hàng `staged` của
lab 12.3 đo trên cùng thiết bị. Mỗi kết quả được kiểm tra trước khi báo số
đo. Đây là số đo của máy bạn.
