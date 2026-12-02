# Lab 11.6 — Mặt nạ giữ token top-p (phần top-p của mốc M5)

Sách: phép quét loại trừ phần tử hiện tại (mục 11.1, trang 253), tính bằng
phép quét theo hàng của lab 11.3. Phép đó dùng gộp việc và chia ô trong thanh
ghi như Hình 11.12 và 11.13 (trang 268 và 271), xây trên phép quét warp và
khối trong Hình 11.8 và 11.9 (trang 264). Lấy mẫu top-p nằm ngoài sách. Quy
tắc, mặt nạ và phép đếm là phần của khóa học. Ký hiệu như (D2) dưới đây
trỏ đến `notes/today/ch11-facts.md`.

Lấy mẫu top-p còn gọi là nucleus sampling. Nó giữ tập nhỏ nhất gồm các
token có xác suất cao nhất sao cho tổng xác suất đạt p, rồi lấy mẫu từ
tập đó. Sau khi sắp xếp xác suất, tập cần tìm theo số học chính xác là
một tiền tố của mỗi hàng. Ta tìm nó bằng phép quét. Viết một kernel theo hàng:

`launchTopPMask(probs, massBefore, keep, kept, rows, cols, p)`

- `probs`: `[rows x cols]` float32, lưu theo hàng với chiều lô đứng trước.
  Mỗi hàng là đầu ra softmax đã sắp xếp giảm dần, cộng lại bằng 1 trong
  giới hạn sai số làm tròn.
- `massBefore`: `[rows x cols]` float32. Tổng xác suất của các token đứng
  trước token đang xét, tức phép quét loại trừ trên hàng.
- `keep`: `[rows x cols]` uint8, 1 là giữ, 0 là bỏ.
- `kept`: `[rows]` int32, số giá trị 1 trong từng hàng `keep`.

Tệp và lệnh chạy:

- Sửa `work/kernel.cu` (`TopPMaskKernel`, `launchTopPMask`; CUDA, cũng
  được dựng cho HIP và trình giả lập), `work/kernel.metal` (`top_p_mask`)
  và `work/launch.mm` (`encodeTopPMask`). Giữ nguyên các tên đó.
- Tệp cấp sẵn trong `labs/ch11/shared-g12/`: `topp_naive.cu` và `.metal`
  (mỗi hàng một luồng, vòng lặp Hình 11.1, dùng làm mốc), `topp_copy.cu`
  và `.metal` (sao chép với cùng 9 byte mỗi token làm mốc băng thông), và
  `topp_launch.mm`.
- Kiểm thử: `python3 labs/pmpp.py run 11.6`. Bắt đầu với `--backend emu`.
- Kiểm tra tranh chấp: `python3 labs/pmpp.py run 11.6 --backend race`.
- Đo: `python3 labs/pmpp.py run 11.6 --bench`.

## Yêu cầu

Với mỗi hàng và token i:

- `massBefore[i] = probs[0] + ... + probs[i-1]`, và `massBefore[0] = 0` chính xác.
- `keep[i] = 1` khi và chỉ khi `i == 0`, hoặc `p >= 1`, hoặc `massBefore[i] < p`.
- `kept = ` số giá trị 1 trong hàng `keep`.

Vì sao dùng các điều kiện này:

- **Giữ token làm tổng đạt ngưỡng p.** Bộ lấy mẫu phía máy chủ của llama.cpp
  cộng lần lượt từng token vào tổng rồi dừng khi tổng đạt p, giữ cả token
  làm tổng đạt ngưỡng. Bộ lấy mẫu đồ thị làm tương tự với tổng tích lũy
  và thêm một token. transformers và vLLM sắp xếp tăng dần rồi bỏ token
  nếu xác suất của nó cộng tổng xác suất xếp dưới nó không vượt 1 - p
  (D2, D4). Với hàng có tổng đúng 1, các cách đều giữ đúng token có tổng
  đứng trước nhỏ hơn p (suy luận của khóa học, D2 và D4). Đó là phép quét
  loại trừ ở mục 11.1. Dùng tổng bao gồm token hiện tại thay cho tổng loại
  trừ làm quyết định lệch đúng token chạm ngưỡng.
- **Luôn giữ token 0.** Tổng trước nó là 0, nên điều kiện `massBefore < p`
  giữ nó khi p > 0. Điều kiện riêng còn xử lý p = 0. vLLM cũng luôn giữ
  ít nhất một token với mọi p (D4).
- **Khi p >= 1, giữ mọi token.** llama.cpp trả về sớm khi `p >= 1.0f`
  (D2). Nếu bỏ điều kiện đó, tổng float trước các token cuối có thể
  làm tròn đến 1 hoặc nhỉnh hơn, khiến p = 1 bỏ token dù người dùng
  muốn tắt lọc top-p.
- **Nếu xác suất bằng nhau, dùng vị trí do phép sắp xếp quyết định.**
  Nếu hai token cùng xác suất nằm hai phía ngưỡng p, token xếp trước
  được giữ. mlx-lm dùng quy tắc khác, giữ mọi token đồng hạng với token
  ở ngưỡng (D3).

Khi tính bằng float, mặt nạ có thể không còn là một tiền tố liền mạch.
Tổng của hai vị trí kề nhau đi qua các cây cộng khác nhau, nên trong
dải dung sai bên dưới, một giá trị 0 có thể đứng trước giá trị 1.
`kept` đếm các giá trị 1. Phép nén ở Chương 12 cũng chấp nhận mặt nạ
không liền mạch.

## Thiết kế gợi ý

Dùng phép quét theo hàng đã sửa ở lab 11.3: một khối 256 luồng cho mỗi
hàng, mỗi đoạn giao 4 phần tử cho mỗi luồng, mang tổng tiền tố sang
đoạn sau. Gộp bước so ngưỡng và đếm vào cùng kernel để chỉ đọc xác suất
một lần:

- Khi tổng trước mỗi token còn ở thanh ghi, quyết định giữ, ghi cờ và
  đếm số cờ giữ.
- Sau vòng lặp qua các đoạn, cộng bộ đếm của các luồng bằng phép rút
  gọn hai giai đoạn của Chương 10, rồi để một luồng ghi `kept`.
- Trên Metal, `simd_prefix_exclusive_sum` và `simd_prefix_inclusive_sum`
  thực hiện công việc của vòng lặp Hình 11.8 bằng một lần gọi.
  `simd_sum` cộng các bộ đếm (C1, `infra-facts.md` C2). Mảng trong bộ
  nhớ nhóm luồng phải khai báo ở kernel (C2).

## Bộ kiểm thử kiểm tra gì

- Kích thước: 1, 4 và 7 hàng, với 1, 2, 31, 32, 33, 255, 256, 257, 1000,
  4096, 32000, 50257 và 128256 cột. Ba số cuối ở cỡ từ vựng. GPT-2 có
  50.257 token (Chương 9, D7). Trình giả lập dùng 1 và 3 hàng, tối đa
  4099 cột. Backend race dùng 2 hàng và 1, 33, 257, 1000 và 2100 cột
  (ba đoạn 1024 phần tử, để kiểm tra tổng mang sang). Trộn nhiều kiểu
  hàng trong một lô để bắt lỗi đọc nhầm hàng.
- **Ngưỡng đạt chính xác.** Dùng hàng với xác suất là bội số nguyên của
  2^-24 và tổng đúng 1. Mọi tổng từng phần đều chính xác trong float,
  bất kể thứ tự cộng. p bằng 0,5 hoặc 0,75. Mỗi hàng tạo một token có
  tổng bao gồm chính nó bằng đúng p: tại token 0 (p bằng xác suất đầu,
  chỉ giữ 1 token), trong đoạn 4 phần tử của một làn, ở cuối đoạn 1024,
  tại một phần ba chiều dài, trước đuôi toàn số 0, và trường hợp bốn
  token có xác suất 0,25 rồi đến các số 0 (đồng hạng hai bên ngưỡng,
  p = 0,5 giữ 2 token). Token có tổng bao gồm nó bằng p phải được giữ,
  token sau phải bỏ. So chính xác để phát hiện việc dùng tổng bao gồm
  token hiện tại với < p hay dùng `massBefore <= p`.
- **Hàng softmax** ở p = 0,1, 0,5, 0,9, 0,95 và 0,99 (trình giả lập:
  0,5 và 0,99): softmax của logit phân bố đều trong [-12, 12], tính ở
  độ chính xác double rồi làm tròn về float và sắp xếp, một hàng có
  logit cao hơn phần còn lại 40 đơn vị, một hàng gần phẳng, và một
  hàng có nửa cuối bằng đúng 0. `massBefore` phải nằm trong dải dung
  sai so với tham chiếu. Quyết định giữ phải đúng ở nơi tham chiếu
  cách p xa hơn dung sai. Trong dải đó, cả hai quyết định đều đạt.
- **Giá trị biên của p:** 0 và 1e-7 chỉ giữ token 0. 1 và 1,5 giữ mọi
  token, kể cả đuôi toàn 0 có tổng phía trước đúng bằng 1. Trình giả
  lập dùng 0 và 1.
- Luôn kiểm tra: `massBefore[r][0]` bằng đúng 0, `keep` chỉ chứa 0 và 1,
  `keep[i]` khớp quy tắc áp dụng cho `massBefore[i]` mà bạn ghi, và
  `kept` bằng số giá trị 1 trong hàng. Đầu ra bắt đầu bằng NaN, 0xAB và
  -1 để phát hiện vị trí chưa ghi. Các giá trị canh gác sau cuối mỗi
  đầu ra phải giữ nguyên.
- Kernel làm mốc và kernel sao chép cấp sẵn cũng được kiểm thử để
  phát hiện tệp cấp sẵn bị lỗi.

## Dải dung sai và lý do

Tham chiếu là vòng lặp Hình 11.1 chạy ở độ chính xác double trên xác
suất float và đổi thành quét loại trừ. Nó cho tổng trước mỗi token
với sai số tương đối khoảng 1e-11. Giá trị `massBefore[i]` của bạn phải
thỏa `|got - ref| <= 1e-4 * ref`.

Tính cận theo thiết kế gợi ý, tương tự lab 10.3. Mọi xác suất đều không
âm, nên tổng từng phần trên đường tính không vượt `ref`. Mỗi lần làm
tròn thêm tối đa `2^-24` lần tổng đó. Để tính tổng trước một token,
cần qua tối đa:

- 3 phép cộng trong đoạn 4 phần tử của làn (phép đầu, 0 + x, chính xác).
- 63 phép trong quét nhóm SIMD hoặc warp và 63 khi quét tổng các warp.
  Vòng Kogge–Stone chỉ cần log2 của độ rộng, nhưng Apple không công
  bố thứ tự của `simd_prefix_*_sum` (C1), nên cận cho phép mọi thứ
  tự của tối đa 64 số hạng.
- 126 phép trong tổng mang sang, một phép mỗi đoạn 1024 với 128.256 token.
- 3 phép để ghép các phần.

Tổng cộng 258 lần làm tròn, cho sai số tương đối tối đa
`(1 + 2^-24)^258 - 1`, khoảng `1.5e-5`. Mức `1e-4` lớn hơn khoảng sáu
lần và bao quát cả thiết kế có đoạn nhỏ hơn bốn lần. Sai chỉ số, bỏ
sót token hay dùng quét bao gồm phần tử hiện tại gây lệch cả một xác
suất. Dải kiểm thử phát hiện nếu xác suất đó lớn hơn `1e-4` lần tổng
phía trước. Các hàng dùng bội số nguyên của 2^-24 được so chính xác.

Kết quả phép quét float phụ thuộc vào cây cộng. Tài liệu CUB, Thrust,
rocPRIM và cumsum CUDA của PyTorch cho biết kết quả có thể khác nhau
giữa các lần chạy nếu không yêu cầu chế độ xác định (A8, B2, D4).
transformers và vLLM áp dụng cùng quy tắc bằng phép quét tăng dần
rồi so với 1 - p, nên token nằm sát p trong giới hạn làm tròn có thể
ở hai phía khác nhau giữa các thư viện (D4). Trong dải dung sai,
cả hai kết quả đều hợp lệ để lấy mẫu.

Bản làm mốc cho một luồng cộng cả hàng, làm tròn một lần mỗi token,
nên dùng dung sai `1e-4 + cols * 2^-24`.

## Trước khi đo

Ghi lại dự đoán. Trang lab hỏi ở `ch11/labs/p-lab6-copy`: **Với 64 hàng,
mỗi hàng 128.256 token, kernel đạt bao nhiêu phần trăm băng thông sao
chép?** Cân nhắc hai điểm. Sao chép dùng một luồng mỗi token, tức
32.064 khối 256 luồng. Thiết kế gợi ý dùng một khối mỗi hàng, tổng
64 khối. Mỗi khối đi lần lượt qua 126 đoạn, mỗi đoạn có hàng rào khối.
Mục 11.8 coi kernel bị giới hạn bởi bộ nhớ là tối ưu tốt nếu đạt hơn
80% băng thông và tránh truy cập thừa (trang 273).

Phép đo chạy kernel sao chép, bản làm mốc một luồng mỗi hàng và kernel
của bạn ở các kích thước hàng × cột: 1 × 128.256, 8 × 128.256, 64 × 128.256
và 256 × 32.000. Dùng hàng softmax đã sắp xếp với p = 0,9. Thời gian mỗi
lần gọi lấy mức tốt nhất trong 5 lượt đo. Mỗi lượt lặp lần gọi đến khi
tổng thời gian đạt ít nhất 2 ms. Kết quả in số mili giây mỗi lần gọi,
GB/s theo 9 byte mỗi token (đọc 4, ghi 4 + 1), tỷ lệ so với băng thông
sao chép và mức tăng tốc so với bản làm mốc. Mọi kết quả đo được kiểm
tra trước khi công bố. Các con số là số đo trên máy của bạn.

Đầu vào 1 hoặc 8 hàng chiếm vài megabyte. Mỗi lượt đo gọi kernel
nhiều lần trên cùng bộ đệm. Nếu GB/s sao chép ở đó cao hơn ở 64
hàng, các lần lặp được phục vụ từ nơi nhanh hơn bộ nhớ chính, và tỷ
lệ “of copy” lấy mức đó làm mốc. Dùng tỷ lệ ở 64 × 128.256 và
256 × 32.000 để xét băng thông. Dùng các kích thước nhỏ để xem thiết
kế một khối mỗi hàng hoạt động ra sao ở lô cỡ 1.

## Tính di động

- HIP: mặt nạ có kiểu riêng và `warpSize` cho phép biên dịch
  `kernel.cu` qua `pmpp/vendors/hip.h`. Khi warp rộng 64 làn, khối 256
  luồng có 4 warp. Chưa xác minh bằng biên dịch hay chạy trên phần
  cứng AMD ở đây.
- Metal: `launch.mm` đọc độ rộng nhóm SIMD từ pipeline
  (`threadExecutionWidth`). Nó từ chối cấu hình 256 luồng nếu không
  chia đúng thành các nhóm SIMD nguyên vẹn, hoặc nếu số nhóm SIMD
  vượt số làn mỗi nhóm. Chế độ tính toán mặc định của Metal cho phép
  đổi cách đặt ngoặc (Chương 5, C7). Dải dung sai trên đã tính mọi thứ
  tự cộng trong nhóm SIMD, và các hàng dùng bội số của 2^-24 cho tổng
  chính xác theo mọi thứ tự.
- NaN và vô cực nằm ngoài yêu cầu vì đầu vào là các hàng softmax.

## Phần tiếp theo của dự án

Đây là phần top-p của mốc M5, sau phần đếm token ở lab 9.3. Chương 12
nén các token được giữ thành một danh sách ngắn. Chương 14 sắp xếp
logit, bước mà lab này nhận dữ liệu đã làm sẵn. Mô-đun X1 rút mẫu từ
tập nucleus, như hình xúc xích ở mục 11.1 (trang 252), với một số ngẫu
nhiên phân bố đều quyết định vị trí cắt.
