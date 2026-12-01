# Lab 10.3 — Softmax và argmax trên logit (mốc M4 của dự án)

Sách: phép rút gọn warp hai giai đoạn (mục 10.8, Hình 10.16, tr. 243),
vòng lặp gộp việc (mục 10.10, Hình 10.20, tr. 247) và phép rút gọn tìm
max ở bài tập 4 (tr. 250). Khóa học dùng các phần đó để xây dựng softmax,
argmax và bộ giải mã. Các mục tham chiếu như (A11) và (D2) nằm trong
`notes/today/ch10-facts.md`.

Viết ba kernel xử lý theo hàng trên logit float32 có dạng `[rows x cols]`,
lưu theo hàng với chiều lô đứng trước.

- `launchRowMax(x, out, rows, cols)` tìm giá trị lớn nhất của mỗi hàng.
- `launchSoftmaxRows(x, y, rows, cols, scale)` tính `y = softmax(scale * x)`
  theo từng hàng. Để ổn định số học, trước hết rút gọn tìm max, rồi tính tổng
  `exp(scale * x - max)` và cuối cùng chia. Hệ số `scale` là 1/temperature
  khi lấy mẫu (mô-đun X1) và 1/sqrt(d) trong attention (Chương 20).
- `launchArgmaxRows(x, idx, rows, cols)` tìm chỉ số logit lớn nhất mỗi hàng.
  Nếu bằng nhau, chọn chỉ số nhỏ nhất. Đây là bước giải mã tham lam.

Mỗi hàng dùng một khối 256 luồng. Mỗi luồng duyệt hàng với bước nhảy bằng
kích thước khối, để các lượt đọc của cả warp có thể hợp nhất. Sau đó khối rút
gọn bằng phép rút gọn warp hai giai đoạn của lab 10.1, dùng mặt nạ có kiểu,
`warpSize` và điều kiện chặn lượt đọc ở giai đoạn 2.

- Sửa `work/kernel.cu` (CUDA, đồng thời được dựng cho HIP và trình giả lập),
  `work/kernel.metal` và `work/launch.mm` (Metal). Giữ nguyên tên vì trình
  chạy gọi `launchRowMax`, `launchSoftmaxRows`, `launchArgmaxRows`, các kernel
  Metal `row_max`, `softmax_rows`, `argmax_rows` và các hàm encode
  `encodeRowMax`, `encodeSoftmaxRows`, `encodeArgmaxRows`.
- Mốc so sánh có sẵn dùng một luồng mỗi hàng. Các tệp là
  `labs/ch10/shared/rowwise_naive.cu`, `rowwise_naive.metal` và
  `rowwise_naive_launch.mm`.
- Kiểm thử bằng `python3 labs/pmpp.py run 10.3`. Bắt đầu với `--backend emu`.
- Tìm tranh chấp dữ liệu với `python3 labs/pmpp.py run 10.3 --backend race`.
  Xem phần backend race bên dưới.
- Đo hiệu năng với `python3 labs/pmpp.py run 10.3 --bench`.

## Điều kiện và quy tắc kết quả

- `rows >= 1` và `cols >= 1`, kể cả các giá trị không chia hết cho 32 hoặc 256.
- Mọi logit đều hữu hạn. Xem phần NaN và vô cực để biết vì sao chúng nằm
  ngoài phạm vi kiểm thử.
- Khi các giá trị bằng nhau, chỉ số nhỏ nhất thắng. Cây kết hợp các cặp
  (giá trị, chỉ số) theo thứ tự bạn không kiểm soát, nên phép kết hợp phải
  chọn cùng một cặp theo mọi thứ tự. Giá trị lớn hơn thắng, và giữa hai giá
  trị bằng nhau thì chỉ số nhỏ hơn thắng. Với giá trị hữu hạn, quy tắc này
  có tính giao hoán và kết hợp, đúng yêu cầu ở mục 10.4 và 10.9. PyTorch
  quy định cùng quy tắc cho `torch.argmax` (notes/today/ch10-facts.md D4).
  Argmax CUDA, argmax Metal và bộ lấy mẫu CPU của llama.cpp dùng ba cách
  xử lý hòa khác nhau (D2), nên cùng bước giải mã tham lam có thể chọn các
  token khác nhau tùy backend.
- Phần tử trung hòa của max là `-FLT_MAX`. Sách dùng âm vô cực (tr. 222),
  nhưng fast math của Metal để hành vi với vô cực ở trạng thái không xác
  định (C3). Dùng một giá trị hữu hạn giúp ba backend có chung quy tắc.
  Phần tử trung hòa của argmax là cặp (`-FLT_MAX`, `INT_MAX`), nên cặp này
  thua cả khi logit thật cũng bằng `-FLT_MAX`.

## Bộ kiểm thử kiểm tra gì?

- Kích thước có 1, 4 hoặc 7 hàng và 1, 2, 31, 32, 33, 255, 256, 257, 1000,
  4096, 32000, 50257 hoặc 128256 cột. Ba kích thước cuối tương ứng với cỡ từ
  vựng. Trình giả lập dùng 1 và 3 hàng, tối đa 4099 cột. Backend race dùng
  2 hàng, tối đa 1000 cột.
- Dữ liệu được trộn theo từng hàng trong cùng một lô để phát hiện đọc nhầm
  hàng. Các dạng gồm logit mô phỏng phân bố đều trong [−12, 12], cùng dữ
  liệu được dịch lên 90 hoặc xuống 90, hàng có toàn giá trị bằng nhau
  (argmax 0, softmax 1/cols), hàng toàn số âm để phát hiện max khởi tạo bằng
  0 và hàng toàn `-FLT_MAX`. Vì exp(90) vượt phạm vi float, softmax bỏ bước
  trừ max sẽ trả vô cực hoặc NaN (phụ lục A, tr. 590–591).
- Các cặp cực đại bằng nhau được đặt tại cột (1, 2), (0, cols-1), (5, 261),
  (6, 261), (3, 40) và (cols-2, cols-1). Chúng thử lần lượt trường hợp hai
  làn kề nhau, hai đầu hàng, hai lượt của vòng lặp trong một luồng, chỉ số
  lớn hơn ở làn thấp hơn, hai warp và cuối hàng. Các ca này phát hiện các
  lỗi giữ cặp của mình khi hòa, dùng `>=` trong vòng lặp mỗi luồng và ưu tiên
  chỉ số lớn nhất.
- Softmax được thử với các hệ số 1, 0,5 và 0,125.
- Max và argmax phải đúng chính xác, softmax phải nằm trong dung sai bên
  dưới và mọi kernel đều không được ghi ngoài phạm vi đầu ra.
- Kiểm thử giải mã tham lam như mô tả bên dưới.
- Mã làm mốc so sánh cũng được chạy qua kiểm thử để phát hiện lỗi trong mã có sẵn.

## Dung sai và cơ sở tính

Max và argmax được so sánh chính xác vì phép chọn max không thực hiện
phép tính số học trên giá trị.

Softmax được so từng phần tử theo `|got - ref| <= 1e-20 + 1e-4 * ref`.
CPU tính `ref` bằng double từ cùng đầu vào float, và tổng mỗi hàng phải
nằm trong `1e-4` quanh 1. Phần dung sai tương đối dựa trên chặn sai số ở
hàng lớn nhất được thử (128.256 cột, đối số hàm mũ từ −24 đến 0).

- `exp`: `expf` của CUDA sai tối đa 2 ulp (ch10-facts A11). Trên Metal,
  `exp` chính xác sai tối đa 4 ulp, còn `exp` nhanh có chặn
  `3 + floor(|2x|)` ulp (C4). Tại x = −24, chặn là 51 ulp, tương đương
  khoảng 6e-6 sai số tương đối. HIP công bố chênh lệch đo được so với thư
  viện C++ (1 ulp cho `expf` trên [−10, 10], B4), và chưa xác minh ngoài
  phạm vi đó.
- Đối số `scale * x - max` tự nó được làm tròn một lần, gây sai số tương
  đối tới 1,4e-6 trong `exp`.
- Với phép tính tổng, mỗi luồng cộng lần lượt khoảng 500 số hạng rồi qua
  hai giai đoạn cây. Có tối đa khoảng 540 lần làm tròn, mỗi lần cỡ 2^-24,
  nên sai số tương đối khoảng 3,2e-5 vì mọi số hạng đều dương.
- Một phép lấy nghịch đảo và một phép nhân đóng góp 1,2e-7.

Tổng các thành phần vào khoảng 4e-5 với `exp` nhanh của Metal
(6,1e-6 + 1,4e-6 + 3,2e-5 + 1,2e-7) và 3,4e-5 với `expf` của CUDA.
Ngưỡng `1e-4` lớn hơn hai lần chặn cao hơn. Bỏ bước trừ max, dùng sai
hệ số hoặc sai mẫu số sẽ gây sai số vượt ngưỡng nhiều bậc độ lớn. Phần
dung sai tuyệt đối nhỏ hơn nhiều xác suất nhỏ nhất mà dữ liệu kiểm thử
sinh ra (khoảng 1e-14), nên trên thực tế phép kiểm chủ yếu theo tỷ lệ.
Phần tuyệt đối giúp một kết quả dưới chuẩn bị GPU đưa về 0 không tự nó
làm cả hàng thất bại.

Dùng `expf` để áp dụng chặn trên. Sai số của `__expf` tăng theo |x|
(`2 + floor(|1.173 x|)` ulp, A11). Mã mốc cộng cả hàng trong một luồng,
có thể làm tròn một lần mỗi cột, nên trình chạy dùng dung sai
`1e-4 + cols * 2^-24` cho mã mốc.

## Backend race

`emu` chạy từng luồng một và bỏ sót tranh chấp dữ liệu nếu giá trị tình cờ
đúng. `race` chạy đồng thời các luồng trong khối dưới ThreadSanitizer. Khi
hai luồng truy cập cùng vùng nhớ mà thiếu thứ tự cần thiết, công cụ báo
cả hai dòng mã. Trường hợp cần kiểm tra ở lab này là hai phép rút gọn liên
tiếp trong cùng khối dùng chung mảng. Phép thứ hai có thể ghi đè lên mảng
khi warp chậm còn đang đọc kết quả của phép đầu, nên cần một cơ chế sắp
thứ tự hai thao tác (cả llama.cpp và PyTorch đều có, D1, D4). Trên GPU,
mã có lỗi vẫn có thể đạt mọi kiểm thử vì lịch thực thi quyết định warp
nhanh có ghi đè trước khi warp chậm đọc hay không.

## Giải mã tham lam (mốc dự án)

Trình chạy cũng dùng argmax của bạn trong một bộ giải mã tham lam minh
họa. “Mô hình” là bảng logit cố định kích thước `V x V`. Sau token t,
logit là hàng t. Mỗi hàng có hai cột cùng đạt giá trị cao nhất. Với lô 4
chuỗi, mỗi bước sao chép các hàng của token hiện tại vào bộ đệm logit
`[4 x V]`, gọi `launchArgmaxRows` rồi dùng các chỉ số thu được làm token kế
tiếp. Sau 16 bước, các chuỗi phải khớp với kết quả CPU.

Phép thử này chạy giải mã tham lam từ đầu đến cuối cho bảng logit. Ở mốc
M10 (lab X3.2), một mô hình nhỏ kiểu Llama được tập lệnh trong kho tạo ra
từ hạt giống cố định. Bước giải mã tham lam ở đó gọi `launchArgmaxRows`
trong lời giải tham khảo của lab này. Bản `work/` của bạn dùng để kiểm
thử độc lập tại đây.

## Dự đoán trước khi đo

Ghi hai dự đoán. Bài học hỏi dự đoán đầu theo mã `ch10/labs/p-lab3-naive`.

1. Với lô cỡ 1 và 128.256 cột, softmax một khối mỗi hàng của bạn nhanh gấp
   bao nhiêu lần cách dùng một luồng mỗi hàng?
2. Chênh lệch sẽ tăng hay giảm với lô cỡ 64?

Mô phỏng mục 10.10 cho thấy vì sao cách dùng một khối mỗi hàng để phần
lớn GPU rảnh khi lô có cỡ 1.

Bộ đo chạy softmax (hệ số 1) và argmax với 1, 8 và 64 hàng, ở 32.000 và
128.256 cột, cho cả kernel của bạn (`block`) và mốc so sánh (`naive`).
Thời gian mỗi lời gọi lấy mức tốt nhất trong năm lần đo. Trong mỗi lần
đo, thao tác được lặp lại đủ để kéo dài ít nhất 2 ms. GB/s tính lượng dữ
liệu tối thiểu, 8 byte mỗi phần tử cho softmax (đọc x và ghi y một lần) và
4 byte cho argmax (đọc x một lần). Softmax của bạn đọc mỗi hàng ba lần,
nên thực tế di chuyển nhiều dữ liệu hơn cách tính này. Trình chạy kiểm
tra từng kết quả trước khi báo. Con số thể hiện phép đo trên máy của bạn.

## NaN và vô cực

Có ba lý do các giá trị này nằm ngoài phạm vi kiểm thử.

- Fast math của Metal để hành vi với NaN và vô cực ở trạng thái không
  xác định (C3) và có thể là chế độ mặc định. Tài liệu Apple mô tả mặc
  định theo ba cách (ch05-facts C7). Qua được một phép thử ở chế độ đó
  không bảo đảm kết quả.
- `fmaxf` của CUDA bỏ qua toán hạng NaN (A10). So sánh như
  `a > b ? a : b` lại trả về toán hạng thứ hai khi một trong hai là NaN.
  Vì vậy cùng phép rút gọn có thể cho đáp án khác tùy cách viết max.
- Các thư viện có quy tắc khác nhau. PyTorch và MLX cho NaN thắng argmax
  (D3, D4). Theo mã nguồn được đọc, argmax CUDA của llama.cpp bỏ qua NaN
  và trả −1 cho hàng toàn âm vô cực (D2). `Max` của CUB bỏ qua NaN, còn
  tài liệu `ArgMax` không nêu cách xử lý (A13).

Giá trị âm vô cực thường gặp khi che logit, chẳng hạn trong mặt nạ
attention hoặc khi cấm token. Chương 20 sẽ xét lại qua kernel mặt nạ
và softmax.

## Khả năng chạy trên các nền tảng

- HIP dựng `kernel.cu` qua `pmpp/vendors/hip.h`, dùng mặt nạ có kiểu và
  `warpSize`. Với warp 64 làn, khối 256 luồng có 4 warp. Giai đoạn 2 đệm
  các làn còn lại. Bản này chưa được biên dịch hoặc chạy trên phần cứng
  AMD để xác minh.
- Trên Metal, `launch.mm` đọc độ rộng SIMD-group từ pipeline
  (`threadExecutionWidth`). Mã kiểm tra 256 luồng chia thành số nguyên nhóm
  và số nhóm không vượt số làn trong một nhóm. Sau đó nó dùng độ rộng ấy
  để định kích thước bộ nhớ threadgroup theo SIMD-group (bội của 16 byte,
  ch05-facts C8).
- Phần kiểm tra frontend CUDA của khóa học khai báo các hàm toán dấu phẩy
  động đơn chính xác trong tệp tiêu đề stub, nên `expf` đã có khai báo.
  Các phiên bản cũ của `kernel.cu` và `shared/rowwise_naive.cu` khai báo
  hàm trong nhánh `PMPP_CUDA_FRONTEND_CHECK`, kèm chú thích rằng trình kiểm
  tra chưa khai báo hàm CUDA Math API nào. Chú thích có từ trước khi stub
  bổ sung các hàm toán và khai báo cũ đã được bỏ. Nếu bản `work/kernel.cu`
  của bạn còn khai báo ấy, nó không ảnh hưởng đến kiểm thử.
