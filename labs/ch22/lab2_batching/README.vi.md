# Lab 22.2: Khảo sát gom lô (mốc M8 của dự án)

Đọc mục 22.5 (tr. 539) về gom lô, mục 22.2 (tr. 532–533) về cách phân rã embedding và mục 22.3 (tr. 537–538) về lý do giữ vòng lặp trên thiết bị. Chương này không in mã. Các kernel và hàm host trong lab đều do khóa học xây dựng. Các ký hiệu như (E1) dẫn đến `notes/today/ch22-facts.md`.

Theo mục 22.5, gom truy vấn của nhiều người dùng biến các tích vectơ–ma trận của mỗi phép chiếu thành một tích ma trận dùng chung trọng số. Mỗi truy vấn đợi lâu hơn, nhưng cả nhóm hoàn thành sớm hơn. Lab ghép các phần sẵn có của dự án thành một bước giải mã tham lam cho `batch` chuỗi đồng thời, rồi đo mức lợi và giới hạn của gom lô trên thiết bị.

## Phần bạn thực hiện

(a) `launchEmbed(E, tokens, H, batch, d)`: `H[r][j] = E[tokens[r]][j]`, một luồng mỗi phần tử H. Chia công việc theo đầu ra (mục 22.2). Luồng phụ trách `H[i]` thu gom đúng một số float cần thiết. Hai chuỗi có cùng token đọc cùng một hàng mà không gây xung đột. Mã token nằm trong bộ nhớ thiết bị, nơi argmax của bước trước đã ghi. Trước khi viết, hãy hình dung cách chia theo đầu vào (một luồng mỗi hàng E) và xác định tiêu chí ở trang 533 khiến cách đó kém phù hợp.

(b) `launchDecodeStep(m, s)`: một bước giải mã cho `s.batch` chuỗi, với một lượt khởi chạy mỗi phép toán cho cả lô và không chờ giữa bước:

| Phép toán | Thành phần | Kích thước |
|---|---|---|
| `H = E[tokens]` | `launchEmbed` do bạn viết | `[batch x d]` |
| Với mỗi lớp: `T = H W_l^T` | `m.linear`: M2, M3 hoặc gather của Lab 22.1, do trình điều khiển chọn | `[batch x d]` |
| `T += b_l` | M0 `launchAddBias`, cập nhật tại chỗ | |
| `H += T` | M0 `launchAddResidual` | |
| `logits = H E^T` | Dùng lại `m.linear`: E là trọng số của LM head | `[batch x vocab]` |
| `probs = softmax(logits / temperature)` | M4 `launchSoftmaxRows`, hệ số `1 / s.temperature` | `[batch x vocab]` |
| `tokens = argmax(logits)` | M4 `launchArgmaxRows`, ghi đè các token mà bước vừa đọc | `[batch]` |

`decode.h` khai báo mọi thành phần cùng thứ tự đối số. Trên Metal, bước tương ứng dùng `embed_rows` trong `kernel.metal`, cùng `encodeEmbed` và `encodeDecodeStep` trong `launch.mm`. Mọi dispatch đều được ghi vào compute encoder của bên gọi. Cả bước dùng một command buffer.

## Thiết kế của lab

- **Mô hình.** Bộ giải mã thu gọn còn các phần dùng trong khảo sát gom lô: embedding, `layers` khối tuyến tính, bias và phần dư, LM head và bộ lấy mẫu. Kích thước do khóa học đặt ra. Embedding dùng chung trọng số với LM head (`Wout = E`), tiết kiệm một ma trận `vocab x d`. E đã lưu theo dạng `(out, in)` cho LM head, nên không cần chuyển vị.
- **Attention.** Chương 20 triển khai phần này ở M6 và M7. Lab bỏ qua phần attention chính vì mỗi chuỗi đọc khóa và giá trị riêng, không có trọng số chung cho cả lô dùng lại. Ghi chú A6 cũng giải thích cách dùng từ rộng hơn ở trang 539. Trong một bước thực tế, chi phí attention tăng từ khi bắt đầu tăng lô, cùng nhóm với các phép theo từng phần tử và softmax.
- **Xác suất.** Giải mã tham lam chỉ đọc argmax. Bước vẫn tính `probs` vì bộ lấy mẫu ở mốc M5 đọc chúng, nên phép đo tính chi phí đó.
- **Token được cập nhật tại chỗ.** Argmax ghi token mới đè lên token bước hiện tại đã đọc. Bước kế tiếp bắt đầu ngay trên thiết bị, không sao chép sang host rồi trở lại. Theo mục 22.3, phần giữ trên host giới hạn tăng tốc. Lượt chuyển qua host mỗi token là một ví dụ của khóa học.
- **Thứ tự tuần tự.** Mỗi lượt khởi chạy thấy dữ liệu lượt trước đã ghi. CUDA và HIP chạy các lượt không chỉ định stream theo thứ tự phát lệnh (ch02-facts A5, B3). Trên Metal, compute encoder thường phát lệnh tính toán tuần tự. Thiết bị theo dõi xung đột cho buffer do nó tạo (ch02-facts C9). Với encoder chạy đồng thời, cần hàng rào bộ nhớ sau mỗi dispatch có đầu ra mà dispatch kế tiếp đọc (C1).

## Tệp

- `work/kernel.cu` (CUDA, HIP, trình giả lập): `embedGatherKernel`, `launchEmbed`, `launchDecodeStep`.
- `work/kernel.metal`: `embed_rows`. `work/launch.mm`: `encodeEmbed`, `encodeDecodeStep`.
- Tệp cung cấp sẵn: `decode.h` khai báo `DecodeModel`, `DecodeState`, `LinearFn`, bản Metal `EncodeLinearFn` và từng thành phần. `provided/pieces.cmake` sao chép lời giải tham chiếu của Lab 2.3 (M0), 6.4 (M2, đổi tên thành `launchLinearM2`, `encodeLinearM2`), 10.3 (M4), 15.6 (M3, đổi tên thành `launchLinearM3`, `encodeLinearM3` nếu có) và 22.1 (`launchGemvGather`, `encodeGemvGather` nếu có) vào thư mục bản dựng. `provided/step_timer.cu` chứa cặp event đo bước trên CUDA và HIP. Trình điều khiển biên dịch kernel Metal của từng phần từ `kernel.metal` của lab tương ứng. Nó dùng các hằng số của trình điều khiển lab đó, gồm TILE_WIDTH 16 cho Lab 6.4, SIMD_WIDTH từ `threadExecutionWidth` của pipeline cho Lab 15.6, và yêu cầu 256 luồng chia hết thành các SIMD-group trong Lab 10.3.
- `main.cpp`: kiểm thử, phép đo và bản tham chiếu CPU `cpuDecodeStep`.

## Lệnh chạy

- Kiểm thử: chạy `python3 labs/pmpp.py run 22.2 --backend emu` trước, sau đó chạy `python3 labs/pmpp.py run 22.2` trên GPU. Trình giả lập chạy chậm vì thực hiện mọi luồng của mọi lượt khởi chạy, qua ba thứ tự luồng cho từng GEMM. Ô lát rộng 16 của M2 khởi chạy nhiều luồng hơn M3.
- Đo hiệu năng: `python3 labs/pmpp.py run 22.2 --bench`.

## Kiểm thử kiểm tra gì?

- Mô hình trên trình giả lập có d = 48, vocab = 301 và 2 lớp, chạy bốn bước tại các lô 1, 2, 3 và 5. Trên GPU có d = 256, vocab = 4099 và 2 lớp, chạy sáu bước tại các lô 1, 2, 3, 8, 17 và 64. Mỗi lô chạy với mọi GEMM có mặt: luôn có m2, có m3 khi có lời giải Lab 15.6 và có gather ở lô tối đa 8 khi có lời giải Lab 22.1.
- Kiểm riêng `launchEmbed` trên các lô có token 0, token `vocab - 1` và một token lặp hai lần. Mỗi hàng H phải khớp từng bit với hàng tương ứng trong E. Các token không đổi.
- Sau mỗi bước, với mọi chuỗi, token phải bằng argmax của bản CPU tính bằng double từ cùng trọng số float. H và logit khớp trong dung sai `1e-4 * (1 + mag)`, với `mag` là tổng trị tuyệt đối của mọi tích và bias đóng góp vào phần tử. Xác suất khớp với softmax tính bằng double trên chính logit của bước, trong dung sai Lab 10.3 (`1e-20 + 1e-4 * p`).
- Khi sinh mô hình kiểm thử, ở mọi bước được kiểm, logit lớn nhất của bản tham chiếu phải vượt logit kế trên `1e-5 * (2 + mag)` tính theo hai giá trị, lớn hơn nhiều sai số làm tròn float32. Seed nào không đạt sẽ được thay bằng seed kế. Quy tắc M4 lấy chỉ số nhỏ nhất khi bằng nhau. Kiểm tra khoảng cách tránh trường hợp bằng nhau.
- Sau khi một lô vượt kiểm thử, kiểm tính bất biến theo lô. Token của mỗi chuỗi trong lô phải bằng token khi giải mã riêng chuỗi đó. Trên GPU, việc này chạy một lần mỗi GEMM ở lô lớn nhất đã kiểm. Trình giả lập chỉ chạy một lần tại lô 3 với M3 (hoặc M2 khi thiếu Lab 15.6) để giảm thời gian. Tính bất biến phụ thuộc cách bước xử lý lô.
- Trọng số giữ nguyên sau lượt chạy. H, T, logit, xác suất và token đều có dải canh ở cuối và dải đó phải nguyên vẹn. Các đầu ra được khởi tạo NaN để giá trị chưa ghi không vượt kiểm thử. Trọng số được cấp đúng kích thước, nên đọc vượt trên `emu` sẽ cho lỗi AddressSanitizer kèm dòng mã.
- Kiểm thử không dùng backend `race` ở lab này vì mỗi luồng ghi một phần tử riêng. Các thành phần đã được kiểm tranh chấp trong lab tương ứng.

## Dự đoán trước khi đo

Dùng ngưỡng T của Lab 5.1, hiển thị trong mô phỏng ở mục 22.5, rồi ghi dự đoán:

1. Điểm gãy với M3: lô đầu tiên trong dãy 1, 2, 4, ... có thời gian mỗi bước ít nhất bằng 1,5 lần lô 1. Dưới điểm đó, thêm chuỗi gần như không tốn thêm thời gian.
2. Tỉ số token mỗi giây ở lô 64 so với lô 1, với M3.

Các yếu tố cần xét:

- Mô hình đặt điểm gãy của phép chiếu float32 gần 2T. Cường độ của `[B x K] x [K x N]` gần B/2 FLOP/B khi B nhỏ hơn nhiều K và N (E1). Phép đo in FLOP/B theo mô hình tại mỗi lô. So nó với T.
- Ô lát khối M3 cao 128 hàng của lô. Mọi lô từ 1 đến 128 khởi chạy cùng lưới và tính cùng lượng việc, với các hàng được đệm 0. Thời gian mỗi bước phẳng trong khoảng này dù giới hạn là băng thông hay tính toán (E3). So với M2 có ô lát 16 và với gather ở lô nhỏ. llama.cpp cũng chuyển từ kernel ma trận–vectơ sang ma trận–ma trận ở khoảng 8 token (D6).
- Chi phí các phần theo từng phần tử và softmax tăng theo lô ngay từ đầu, vì cường độ của chúng không tăng với B (E2). Các hàng 'piece' cho thấy khi nào phần đó trở nên đáng kể.
- Cache có thể giữ một phần trọng số nếu cache đủ lớn. Apple không công bố kích thước cache (infra-facts C13). Nếu việc dùng lại này xảy ra, băng thông trọng số ở lô 1 có thể cao hơn số đo Lab 5.1.
- Trên Metal, ngưỡng lấy từ Lab 5.1. Apple không công bố thông lượng tính toán hay băng thông đỉnh (C13).

## Phép đo ghi gì?

Chỉ chạy trên thiết bị thực. Mô hình có d = 4096, 2 lớp, vocab = 32000, dùng float32 và chung trọng số embedding với LM head. Đây là kích thước của khóa học, với khoảng 650 MB trọng số. Nếu trọng số chiếm hơn một phần tư bộ nhớ thiết bị báo hoặc cấp phát thất bại, d giảm một nửa cho đến khi vừa. Chương trình in kích thước và số byte trọng số. Một bước dùng một command buffer trên Metal (`GPUEndTime - GPUStartTime`) và một cặp event trên CUDA hay HIP. Mỗi giá trị lấy lượt tốt nhất trong nhiều lượt đo sau một lượt làm nóng.

- Các hàng `step` cho từng GEMM có mặt với các lô 1, 2, 4, ... đến 1024 hoặc đến 8 với gather. Dừng khi bước vượt 2 giây hoặc cấp phát thất bại. Hàng ghi giây, token mỗi giây (`batch / seconds`), số byte trọng số, GB/s trọng số (số byte chia cho giây) và FLOP/B theo mô hình. FLOP/B là số FLOP lý tưởng chia lượng byte lý tưởng khi mỗi mảng được đọc hay ghi một lần. Đếm `2 B K N` FLOP cho GEMM và một phép toán mỗi phần tử của bias hoặc phần dư (cách đếm của khóa học, E1 và E2). Bảng cũng in tỉ số token mỗi giây so với hàng trước.
- Các hàng `one_by_one` đo từ 1 đến 32 chuỗi bằng từng ấy bước lô 1 nối tiếp nhau trong một command buffer hoặc một cặp event. Đây là tổng thời gian của các tích vectơ–ma trận (tr. 539), đặt cạnh bước gom lô cùng số chuỗi.
- Các hàng `piece` đo riêng từng thành phần tại lô 1, 16, 256 và lô lớn nhất đã đo, gồm embed, tuyến tính của một lớp, bias, phần dư, LM head, softmax và argmax. Một bước thực hiện tuyến tính, bias và phần dư một lần cho mỗi lớp.

Đây là số đo trên máy của bạn. Ứng dụng tìm điểm gãy từ các hàng `step`: lô đầu tiên có thời gian mỗi bước ít nhất bằng 1,5 lần lô nhỏ nhất đã đo, theo định nghĩa của khóa học dùng trong mô phỏng mục 22.5. `llama-batched-bench` đo cùng đại lượng trên mô hình thực tế (D3).

## Khả năng chạy trên các nền tảng

- HIP: `kernel.cu` của bạn chỉ dùng luồng, khối và API khởi chạy, nên có thể dựng qua `pmpp/vendors/hip.h` với cùng mã. Các thành phần dùng shuffle warp (M4, Lab 22.1) dùng kiểu mặt nạ lane riêng vì HIP cần 64 bit và lặp theo `warpSize`. M3 không dùng hàm nội tại warp, nhưng bố trí warp theo độ rộng thiết bị báo (32 hoặc 64). Các trường hợp trong lab chưa được biên dịch hoặc chạy trên phần cứng AMD tại đây.
- CUDA: cần `reports/verify-*.md` từ máy CUDA cho thấy lab vượt kiểm thử để xác nhận.
- Metal: độ rộng SIMD-group của M3 lấy từ `threadExecutionWidth` của pipeline, như Lab 15.6. Apple không công bố độ rộng cố định (ch15-facts C1).
