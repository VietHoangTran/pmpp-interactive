# Bài thực hành X3.2 — Chạy trọn một mô hình kiểu Llama (mốc M10 của dự án)

Mô-đun X3 do nhóm biên soạn xây dựng, nằm ngoài sách. Mô hình ở đây là bộ giải mã trong `run.c` của llama2.c, hiện thực kiến trúc Llama của Meta trong khoảng 130 dòng C. Định dạng tệp lấy từ llama2.c, cách báo cáo sai số lấy từ llama.cpp. Các ký hiệu đứng riêng như (D1) bên dưới trỏ đến mục tương ứng trong `notes/today/x3-facts.md`.

Đến đây bạn đã có đủ các kernel cho một bước giải mã Llama, gồm tra embedding (M8), lớp tuyến tính (M2, M3, phép gather của bài 22.1), RMSNorm, RoPE và SwiGLU (bài X3.1), bộ đệm KV và attention khi giải mã (M7), phép cộng kết nối tắt (M0), argmax (M4) và bộ lấy mẫu (M5). Trong bài này bạn ghép chúng thành một bước giải mã tham lam, chạy mô hình do một tập lệnh trong kho tạo từ hạt giống cố định rồi đối chiếu từng logit và từng token với bản tham chiếu trên CPU. Bạn không cần viết thêm kernel số học. Bạn sẽ quyết định thứ tự các thành phần, đối số cần truyền và nơi lưu từng kết quả. Đó cũng là phần lớn công việc trong tệp định nghĩa mô hình của một framework.

## Phần việc của bạn

**(a)** Viết `advancePositionsKernel` và `launchAdvancePositions` (trên Metal là `advance_positions` và `encodeAdvancePositions`). Mỗi chuỗi dùng một luồng, chạy ở cuối mỗi bước.

```
out[pos[b] * batch + b] = tokens[b]                       record this step's argmax
if (pos[b] + 1 < promptLen) tokens[b] = prompt[(pos[b] + 1) * batch + b]   still in the prompt
pos[b] += 1;  len[b] += 1;  rngStep[b] += 1
```

Giống llama2.c (D1), ta đưa từng token của lời nhắc qua cùng bước giải mã. Khi chuỗi vẫn còn trong lời nhắc, token tiếp theo của lời nhắc thay thế kết quả argmax. Nhờ kernel này, toàn bộ vòng lặp sinh token có thể ở lại trên thiết bị. Trước khi viết mã, hãy thử nêu những việc máy chủ phải làm giữa hai bước nếu thiếu kernel đó.

**(b)** Viết `launchLlamaStep(m, s)` (trên Metal là `encodeLlamaStep`) để xử lý một bước cho `s.batch` chuỗi. Mỗi phép toán chỉ khởi chạy một lần cho cả lô. Không chờ GPU hay sao chép dữ liệu về máy chủ. Thứ tự dưới đây theo bản tham chiếu, cũng được minh họa trong mô hình từng bước của ứng dụng (`sim/llamastep.ts`).

| Phép toán | Thành phần | Hình dạng |
|---|---|---|
| `x = E[tokens]` | Bài 22.2 (M8), `launchEmbed` | `[batch x d]` |
| Ở mỗi lớp, tính `xb = rmsnorm(x) * rmsAtt` | Bài X3.1, `launchRmsNorm` | `[batch x d]` |
| `q, k, v = xb wq^T, xb wk^T, xb wv^T` | Gọi `m.linear` ba lần | `[batch x dq]` và hai lần `[batch x dkv]` |
| Quay `q` (h_q đầu) và `k` (h_kv đầu) tại `pos` | Bài X3.1, `launchRope`, ghép cặp theo `m.ropeMode` | Tại chỗ |
| Ghi thêm `k`, `v` vào bộ đệm lớp l ở `pos` | Bài 20.4 (M7), `launchKvAppend` | `[batch x seqLen x h_kv x 128]` |
| `att = softmax(q K^T / sqrt(128)) V` trên `len` hàng | `m.attention` dùng kernel bài 20.4 hoặc kernel theo nhóm của bài 20.5 | `[batch x dq]` |
| `x += att wo^T` | `m.linear` rồi `launchAddResidual` của bài 2.3 (M0) | |
| `xb = rmsnorm(x) * rmsFfn` | Bài X3.1, `launchRmsNorm` | |
| `x += (silu(xb w1^T) * (xb w3^T)) w2^T` | Hai lần `m.linear`, rồi `launchSwiGLU` của bài X3.1, `m.linear` và M0 | `[batch x hidden]` |
| `logits = (rmsnorm(x) * rmsFinal) E^T` | Bài X3.1 rồi `m.linear` với E vì đầu ra LM dùng chung trọng số | `[batch x vocab]` |
| `tokens = argmax(logits)` | `launchArgmaxRows` của bài 10.3 (M4) hoặc `s.sample` (M5) nếu chương trình điều khiển đã thiết lập | `[batch]` |
| Ghi kết quả, nạp lời nhắc, tăng vị trí | Hàm `launchAdvancePositions` của bạn | |

Ở đây `dq = h_q * 128 = d` và `dkv = h_kv * 128`. Tệp `llama.h` khai báo thứ tự đối số của từng thành phần và hình dạng của từng bộ đệm. Trước khi chạy, hãy trả lời hai câu hỏi. Attention cần thấy giá trị `len` nào để đọc đến đúng hàng vừa ghi thêm và dừng ở đó? Các token tiếp theo phải nằm ở đâu để bước kế tiếp bắt đầu ngay trên thiết bị?

## Những lựa chọn thiết kế của nhóm biên soạn

- **Mô hình.** Dùng cách tính của `forward` trong llama2.c (D1), gồm RMSNorm với epsilon `1e-5`, attention theo nhóm truy vấn với cơ số RoPE 10000, mạng truyền thẳng có cổng SiLU và bộ phân loại dùng chung ma trận nhúng. Mỗi đầu có 128 chiều vì kernel giải mã của M7 được biên dịch với `HEAD_DIM 128`. Mô hình có kích thước đầu khác cần kernel giải mã nhận kích thước đầu làm tham số. Trình nạp hiện sẽ từ chối mô hình đó (E2).
- **Tệp.** Tập lệnh `provided/make_model.py` ghi tệp `.bin` phiên bản 0 của llama2.c (D1). Phần đầu dài 28 byte chứa bảy số `int32`, tiếp theo là các trọng số float32 theo thứ tự của llama2.c. Hai bảng RoPE mà llama2.c bỏ qua được điền số 0. Giá trị `vocab_size` dương nghĩa là bộ phân loại dùng chung ma trận nhúng. Tập lệnh chỉ dùng thư viện chuẩn Python, tự cài đặt bộ sinh splitmix64 thay cho mô-đun `random` và dùng `struct.pack('<f')` để máy nào cũng ghi ra cùng dãy byte. Trong lúc cấu hình, CMake chạy tập lệnh để ghi tệp vào thư mục biên dịch. CMake, tập lệnh, chương trình điều khiển và các kiểm thử đều không tải dữ liệu từ mạng.
- **Trọng số.** Lấy các giá trị phân bố đều rồi nhân với hệ số riêng cho từng tensor (`--block-scale`, `--qk-scale`, giá trị mặc định do nhóm biên soạn chọn). Mục tiêu là tạo được nhiều token khác nhau và giữ khoảng cách lớn giữa hai logit cao nhất ở các bước giải mã tham lam của bản tham chiếu (xem phần kiểm thử). Mô hình chưa được huấn luyện nên các token sinh ra không mang ý nghĩa.
- **Một token mỗi bước.** Lời nhắc đi qua bước giải mã từng token như trong llama2.c. Ta chưa ghép M6 (flash attention khi nạp trước ở bài 20.2) vì nó nhận cả lời nhắc dưới dạng một khối `[T x d]` với cách bố trí riêng, khác bố cục bộ đệm mà M7 đọc (`[batch x seqLen x h_kv x 128]`). Bản tham chiếu cũng xử lý từng token của lời nhắc. Muốn có nhánh nạp trước, phải sửa M6 để ghi vào bộ đệm.
- **Giữ vòng lặp trên thiết bị.** Argmax ghi token kế tiếp đè lên token mà bước vừa đọc. Hàm tăng vị trí của bạn ghi nhận chúng trong `out` (`[seqLen x batch]`) rồi nạp lời nhắc. Chương trình điều khiển chỉ sao chép `out` về máy chủ một lần sau bước cuối. Trên CUDA và HIP, các bước được khởi chạy liên tiếp trên luồng mặc định và chạy theo thứ tự phát lệnh (ch02-facts A5, B3). Trên Metal, mỗi bước dùng một bộ đệm lệnh. Chương trình gửi tất cả vào cùng một hàng đợi rồi mới chờ. Hàng đợi duy trì danh sách bộ đệm lệnh theo thứ tự (infra-facts C12). Trong mỗi bước, bộ mã hóa tính toán thông thường thực thi tuần tự các lệnh trên những bộ đệm có theo dõi xung đột truy cập (ch02-facts C9).
- **Ghép cặp RoPE (B6).** Khi `m.ropeMode` bằng 0, ta quay các cặp liên tiếp `(2i, 2i+1)` như llama2.c và `LLAMA_ROPE_TYPE_NORM` của llama.cpp. Giá trị 1 quay cặp `(i, i + 64)` như `rotate_half` của Hugging Face. Lệnh `make_model.py --permute-qk` ghi cùng bộ trọng số sau khi hoán vị hàng của `wq` và `wk` theo cách trình chuyển đổi của llama.cpp xử lý checkpoint Hugging Face. Mô hình đã hoán vị ở chế độ 0 tính cùng kết quả như mô hình gốc ở chế độ 1.
- **Dùng M9 trong M10.** Lớp tuyến tính lượng tử hóa được nối vào qua `LinearFn`. Hàm `launchQLinear(X, const QMatrix& W, Y, batch)` ở bài X2.4 (M9) nhận mô tả ma trận lượng tử hóa, trong khi `LinearFn` nhận `(X, const float* W, Y, batch, in, out)`. Bộ chuyển tiếp có sẵn trong `provided/m9_linear.h`, `.cu` và `.mm` nối hai giao diện này. Chương trình điều khiển lượng tử hóa bảy ma trận chiếu của mỗi lớp cùng ma trận nhúng dùng chung theo quy tắc `_ref` của llama.cpp như ở bài X2.4 (x2-facts D1). Nó lưu giá trị đã giải lượng tử hóa trong các bộ đệm float của mô hình để phép tra embedding và bản tham chiếu CPU đọc, đồng thời liên kết từng bộ đệm với bản lượng tử hóa tương ứng. Bộ chuyển tiếp là một `LinearFn` tra cứu `W` được truyền vào rồi gọi `launchQLinear` của M9 với bản lượng tử hóa. Nó không đọc dữ liệu float của `W`. Nếu con trỏ chưa được đăng ký, chương trình điều khiển sẽ báo lỗi. Giao diện `llama.h` giữ nguyên nên cùng một bước có thể chạy với float32 hoặc trọng số lượng tử hóa. Trọng số RMSNorm vẫn là float32 vì chúng là các vectơ nằm ngoài các ma trận mà lớp tuyến tính đọc. Cần có lời giải bài X2.4 và 22.1 (M9 chuyển ma trận float32 sang phép gather). Bài dùng GEMV của X2.1 và X2.2 hoặc các bản thay thế trong `labs/x2/shared-g12`. Khi chạy, chương trình in ra bản được dùng. GEMV của M9 nhận lô tối đa 8 và yêu cầu `in` chia hết cho 32.

## Các tệp

- Trong `work/kernel.cu` (CUDA, HIP và trình giả lập), bạn viết `advancePositionsKernel`, `launchAdvancePositions`, `launchLlamaStep`.
- Trong `work/kernel.metal`, bạn viết `advance_positions`. Trong `work/launch.mm`, bạn viết `encodeAdvancePositions` và `encodeLlamaStep`.
- Các tệp sau đã có sẵn, bạn giữ nguyên.
  - `llama.h` chứa `LlamaConfig` theo thứ tự phần đầu tệp llama2.c, `LlamaModel` với các con trỏ thiết bị cho từng lớp, `LlamaState`, `LinearFn`, `AttentionFn`, `SampleFn` cùng các thành phần tương ứng trên Metal và khai báo của từng hàm.
  - `provided/pieces.cmake` chép lời giải tham chiếu của các bài bắt buộc 2.3, 6.4, 10.3, 20.4, 22.2, X3.1 và các bài 15.6, 20.5, 22.1, X1.3, X2.4 nếu có vào thư mục biên dịch. X2.4 đi kèm GEMV của X2.1, X2.2 hoặc bản thay thế. Tên có thể xung đột được đổi như ở bài 22.2. Nếu thiếu một thành phần bắt buộc hoặc chữ ký hàm khác với `llama.h`, hệ thống bỏ qua bài và thông báo tên thành phần đó.
  - `provided/m9_linear.h`, `.cu` và `.mm` là bộ chuyển tiếp M9. `provided/make_model.py` tạo mô hình. `provided/step_timer.cu` dùng cặp sự kiện của bài 22.2 để đo thời gian một bước trên CUDA và HIP.
- `main.cpp` chứa trình nạp (có bước kiểm tra dung lượng E1), bản tham chiếu CPU (`RefSeq` thực hiện bước truyền xuôi của llama2.c ở độ chính xác kép, giải mã tham lam và chọn chỉ số nhỏ nhất khi hòa, D9), các kiểm thử và phép đo hiệu năng. Chương trình điều khiển biên dịch từng kernel Metal từ `kernel.metal` của chính bài tương ứng, dùng đúng các hằng số của bài đó.

## Lệnh chạy

- Kiểm thử bằng `python3 labs/pmpp.py run x3.2 --backend emu` trước rồi chạy `python3 labs/pmpp.py run
  x3.2` trên GPU của bạn. Trình giả lập chạy từng luồng của từng lần khởi chạy trong từng bước theo ba thứ tự khác nhau, nên hãy dành vài phút cho lượt chạy.
- Sau khi ghi dự đoán bên dưới, đo hiệu năng bằng `python3 labs/pmpp.py run x3.2 --bench`.
- Muốn thử hạt giống khác, dùng `PMPP_X3_SEED=5 python3 labs/pmpp.py run x3.2`. Lúc cấu hình, lệnh này ghi lại mô hình kiểm thử với hạt giống 5. Lần chạy tiếp theo không có tùy chọn đó sẽ tạo lại các mô hình mặc định.

## Nội dung kiểm thử

Chương trình điều khiển in ra các kích thước sau.

- Trên GPU, d = 512 (4 đầu truy vấn dùng chung 2 đầu KV), kích thước ẩn trung gian 1376, 4 lớp, từ vựng 4099, seqLen 128, lời nhắc 4 token, sinh 60 token (63 bước), lô 1 và 3.
- Trên trình giả lập, d = 256 (2 đầu truy vấn dùng chung 1 đầu KV), kích thước ẩn trung gian 352, 2 lớp, từ vựng 300, seqLen 16, lời nhắc 3 token, sinh 5 token (7 bước), lô 1 và 2.

Trên trình giả lập, d, dkv = 128, kích thước trung gian và kích thước từ vựng đều khác nhau để phát hiện cả lỗi truyền nhầm kích thước vào đối số. Với đầu 128 chiều, không thể giảm d thêm mà vẫn giữ được attention theo nhóm truy vấn nên mỗi lượt chạy giả lập mất vài phút. Mọi lời nhắc đều bắt đầu bằng token 1, tức BOS của llama2.c (D1). Trên GPU, lớp tuyến tính dùng gather của bài 22.1. Trình giả lập dùng M3 của bài 15.6 vì ô rộng 128 cần khởi chạy ít luồng nhất nên tốn ít thời gian giả lập nhất (bài 22.2 cũng chọn như vậy). Nếu thiếu cả hai thì dùng M2.

- **Tệp mô hình.** Dung lượng tệp phải khớp với công thức E1 áp dụng cho phần đầu tệp. Mã kiểm tra của 256 trọng số đầu và 256 trọng số cuối (FNV-1a 64 trên các số float đầu ma trận nhúng và cuối `rms_final_weight`) phải khớp với kết quả tập lệnh in ra khi CMake chạy và giá trị ghi trong `provided/pieces.cmake` cho hạt giống mặc định. Nếu bộ sinh trên máy khác ghi ra dãy byte khác, kiểm thử này sẽ thất bại. Tệp tạo với `--permute-qk` phải chứa đúng phép hoán vị của llama.cpp trên `wq` và `wk`, mọi phần khác giữ nguyên.
- **Từng thành phần riêng lẻ.** Trước khi mã của bạn chạy, mỗi thành phần có sẵn được đối chiếu một lần với bản tham chiếu CPU. Các phép thử gồm embedding khớp từng bit, RMSNorm, mọi lớp tuyến tính có mặt, RoPE với cả hai cách ghép ở vị trí 3 và seqLen - 1, ghi thêm KV, từng kernel attention trên bộ đệm có các hàng chưa cần đọc chứa NaN, cộng kết nối tắt khớp từng bit, SwiGLU và argmax có tình huống hòa chủ ý. Lỗi ở đây thuộc về mã của khóa học. Tiếp đó, chương trình thử riêng hàm tăng vị trí của bạn ở vị trí 0, 2 và 5 với lời nhắc 4 token.
- **Logits khi dùng cùng đầu vào.** Mỗi bước nhận token của bản tham chiếu bằng cách dùng toàn bộ dãy tham chiếu làm lời nhắc. Như vậy có thể so sánh logits ở từng bước. Chương trình in NMSE theo công thức `sum (got - ref)^2 / sum ref^2` (thước đo của llama.cpp, D7), sai số tuyệt đối lớn nhất và tỉ số lớn nhất giữa sai số và ngưỡng cho phép. Một logit đạt khi `|got - ref| <= 4e-5 * (1 + mag)`, trong đó `mag = sum_j |xn_j E_vj|` là tổng độ lớn các số hạng trong tích vô hướng ở đầu ra LM (`xn` là trạng thái ẩn cuối đã chuẩn hóa của bản tham chiếu). Mọi backend dùng cùng ngưỡng, được chọn để chế độ toán học mặc định của Metal vẫn còn dư địa. Trên máy dùng để viết bài, sai số lớn nhất bằng 0,06 lần ngưỡng với GEMM bài 6.4 hoặc 15.6, bằng 0,02 lần với gather trên Metal và khoảng 0,013 lần trên trình giả lập. Đây là số đo từ một máy, chưa chạy CUDA hay HIP. Mỗi bước còn phải ghi argmax của chính nó vào `out`, nạp token tiếp theo của lời nhắc và đặt `pos`, `len` lần lượt bằng step + 1 và step + 2.
- **Tự sinh theo cách tham lam.** Dùng lời nhắc thật rồi chạy liên tiếp mọi bước, không có thao tác trên máy chủ ở giữa. Cuối cùng sao chép `out` về một lần. Token phải khớp tuyệt đối với bản tham chiếu ở mọi bước mà khoảng cách giữa hai logit cao nhất của bản tham chiếu vượt hai lần ngưỡng sai số logit (tổng ngưỡng của hai logit). Với các hạt giống mặc định, mọi bước được thử đều đáp ứng điều kiện và chương trình in ra hệ số vượt ngưỡng. Với hạt giống khác, nếu khoảng cách quá nhỏ trong lời nhắc, chỉ bỏ qua bước đó vì đầu vào bước sau đã cố định. Khi đang sinh, từ bước đầu tiên có khoảng cách quá nhỏ, chương trình sẽ in “không đủ cơ sở kết luận từ bước k” cho phần còn lại thay vì tự cho qua. Đổi một token ở đây có thể làm đổi mọi token sau.
- **Tính nhất quán giữa các cỡ lô.** Mỗi chuỗi trong lô 2 (lô 3 trên GPU) phải có cùng dãy token như khi giải mã riêng.
- **Các kernel khác** (chỉ trên GPU). Thử mọi lớp tuyến tính và kernel attention còn lại với cùng đầu vào ở lô 1. Trên trình giả lập, mỗi kernel sẽ tốn vài phút và tất cả đã được thử riêng.
- **M9 trong M10** khi có lời giải bài X2.4. Thử cả Q8_0 và Q4_0, mỗi lượt dùng cùng một định dạng cho mọi phép chiếu và đầu ra LM. Trước hết chạy riêng lớp M9 qua bộ chuyển tiếp trên `wq` và `w2`, đối chiếu với CPU dùng trọng số đã giải lượng tử hóa. Sau đó dùng bộ chuyển tiếp làm lớp tuyến tính trong bước của bạn. Trên trình giả lập, tự sinh với lô 2 qua lời nhắc và hai token sinh thêm để kịp giới hạn thời gian của `pmpp.py`. Trên GPU, chạy lô 3 qua đủ 63 bước. Token phải khớp với bản tham chiếu CPU dùng cùng trọng số lượng tử hóa theo quy tắc khoảng cách ở trên. GPU còn kiểm tra từng logit ở mọi bước khi dùng cùng đầu vào. Sau đó, mã lượng tử hóa, hệ số tỉ lệ và các bản float phải nguyên vẹn. Với hạt giống GPU mặc định, một chuỗi Q4_0 có một bước dưới ngưỡng khoảng cách nên chương trình báo chưa thể kết luận từ đó. Chương trình cũng in vị trí đầu tiên mỗi chuỗi tham lam lệch khỏi mô hình float32. Thông tin này chỉ để quan sát vì mô hình ngẫu nhiên và một token thay đổi có thể làm đổi mọi token sau.
- **Ghép cặp RoPE.** Bản tham chiếu CPU của mô hình đã hoán vị ở chế độ 0 phải khớp với mô hình gốc ở chế độ 1 trong phạm vi 1e-9. Tiếp đó, đối chiếu cả hai mô hình trên với bản tham chiếu chế độ 1 khi dùng cùng đầu vào (kiểm tra cả token từng bước) và khi tự sinh trên GPU.
- **Bộ lấy mẫu M5** chỉ chạy trên GPU khi có lời giải bài X1.3. Ở nhiệt độ 0, `s.sample` phải trả về chính xác các token tham lam. Ở nhiệt độ 0,8, top-k 40, top-p 0,95, min-p 0,05, với hạt giống cố định và mỗi chuỗi một luồng số ngẫu nhiên, hai lượt chạy phải cho dãy token giống nhau. Việc so sánh token lấy mẫu giữa các backend nằm ở bài X1.3.
- **Giá trị đánh dấu và vùng bảo vệ.** Khởi tạo các giá trị kích hoạt, logits và mọi hàng bộ đệm bằng NaN. Nếu đọc giá trị chưa ai ghi hoặc hàng bộ đệm mà attention không được đọc, logits sẽ thành NaN. Vùng bảo vệ sau mỗi đầu ra phải nguyên vẹn. Sau mỗi lượt chạy, các hàng bộ đệm có chỉ số nhỏ hơn số bước đã được ghi, các hàng còn lại vẫn là NaN. Trọng số, lời nhắc và các bảng cos/sin phải giữ nguyên. Trên `emu`, trọng số và đầu vào được cấp phát vừa đủ để AddressSanitizer báo dòng đọc vượt biên.
- Bài này không chạy trên backend `race` vì mã của bạn chỉ khởi chạy các thành phần và không ghi bộ nhớ dùng chung. Từng thành phần đã được kiểm tra tranh chấp dữ liệu trong bài riêng.

## Hãy dự đoán trước khi đo

Ghi hai dự đoán vào các câu `x3/labs/p-lab2-bwfraction` và `x3/labs/p-lab2-attn-share` trong bài học.

1. Với lô 1 ở vị trí 16, số token mỗi giây đạt bao nhiêu phần mức trần? Tính mức trần bằng băng thông bài 5.1 chia cho số byte trọng số mỗi token. Chương trình in cả hai số này.
2. Biết tỉ trọng thời gian attention trong một bước đo ở vị trí 16, bạn dự đoán tỉ trọng ở vị trí 512 là bao nhiêu?

Hãy cân nhắc các yếu tố sau.

- **Chọn GEMV.** Với lô 1, mọi phép chiếu đều là phép nhân ma trận với vectơ. Gather của bài 22.1 đọc mỗi trọng số một lần mỗi bước. Các ô của bài 6.4 thiết kế cho ma trận nên phải khởi chạy cả ô 16 hàng dù chỉ làm việc trên một hàng. llama.cpp chuyển từ kernel ma trận–vectơ sang ma trận–ma trận ở khoảng 8 token (ch22-facts D6). Phép đo chạy cả hai.
- **Số lần khởi chạy mỗi token.** Mỗi bước cần 16 lần khởi chạy cho mỗi lớp rồi thêm 5 lần nữa. Với lô 1, mỗi lần chạy rất ngắn. Chi phí khởi chạy trên CUDA, HIP hoặc phát lệnh trên Metal không giúp truyền thêm trọng số nào. Bảng phân tích đo riêng từng thành phần rồi cộng thời gian lại. Hãy so tổng này với thời gian cả bước.
- **Bộ đệm KV tăng dần, trọng số giữ nguyên.** Số byte trọng số đọc cho mỗi token cố định. Attention đọc `2 x layers x batch x len x dkv x 4` byte và con số này tăng theo vị trí. Ở vị trí 512 (len 513), lượng đọc gấp khoảng 30 lần ở vị trí 16 (len 17). Muốn biết mức tăng có đáng kể không, hãy so với số byte trọng số được in bên cạnh.
- **Bộ nhớ đệm.** Một phần trọng số mô hình nhỏ có thể nằm vừa bộ nhớ đệm thiết bị, khiến băng thông đọc trọng số vượt mức ở bài 5.1. Apple chưa công bố kích thước bộ nhớ đệm (infra-facts C13).

## Các đại lượng được đo

Chỉ đo trên thiết bị thật. Cũng tập lệnh trên tạo mô hình lúc đo với `--fill tile`. Mỗi tensor lặp lại một khối giá trị ngẫu nhiên để ghi xong tệp lớn trong vài giây. Các giá trị này không mang ý nghĩa. Nhóm chọn d = 2048 với 16 đầu truy vấn dùng chung 4 đầu KV, kích thước trung gian 5632, 8 lớp, từ vựng 32000 và seqLen 1024. Nếu trọng số chiếm hơn một phần tư bộ nhớ thiết bị báo cáo, chương trình liên tục giảm một nửa d, số đầu và chiều rộng trung gian đến khi vừa. Chương trình in hình dạng và số byte trọng số. Trên Metal, đo một bước bằng một bộ đệm lệnh (`GPUEndTime -
GPUStartTime`). Trên CUDA và HIP, dùng một cặp sự kiện (`provided/step_timer.cu`). Mỗi số liệu là kết quả tốt nhất trong nhiều lượt đo sau một lượt khởi động không tính giờ.

- Các hàng `step` đo từng lớp tuyến tính có sẵn với lô 1 và 4 ở vị trí 16 và 512. Các hàng bộ đệm trước vị trí đó có giá trị hữu hạn như sau khi xử lý lời nhắc. Giá trị cụ thể không làm thay đổi thời gian và mỗi bước được đặt lại đúng vị trí trước khi đo. Kết quả gồm mili giây mỗi bước, token mỗi giây (`batch / seconds`), byte trọng số mỗi token (`weight bytes / batch`), băng thông trọng số theo GB/s và số byte bộ đệm KV mà attention đọc.
- Các hàng `piece` dùng gather (hoặc M2 nếu thiếu bài 22.1). Với cùng cỡ lô và vị trí, đo riêng từng thành phần rồi nhân với số lần chạy trong một bước. Cộng thành bốn nhóm gồm nhân ma trận, attention (ghi thêm và tính attention), chuẩn hóa cùng RoPE, SwiGLU và cộng kết nối tắt, cuối cùng là embedding cùng đầu ra LM, argmax và tăng vị trí. Bảng còn ghi tỉ trọng thời gian attention trong tổng này.
- Hàng `ceiling` lấy băng thông bài 5.1 từ `reports/runs/<backend>.json` nếu bạn đã đo bài đó rồi chia cho số byte trọng số mỗi token. Hàng này cũng cho biết tốc độ token mỗi giây đo ở lô 1, vị trí 16 đạt bao nhiêu phần mức trần vừa tính.

Các hàng phản ánh số đo trên máy của bạn, không phải mức cần đạt.

## Tự tải checkpoint thực

Quy trình này đọc định dạng llama2.c nên bạn có thể bắt đầu với một trong các mô hình tinyllamas của Karpathy (MIT, D2), chẳng hạn `stories260K.bin` (1,056,540 byte) hoặc `stories15M.bin`. Phép kiểm tra E1 của trình nạp tính đúng dung lượng cả hai từ phần đầu tệp. Tuy nhiên, chúng chưa chạy được ngay vì kích thước mỗi đầu lần lượt là 8 và 48, còn kernel giải mã M7 được biên dịch cho 128 (E2). Trước hết cần cho phép truyền kích thước đầu vào attention dưới dạng tham số và điều chỉnh cả hằng `LLAMA_HEAD_DIM` trong `llama.h`. Sau khi sửa, dùng `run.c` với `-t 0.0` làm bản tham chiếu để so sánh token.

Với checkpoint Llama từ Hugging Face như SmolLM2-135M (Apache-2.0), còn bốn điều chỉnh nữa (D4).

1. Chuyển bfloat16 sang float32 chính xác bằng cách đặt 16 bit đã lưu vào nửa trên của số float và điền 0 vào nửa dưới.
2. Ghép cặp RoPE giữa hai nửa bằng chế độ 1 hoặc hoán vị `wq` và `wk` như tùy chọn `--permute-qk`.
3. Dùng 9 đầu truy vấn trên 3 đầu KV, mỗi đầu 64 chiều.
4. Lấy cơ số RoPE 100000 và epsilon 1e-5 từ `config.json` của mô hình.

Đừng dùng `export.py` của llama2.c cho mô hình này. Theo cách nhóm đọc mã nguồn, phép hoán vị `k_proj` giả định số đầu KV bằng số đầu truy vấn (D6). llama.cpp nạp định dạng GGUF, nhưng định dạng đó có thêm siêu dữ liệu định kiểu, phần đệm căn chỉnh và thường có cả tensor lượng tử hóa (D5).

Khi viết bài, nhóm chưa chạy thử quy trình với checkpoint thực. Các bước trên mô tả công việc cần làm và chưa được kiểm chứng.

## Khả năng chạy trên nhiều nền tảng

- HIP. Tệp `kernel.cu` của bạn chỉ dùng luồng, khối và lệnh khởi chạy lúc thực thi nên có thể biên dịch qua `pmpp/vendors/hip.h` mà không cần sửa. Các thành phần dùng hoán đổi trong warp (bài 10.3, 20.4, 20.5, 22.1 và X3.1) dùng mặt nạ lane đúng kiểu và `warpSize` hoặc warp logic 32 lane. Nhóm chưa biên dịch hay chạy trên phần cứng AMD nên chưa kiểm chứng được.
- CUDA. Chưa thể xác nhận cho đến khi có báo cáo `reports/verify-*.md` từ máy CUDA cho thấy bài đã vượt qua kiểm thử.
- Metal. Kernel giải mã của bài 20.4 và 20.5 cần nhóm SIMD 32 lane. Chương trình hỏi pipeline qua `threadExecutionWidth`. Nếu nhận được độ rộng khác, kiểm thử từng thành phần sẽ thất bại và báo độ rộng tìm thấy. Apple không cam kết một độ rộng cố định trong tài liệu (ch20-facts C3).
