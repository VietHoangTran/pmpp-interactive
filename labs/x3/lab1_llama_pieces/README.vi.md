# Bài thực hành X3.1 — Các thành phần Llama còn thiếu và cách rà soát mã chuyển từ nền tảng khác (chuẩn bị cho mốc M10)

Mô-đun X3 do nhóm biên soạn xây dựng, nằm ngoài sách. Phép rút gọn lấy từ bài thực hành 10.3, dựa trên phép rút gọn hai giai đoạn trong sách (mục 10.8, hình 10.16, trang 243) và có các chỉnh sửa của bài đó. Cách tính của kernel và những quy ước cần kiểm thử được rút ra từ các dự án mà nhóm đã đọc ngày 2026-11-20 tại các commit cố định trong `notes/today/x3-facts.md`. Các ký hiệu đứng riêng như (B2) bên dưới trỏ đến mục tương ứng trong tệp này.

Qua các mốc M0 đến M8, bạn đã có kernel tính theo từng phần tử, GEMM, softmax, argmax, attention với bộ đệm KV, GEMV và phép tra embedding. Một bước giải mã Llama cần thêm ba thành phần được mô tả trong x3-facts, gồm RMSNorm (B2), RoPE (B6) và khối truyền thẳng có cổng SiLU gọi là SwiGLU (B1). Ở phần A, bạn sẽ viết phiên bản tối giản của cả ba. Ở phần B, hãy tập đọc mã như khi đọc llama.cpp. Bạn cần tìm ba lỗi trong một bản RMSNorm có cấu trúc giống các kernel của dự án đó.

- Sửa `work/kernel.cu` (CUDA, cũng dùng để biên dịch cho HIP và các trình giả lập), cùng `work/kernel.metal` và `work/launch.mm` (Metal). Giữ nguyên tên vì chương trình điều khiển gọi các hàm `launchRmsNorm`, `launchRope`, `launchSwiGLU`, `launchRmsNormPort`, các kernel Metal `rms_norm_rows`, `rope_rows`, `swiglu`, `rms_norm_port` và các hàm ghi lệnh `encodeRmsNorm`, `encodeRope`, `encodeSwiGLU`, `encodeRmsNormPort`. Các hàm này ghi lệnh vào bộ mã hóa được truyền vào.
- Chạy kiểm thử bằng `python3 labs/pmpp.py run X3.1`. Ban đầu hãy thêm `--backend emu`.
- Kiểm tra tranh chấp dữ liệu bằng `python3 labs/pmpp.py run X3.1 --backend race`.
- Đo hiệu năng bằng `python3 labs/pmpp.py run X3.1 --bench` (chỉ phần A, hãy ghi dự đoán bên dưới trước khi đo).

## Phần A — Yêu cầu đối với các hàm

Dữ liệu float32 xếp theo hàng, chiều đầu tiên là các token (các hàng). Đối số là con trỏ thô và kích thước.

- `launchRmsNorm(x, w, y, rows, d, eps)` tính `y[r][c] = x[r][c] * (1 / sqrtf(mean(x[r]^2) + eps)) * w[c]`. Hai ma trận `x`, `y` có hình dạng `[rows x d]`, còn `w` có hình dạng `[d]`. Đầu ra `y` có thể trùng với `x`. Mỗi hàng dùng một khối 256 luồng và cách tính tổng trong khối của bài 10.3, gồm mặt nạ lane đúng kiểu, `warpSize` và điều kiện bảo vệ ở giai đoạn hai. llama.cpp, MLX và PyTorch cũng tính như vậy trên từng hàng (B2). Hugging Face ép kết quả về kiểu đầu vào trước khi nhân trọng số. Với float32, bước này không làm thay đổi giá trị.
- `launchRope(x, pos, cosT, sinT, rows, heads, headDim, mode)` cập nhật tại chỗ trên `x[rows x heads x headDim]` với `headDim` chẵn. Hàng `r` ở vị trí `pos[r]`. Các bảng có dạng `[maxPos x headDim/2]`. Chương trình điều khiển tạo bảng ở độ chính xác kép với góc `p * 10000^(-2i/headDim)` (góc dùng trong llama.cpp, Hugging Face và llama2.c theo B6, D1), rồi làm tròn sang float một lần. Nhờ vậy kernel không phải tính hàm lượng giác. Cặp `i` của mỗi đầu dùng phần tử `i` của bảng để biến `(a, b)` thành `(a cos - b sin, a sin + b cos)`.
  - Chế độ 0 quay cặp `(2i, 2i+1)`, như NORM của llama.cpp (`rope_norm`) và llama2.c.
  - Chế độ 1 quay cặp `(i, i + headDim/2)`, như NeoX, `rotate_half` của Hugging Face và thiết lập mặc định của mlx-lm (`rope_traditional = False`).
- `launchSwiGLU(gate, up, out, n)` tính `out[i] = gate[i] / (1 + expf(-gate[i])) * up[i]` (hàm `op_silu` của llama.cpp, B1). Đầu ra `out` có thể trùng với `gate`.

Trên Metal, `rms_norm_rows` dùng một nhóm 256 luồng cho mỗi hàng, gọi `simd_sum` và lấy độ rộng nhóm SIMD từ pipeline. Hai kernel `rope_rows` và `swiglu` cũng tuân theo các yêu cầu tương ứng ở trên. Hàm `encodeRmsNorm` phải trả về false và không phát lệnh nếu pipeline không thể chia 256 luồng thành các nhóm SIMD trọn vẹn với số nhóm không vượt quá số lane trong một nhóm.

### Hai cách ghép cặp của RoPE

Trên cùng đầu vào, hai cách ghép cho kết quả khác nhau. Muốn chạy checkpoint đã huấn luyện theo một cách bằng kernel dùng cách kia, trước hết phải hoán vị các hàng trọng số Q và K. llama.cpp chạy Llama với NORM và hoán vị trọng số Hugging Face lúc chuyển đổi (B6).

```python
def permute(weights, n_head, n_head_kv):
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return (weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
            .swapaxes(1, 2).reshape(weights.shape))
```

Áp dụng hàm này cho `q_proj.weight` với `(n_head, n_head)` và cho `k_proj.weight` với `(n_head, n_kv_head)`. Trong mỗi đầu, hàm chuyển hàng `k * headDim/2 + j` đến hàng `2j + k`. Chương trình điều khiển kiểm tra trực tiếp trên kernel của bạn rằng chế độ 1 trên `W x` cho cùng kết quả với chế độ 0 trên `(P W) x` sau khi đảo ngược hoán vị đầu ra. Phép kiểm tra áp dụng cho cả Q (4 đầu) và K (2 đầu KV dùng chung cho 4 đầu truy vấn). Chương trình cũng kiểm tra rằng nếu dùng số đầu truy vấn để hoán vị K thì đẳng thức không còn đúng. Đây là kiểm tra do nhóm biên soạn thiết kế. Mục D6 của x3-facts ghi nhận lỗi tương tự khi đọc `export.py` của llama2.c. Trước khi chạy, hãy tự hỏi vì sao cùng phần tử `i` trong bảng lại dùng cho cặp `(2i, 2i+1)` ở chế độ này và cặp `(i, i + headDim/2)` ở chế độ kia.

### SwiGLU và giá trị vô cực

Ca kiểm thử truyền `gate = -100`. Với kiểu float, `expf(100)` tràn thành vô cực. Theo phép chia IEEE mặc định của CUDA, `-100 / infinity` bằng `-0` nên công thức của llama.cpp cho kết quả hữu hạn. Với chế độ toán học nhanh của Metal, có thể là chế độ mặc định của môi trường này (ch05-facts C7), hành vi khi gặp vô cực không được xác định (ch10-facts C3). Hãy viết kernel Metal sao cho không phép tính nào bị tràn. Có thể viết lại cùng hàm đó sao cho đối số của hàm mũ luôn nhỏ hơn hoặc bằng 0.

## Phần B — Rà soát bản chuyển

Trong `work/kernel.cu` (`rmsNormPortKernel`, `launchRmsNormPort`) và `work/kernel.metal` (`rms_norm_port`, cùng `encodeRmsNormPort` trong `work/launch.mm`) có một bản RMSNorm mà đồng nghiệp đã chuyển sang cấu trúc kernel của llama.cpp (B2).

- Khi khởi chạy, hàm chọn 256 luồng nếu hàng có ít hơn 1024 phần tử, nếu không thì chọn 1024 luồng (nhánh vô hướng của llama.cpp). Hàm chọn nhánh float4 nếu xét thấy an toàn.
- Lưới cố định gồm 4 khối lần lượt duyệt các hàng. Khối `b` xử lý các hàng `b`, `b + 4`, ... nên một khối dùng lại bộ đệm chung qua nhiều hàng. Bản thân llama.cpp chạy mỗi hàng một khối.
- Phép rút gọn có hai giai đoạn dùng chung bộ đệm `s_sum` gồm 64 ô, mỗi ô ứng với một lane của warp rộng nhất ở đây. Cả khối nhận hệ số tỉ lệ qua `s_sum[0]`.

Mã biên dịch được và vượt qua một số kiểm thử. Tuy nhiên, cả hai phiên bản đều mắc cùng **ba lỗi độc lập**. Trên Metal, một lỗi nằm trong `launch.mm` vì phía máy chủ chọn nhánh float4, giống như trong llama.cpp. Hãy tìm và sửa cả ba. Hàm `launchRmsNormPort` nhận các đối số giống `launchRmsNorm` và phải cho kết quả giống hệt với mọi số hàng `rows` và mọi `d >= 1` khi ghi ra vùng nhớ riêng.

Những chi tiết sau đều hợp lệ trong bài này.

- Mặt nạ lane có kiểu cụ thể và `warpSize`.
- Phép ép từ `float*` sang `float4*` trong `kernel.cu`. Đây là kỹ thuật trong sách mà chưa nhà cung cấp nào mô tả trong tài liệu (infra-facts A6).
- Gắn mỗi bộ đệm Metal lần thứ hai dưới dạng `device float4*`. Metal có tài liệu mô tả cách đọc bốn số float cùng lúc này (infra-facts C7).
- 64 ô, lưới 4 khối, quy tắc chọn kích thước khối, phép tính `1 /
sqrtf` và việc đọc hệ số từ `s_sum[0]`.

### Cách làm

1. Chạy `python3 labs/pmpp.py run X3.1 --backend emu` trước. Trình giả lập dùng ba thứ tự chạy luồng có thể tái hiện. Ban đầu, mọi byte trong bộ nhớ dùng chung của mỗi khối đều bằng `0xCD` nên ô chưa ai ghi sẽ hiện dữ liệu rác. AddressSanitizer dừng ở lần đọc đầu tiên vượt vùng cấp phát và chỉ ra dòng gây lỗi. Các ca đọc vượt vùng cấp phát được xếp cuối trong bộ kiểm thử bản chuyển.
2. Sửa từng lỗi một rồi chạy lại. Bạn sẽ thấy các ca thất bại thay đổi dần.
3. Lệnh `python3 labs/pmpp.py run X3.1 --backend race` chạy các luồng đồng thời dưới ThreadSanitizer và chỉ ra hai dòng mã đọc và ghi mà không có cơ chế xác định thứ tự. Điều này quan trọng vì trình giả lập cho mỗi luồng chạy đến điểm đồng bộ tiếp theo (hàng rào hoặc hoán đổi trong warp) rồi mới chạy luồng khác. Vì thế nó chỉ bộc lộ lỗi thiếu hàng rào khi luồng ghi vào bộ đệm chung trước điểm đồng bộ tiếp theo của chính nó. ThreadSanitizer có thể phát hiện cả hai trường hợp, nhưng chỉ với những lịch thực thi thực sự xảy ra.
4. Sau đó chạy `python3 labs/pmpp.py run X3.1` trên GPU của bạn. Ghi lại những lỗi GPU bộc lộ và những lỗi nó che khuất. Vùng nhớ dùng chung hoặc bộ nhớ nhóm luồng chưa ai ghi có thể chứa bất kỳ giá trị nào. Các tài liệu nhóm đã đối chiếu không cho biết GPU sẽ đặt gì ở đó.

Số hàng 1 và 3 giúp thử trường hợp mỗi khối xử lý một hàng. Trên 4 hàng, mỗi khối có thể xử lý nhiều hàng (6 hàng trên `race`, 9 trên `emu` và 17 trên GPU). Các giá trị `d` bằng 64 và 4096 đều chia hết cho 4, ứng với 256 và 1024 luồng. Các giá trị `d` bằng 577, 1001 và 4097 không chia hết cho 4. Trên thiết bị thật và `race`, sau `x` và `w` có vùng đệm bảo vệ chứa 1000.0 để việc đọc quá cuối mảng làm thay đổi kết quả thay vì đọc phải số 0. Trên `emu`, các mảng được cấp phát vừa đủ để AddressSanitizer bắt được lần đọc vượt biên.

Sau khi tìm đủ ba lỗi, hãy đối chiếu với llama.cpp. Kernel của dự án đều có biện pháp phòng cả ba (B2 và ch10-facts D1). Trong softmax có chú thích giải thích rằng cần đồng bộ vì buf_iw được dùng lại qua nhiều lần gọi block_reduce, xem #26385.

## Nội dung kiểm thử

- RMSNorm chạy với 1, 3 và 17 hàng, `d` lần lượt bằng 1, 7, 64, 128, 576 (độ rộng của SmolLM2-135M theo D4), 1000 và 4097, cả tại chỗ lẫn ghi ra vùng riêng. Các hàng trong cùng lô có độ lớn khác nhau để phát hiện kernel dùng nhầm tổng của hàng khác. Hàng toàn số 0 phải cho đầu ra toàn 0. Dùng `eps = 1e-5` như llama2.c và SmolLM2 (D1, D4). Đầu ra khởi tạo bằng NaN. Không được thay đổi 64 giá trị bảo vệ sau `y`, trọng số `w` hay đầu vào `x` khi ghi ra vùng riêng. Backend kiểm tra tranh chấp chạy 1 và 3 hàng với `d` bằng 1, 7, 64 và 1000.
- RoPE chạy 1 và 3 hàng tại các vị trí khác nhau, có cả 0 và `maxPos - 1` (`maxPos` là 4096 trên GPU, 512 trên `emu` và 64 trên `race`). Thử 1, 2 và 4 đầu, `headDim` bằng 8, 64 và 128 (64 và 8 trên `race`). Đối chiếu cả hai chế độ với bản tham chiếu. Ở vị trí 0, cả hai phải trả lại chính xác đầu vào. Bộ kiểm thử cũng xác nhận hai chế độ cho kết quả khác nhau và kiểm tra đẳng thức hoán vị ở trên.
- SwiGLU chạy với `n` bằng 1, 31, 1000 và 4099 (bỏ 4099 trên `race`), ghi ra vùng riêng và cả khi `out == gate`. Giá trị cổng phân bố đều trong [-8, 8], riêng hai đầu được gán -100 và +100. Mọi kết quả phải hữu hạn.
- Bản chuyển dùng các trường hợp ở phần B.

## Ngưỡng sai số và lý do chọn

Từ cùng đầu vào float, CPU tính bản tham chiếu ở độ chính xác kép. Mọi kết quả được đối chiếu theo `|got - ref| <= k * FLT_EPSILON * (1 + |ref|)`. Hằng số `FLT_EPSILON` bằng 2^-23 và sai số tương đối của một lần làm tròn tối đa bằng một nửa giá trị này. Thành phần `1 +` giúp cận sai số vẫn có ý nghĩa khi `ref` bằng 0. Các cận dưới đây tính theo đơn vị `FLT_EPSILON`, tương đối so với giá trị.

- RMSNorm dùng `k = 32`. Để tính tổng bình phương, mỗi luồng cộng tuần tự tối đa `ceil(d / 256)` số hạng (17 khi `d = 4097`), tiếp đến 5 tầng cây trong warp và 5 tầng nữa ở giai đoạn hai (6 và 6 với warp 64 lane). Các số hạng đều không âm nên trên đường dài nhất, mỗi phép cộng đóng góp tối đa nửa đơn vị sai số. Tính cả phép bình phương, ta được khoảng (17 + 12 + 1) / 2 = 15. Qua căn bậc hai, hệ số tỉ lệ nhận một nửa sai số này. Cần cộng thêm sai số khi chia cho `d`, khi thực hiện `+ eps`, lấy căn và lấy nghịch đảo. Trên CUDA, `sqrtf` và `/` mặc định được làm tròn đúng (ch21-facts A10). Với chế độ toán học nhanh của Metal, `x / y` sai tối đa 2,5 ulp, `1.0 / x` tối đa 1 ulp, còn `sqrt` được tính bằng `x * rsqrt(x)` với sai số của `rsqrt` tối đa 2 ulp (ch21-facts C3). Gộp lại tối đa khoảng 7 đơn vị. Sau đó còn hai phép nhân. Tổng khoảng 7,5 + 7 + 1, dưới 16. Chọn `k = 32` để có dư địa gấp đôi. Thứ tự cộng của `simd_sum` chưa được mô tả (ch10-facts A4, C1). Ngay cả khi cộng tuần tự 32 lane, cận cũng chỉ khoảng 25.
- RoPE dùng `k = 8`. Mỗi đầu ra gồm hai tích và một phép cộng với các giá trị có độ lớn tối đa 1, sai số dưới 3 dù có dùng phép nhân cộng hợp nhất hay không. Bản tham chiếu đọc cùng bảng float nên không tính sai số làm tròn của bảng. Riêng vị trí 0 phải khớp tuyệt đối.
- SwiGLU dùng `k = 16`. Trên CUDA, `expf` sai tối đa 2 ulp (ch10-facts A11), sau đó là một phép cộng, phép chia làm tròn đúng và phép nhân, tổng sai số dưới 4. Trên Metal với `e = exp(-|g|)`, hàm `exp` nhanh có sai số tối đa `3 + floor(|2x|)` ulp (ch10-facts C4). Cận lớn khi `|g|` lớn nhưng lúc ấy `e` lại nhỏ. Khi `g >= 0`, sai lệch của `1 / (1 + e)` tối đa khoảng 1,5. Khi `g < 0`, bản thân kết quả nhỏ và sai số tuyệt đối vẫn dưới khoảng 4 trên [-8, 8]. HIP công bố mức chênh đo được so với thư viện C++ mà chưa đưa ra cận sai số (ch10-facts B4, ch21-facts B2), nên phần này chưa được kiểm chứng trên HIP.

Nếu chọn sai hàng, ghép sai cặp, bỏ sót trọng số hoặc đọc dữ liệu rác khi rút gọn, sai lệch sẽ lớn hơn nhiều bậc độ lớn.

## Trước khi đo hiệu năng

Ghi dự đoán của bạn vào câu `x3/labs/p-lab1-rmsnorm-bw` trong bài học. Với 1 hàng và d = 4096, `launchRmsNorm` sẽ đạt bao nhiêu phần băng thông của bài 5.1? Nếu tăng lên 256 hàng thì sao? Với 1 hàng, mỗi lần gọi truyền khoảng 48 KiB gồm `x` và `y` mỗi bên 16 KiB, cộng 16 KiB trọng số.

Hãy cân nhắc ba yếu tố sau trước khi trả lời.

- Một hàng ứng với một khối. Một khối chỉ chạy trên một lõi GPU, các lõi còn lại phải đợi.
- Dù truyền bao nhiêu dữ liệu, mỗi lần khởi chạy đều tốn một khoảng thời gian cố định.
- Phép đo gọi kernel nhiều lần trên cùng bộ đệm. Sau lần đầu, dữ liệu vừa bộ nhớ đệm có thể không cần đọc lại từ bộ nhớ chính. Bài 5.1 truyền liên tục một tập dữ liệu lớn hơn rất nhiều so với mọi bộ nhớ đệm.

## Cách đo hiệu năng

Chỉ đo trên thiết bị thật. Chạy `launchRmsNorm`, `launchRope` (chế độ 0) và `launchSwiGLU` với 1, 16 và 256 hàng (token), mỗi trường hợp thử `d` bằng 576 và 4096. RoPE dùng đầu 128 chiều khi `d` chia hết cho 128 (4096 = 32 × 128), nếu không thì dùng đầu 64 chiều (576 = 9 × 64, hình dạng của SmolLM2-135M theo D4). SwiGLU dùng `n = rows x 4d`.

Khi tính GB/s, mỗi byte cần đọc hoặc ghi trong một lần gọi chỉ được tính một lần cho mỗi chiều truyền. RMSNorm tính `x`, `w` và `y`. RoPE tính `x` hai lần, cộng `pos` và các hàng cos, sin ứng với vị trí từng hàng. SwiGLU tính `gate`, `up` và `out`.

Sau một lượt khởi động không tính giờ, chọn thời gian tốt nhất trong 5 lượt đo. Mỗi lượt gọi liên tiếp cho đến khi kéo dài ít nhất 2 ms, như ở bài 10.3. Thời gian lấy trên thiết bị bằng sự kiện CUDA hoặc HIP, còn Metal dùng khoảng từ `GPUStartTime` đến `GPUEndTime` của bộ đệm lệnh. Mọi kết quả đo đều được kiểm tra trước khi báo cáo. Nếu `reports/runs/<backend>.json` có băng thông bài 5.1, mỗi hàng còn cho biết tỉ lệ so với băng thông đó, ưu tiên kết quả bài làm của bạn rồi mới đến lời giải. Các con số này phản ánh máy của bạn ở những kích thước đã thử, không phải chỉ tiêu cần đạt.

## Khả năng chạy trên nhiều nền tảng

- HIP biên dịch `kernel.cu` qua `pmpp/vendors/hip.h` với mặt nạ đúng kiểu và `warpSize`. Khi warp có 64 lane, khối 256 luồng có 4 warp. 64 ô trong bản chuyển đủ cho giai đoạn hai với 64 lane. Nhóm chưa biên dịch hay chạy trên phần cứng AMD nên chưa kiểm chứng được.
- Trên Metal, luôn lấy độ rộng nhóm SIMD từ pipeline (`threadExecutionWidth`). Độ dài vùng nhớ nhóm luồng phải là bội của 16 byte (ch05-facts C8). Các tài liệu đã đối chiếu chưa cho biết bộ đệm gắn tại độ lệch 0 có bắt đầu đúng biên 16 byte mà `float4` yêu cầu hay không. Mọi kiểm thử ở đây đều đi qua đường xử lý đó nhưng điều kiện căn chỉnh vẫn chưa được xác minh.
- Không cần khai báo riêng `expf` và `sqrtf`. Phần kiểm tra giao diện biên dịch CUDA của khóa học đã khai báo các hàm toán học độ chính xác đơn trong tệp tiêu đề mô phỏng. Phiên bản cũ của tệp này từng khai báo chúng dưới `PMPP_CUDA_FRONTEND_CHECK` trước khi tệp tiêu đề có các khai báo đó.
