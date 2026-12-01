# Lab 9.3 — Đếm token để áp dụng mức phạt lặp

Đọc mục 9.2 đến 9.5 (trang 203–217), Hình 9.6, 9.9 và 9.14. Phần đếm ID token,
cập nhật ở mỗi bước giải mã và công thức mức phạt nằm ngoài sách. Đây là phần đếm của
cột mốc M5. Mô-đun X1 kết hợp nó với lấy mẫu top-k và top-p.

Bộ lấy mẫu dùng mức phạt theo tần suất và sự xuất hiện cần biết từng ID từ vựng đã
xuất hiện bao nhiêu lần trong ngữ cảnh của mỗi yêu cầu trong batch. Đây là histogram
với mỗi ID từ vựng là một ô: 50,257 ID cho GPT-2, 151,936 cho Qwen3-8B và 201,088
cho gpt-oss-20b (`notes/today/ch09-facts.md` D7). vLLM giữ đúng cấu trúc này trên GPU,
dưới dạng tensor `int32` kích thước `[max_num_reqs, vocab_size]` được cập nhật bằng
phép cộng nguyên tử (D6).

## Trước khi viết mã, cách đếm riêng nào vẫn dùng được?

Chương 9 giảm tranh chấp bằng cách cấp các ô đếm riêng cho từng nhóm luồng.
Trước khi mở `work/`, hãy ghi với từng cách dưới đây xem nó có áp dụng được khi số ô
bằng kích thước từ vựng hay không, kèm một câu giải thích. Khi cần, dùng giới hạn
do thiết bị báo qua `python3 labs/pmpp.py doctor` (`sharedMemPerBlock` trên CUDA và HIP,
`maxThreadgroupMemoryLength` trên Metal).

1. Mỗi khối một bản riêng trong bộ nhớ chia sẻ (Hình 9.10, trang 214).
2. Mỗi khối một bản riêng trong bộ nhớ toàn cục (Hình 9.9, trang 212).
3. Mỗi cụm khối luồng một bản riêng trong bộ nhớ chia sẻ phân tán (trang 213).
4. Đếm riêng từng luồng bằng cách gộp dãy giá trị bằng nhau trong thanh ghi (Hình 9.15, trang 218).
5. Tận dụng batch, mỗi yêu cầu đã có một hàng bộ đếm riêng.
6. Bỏ việc đếm lại, mỗi bước giải mã chỉ thêm một token cho từng yêu cầu.

Câu trả lời quyết định thiết kế của `countTokens`. Phần cuối tệp có đáp án tham khảo.

## Phần bạn thực hiện

Viết ba kernel, mỗi kernel có một hàm khởi chạy. Dữ liệu lưu theo hàng, chiều batch
đứng trước, ID dùng int32 và bộ đếm dùng uint32.

- **`countTokens`**: `counts[r*vocab + t]` bằng số lần ID `t` xuất hiện trong `len` token
  của hàng `r`. Bên gọi đã đặt `counts` về 0. Hỗ trợ `len` từ 1 trở lên và `vocab`
  từ 1,000 (kiểm thử nhỏ) tới 201,088. Dùng API ở mục 9.2, tức `cuda::atomic_ref` và
  `fetch_add` với `cuda::memory_order_relaxed`, cùng phạm vi phù hợp với thiết kế.
- **`appendTokens`**: mô phỏng một bước giải mã. Hàng `r` nhận thêm token `newTokens[r]`.
  Hãy cộng token đó vào bộ đếm của hàng. Kết quả phải khớp với khi đếm đủ `len + 1` token.
- **`applyPenalties`**: với mỗi logit trong batch, tính
  `logit -= count * frequencyPenalty + (count > 0) * presencePenalty`. Đây là mức phạt
  theo tần suất và sự xuất hiện của llama.cpp (D4). Nếu cả hai mức phạt đều bằng 0,
  mọi logit phải giữ nguyên.

Biến thể mức phạt lặp xét dấu logit, chia logit dương và nhân logit âm, được bổ sung
trong mô-đun X1, mục X1.3 “Mức phạt từ số đếm token” và Lab X1.3
(`notes/today/x1-facts.md` D2, D9).

## Tệp cần dùng

- Sửa `work/kernel.cu` (CUDA, HIP và cả hai trình giả lập) để triển khai
  `countTokens`, `appendTokens`, `applyPenalties` và các hàm:
  - `launchCountTokens(const int* tokens, unsigned int* counts, int batch, int len, int vocab)`
  - `launchAppendTokens(const int* newTokens, unsigned int* counts, int batch, int vocab)`
  - `launchApplyPenalties(float* logits, const unsigned int* counts, int batch, int vocab, float frequencyPenalty, float presencePenalty)`
- Sửa `work/kernel.metal` (`count_tokens`, `append_tokens`, `apply_penalties`) và
  `work/launch.mm` (`encodeCountTokens`, `encodeAppendTokens`, `encodeApplyPenalties`).
  Chữ ký kernel và liên kết buffer đã có sẵn. Bạn chọn kích thước lưới.
- Dùng nguyên bản `provided/count_pool.cu`, `provided/count_pool.metal` và
  `provided/count_pool.mm`. Đây là thiết kế Hình 9.9 áp dụng vào đếm token. Mỗi khối
  có một bản riêng của cả từ vựng trong vùng bộ nhớ toàn cục, đếm bằng phép nguyên tử
  phạm vi khối rồi gộp các ô khác 0 vào hàng của yêu cầu. Dùng một luồng cho mỗi token
  và 256 luồng mỗi khối như Hình 9.9. Hàm khởi chạy đặt vùng nhớ này về 0, và thời gian
  đo gồm cả bước đó. Đây là kernel đối chứng của phép đo. Bộ kiểm thử cũng chạy kernel
  này để phát hiện bản sao có lỗi.

## Lệnh chạy

- Kiểm thử: chạy `python3 labs/pmpp.py run 9.3 --backend emu` trước, rồi chạy `python3 labs/pmpp.py run 9.3`.
- Kiểm tra phép nguyên tử: `python3 labs/pmpp.py run 9.3 --backend race`.
- Đo hiệu năng: `python3 labs/pmpp.py run 9.3 --bench` (chỉ trên thiết bị thật).
- Dùng lời giải tham chiếu: thêm `--solution`.

## Bộ kiểm thử làm gì?

- Kích thước (batch, len, vocab) trên `emu` và `race`: (1, 1, 1000), (3, 100, 1000)
  và (2, 64, 50257). Thiết bị thật còn chạy (1, 1, 50257), (3, 1000, 50257),
  (2, 4096, 151936), (4, 777, 201088) và (8, 2048, 151936).
- Mỗi kích thước có bốn phân bố token với hạt giống cố định: phân bố đều trên từ vựng,
  phân bố gần Zipf với vài ID chiếm phần lớn mỗi hàng, một ID lặp suốt hàng khiến mọi
  luồng cùng chạm một ô, và các hàng dùng ID 0 cùng vocab-1 để bắt lỗi lệch vị trí hàng.
- `countTokens`: các số đếm phải khớp chính xác với bản tham chiếu trên CPU. Khi sai,
  kiểm thử ghi cặp (hàng, ID) sai đầu tiên và so sánh tổng số đếm với bản tham chiếu.
  Tổng quá nhỏ cho thấy mất lượt cập nhật. Tổng đúng mà ô sai cho thấy lỗi chỉ số.
- `countTokens` rồi `appendTokens`: thêm một token mỗi hàng phải cho đúng số đếm của
  toàn bộ `len + 1` token. Nếu `countTokens` sai, kiểm thử vẫn kiểm tra `appendTokens`
  từ các số đếm tham chiếu và báo rõ hàm nào sai.
- `applyPenalties`: mỗi kích thước được thử một lần trên batch gần phân bố Zipf (nhiều
  ô bằng 0, một vài ô đếm lớn) và logit trong [-8, 8]. Với mức phạt (0.5, 0.25),
  sai số phải nằm trong 1e-5 lần độ lớn các thành phần trong công thức của bản CPU
  (Metal mặc định không dùng chế độ số học IEEE nghiêm ngặt). Với (0, 0), mọi logit
  phải giữ nguyên từng bit.
- Trình điều khiển của bài lab đặt `counts` về 0 trước mỗi lần gọi `countTokens`,
  đúng như giao ước với bên gọi. Buffer thiết bị ban đầu chứa dữ liệu tồn dư
  (trên Metal, bài lab điền byte `0xA5`).

Mỗi backend phát hiện được gì?

- `emu` chạy từng luồng dưới AddressSanitizer với ba thứ tự cố định. Nó bắt lỗi chỉ số,
  độ dời hàng lệch một vị trí và đọc hoặc ghi ngoài buffer. Phép `++` thường luôn cho
  số đếm đúng ở đây, nên `emu` không phát hiện phép nguyên tử bị thiếu.
- `race` chạy đồng thời các luồng trong khối và các khối nhỏ dưới ThreadSanitizer.
  Khi hai luồng chạy đồng thời chạm cùng ID, nó báo dòng có `++` thường trong
  `countTokens`. Dữ liệu gần Zipf và hàng lặp một ID dễ tái hiện trường hợp này.
  Phép tăng thường trong `appendTokens` không bị báo vì chỉ một luồng sở hữu mỗi hàng.
- Metal chạy trên GPU thật. Trên máy dùng để phát triển lab, phép `+= 1` thường trong
  `count_tokens` làm mất phần lớn lượt cập nhật ở các hàng lặp, và mỗi lần mất những
  lượt khác nhau.
- Cần đọc lại mã để phát hiện phạm vi sai. Nếu nhiều khối dùng chung một hàng,
  cập nhật hàng với `cuda::thread_scope_block` gây tranh chấp dữ liệu và hành vi
  không xác định (ch09-facts A2). Hai trình giả lập bỏ qua phạm vi và Metal không có
  tham số phạm vi, nên các kiểm thử ở đây không bắt được lỗi này.

## Khác biệt giữa các backend

- **CUDA**: nếu bỏ qua tham số, `cuda::atomic_ref<T, Scope>` dùng phạm vi hệ thống
  và `fetch_add` dùng `seq_cst` (ch09-facts A1). Hãy truyền cả hai như trong sách.
- **HIP**: từ ROCm 10.1, `<cuda/atomic>` giữ tên qua libhipcxx. Bản dựng HIP phải liên kết
  thư viện này (infra-facts B2). Phạm vi vẫn là tham số mẫu (ch09-facts B1).
  Phần này chưa được xác minh trên phần cứng AMD.
- **Metal**: không thể dùng phép nguyên tử trực tiếp qua khai báo mảng thường.
  `count_tokens` khai báo số đếm là `device atomic_uint*` và cập nhật với
  `atomic_fetch_add_explicit(..., memory_order_relaxed)`. Phép đọc, sửa rồi ghi
  không có tham số phạm vi (ch09-facts C1). Kiểu nguyên tử thuộc khai báo của kernel.
  Buffer vẫn chứa các `uint` thường. `append_tokens` và `apply_penalties` khai báo
  cùng buffer là `device uint*`. Tương tự, PyTorch gắn tensor `uint32` thường dưới
  dạng `device atomic_uint*` (C1).
- **Vùng bản riêng có sẵn trên Metal**: một kernel riêng đặt vùng nhớ về 0 và được
  phát trước kernel đếm trong cùng lượt compute. Lượt đó chạy nối tiếp nên kernel
  thứ hai thấy các lần ghi của kernel đầu (ch02-facts C9). Lượt đọc thường của ô riêng
  trong bước gộp trở thành `atomic_load_explicit`, và hàng rào giữa hai giai đoạn
  áp đặt thứ tự truy cập bộ nhớ thiết bị bằng `threadgroup_barrier(mem_flags::mem_device)`
  (ch05-facts C2).

## Dự đoán trước khi đo

Phép đo chạy batch 8, len 4096, vocab 151,936, với hàng phân bố đều và gần Zipf.
Vùng bản riêng có sẵn dùng 256 luồng mỗi khối, một token mỗi luồng. Tổng cộng 128
khối, tức 16 khối mỗi hàng. Mỗi khối đếm 256 token vào bản riêng gồm 151,936 ô.
Hãy ghi các dự đoán sau. Bài học dùng ID trong ngoặc để lưu câu thứ nhất.

1. `count_pool` nhanh hơn hay chậm hơn phép nguyên tử trực tiếp vào hàng của từng
   yêu cầu, và chênh lệch khoảng bao nhiêu lần? Hãy so số cập nhật của một khối
   với số ô nó phải đặt về 0 rồi đọc lại để gộp (`ch09/labs/p-lab3-pool`).
2. Một bước `appendTokens` tốn ít hơn bao nhiêu lần so với dùng `countTokens` đếm
   lại cả ngữ cảnh? Ghi tỉ lệ số thao tác trước, rồi dự đoán tỉ lệ thời gian và giải
   thích vì sao chúng có thể khác nhau.

## Đọc kết quả

Phép đo trước tiên in kích thước một bản riêng của từ vựng cạnh dung lượng trên chip
mỗi khối mà thiết bị báo. Tiếp theo là bảng với hai nhóm kết quả, phân bố đều và gần
Zipf. `pmpp.py` lưu các dòng vào `reports/runs/` để ứng dụng đọc.

- `count (yours)`: một lần chạy `countTokens`. `counts` được đặt về 0 trước mỗi
  lần, ngoài khoảng đo. `tokens/s` bằng batch × len chia cho thời gian.
- `count_pool (provided)`: đo chung bước đặt vùng bản riêng về 0 và kernel Hình 9.9.
  Dòng này còn ghi số khối mỗi hàng và số byte của vùng nhớ. Chỉ chạy khi vùng nhớ
  chiếm tối đa một phần tư bộ nhớ mà thiết bị báo.
- `append (yours)`: một bước giải mã cho cả batch. `tokens/s` bằng batch chia cho
  thời gian.
- `penalties (yours)`: áp dụng mức phạt (0.5, 0.25) cho mọi logit của batch.
  `elements/s` bằng batch × vocab chia cho thời gian. `GB/s` đếm 12 byte tối thiểu
  cho mỗi logit (đọc logit và bộ đếm, rồi ghi logit). Đây là lượng dữ liệu tối thiểu
  kernel cần chuyển. Vì mỗi lần chạy dùng lại cùng buffer, hãy dùng Lab 5.1 để đo
  băng thông bộ nhớ.
- Dòng cuối mỗi nhóm chia các thời gian đo được: đếm lại so với một lượt thêm token,
  và vùng bản riêng so với cách đếm của bạn.
- Mỗi thời gian lấy kết quả tốt nhất của ít nhất 10 lần chạy sau một phần tư giây
  chạy khởi động ngoài khoảng đo để kernel đầu không phải chịu chi phí đánh thức
  thiết bị. Trên Metal, phép đo lấy thời gian GPU từ đầu đến cuối một command buffer.
  Trên CUDA và HIP, máy chủ đo thời gian thực từ lúc khởi chạy đến khi đồng bộ xong,
  gồm cả chi phí cố định của lần khởi chạy.

Sau khi đo, các số đếm do `count` và `count_pool` để lại phải khớp với bản tham chiếu
CPU. Khi sai, kết quả đánh dấu lỗi và bỏ số đo thời gian. Các số đo ứng với máy này
và kích thước đầu vào này.

## Thử thêm

- Mục 9.5 giảm chi phí của vùng bản riêng bằng cách giao thêm việc. Ít khối hơn, mỗi
  khối đếm nhiều token hơn, nghĩa là ít bản phải đặt về 0 và gộp hơn. Dựa trên thời gian
  `count_pool` bạn đo được, tính xem 4, 16 và 64 token mỗi luồng sẽ giảm được bao nhiêu
  thời gian ở kích thước dùng để đo. Ước lượng chi phí giai đoạn đếm khi dùng số khối ít
  nhất, một khối mỗi hàng. Có hệ số nào đưa thời gian của vùng bản riêng về ngang phép
  nguyên tử trực tiếp không?
- llama.cpp đếm token để áp dụng mức phạt trên CPU bằng bảng băm cho cửa sổ
  `penalty_last_n` token gần nhất. Nó thêm token mới và bỏ token rời cửa sổ (D4).
  Viết `removeTokens` để giảm bộ đếm khi cửa sổ trượt và giải thích vì sao bước này
  cũng có thể dùng phép thường.

## Đáp án tham khảo cho phần mở đầu

Đọc phần này sau khi đã tự viết câu trả lời.

1. **Bộ nhớ chia sẻ thường không đủ.** Một bản `uint32` cần 196.3 KiB với GPT-2,
   593.5 KiB với Qwen3 và 785.5 KiB với gpt-oss. Chỉ GPT-2 vừa khi dùng giới hạn mở
   rộng trên một số phiên bản compute capability của NVIDIA. Hai bộ từ vựng còn lại
   vượt mọi giới hạn mỗi khối đã công bố cho ba backend. Đổi sang `uint16` cũng ít
   giúp ích. Khi đó Qwen3 chỉ vừa giới hạn mở rộng của một phiên bản compute capability,
   và phép nguyên tử 16 bit được giả lập trên CUDA và HIP, còn Metal không có
   (D7, A1, C2). Hãy đối chiếu với số liệu `doctor`. Phép đo in ra cả hai.
2. **Bản riêng mỗi khối trong bộ nhớ toàn cục dùng được, nhưng tốn một bản cả từ vựng
   cho mỗi khối.** Mỗi khối phải đặt mọi ô về 0 và duyệt mọi ô khi gộp, bất kể đếm
   được gì. Với 256 token mỗi khối và 151,936 ô, chi phí đó lấn át phần cập nhật tiết
   kiệm được. Bài lab sẽ đo chi phí này.
3. **Lab này không dùng cụm khối luồng.** Bộ nhớ chia sẻ phân tán cần CUDA compute
   capability 9.0 trở lên (ch05-facts A6) hoặc thiết bị HIP báo hỗ trợ khởi chạy cụm
   (infra-facts B4). Metal không có tính năng này và hai trình giả lập không mô hình hóa
   cụm (`labs/README.md`).
4. **Gộp dãy mang lại ít lợi ích.** Hình 9.15 có lợi khi một giá trị lặp thành dãy dài
   trong phần tử do một luồng xử lý. Với chỉ số xen kẽ, các phần tử đó cách nhau theo
   số luồng mỗi khối, và văn bản hiếm khi lặp token ở khoảng cách đó (đây là nhận xét
   khi đọc mã, chưa đo). Các hàng kiểm thử lặp một ID là ngoại lệ, tương ứng trường hợp
   mô hình mắc kẹt trong vòng lặp.
5. **Mỗi yêu cầu đã có sẵn một bản riêng nhờ batch.** Hàng của các yêu cầu khác nhau
   không dùng chung ô. Mỗi yêu cầu có histogram riêng và không phải gộp giữa các hàng,
   nên tranh chấp chỉ xảy ra giữa các khối cùng hàng. Các phép nguyên tử cần phạm vi
   thiết bị vì nhiều khối cập nhật cùng hàng.
6. **Có thể bỏ đếm lại ở giai đoạn giải mã.** Sau khi đếm prompt một lần, mỗi bước thêm
   một token cho mỗi yêu cầu. Một luồng sở hữu mỗi hàng, áp dụng lại quy tắc mỗi phần
   do luồng sở hữu xử lý (trang 201), nên phép tăng thường là đúng. llama.cpp giữ bộ đếm
   theo cách này trên CPU (D4).
