# Lab 20.2: Lượt tính xuôi của FlashAttention (mốc M6, phần hai)

Sách: mục 20.5 (tr. 492–504), softmax trực tuyến ở PT 20.3 đến 20.6, cách
chia ô lát ở Hình 20.8, kernel ở Hình 20.9 đến 20.16 và Bài tập 1, 3 (tr. 511).
Lab bổ sung chiều lô và đầu attention, hỗ trợ mọi `n`, ghi logsumexp `L`,
bỏ qua ô lát bị che toàn bộ và hỗ trợ Metal. Các phần dưới giải thích lý do.
Tham chiếu như (A3) hoặc (C1) trỏ đến `notes/today/ch20-facts.md`.

Viết attention nhân quả bằng một kernel để không phải lưu ma trận điểm số
`n x n` của Lab 20.1 trong bộ nhớ thiết bị:

```
launchFlashAttention(Q, K, V, O, L, batch, heads, n, scale)
```

| Tensor | Kích thước |
|---|---|
| `Q`, `K`, `V` (đầu vào), `O` (đầu ra) | `[batch, heads, n, 128]` |
| `L` (đầu ra) | `[batch, heads, n]` |

Dữ liệu `float` lưu theo hàng, chiều lô đứng đầu, mỗi đầu rộng 128
(`HEAD_DIM`, tức d trong sách).

## Yêu cầu

- Mọi `n >= 1` đều hợp lệ, kể cả khi không chia hết cho 32. Chiều y của
  lưới có `batch * heads` khối.
- Mặt nạ nhân quả: hàng `r` thấy các cột `c <= r`. Ma trận vuông nên mặt
  nạ của sách và mặt nạ căn dưới bên phải ở Lab 20.1 trùng nhau.
- Đặt `s = scale * Q K^T`. Gọi `m` là `s` lớn nhất trong các cột nhìn
  thấy của hàng, và `D` là tổng `exp(s - m)` trên các cột ấy. Khi đó
  `O = (sum of exp(s - m) V) / D` và `L = m + log(D)`. Với cùng điểm số,
  `L` phải khớp đầu ra của Lab 20.1.
- Không cấp vùng đệm `n x n`. Trình điều khiển chỉ cấp Q, K, V, O và L và
  kiểm tra điều kiện này.

## Thiết kế

- **Mỗi dải `B_r = 32` hàng Q dùng một khối 512 luồng.** Có 16 warp và mỗi
  warp phụ trách hai hàng (`B_r_warp`). Chiều x của lưới duyệt các dải theo
  vòng lặp ngoài trong sách, với `i` bắt đầu ở `blockIdx.x` và tăng
  `gridDim.x` mỗi lượt (tr. 497). Chiều y duyệt các cặp (chuỗi, đầu attention),
  ứng với “các chiều bổ sung của khối luồng” ở tr. 495.
- **Lưu trữ (tr. 497).** Mỗi luồng giữ phần Q và O thuộc các hàng do warp
  phụ trách, cùng max đang giữ `m_i` và mẫu số `D_i` của hai hàng của nó.
  Các mảng cục bộ này được thiết kế để nằm trong thanh ghi. Cả khối dùng
  chung ba ô lát: `KT_j` (ô lát K đã chuyển vị, có đệm), `S_i` (điểm giữa
  dải Q và ô lát K, sau đó được P ghi đè tại chỗ) và `V_j`.
- **Các lane giữ cột xen kẽ (Hình 20.10).** Lane L giữ các cột L, L + 32,
  L + 64, L + 96 của một hàng Q hoặc O. Khi tính điểm số, mỗi lane cần mọi
  phần tử của hàng Q nên lane sở hữu phần tử dùng shuffle để phát giá trị
  cho các lane còn lại (Hình 20.12).
- **Hai vòng lặp.** Với mỗi ô lát j, nạp `KT_j` và `V_j` rồi đồng bộ.
  Mỗi warp duyệt hai hàng (`ii`), tính đoạn S cùng max của đoạn, cập nhật
  `m` và đổi thang `D`, đổi S thành P tại chỗ rồi cộng tổng P vào `D`,
  đổi thang O rồi cộng tích P với `V_j`. Đặt hàng rào thứ hai trước khi lượt
  nạp tiếp theo ghi đè các ô lát (Hình 20.9, dòng 39). Sau ô lát cuối,
  `store_O` chia cho `D` một lần.
- **`B_c`** là chiều rộng ô lát, lấy từ `TILE_WIDTH` khi biên dịch. Mặc
  định dùng 32 như sách, và có bản 16 để đo hiệu năng. Mỗi lane giữ tối đa
  một cột. Với `B_c = 16`, lane 16 đến 31 không giữ cột nhưng vẫn tham gia mọi
  shuffle với phần tử trung hòa (`-FLT_MAX` cho max và 0 cho tổng).

**Đã cung cấp và sửa:** các hằng số, kiểu mặt nạ lane và warp logic 32 lane,
`load_Q`, `load_KT_and_V` (điền 0 ở ngoài `n`, thêm đệm qua `addr()`)
và `store_O` (kiểm tra giới hạn, ghi `O = O~ / D` và `L = m + log(D)`).

**Bạn viết:** `initialize` (Bài tập 3), `compute_S_and_max`, `update_m_and_D`,
`compute_P_and_update_D`, `compute_O`, hai vòng lặp của kernel với cả hai
hàng rào cấp khối và phần khởi chạy (Bài tập 1). Trên Metal, viết thêm phần
của `launch.mm` được mô tả ở mục Metal.

## Những điểm khác với sách

1. **Bổ sung hàng rào cấp warp (A3).** Trong `compute_P_and_update_D`, mỗi
   lane ghi một phần tử của hàng P thuộc warp. Trong `compute_O`, mọi lane
   đọc cả hàng. Các shuffle ở giữa không áp đặt thứ tự truy cập bộ nhớ (tài
   liệu ghi “các hàm nội tại này không tạo hàng rào bộ nhớ”). Do đó, thêm
   `__syncwarp()` sau khi ghi P để bảo đảm thao tác đọc thấy dữ liệu đã ghi.
   llama.cpp đặt cùng hàng rào ở vị trí đó (D1). Lab 20.3 kiểm tra lỗi này.
2. **Thay `NEG_INFINITY` (A5).** Header CUDA không định nghĩa tên này và
   theo IEEE, `(-inf) - (-inf)` cho NaN. Kernel kiểm tra chỉ số để tránh
   dùng điểm bị che. Phần tử trung hòa của max là `-FLT_MAX`. Max đang giữ
   bắt đầu từ `-FLT_MAX/2` như llama.cpp để phép trừ không bị tràn. Khởi tạo
   O và D bằng 0 theo lời giải Bài tập 3, giống FlashAttention-2 (A7).
3. **Thay CUB.** `cub::Max()` và `cub::Sum()` đã bị loại bỏ (infra A11).
   Việc dùng chung một `WarpReduce::TempStorage` cho cả 16 warp trong sách
   khác với cách CUB mô tả (A2). Cây butterfly dùng `__shfl_xor_sync` trả
   max hoặc tổng cho mọi lane, bỏ được thao tác phát từ lane 0.
4. **Dùng mặt nạ đúng kiểu và chỉ rõ chiều rộng mỗi shuffle.** Giá trị
   `0xFFFFFFFF` không biên dịch được cho HIP (B1). Trên wavefront AMD 64 lane,
   warp 32 lane của sách là nửa wavefront. Chiều rộng shuffle mặc định của
   HIP là 64, nên thao tác có thể đọc sang nửa kia. Truyền chiều rộng 32 giữ
   mọi trao đổi trong đúng warp logic (B2).
5. **Ghi `L` ở nơi sách ghi `out_D`.** Chỉ có mẫu số thì không dựng lại
   được P vì sách không lưu max của hàng. FlashAttention-2 lưu
   `m + log(D)` (A7).
6. **Hỗ trợ mọi `n`.** Sách chia N cho `B_r` và `B_c` mà không làm tròn
   lên, nên N phải là bội của cả hai (xem mục “Unclear in the PDF” trong ghi
   chú). Lab làm tròn số ô lát lên, nạp 0 ở hàng ngoài `n`, che cả các cột
   `>= n` và bỏ qua các hàng `>= n` trong `store_O`.
7. **Khai báo ô lát trong kernel** rồi truyền vào các hàm phụ. Metal từ chối
   mảng threadgroup trong hàm phụ (C2). Tài liệu AMD chỉ mô tả khai báo trong
   phạm vi kernel (B3).
8. **Có thể bỏ qua ô lát nằm hoàn toàn trên đường chéo** như FlashAttention-2
   (A7). Sách chạy mọi ô lát cho mọi dải. Lời giải tham chiếu bỏ qua các ô
   này. Kernel chạy chúng vẫn đúng nhưng mất thêm thời gian.
9. Tên `d` trong sách được viết thành `HEAD_DIM`, vì macro tên `d` sẽ
   thay mọi `d` trong tệp. Các hàm `exp` và `log` được viết thành `expf`
   và `logf`.

## Metal

Cấu trúc giữ nguyên với các tên của Metal (xem bảng ở đầu `kernel.metal`).
Dùng `simd_broadcast` để phát Q, với cùng lane nguồn ở mọi lane, và
`simd_max`, `simd_sum` để reduction trả kết quả cho mọi lane. Hàng rào
warp là `simdgroup_barrier(mem_flags::mem_threadgroup)` (C4). Hàng rào
khối là `threadgroup_barrier(mem_flags::mem_threadgroup)`.

Bạn cũng viết phần sau trong `launch.mm`:

- **Chọn `B_c` theo thiết bị.** Với `B_c = 32`, các ô lát trong sách chiếm
  37.376 byte, vượt 32 KB bộ nhớ threadgroup được Apple công bố (C1), khiến
  việc tạo pipeline thất bại. Chọn `B_c` lớn nhất trong {32, 16, 8} sao cho
  ô lát vừa `maxThreadgroupMemoryLength` (với 16, cần 18.688 byte, F1).
- **Dùng giá trị đó khi biên dịch.** `kernel.metal` đọc `TILE_WIDTH`.
  Truyền giá trị qua `MTLCompileOptions.preprocessorMacros` (C6).
- **Kiểm tra pipeline.** Bố trí lane yêu cầu SIMD-group có đúng 32 lane
  (`threadExecutionWidth`, Apple không công bố chiều rộng cố định, C3).
  Pipeline phải hỗ trợ 512 luồng trên mỗi threadgroup
  (`maxTotalThreadsPerThreadgroup`). Nếu điều kiện nào trượt, trả nil kèm
  thông báo nêu điều kiện đó.
- **Điều phối** một threadgroup 512 luồng cho mỗi dải theo chiều x và mỗi
  cặp (chuỗi, đầu attention) theo chiều y.

## Tệp

- `work/kernel.cu` (CUDA, cũng biên dịch cho HIP và hai trình giả lập).
  Thực hiện các TODO theo thứ tự.
- `work/kernel.metal` và `work/launch.mm` (Metal).
- `main.cpp` là trình điều khiển. Bộ kiểm thử, lời giải CPU và dung sai
  nằm trong `../shared-g11/flash_test.hpp` và được Lab 20.3 dùng chung.
- `../shared-g11/unfused.cmake` đưa các lời giải tham chiếu `launchLinear`
  của Lab 15.6 (M3), `launchCausalSoftmax` của Lab 20.1 và `launchGemm` của
  Lab 5.3 (M2) vào bản dựng dưới tên mới. Tệp này phục vụ đo hiệu năng.
  Thiếu một trong các lời giải thì các hàng đo bản tách kernel sẽ vắng mặt.

## Lệnh

- Kiểm thử: chạy `python3 labs/pmpp.py run 20.2 --backend emu` trước. Lệnh
  chạy bốn trường hợp và mỗi trường hợp mất một lúc. Sau đó dùng
  `--backend race` (bên dưới), rồi chạy `python3 labs/pmpp.py run 20.2` trên GPU.
- Đo hiệu năng: `python3 labs/pmpp.py run 20.2 --bench`. Với CUDA và HIP,
  phép đo chạy thêm bản `B_c = 16`.

## Bộ kiểm thử kiểm tra gì?

- **Kích thước.** `n` = 1, 2, 31, 32, 33, 63, 64, 65, 100, 257, 1000, 2048,
  gồm cả bội và số không phải bội của `B_r` và `B_c`. Mỗi kích thước chạy
  với (lô, số đầu) = (1, 1) và (2, 3). `emu` chạy `n` = 1, 33 (hai đầu),
  64 và 70. `race` chạy `n` = 33 và 40.
- **Dữ liệu.** Mỗi đầu dùng một cách sinh dữ liệu. Mỗi kích thước thử tất
  cả các cách sau:
  - Q, K, V lấy đều trong [-1, 1].
  - **Max xuất hiện muộn:** điểm số ở cột c tăng khoảng 0,04 mỗi cột. Max
    đang giữ tăng ở mỗi ô lát, nên lần đổi thang nào cũng quan trọng. Thiếu
    hoặc đặt sai vị trí đổi thang sẽ làm trượt trường hợp này.
  - Điểm số đều tăng khoảng +90. `exp(90)` vượt phạm vi float. Kernel không
    trừ max sẽ tràn. Nếu độ lệch vẫn cho số mũ vừa phạm vi float, phép thử
    sẽ không phát hiện được lỗi này.
  - Các cột V có mức giá trị khác nhau để phát hiện nhầm cột trong O.
- **Kiểm tra.** Đối chiếu mọi hàng O và L của mọi đầu với lời giải CPU bằng
  double theo dung sai bên dưới. Khởi tạo O và L bằng NaN để phát hiện phần
  tử không được ghi. 64 giá trị canh gác sau O và sau L phải giữ nguyên.
  Thiết bị không được cấp vùng đệm chứa `n x n` float.

## Dung sai và cách suy ra

Lời giải tham chiếu (`flash::refRow`) tính mỗi hàng bằng double từ cùng dữ
liệu float. Mỗi hàng có cận riêng theo dữ liệu của hàng. Dùng u = 2^-24
(sai số một lần làm tròn) và với mỗi hàng, đặt:

- `A` là `scale * sum |q k|` lớn nhất trên các cột nhìn thấy, biểu thị
  độ lớn các số hạng của tích vô hướng.
- `X` là `m - s` lớn nhất, biểu thị độ sâu của đối số hàm mũ về phía âm.
- `T` là số ô lát mà hàng đi qua.

Sai số tương đối ước tính của đầu ra chưa chuẩn hóa và `D` không vượt:

```
e = 2 (d + 2) u A  +  u X  +  2u (3 + 2X)  +  2u (3T + 2X)  +  (B_c + 2T + 8) u
```

Các số hạng lần lượt đến từ:

- **Điểm số.** Tích vô hướng 128 số hạng được cộng tuần tự rồi nhân hệ số:
  tối đa `(d + 1)` lần làm tròn và tổng độ lớn các số hạng không vượt
  `A`. Hiệu `s - m` mang sai số của hai điểm số, nên sai số tuyệt đối trong
  số mũ xấp xỉ `2 (d + 2) u A`.
- **`s - m`** được làm tròn một lần, cho `u X`.
- **Hàm mũ.** Trong ba backend, cận lớn nhất đến từ `exp` chế độ fast của
  Metal, `3 + floor(|2x|)` ulp (ch10-facts C4). `expf` của CUDA sai tối đa
  2 ulp (ch10-facts A11). Một ulp có sai số tương đối tối đa `2u`, cho
  số hạng `2u (3 + 2X)`.
- **Hệ số đổi thang** `exp(old max - new max)`, mỗi ô lát một hệ số. Tổng
  độ lớn đối số trên cả hàng không vượt `X`. Áp dụng cùng cận ulp cho
  từng hệ số được `2u (3T + 2X)`.
- **Phép cộng dồn.** Các số hạng của mẫu số đều dương. `P V` cộng `B_c` tích
  mỗi ô lát, với sai số của mỗi ô lát tính theo phần đóng góp của nó.
  `O` và `D` đang giữ được đổi thang rồi cộng thêm mỗi ô lát (`2T`).
  Hằng số 8 tính cả cây butterfly (5 bước), phép chia và một phần dư.

Kiểm thử cho phép sai số gấp đôi, vì cả tử số lẫn mẫu số đều mang sai số:

- O: `|got - ref| <= 2 e * sum_c p_c |v_c| + 1e-7` cho mỗi cột, với `p`
  là xác suất tham chiếu. Dung sai tuyệt đối chỉ đáng kể khi đầu ra gần 0.
- L: `|got - ref| <= 2 e + 1e-5 + 2^-22 |ref|`. `log` biến sai số tương
  đối của `D` thành sai số tuyệt đối cùng cỡ. Các ghi chú chưa có cận sai
  số riêng của `log` nên chừa `1e-5` cho phần này. `m` và phép cộng cuối
  đều được làm tròn một lần.

Đây là ước tính bậc nhất, với hệ số 2 dành làm biên an toàn. Bỏ đổi thang,
chọn sai max hoặc thiếu hàng rào sẽ sinh sai số lớn hơn nhiều bậc. HIP công
bố sai số đo được (ch10-facts B4).

## Backend race

`emu` chạy từng luồng một, mỗi luồng chạy tới điểm đồng bộ tiếp theo.
Shuffle là điểm gặp của toàn warp, nên trước khi một lane rời cây cộng
butterfly, mọi lane đều đã ghi P. Vì vậy, `emu` không thấy lỗi thiếu hàng
rào warp ở mục 1. `race` chạy đồng thời các luồng dưới ThreadSanitizer.
Tương tự GPU, shuffle không áp đặt thứ tự truy cập bộ nhớ. Công cụ báo
xung đột giữa dòng ghi P và thao tác đọc trong `compute_O`. Nó cũng
phát hiện hàng rào cấp khối giữa các ô lát bị thiếu, chỉ ra thao tác nạp
ô lát và thao tác đọc xung đột. Một lượt không có báo cáo chưa chứng minh
mã đúng. Bạn sẽ tìm cả hai lỗi ở Lab 20.3.

## Dự đoán trước khi đo

Phép đo so sánh FlashAttention với chuỗi tách kernel của Lab 20.1 ở 8 đầu,
d = 128, n = 512, 1024, 2048 và 4096, lô 1:

- FlashAttention: một lượt khởi chạy kernel của bạn cho mọi đầu.
- Bản tách kernel: với mỗi đầu, tính `S = Q K^T` bằng M3 (tham chiếu Lab
  15.6), softmax nhân quả tham chiếu của Lab 20.1, rồi `O = P V` bằng M2
  (tham chiếu Lab 5.3).

Báo cáo in mili giây mỗi lần gọi ở lượt nhanh nhất trong 5 lượt đo. Mỗi
lượt lặp lời gọi đến khi tổng thời gian ít nhất 2 ms. GFLOP/s của attention
nhân quả được tính theo `2 n^2 d` mỗi đầu, bằng một nửa `4 n^2 d` của hai
phép nhân đầy đủ vì nửa S bị che. Bản tách kernel vẫn tính nửa bị che đó.
Báo cáo còn in tỷ lệ thời gian và số byte bản tách kernel cấp cho S và P.
Cả hai đầu ra được kiểm tra trước khi báo thời gian. Nếu một kích thước
cần hơn một phần tư bộ nhớ thiết bị báo cáo, phép đo ghi rõ đã bỏ qua.

**Dự đoán `ch20/labs/p-lab2-ratio`.** Trước khi chạy, hãy ước lượng tỷ số
thời gian FlashAttention chia cho thời gian tách kernel ở n = 4096 trên máy
của bạn.

Hai yếu tố ảnh hưởng theo hướng ngược nhau. Hãy xem yếu tố nào chi phối
trên thiết bị của bạn:

- FlashAttention không lưu S và P trong bộ nhớ thiết bị. Với mỗi đầu,
  bản tách kernel ghi S, đọc S trong softmax, ghi P và đọc lại P ở `P V`.
  Lượng ghi tối thiểu là `2 n^2 x 4` byte và lượng đọc tối thiểu cũng bằng
  vậy, tức 128 MiB mỗi chiều trên mỗi đầu ở n = 4096.
- Hai phép nhân của FlashAttention dùng vòng lặp warp đơn giản của sách:
  một shuffle mỗi phép nhân-cộng khi tính điểm, và FMA vô hướng với bộ
  nhớ chia sẻ trong `P V`. Bản tách kernel dùng GEMM đã tối ưu của M3 và
  M2. Chú thích 8 của sách (tr. 500–501) nêu rằng hai phép nhân có thể tận
  dụng các tối ưu nâng cao ở Chương 15. Kernel dùng trong thực tế tận
  dụng phần cứng nhân ma trận (A6, D2).

Các số liệu đo phản ánh thiết bị và kích thước đã chạy. Chúng không phải chỉ tiêu.

## Tính khả chuyển

- HIP: `kernel.cu` biên dịch qua `pmpp/vendors/hip.h`. Warp logic 32 lane,
  mặt nạ đúng kiểu và chiều rộng khai báo tường minh cho phép hai warp logic
  dùng chung wavefront 64 lane mà không trộn dữ liệu (B2). Chưa xác minh
  bằng cách biên dịch hay chạy trên phần cứng AMD. Phép thêm đệm `addr()`
  được tối ưu cho 32 bank. AMD có thể có 32 hoặc 64 bank (B3).
- Metal: xem mục Metal. Giá trị `B_c` của thiết bị được in khi bắt đầu
  lượt kiểm thử.
- `expf` và `logf` đã được header mô phỏng của bộ kiểm tra frontend CUDA
  khai báo với độ chính xác đơn.
