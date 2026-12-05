# Lab 22.1: Hai cách phân rã tích ma trận–vectơ khi giải mã

Đọc mục 22.2 của sách (tr. 532–536), nhất là các tiêu chí ở trang 533, và mục 22.5 (tr. 539) để hiểu vì sao giải mã dùng tích ma trận–vectơ. Chương 22 không in mã. Hai kernel, lỗi và phép đo trong lab do khóa học xây dựng.

Khi giải mã, một số ít token đi qua từng lớp tuyến tính:
`Y[batch x out] = X[batch x in] * W^T`, trong đó W lưu theo hàng với kích thước (out, in). Đây là bố cục và thứ tự đối số của `launchLinear` trong dự án (Lab 6.4 và 15.6). Với lô tối đa 8 (`MAX_BATCH`), phép tính gồm vài tích ma trận–vectơ dùng chung W (tr. 539) và chi phí chính là đọc W một lần. Lab chia việc cho các warp theo hai cách rồi đo cách nào phù hợp với thiết bị của bạn.

- **(a) Gather theo đầu ra, do bạn viết.** Một warp phụ trách cột đầu ra j. Các lane cùng đi dọc chiều `in`, đọc hàng j của W theo các địa chỉ liền nhau. Mỗi lane giữ một tổng tạm trong thanh ghi cho từng hàng trong lô. Warp dùng shuffle để giảm từng tổng, rồi lane 0 ghi `Y[b][j]`. Chỉ lane đó ghi phần tử nên không cần atomic. Kernel có `out` warp để chạy song song.
- **(b) Split-K, chia theo chiều đầu vào `in`, mã có sẵn với một lỗi.** Chia `in` thành S đoạn. Mỗi warp nhận một cặp đoạn và đầu ra. Warp dùng cùng hàm giảm tổng như bản gather để tính tổng từng phần của đoạn rồi cộng vào `Y[b][j]`, nơi S warp cùng ghi. Hàm khởi chạy đặt Y về 0 trước. Đây là scatter. Theo trang 533, nhiều luồng có thể cùng cập nhật một đầu ra nên cần atomic để tránh mất cập nhật. Đổi lại, số warp tăng gấp S.

Sách thường ưu tiên gather trên CUDA vì mỗi luồng cộng trong thanh ghi riêng và không cần atomic. Các tiêu chí khác gồm mức song song, mức độ dễ xác định đầu vào của mỗi đầu ra và cân bằng tải (tr. 533). Trong bài này, hai tiêu chí cuối bằng nhau ở cả hai cách. Khác biệt nằm ở mức song song. Ví dụ trong sách về việc chấp nhận atomic để tăng song song và cân bằng tải là SpMV định dạng COO (tr. 535–536). Lab đo đánh đổi đó trên các kích thước lớp hay gặp trong mô hình thực tế.

## Phần bạn thực hiện

1. **(a)** Viết một lần phần công việc hai kernel dùng chung, `warpRowDots` trong `work/kernel.cu` (`simdRowDots` trong `work/kernel.metal`). Một warp lấy đoạn `[k0, k1)` của một hàng W và đưa vào lane 0 tích vô hướng của đoạn đó với từng hàng X. Viết tổng tạm trong thanh ghi, vòng lặp với bước nhảy bằng độ rộng warp và phép giảm trong warp. Sau đó viết `gemvGatherKernel` và `launchGemvGather` trong `work/kernel.cu`, cùng `gemv_gather` trong `work/kernel.metal` và lệnh dispatch trong `encodeGemvGather` ở `work/launch.mm`. Split-K có sẵn gọi hàm này trên đoạn của nó, nên cần hoàn thành hàm trước khi nó tính được.
   - Dùng độ rộng thực tế, `warpSize` trong kernel, thuộc tính thiết bị ở hàm khởi chạy (đã có `deviceWarpSize()`) và `threadExecutionWidth` của pipeline trên Metal. Dự án cung cấp `warpSum` từ Chương 10 với kiểu mặt nạ lane riêng.
   - Mỗi khối hoặc threadgroup có `WARPS_PER_BLOCK` = 4 warp hoặc SIMD-group. Giao một warp cho mỗi đầu ra.
2. **(b)** Tìm lỗi trong `gemvSplitKKernel` (Metal: `gemv_splitk`). Chạy `emu` trước để thấy kiểm thử vượt qua, rồi chạy `race`. Ghi lại vì sao `emu` không thấy lỗi. Sửa như sau:
   - CUDA và HIP: `atomicAdd(&Y[...], total)`.
   - Metal: hàm atomic chỉ nhận kiểu atomic. Đổi tham số `Y` của kernel thành `device atomic_float*` và đổi phép cộng thành `atomic_fetch_add_explicit(..., memory_order_relaxed)` (infra-facts C1). `launch.mm` vẫn liên kết cùng buffer với mọi kiểu tham số trong kernel.
3. Ghi dự đoán ở dưới rồi đo cả hai cách phân rã.

## Tệp

- `work/kernel.cu` (CUDA, HIP và hai trình giả lập): bạn viết `warpRowDots`, `gemvGatherKernel` và `launchGemvGather`. Sửa lỗi trong `gemvSplitKKernel`, hàm gọi `warpRowDots` của bạn. `launchGemvSplitK` đã có và chạy đúng. Nó đặt Y về 0 bằng `cudaMemset` rồi khởi chạy `ceil(S x out / 4)` khối, mỗi khối 4 warp.
- `work/kernel.metal`: viết `simdRowDots` và `gemv_gather`. Sửa `gemv_splitk`. Dự án đã cung cấp `gemv_zero`.
- `work/launch.mm`: viết phần dispatch trong `encodeGemvGather`. Dự án cung cấp `encodeGemvSplitK`, hàm dispatch `gemv_zero` rồi `gemv_splitk` trong cùng encoder tuần tự.
- `main.cpp`: trình điều khiển và bản tham chiếu CPU `cpuLinear`. Có thể dùng nguyên tệp.

Tên và chữ ký cố định. Lab 22.2 liên kết các hàm này khi có bản lời giải của lab hiện tại:

```cpp
void launchGemvGather(const float* X, const float* W, float* Y, int batch, int in, int out);
void launchGemvSplitK(const float* X, const float* W, float* Y, int batch, int in, int out, int splits);
// Metal: kernels gemv_gather, gemv_splitk, gemv_zero. Buffers: X 0, W 1, Y 2, batch 3, in 4, out 5, splits 6.
void encodeGemvGather(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline,
                      id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y,
                      uint32_t batch, uint32_t in, uint32_t out);
void encodeGemvSplitK(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> splitPipeline,
                      id<MTLComputePipelineState> zeroPipeline, id<MTLBuffer> X, id<MTLBuffer> W,
                      id<MTLBuffer> Y, uint32_t batch, uint32_t in, uint32_t out, uint32_t splits);
```

Hai hàm encode ghi lệnh vào encoder được truyền vào và không commit, nên nhiều lượt khởi chạy có thể dùng chung một command buffer.

## Lệnh chạy

- Kiểm thử: chạy `python3 labs/pmpp.py run 22.1 --backend emu` trước (khoảng một phút), rồi `--backend race`, sau đó `python3 labs/pmpp.py run 22.1` trên GPU của bạn.
- Đo hiệu năng: `python3 labs/pmpp.py run 22.1 --bench` (chỉ thiết bị thật).
- Bản lời giải tham chiếu: thêm `--solution`. Làm lại từ đầu: `python3 labs/pmpp.py reset 22.1 --yes`.

## Kiểm thử kiểm tra gì?

- Kích thước (batch, in, out): (1, 1, 1), (1, 31, 5), (2, 33, 7), (3, 100, 64), (8, 257, 130), (5, 64, 1). Trên GPU có thêm (1, 4096, 16), (8, 4096, 4096), (4, 14336, 4096) và (8, 1000, 4099).
- Số đoạn: 1, 2, 3, 7, 32 và một đoạn cho mỗi độ rộng warp của chiều đầu vào, `ceil(in / width)`. Một số cấu hình có đoạn rỗng. Chẳng hạn S = 32 với in = 33 cho 17 đoạn có tối đa 2 phần tử và 15 đoạn rỗng. Một số cấu hình không chia hết `in`. Tên mỗi ca cho biết cách các đoạn được chia.
- Hai trình giả lập mô hình hóa warp 32 lane. Trình điều khiển còn chạy số đoạn dành cho warp 64 lane, `ceil(in / 64)`, làm thay đổi lane nào đọc phần tử nào và có bao nhiêu đoạn rỗng.
- Trên trình giả lập, hai kích thước rộng nhất dùng ít đầu ra hơn cho split-K, (3, 100, 9) và (8, 257, 5). Mỗi shuffle chuyển qua lại giữa luồng và một lượt split-K có S × out warp. Chiều `in` vẫn giữ nguyên vì đây là chiều chia đoạn.
- X và W chứa vừa đủ số float. Vì vậy, trên `emu`, đọc vượt một mảng sẽ làm AddressSanitizer báo dòng lỗi. Y ban đầu là NaN, nên phần tử nào không được ghi sẽ làm kiểm thử thất bại. Dải canh sau Y chứa các giá trị mốc cần giữ nguyên.
- Mỗi ca khởi chạy hai lần mà không đặt lại Y. Hàm khởi chạy split-K nào không tự đặt Y về 0 sẽ sai ở lần thứ hai.
- So kết quả với `y = x W^T` tính bằng double trên CPU. Dung sai là 1e-4 nhân với (1 + tổng |x w| của đầu ra đó), như Lab 15.6. Phép so cho phép khác bit vì các atomic có thể cộng tổng từng phần theo bất kỳ thứ tự nào.
- GPU có thêm một ca split-K (1, 4096, 16) với S = 64, khởi chạy năm lần. Có 64 warp cộng vào từng đầu ra trong 16 đầu ra, là ca tranh chấp lớn nhất. Chỉ cần sai một lượt là ca thất bại và báo số lượt sai.

## Mỗi backend phát hiện được gì?

- **`emu`** chạy một luồng mô phỏng đến điểm đồng bộ (shuffle hoặc hàng rào) hoặc khi nó trả về, rồi mới chạy luồng kế. Nó phát hiện sai chỉ số, đọc vượt X hay W, ghi vượt Y và lane bỏ qua shuffle. Nó không thấy lỗi split-K vì đoạn đọc, cộng và ghi `Y[b][j]` của lane 0 không có điểm đồng bộ bên trong. Luồng khác không chạy xen giữa nên tổng luôn đúng trên trình giả lập này.
- **`race`** chạy đồng thời các luồng trong một khối và nhiều khối dưới ThreadSanitizer. Công cụ báo hai truy cập không đồng bộ vào cùng bộ nhớ và chỉ ra các dòng mã. Ở đây cả hai truy cập nằm trên dòng đọc, sửa và ghi. Công cụ chỉ thấy va chạm giữa hai warp chạy cùng lúc. Nó chạy đồng thời các khối tối đa 128 luồng và không phát hiện cùng chỉ số luồng của hai khối chạy nối tiếp trên một luồng hệ điều hành (`labs/README.md` và phần đầu của `common/include/pmpp/emu/cuda_emu.h`). Vì vậy split-K đánh số để S warp của mỗi đầu ra nằm kề nhau. Với khối 4 warp, S = 4 đặt đủ 4 warp cho một đầu ra trong cùng khối, còn S = 16 dùng 4 khối mỗi đầu ra. Các ca tranh chấp đầu tiên là (2, 64, 8) với S = 4 và S = 16. Sau đó có thêm một số ca. ThreadSanitizer báo mỗi cặp dòng một lần trong mỗi lượt chạy, nên ca về sau có thể vượt kiểm thử dù lỗi còn đó.
- **Metal** trong lab chỉ quan sát được mất cập nhật qua tổng sai khi hai SIMD-group tình cờ va chạm theo thời gian. Trên máy xây dựng lab, bản thường cho tổng sai trong phần lớn ca split-K và cả 5 lượt tranh chấp. Đây là kết quả quan sát theo thời điểm chạy. Quy tắc NVIDIA cho GPU của hãng là đọc hoặc ghi cùng địa chỉ mà thiếu hàng rào bộ nhớ hoặc đồng bộ sẽ có hành vi không xác định (ch10 facts A1). Một lượt chạy đúng chưa chứng minh kernel đúng.
- **Warp 64 lane cần được đối chiếu qua mã trên Mac.** Hai trình giả lập mô hình hóa warp 32 lane và Metal báo độ rộng riêng, nên viết cứng 32 vẫn có thể vượt mọi kiểm thử tại đây. Vòng shuffle bắt đầu tại `warpSize / 2`, mặt nạ có kiểu riêng và bước nhảy là `warpSize`.

## Khác biệt giữa backend

- **HIP**: các hàm nội tại `_sync` dùng `static_assert` để yêu cầu mặt nạ 64 bit trên mọi đích, nên có kiểu `lane_mask_t` (infra-facts B3). `warpSize` bằng 64 trên gfx9 (Instinct) và 32 trên thiết bị AMD đời sau (ch05 facts B5). HIP có `atomicAdd` cho float. Mặc định nó biên dịch thành phép an toàn, có thể là vòng so sánh và hoán đổi, trừ khi bản dựng dùng `-munsafe-fp-atomics` (infra-facts B1). Bản dựng HIP của khóa học không dùng cờ đó. Các trường hợp này chưa được xây dựng hay chạy với ROCm tại đây.
- **Metal**: chỉ số SIMD-group và lane lấy từ `[[simdgroup_index_in_threadgroup]]` và `[[thread_index_in_simdgroup]]`, vì Metal để triển khai quyết định cách chia threadgroup thành SIMD-group (ch04 facts C2). Độ rộng SIMD-group là `threadExecutionWidth` của pipeline (ch03 facts C9). `launch.mm` đặt mỗi threadgroup chứa nguyên số SIMD-group. `simd_sum` cộng trong một SIMD-group, không dùng mặt nạ và cần GPU Apple7 hoặc mới hơn (infra-facts C2). Atomic float cần `device atomic_float*`, Metal 3 với Apple7 trở lên và `memory_order_relaxed` (infra-facts C1). Nếu `gemv_splitk` không biên dịch trên GPU của bạn, trình điều khiển nêu đó là lý do ca split-K thất bại.
- **Đặt về 0 trên Metal**: compute pass không có `cudaMemset`. Lab 10.1 ghi 0 từ CPU trước khi commit command buffer và chỉ dùng một lượt khởi chạy trên mỗi command buffer. Ở đây `gemv_zero` là dispatch riêng, trong cùng encoder tuần tự với `gemv_splitk`. Encoder thường chạy theo thứ tự dispatch và buffer thiết bị được theo dõi xung đột, nên `gemv_splitk` thấy các số 0 (ch02 facts C9).

## Dự đoán trước khi đo

Ghi lại hai dự đoán:

1. Với lớp 4096 → 16 và lô 1, split-K tốt nhất nhanh gấp bao nhiêu lần gather?
2. Tính cùng tỉ số với lớp 4096 → 4096, lô 1. Dưới 1 nghĩa là gather nhanh hơn.

Hãy cân nhắc:

- **Số luồng có thể chạy song song.** Gather có một warp cho mỗi đầu ra, tức 16 warp ở lớp hẹp. Split-K có S × 16 warp.
- **Số warp thiết bị có thể giữ thường trú.** Trên CUDA và HIP, `python3 labs/pmpp.py doctor` báo `multiProcessorCount`, `maxThreadsPerMultiProcessor` và `warpSize`. Phép đo in mức thường trú tính từ các số đó. Metal không có API occupancy. Công cụ GPU trong Xcode hiển thị occupancy (ch06 facts C5, ch15 facts C3).
- **Số atomic mỗi đầu ra** là S.
- **Số byte đọc từ W** bằng nhau với mọi S. Warp phụ trách một đoạn đọc đúng phần của mình trong hàng j một lần.
- **HIP** có thể biên dịch `atomicAdd` trên float thành vòng so sánh và hoán đổi (infra-facts B1).

## Đọc kết quả

- Các lớp: 4096 → 4096, 4096 → 16 (lớp hẹp như router), và 14336 → 4096 (phép chiếu giảm chiều của MLP). Hai kích thước cuối là ví dụ của khóa học. Các lô là 1, 4 và 8.
- Kernel: gather (S = 1), sau đó split-K với S = 2, 4, 8, ... đến `in / (8 x width)` để mỗi đoạn có ít nhất 8 độ rộng warp dữ liệu đầu vào.
- Các kernel chạy luân phiên. Có một lượt làm nóng không đo, rồi năm lượt đo. Lấy thời gian tốt nhất của mỗi kernel.
- Một lần gửi lệnh có đo khởi chạy kernel một lần trên mỗi bản sao W, dùng các bản sao có tổng ít nhất 256 MB, tối đa 1024 bản. Nhờ đó lượt tiếp theo không gặp trọng số tại chỗ lượt trước để lại. Dòng đầu của mỗi lớp cho biết số bản sao. `time (us)` là thời gian mỗi lượt khởi chạy. Với split-K, nó gồm đặt về 0 (`cudaMemset` hoặc dispatch `gemv_zero` trên Metal) vì đó là một phần của lượt chạy. CUDA và HIP đo thời gian gửi lệnh bằng đồng hồ host, bao quanh các lượt khởi chạy và lần đồng bộ cuối. Metal dùng mốc bắt đầu và kết thúc trên GPU của command buffer.
- `W GB/s` là 4 × in × out byte chia cho thời gian, tức số byte W mà tích ma trận–vectơ phải đọc. Tổng lưu lượng qua hệ thống bộ nhớ có thể khác. Trang thực hành so giá trị này với băng thông đo ở Lab 5.1, giới hạn tốc độ cho tích ma trận–vectơ.
- `warps` là S × out. Dòng cuối mỗi lô ghi S tốt nhất và tốc độ so với gather.
- Báo cáo ghi các hàng `gemv` với trường `{kernel, splits, batch, in, out, seconds, weight_gb_per_s}`.

Đối chiếu số đo với trang 533. Khi nào lợi thế ghi thường của gather chi phối? Khi nào split-K thắng nhờ thêm song song? Kích thước nào đảo kết quả và vì sao? Các số đo áp dụng cho thiết bị và các kích thước đã chạy.

## Khảo sát thêm

- **Backend thực tế chọn ngưỡng ở đâu** (ví dụ từ ch22-facts D6): llama.cpp có kernel ma trận–vectơ riêng cho lô nhỏ và chọn theo số token. Trên CUDA và HIP, `mmvf` và `mmvq` dùng đến 8 token với ngoại lệ theo GPU. Metal dùng `mul_mv_ext` cho 2 đến 8 token. Phép đo Lab 22.2 dùng gather của lab này làm nhánh lô nhỏ đến 8 khi có bản lời giải.
- **Cách thứ ba không cần atomic** (ví dụ của khóa học): giao một khối S warp cho mỗi đầu ra. Mỗi warp giảm đoạn riêng, rồi khối gộp S tổng từng phần trong bộ nhớ chia sẻ bằng phép giảm hai giai đoạn của Chương 10. Cách này tạo cùng mức song song như split-K khi S không vượt số warp mỗi khối, đồng thời bỏ được atomic và bước đặt về 0. Hãy viết rồi thêm vào phép đo.
- **Tính xác định**: atomic cộng S tổng từng phần của một đầu ra theo thứ tự các warp hoàn thành, nên các bit cuối của Y có thể đổi giữa các lần chạy. Gather giữ một thứ tự. Đếm số kết quả khác nhau qua 20 lượt như Lab 10.1 và suy nghĩ về ảnh hưởng tới giải mã tham lam.
