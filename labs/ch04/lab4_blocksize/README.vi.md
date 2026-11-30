# Lab 4.4 · Đo kích thước khối cho kernel chờ bộ nhớ

Đọc mục 4.6 (trang 82–85) về cách warp sẵn sàng che thời gian chờ, mục 4.7
(trang 85–87) về phép tính mức chiếm dụng, và bài tập 6 đến 8 (trang 91–92).
Kernel do khóa học bổ sung.

Viết kernel gom dữ liệu theo dạng embedding bag:

    out[i] = tổng table[idx[i*k + j]] với j từ 0 đến k-1, cho i < n

Chỉ số ngẫu nhiên và bảng lớn, nên gần như mỗi bước lặp đều tải từ bộ nhớ
toàn cục ở địa chỉ khó dự đoán. Đây là dạng kernel mục 4.6 mô tả. Nó dành
phần lớn thời gian để chờ và cần SM có warp khác chạy trong lúc đó. Phép
tra embedding của token ở đầu mô hình cũng có hình dạng tương tự.

- Sửa `work/kernel.cu`:
  - `gatherSumKernel` và `launchGatherSum(table, idx, out, n, k, threadsPerBlock)`.
    Mỗi đầu ra một luồng trên lưới 1D. Kích thước khối là đối số lúc chạy.
  - `modelBlocksPerSm(limits, threadsPerBlock, regsPerThread)` và
    `modelOccupancy(...)` dùng cách tính của sách trên khe khối, khe luồng
    và thanh ghi. Hãy tự tính các ví dụ của sách trước rồi viết hàm cho cùng
    đáp án. Khối chiếm khe luồng theo warp nguyên vẹn, dùng độ rộng từ
    `limits.warpSize`. Giới hạn 0 nghĩa là thiết bị không báo, nên bỏ qua quy
    tắc cần trường đó. Struct có sẵn trong `sm_limits.h`.
- Sửa `work/kernel.metal` (`gather_sum`) và `work/launch.mm`
  (`encodeGatherSum`, nhận kích thước nhóm luồng làm đối số). Apple không
  công bố giới hạn mỗi lõi, số thanh ghi hay hàm tính mức chiếm dụng, nên
  Metal không cần phần mô hình (`notes/today/ch04-facts.md`, C5).
- `provided/occupancy_api.cu` thuộc chương trình điều khiển. Trên CUDA và
  HIP, nó hỏi môi trường thực thi có bao nhiêu khối của kernel vừa trên một SM.
- Kiểm thử bằng `python3 labs/pmpp.py run 4.4`, bắt đầu với `--backend emu`.
- Đo trên thiết bị thật bằng `python3 labs/pmpp.py run 4.4 --bench`.

## Các phép kiểm thử

Bộ kiểm thử đối chiếu kernel với kết quả CPU trong dung sai cho nhiều n, k
và kích thước khối. Các khối dùng một, một rưỡi, hai hoặc ba lần độ rộng
thiết bị, khối lớn nhất thiết bị chấp nhận và khối 7 luồng. Nhiều ca có
khối cuối không đầy. `out` được điền sẵn để phát hiện phần tử chưa ghi.
Thiết bị thật phát hiện lần ghi quá cuối `out`. Trên trình giả lập,
AddressSanitizer dừng ở lượt truy cập đầu tiên ngoài buffer và báo dòng mã.

Phần mô hình dùng các bộ giới hạn dựng sẵn trên CUDA, HIP và trình giả lập:

- Bảy kích thước khối trong sách trên thiết bị ví dụ: 100% với 1024 xuống
  64 luồng mỗi khối, 50% với 32 và 75% với 768.
- Trên cùng thiết bị, khối 512 luồng dùng 31 rồi 33 thanh ghi mỗi luồng
  (4 rồi 3 khối vừa), và trường hợp 64 thanh ghi mỗi luồng (50% với mọi
  kích thước khối được thử).
- Bài tập 6, 7 và 8.
- Thiết bị có 1536 khe luồng và 16 khe khối, nơi 768 cho 100% và 1024 cho
  66,7%. Giới hạn thay đổi theo GPU (facts A12).
- Khối không chứa số warp nguyên vẹn, chẳng hạn 48 luồng chiếm hai warp
  khi warp rộng 32, và trường hợp độ rộng 64.
- Giới hạn bằng 0 và các khối không thể khởi chạy.

Thanh ghi là phần mô hình xấp xỉ nhiều nhất. Sách lấy số luồng nhân số thanh
ghi mỗi luồng. NVIDIA chia thanh ghi theo warp và không công bố mức cấp phát.
AMD cấp theo wavefront với kích thước phần cấp quy định và có tập thanh ghi
thứ hai không xuất hiện trong các trường thiết bị (facts A13, B10). Vì vậy
phép đo hiện kết quả hàm tính của hãng cạnh mô hình cho kernel thật.

## Trước khi đo

Phép đo chạy cùng kernel trên bảng từ 32 MB đến 256 MB tùy bộ nhớ thiết bị,
với khối bằng 1, 2, 3, 4, 6, 8, 12, 16, 24 và 32 lần độ rộng, đến khối lớn
nhất mà thiết bị hoặc pipeline chấp nhận. Các kích thước được đo theo vòng.
Mỗi kích thước có thời gian tốt nhất, thời gian trung vị và lượt tra mỗi giây.

Hãy dự đoán kích thước khối nào chậm nhất trên thiết bị của bạn và mất thời
gian gấp bao nhiêu lần kích thước nhanh nhất.

CUDA và HIP có thêm số khối mỗi SM và mức chiếm dụng từ mô hình theo giới
hạn thiết bị, kèm kết quả tương ứng của hàm nhà cung cấp cho kernel đã biên
dịch. Nếu chúng khác nhau, hãy tìm tài nguyên mô hình bỏ qua.

- Báo cáo thiết bị không có số thanh ghi mỗi kernel. Trình biên dịch in số
  đó qua `nvcc --resource-usage` hoặc `hipcc --resource-usage`. Truyền bằng
  `PMPP_REGS_PER_THREAD=<n> python3 labs/pmpp.py run 4.4 --bench`.
- Trên AMD, `maxBlocksPerMultiProcessor` được tính từ khe luồng, khối được
  làm tròn lên theo wavefront và trường thanh ghi chỉ đếm thanh ghi vectơ
  (facts B9, B10). Khi chạy HIP, phép đo giải thích các khác biệt này.
- `provided/occupancy_api.cu` chưa được biên dịch bằng nvcc hay trình biên
  dịch HIP. Nếu bộ công cụ của bạn không biên dịch được, cấu hình với
  `cmake -S labs -B labs/build -DPMPP_CH04_OCCUPANCY_API=OFF` để bỏ các cột
  của hàm nhà cung cấp.

Metal chỉ đo thời gian theo kích thước khối vì thiếu dữ liệu mức chiếm dụng
để đối chiếu.

Hai dòng cuối cho tỷ lệ chậm nhất trên nhanh nhất và mức chênh giữa thời
gian trung vị và thời gian tốt nhất của một kích thước để so sánh. Nếu
chênh giữa hai kích thước không lớn hơn mức dao động đó, số đo chưa cho
thấy ảnh hưởng của kích thước khối. Kết quả gần như phẳng cũng có ý nghĩa.
