# Lab 12.2: tìm lỗi trong phép lọc

Sách: mục 12.2 đến 12.4 (trang 290–297), Hình 12.2, 12.3 và 12.6. Các lỗi do dự án
đưa vào bài tập.

`work/kernel.cu` và `work/kernel.metal` chứa ba phép lọc không ổn định của lab 12.1,
giữ khóa nếu key < threshold. Mã biên dịch được nhưng có **ba lỗi độc lập**. Hãy tìm
và sửa cả ba.

- `filterAtomicKernel` (Metal: `filter_atomic`): cập nhật bộ đếm một lần mỗi khóa giữ lại.
- `filterWarpAggregatedKernel` (Metal: `filter_warp_aggregated`): một phép nguyên tử
  mỗi warp dựa trên biểu quyết của mọi làn.
- `filterPrivatisedKernel` (Metal: `filter_privatised`): danh sách và bộ đếm riêng
  trong bộ nhớ dùng chung, một phép nguyên tử trên bộ đếm chung mỗi khối.

Tên, chữ ký và yêu cầu giống lab 12.1: `launchFilterAtomic`,
`launchFilterWarpAggregated`, `launchFilterPrivatised(input, output, n, threshold,
outputSize)`, và trên Metal là `encodeFilterAtomic` cùng các hàm tương ứng. Bên gọi
đặt `*outputSize` về 0 trước mỗi lượt.

- Sửa `work/kernel.cu` (ba kernel, các hàm gọi ở bên dưới đã đúng) và
  `work/kernel.metal`. Cả hai tệp có cùng ba lỗi. `work/launch.mm` đã đúng.
- Các phần sau đã đúng: kiểu `lane_mask_t` và hai hàm phụ có kiểu `maskPopc` và
  `maskFfs`, biểu quyết của mọi làn trước khi có luồng thoát, chỉ số làn tính từ
  `warpSize`, lệnh `atomicAdd` kiểu cũ dưới `__HIPCC__`, và các hàm nhóm SIMD
  trên Metal được gọi từ mọi luồng. Hướng dẫn lab 12.1 giải thích từng điểm.
- Kiểm thử: `python3 labs/pmpp.py run 12.2 --backend emu`, rồi `--backend race`,
  rồi `python3 labs/pmpp.py run 12.2` trên GPU của bạn.

## Chương trình kiểm thử kiểm tra gì?

Kiểm tra như lab 12.1 nhưng ở kích thước nhỏ hơn. Với mỗi đầu vào, chương trình xác
nhận `*outputSize` bằng số khóa mà phép lọc tuần tự giữ, `output[0, count)` sau khi
sắp xếp bằng danh sách của phép lọc tuần tự sau khi sắp xếp, và mọi ô từ `count`
đến trước `n` vẫn giữ dấu `0xFFFFFFFF` đã ghi trước khi gọi. Sau đó chương trình
đặt `*outputSize` về 0, gọi kernel lần thứ hai và lặp lại các phép kiểm tra.

- Kích thước 1, 31, 32, 33, 255, 256, 257, 1000, 4099. Trên GPU có thêm 65537 và
  2^20. Nền tảng `race` dừng ở 1000.
- Khóa phân bố đều trong [0, 2^24) với tỷ lệ giữ 0, 0.001, 0.03, 0.5, 0.97 và 1,
  cùng các mẫu của lab 12.1 (giữ tất cả, bỏ tất cả, chỉ giữ khóa cuối, chỉ giữ khóa 31
  mỗi nhóm 32, chỉ giữ khóa 32 đến 63 mỗi nhóm 64, giữ xen kẽ, các dải dài 40).
- GPU chạy mỗi đầu vào qua 5 vòng, mỗi vòng hai lần gọi. Nếu lỗi, báo số vòng sai.
  Các trình giả lập chạy một vòng (nếu dùng `emu` thì một vòng cho mỗi thứ tự
  luồng trong ba thứ tự).

## Dự đoán của bạn

Trước khi chạy, đọc `work/kernel.cu` và ghi lại các lỗi bạn phát hiện. Với mỗi lỗi,
hãy dự đoán nền tảng nào báo lỗi và vì sao: `emu`, `race`, GPU của bạn hoặc không
nền tảng nào. Trang lab hỏi một con số (`ch12/labs/p-lab2-emu`): `emu` bắt được
bao nhiêu trong ba lỗi? Sau đó chạy `emu`, `race` và GPU, rồi điền bảng theo kết quả:

| Lỗi | `emu` | `race` | GPU của bạn |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

## Cách làm

1. Chạy trình giả lập trước: `python3 labs/pmpp.py run 12.2 --backend emu`. Nó chạy
   một luồng đến rào đồng bộ, lệnh `_sync` cấp warp hoặc lúc kết thúc, rồi chạy
   luồng kế tiếp. Nó dùng ba thứ tự cố định. Nhận biết từng dạng lỗi:
   - **Sai số đếm**: `*outputSize is 3; the sequential filter keeps 12`.
   - **Ô bỏ trống hoặc ghi tràn vùng kết quả**: `slot 0 of [0, 1) was never written (it still holds the
     sentinel)` hoặc `slot 19, at or past the count 19, was written`. Số đếm đúng,
     nhưng khóa được ghi sai chỗ.
   - **Ghi ngoài mảng đầu ra.** Mỗi bộ đệm thiết bị trong trình giả lập ứng với đúng
     một vùng cấp phát heap. AddressSanitizer dừng ngay ở lượt ghi ngoài phạm vi
     đầu tiên. Hãy đọc `WRITE`, khung gọi đầu tiên (`kernel.cu:` và số dòng) và số
     byte từ cuối vùng đến địa chỉ lỗi. Các ca sau điểm dừng chưa được chạy. Sửa
     lỗi này rồi chạy lại.
   - **Lỗi phụ thuộc thứ tự luồng.** Một lỗi xuất hiện với “threads in order” và
     biến mất với “threads reversed”. Ở thứ tự thuận, luồng 0 chạy trước từ rào này
     đến rào tiếp theo. Khi đảo thứ tự, luồng 0 chạy cuối. Hãy xét thao tác nào của
     luồng 0 giữa hai rào cần các luồng còn lại trong khối làm xong trước.
2. Sửa từng lỗi rồi chạy lại. Các lỗi được báo sẽ thay đổi khi bạn sửa dần.
3. `python3 labs/pmpp.py run 12.2 --backend race` chạy các luồng mô phỏng thật sự
   đồng thời dưới ThreadSanitizer. Khi hai luồng truy cập cùng vùng nhớ mà thiếu
   đồng bộ, công cụ báo cả hai truy cập và các dòng `kernel.cu:`, dù kết quả lần đó
   đúng hay sai. Có một lỗi `emu` không thấy vì luồng mô phỏng không bị ngắt giữa
   thao tác đọc, cộng và ghi, nên không mất lượt cập nhật. Một truy cập trong cặp
   có thể nằm trong phép nguyên tử của trình giả lập (`pmpp_emu::atomic_rmw ...
   fetch_add`). Đó là lệnh `atomic_ref` của bạn tranh chấp với lượt truy cập thường
   ở dòng còn lại. ThreadSanitizer báo mỗi cặp dòng một lần mỗi lượt chạy, nên ca
   sau báo cáo đầu tiên có thể đạt dù lỗi còn đó.
4. Sau đó chạy GPU: `python3 labs/pmpp.py run 12.2`. Ghi lỗi nào xuất hiện và lỗi
   nào bị che khuất. Để ý kích thước đầu vào gây lỗi. Lỗi giữa các warp có thể ẩn
   khi toàn bộ đầu vào vừa trong một warp.

Nếu cần phép nguyên tử để sửa lỗi, trên CUDA dùng `cuda::atomic_ref<unsigned int, scope>`
của sách với `fetch_add(..., cuda::memory_order_relaxed)`. Chọn phạm vi theo nhóm
luồng dùng chung bộ đếm. Trên HIP, đặt lệnh `atomicAdd` kiểu cũ song song dưới `#if
defined(__HIPCC__)`, vì `<cuda/atomic>` đến từ libhipcxx. Bản HIP của khóa học
liên kết `libhipcxx::libhipcxx` khi CMake tìm được thư viện (đi kèm ROCm 10.1 trở lên,
`notes/today/infra-facts.md` B2). Mã dùng `<cuda/atomic>` không biên dịch nếu thiếu
thư viện, và vẫn chưa được xác minh trên máy ROCm có thư viện. Lệnh kiểu cũ dùng được
trên bộ nhớ dùng chung và toàn cục theo tài liệu (B1), không cần thư viện bổ sung.
Trên Metal, hàm nguyên tử chỉ nhận kiểu nguyên tử. Hãy đổi tham số sang
`device atomic_uint*` và dùng `atomic_fetch_add_explicit` (infra-facts C1).
Mã máy chủ vẫn cấp phát bộ đếm 32 bit thông thường.

## Đọc bảng kết quả

Đối chiếu điều bạn thấy trên GPU với tài liệu của nhà cung cấp. Thiết bị khác có
thể hành xử theo bất kỳ cách nào tài liệu cho phép.

- Phép nguyên tử trên cùng địa chỉ được tuần tự hóa theo thứ tự bất kỳ
  (`notes/today/ch12-facts.md`, bảng “Already settled elsewhere”, dẫn tới ch09 A3
  và B1). Điều đó làm Hình 12.2 không ổn định và là giới hạn bảo đảm của phép
  nguyên tử ở đây. Khi đọc, cộng rồi ghi thông thường, hai luồng có thể đọc cùng số.
- Thiếu rào đồng bộ thì không có gì bảo đảm phần còn lại của khối đã xong một bước.
  NVIDIA nêu rằng lập lịch luồng độc lập cho phép các luồng hiện hành thực thi đồng
  thời, bất kể chúng thuộc warp nào (`notes/today/ch12-facts.md` A1). Apple nêu
  rằng các nhóm SIMD trong một nhóm luồng tiến triển độc lập với nhau nếu không có
  rào đồng bộ nhóm luồng (`notes/today/infra-facts.md` C5). Việc các luồng tình cờ
  chạy cùng nhau trên máy bạn không tạo ra bảo đảm.
- Công cụ GPU ở đây không chỉ ra lỗi ở bộ đếm toàn cục. `compute-sanitizer --tool
  racecheck` của NVIDIA chỉ kiểm tra bộ nhớ dùng chung. Nó có thể thấy bộ đếm riêng
  trong bộ nhớ dùng chung, còn bộ đếm toàn cục thiếu đồng bộ nằm ngoài phạm vi.
  AMD và Apple không công bố trình phát hiện tranh chấp (ch12-facts, bảng “Already
  settled elsewhere”, dẫn tới ch09 A10, B6, C5). Nền tảng `race` là
  ThreadSanitizer trên luồng CPU. Một lần chạy không báo lỗi chỉ phản ánh những
  lịch thực thi đã xảy ra.
- Một trong ba lỗi không liên quan tranh chấp. Nó cho kết quả sai trên mọi nền
  tảng, mọi lần chạy, bất kể lịch thực thi.

Một ca đạt 5 vòng trên GPU chỉ cho bạn thấy 10 lần gọi trên một thiết bị. Cần thêm
lập luận về thứ tự để chứng minh kernel đúng.

Lab này không có benchmark.
