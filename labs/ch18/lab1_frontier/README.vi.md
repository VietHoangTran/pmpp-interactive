# Lab 18.1 — BFS theo tập đỉnh biên với hàng đợi riêng

Sách: Mục 18.5 tới 18.7 (tr. 438–448), Hình 18.14, 18.15 và 18.17.

Viết tìm kiếm theo chiều rộng như cách xây dựng ở mục 18.6. Mỗi mức dùng một lượt
khởi chạy, mỗi đỉnh trong tập đỉnh biên trước có một luồng. Mỗi block gom các đỉnh
mới tìm được vào hàng đợi riêng trong bộ nhớ dùng chung, rồi chép ra tập đỉnh biên
chung với một phép nguyên tử mỗi block. Phần tùy chọn gộp tất cả các mức vào một
lượt khởi chạy nhờ hàng rào đồng bộ toàn lưới (mục 18.7).

Đồ thị lưu ở dạng CSR (tr. 427). Các láng giềng đi ra từ `v` nằm từ `dst[srcPtrs[v]]`
tới `dst[srcPtrs[v + 1] - 1]`. `level` là mảng `unsigned int`. Khi bắt đầu,
`level[root]` bằng 0 và mọi phần tử khác bằng `UNVISITED`. Khi kết thúc, mỗi đỉnh
đi tới được từ gốc giữ mức của nó. Các đỉnh còn lại vẫn là `UNVISITED`.

**Phần A (bắt buộc trên mọi nền tảng).**

- `visitVertexAtomically` (Metal: `visit_vertex`), Hình 18.14. Dùng một
  compare-and-swap để thực hiện cả kiểm tra chưa thăm và gán mức. Đúng một luồng
  trong số các luồng thử giành cùng đỉnh nhận true.
- `bfsPrivatisedKernel` (Metal: `bfs_privatised`), Hình 18.15. Dùng hàng đợi có
  `PRIVATE_FRONTIER_CAPACITY` ô và một bộ đếm riêng trong bộ nhớ dùng chung.
  Dùng phép nguyên tử phạm vi block trên bộ đếm riêng. Khi hàng đợi đầy, thêm
  thẳng đỉnh sang tập đỉnh biên chung. Dùng ba hàng rào block, một phép nguyên tử
  phạm vi thiết bị mỗi block để giữ chỗ trong tập chung, rồi chép sao cho luồng
  lân cận ghi địa chỉ liền nhau.

**Phần B (tùy chọn trên CUDA, HIP và trình giả lập).**

- `bfsCooperativeKernel`, Hình 18.17. Đưa vòng lặp qua các mức vào kernel. Lưới
  có thể nhỏ hơn một tập đỉnh biên lớn, nên mỗi luồng duyệt tập đỉnh biên trước
  theo bước nhảy `grid.num_threads()`. Ba lần gọi `grid.sync()` kết thúc mỗi mức.
- Các dòng đánh dấu của `launchBfsCooperative`. Tính kích thước lưới để mọi block
  thường trú cùng lúc, bằng số block mỗi SM từ truy vấn độ chiếm dụng nhân số SM
  (tr. 445–446), rồi khởi chạy bằng `cudaLaunchCooperativeKernel`.

Metal chỉ thực hiện phần A. Tài liệu chưa nêu hàng rào toàn lưới, khởi chạy hợp
tác hoặc truy vấn độ chiếm dụng để tính lưới thường trú (`notes/today/ch18-facts.md`
C1, ch04 C3 và C5). Trên Metal, tìm kiếm dùng một dispatch mỗi mức.

## Tệp và lệnh

- Sửa `work/kernel.cu` (cả hai phần) và `work/kernel.metal` (phần A).
- Mã có sẵn gồm `launchBfsPrivatised` trong `work/kernel.cu` (đặt bộ đếm về 0,
  khởi chạy `ceil(numPrevFrontier / BLOCK_DIM)` block, đọc lại số đếm, đổi hai tập
  đỉnh biên), bước kiểm tra thiết bị ở đầu `launchBfsCooperative`, và
  `work/launch.mm` (vòng lặp tương tự trên Metal, một command buffer mỗi mức,
  `waitUntilCompleted` rồi đọc bộ đếm). Bạn có thể giữ nguyên `launch.mm`.
- `provided/ref_kernels.cu`, `.metal` và `ref_launch.mm` chứa các bản so sánh
  dùng sẵn khi đo. `push` theo Hình 18.6, kiểm tra mọi đỉnh ở mỗi mức và dùng
  phép nguyên tử relaxed thay đoạn có tranh chấp trong sách. `frontier` theo
  Hình 18.12 và 18.14, dùng một phép nguyên tử trên bộ đếm chung cho mỗi đỉnh
  mới. `floor` là kernel rỗng. Các bản này cũng được kiểm thử.
- Bản dựng định nghĩa `BLOCK_DIM` là 128 và `PRIVATE_FRONTIER_CAPACITY` là 256
  (1 KB bộ nhớ threadgroup trên Metal). Sức chứa lớn hơn số luồng trong block,
  nên một block có thể giữ nhiều phần tử hơn số luồng của nó.
- Kiểm thử bằng `python3 labs/pmpp.py run 18.1`. Bắt đầu với `--backend emu`,
  rồi chạy `--backend race`.
- Đo trên GPU bằng `python3 labs/pmpp.py run 18.1 --bench`.

Trên HIP, `<cuda/atomic>` đến từ libhipcxx. Bản dựng HIP của khóa học không
phụ thuộc vào thư viện đó (`notes/today/infra-facts.md` B2). Hơn nữa, libhipcxx
hiện thực `compare_exchange_strong` bằng compare-and-swap yếu ở phạm vi block
và thiết bị (ch18-facts B4). Vì vậy, bên cạnh mỗi `cuda::atomic_ref`, hãy viết
lời gọi cũ dưới `#if defined(__HIPCC__)`. Dùng `atomicCAS` dạng mạnh, trả về
giá trị cũ dưới dạng số, cùng `atomicAdd` và `atomicExch`. Các phép này có thứ
tự relaxed và dùng được trên bộ nhớ dùng chung lẫn bộ nhớ toàn cục (infra B1)
như Lab 12.1. Tệp cooperative groups có đường dẫn khác trên HIP. Phần `#if`
chọn đường dẫn đã được viết sẵn.

Trên Metal, compare-and-exchange duy nhất là `atomic_compare_exchange_weak_explicit`.
Phép này có thể thất bại dù các giá trị bằng nhau (ch18-facts C4). Sau thất bại
thật, `expected` giữ giá trị trong bộ nhớ. Sau thất bại giả, nó giữ giá trị
bạn đã truyền. Hãy dùng điều kiện đó để thử lại. Hàm nguyên tử chỉ nhận kiểu
nguyên tử, nên `level` có kiểu `device atomic_uint*`, còn bộ đếm riêng là
`threadgroup atomic_uint`, đặt về 0 bằng `atomic_store_explicit`. MSL dành
riêng từ `vertex`, nên các tệp dùng tên `vertexId`.

## Những điểm lab triển khai khác sách

- **Dòng 29 Hình 18.15** (dòng 35 Hình 18.17). Khi tràn, sách đặt bộ đếm riêng
  về sức chứa bằng lượt ghi thường `numCurrFrontier_s =
  PRIVATE_FRONTIER_CAPACITY;`, trong lúc các luồng khác cùng block có thể gọi
  `fetch_add` trên nó. Đây là tranh chấp dữ liệu và có hành vi không xác định
  theo mô hình bộ nhớ CUDA, dù kết quả phần cứng ra sao (ch18-facts A7). Ghi qua
  cùng `atomic_ref` với thứ tự relaxed, hoặc bỏ lượt ghi đó và dùng `min` chặn
  số đếm sau hàng rào. Nhóm soạn khóa học liệt kê mọi thứ tự xen kẽ ở các trường
  hợp nhỏ và kiểm tra rằng số đếm đúng khi dùng phép ghi nguyên tử (E1). Trên
  Metal, bộ đếm có kiểu nguyên tử nên dùng phép ghi nguyên tử.
- **Giá trị đánh dấu.** Sách gợi ý `UNVISITED` là
  `cuda::std::numeric_limits<unsigned>` (tr. 433). Đó là tên trait và còn
  thiếu `::max()` (A9).
- **`UINT_MAX`.** Ở đây `UNVISITED` là `UINT_MAX` từ `<climits>`, cùng giá trị
  và có sẵn trong trình giả lập CPU. Header `<cuda/std/limits>` có trên CUDA và
  libhipcxx. Metal viết `numeric_limits<uint>::max()` (C5).
- **Khai báo `__shared__` ở đầu kernel.** Hình 18.17 khai báo các biến dùng
  chung trong vòng lặp qua mức. Vòng đời một biến `__shared__` kéo dài suốt
  block, nên hãy khai báo ở đầu kernel. Đặt lại bộ đếm tại đầu mỗi mức làm rỗng
  hàng đợi riêng.
- **Sáu đối số.** Sách gọi `cudaLaunchCooperativeKernel` với bốn đối số. CUDA
  có mặc định cho hai tham số cuối (A1), còn HIP yêu cầu điền đủ (B1). Truyền
  đủ sáu đối số theo dạng `(..., kernelArgs, 0, 0)`.
- **Chỉ số 64 bit.** `grid.thread_rank()` và `grid.num_threads()` trả về
  `unsigned long long` trên CUDA (A4) và giá trị 32 bit trên HIP (B2). Ép
  sang `unsigned int` một lần. Sách thu hẹp kiểu ngầm ngay trong đầu vòng lặp.
- **Từ canh gác sau tập đỉnh biên chung.** Các đoạn mã trong sách lược kiểm
  tra sức chứa và phần cấp phát (ghi chú “Unclear in the PDF”). Mỗi bộ đệm
  chung ở đây chứa `numVertices` phần tử, đủ cho tìm kiếm thăm mỗi đỉnh một
  lần. Chương trình đặt các từ canh gác sau cả hai bộ đệm và kiểm tra sau mỗi
  lần tìm kiếm. Nếu thêm một đỉnh hai lần làm tập đỉnh biên vượt giới hạn,
  vùng canh gác phát hiện lượt ghi vượt đó.
- **Con trỏ trực tiếp.** Truyền `srcPtrs`, `dst` và `numVertices` thành từng
  đối số. Sách để ngỏ định nghĩa struct `CSRGraph` và gọi mọi kernel trong
  chương là `bfs_kernel`. Các tên ở đây do nhóm soạn khóa học đặt.

## Kiểm thử những gì

Mỗi trường hợp đối chiếu chính xác `level` với BFS tuần tự trong `main.cpp`.
Mức là số nguyên nên sai số cho phép bằng 0. Kiểm thử kiểm tra từ canh gác sau
cả hai bộ đệm tập đỉnh biên chung. Với cách khởi chạy mỗi mức một lượt, nó còn
đối chiếu số lượt khởi chạy và kích thước tập đỉnh biên ở từng mức với số đỉnh
mà BFS tuần tự đếm được. Dư nghĩa là đã thêm trùng đỉnh, thiếu nghĩa là mất đỉnh.

Các đồ thị kiểm thử gồm Hình 18.1 từ gốc 0 và gốc 2 (các mức của Hình 18.4),
đồ thị Bài 1 từ đỉnh 0 (theo cách đọc hình trang 450 của nhóm soạn khóa học),
đồ thị một đỉnh, gốc không có cạnh đi ra, hai thành phần, cạnh tự nối và cạnh
lặp, chuỗi (300 đỉnh trên GPU và 100 trên trình giả lập), và lưới với bốn
láng giềng mỗi đỉnh (24 × 24 trên trình giả lập, 1024 × 1024 trên GPU).
Trường hợp “tỏa nhánh” cho 128 đỉnh con tìm ra 512 đỉnh cháu trong một block
với 256 ô riêng, để nhiều luồng cùng tràn và có nhiều phần tử cần chép hơn số
luồng của block. Bản 256 đỉnh con cho hai block chạy. Trường hợp “tỏa nhánh
dùng chung” cho các đỉnh con tranh cùng đỉnh cháu. Bẫy biến kỳ vọng giữ giá
trị cũ dùng các cạnh 0 tới {1, 2}, 1 tới {3}, 2 tới {3, 4}, để luồng của
đỉnh 2 thua khi giành đỉnh 3 nhưng vẫn phải giành được đỉnh 4. Các thử nghiệm
còn có đỉnh trung tâm bậc 5.000, để một luồng tự làm tràn hàng đợi, và hai đồ
thị R-MAT từ seed cố định (bản nhỏ trên trình giả lập).

Phần B chạy cùng các đồ thị qua `launchBfsCooperative`. Trên `emu`, lượt đó
gồm 8 block, mỗi block 128 luồng, đúng giới hạn hợp tác 1.024 luồng của trình
giả lập. Phần B báo bỏ qua khi `launchBfsCooperative` trả
`BFS_COOP_NOT_WRITTEN`, trên Metal, và trên thiết bị báo thiếu hỗ trợ khởi chạy
hợp tác.

Những gì từng nền tảng có thể phát hiện

- `emu` chạy một luồng mỗi lần cho tới hàng rào hoặc hết luồng, theo ba thứ
  tự. Phần lớn lỗi thiếu hàng rào block hoặc lưới lộ ra ở ít nhất một thứ tự.
  Một số lỗi chỉ hiện trên `race` vì lịch của trình giả lập tình cờ cho kết
  quả đúng. Biến kỳ vọng dùng lại giữa các lần gọi sẽ cho kết quả sai.
  AddressSanitizer dừng ở truy cập ngoài giới hạn trong bộ nhớ dùng chung hoặc
  toàn cục và chỉ ra dòng mã. Thiếu compare-and-swap hoặc lượt ghi thường ở
  dòng 29 có thể lọt qua vì từng luồng chạy liền mạch giữa kiểm tra và ghi.
- `race` chạy các luồng đồng thời dưới ThreadSanitizer. Khi hai luồng chạm cùng
  bộ nhớ mà thiếu đồng bộ, nó báo cả hai dòng mã. Chế độ này phát hiện phép
  nguyên tử bị thiếu.
- GPU cho thấy đỉnh trùng hoặc đỉnh mất khi lịch chạy gây ra lỗi. Một lượt
  kiểm thử có thể đạt dù thiếu hàng rào.

## Trước khi đo

`--bench` dựng hai đồ thị có số cạnh gần bằng nhau, thu nhỏ nếu cần hơn một
phần tư bộ nhớ mà thiết bị báo cáo.

- **grid** gồm 1024 × 1024 đỉnh, bốn láng giềng, gốc ở một góc. Có 2.046 mức
  và tập đỉnh biên tối đa 1.024 đỉnh, như mạng đường bộ thu nhỏ.
- **rmat** là R-MAT với seed cố định. Nhóm soạn khóa học viết bộ sinh và tham
  số trong `main.cpp`. Nó có ít mức với tập đỉnh biên lớn, như mạng xã hội
  thu nhỏ.

Chương trình đo trọn lần tìm kiếm trên từng đồ thị. Nó làm nóng một lần rồi
lấy thời gian thấp nhất trong 5 lần. `level` được đặt lại ngoài khoảng đo,
và mọi kết quả được kiểm tra trước khi báo. Các dòng gồm `push`, `frontier`,
`privatised` của bạn, `cooperative` của bạn (chỉ CUDA và HIP), và `floor`.
`floor` chạy cùng vòng lặp máy chủ như các cách khởi chạy từng mức, nhưng dùng
kernel rỗng một lần mỗi mức của đồ thị. Nó đặt bộ đếm về 0, khởi chạy rồi đọc
lại 4 byte. Trên Metal, nó dispatch rỗng, gọi `waitUntilCompleted` rồi đọc số
đếm. Đây là chi phí cố định của một mức không có công việc tìm kiếm. Mỗi dòng
ghi mili giây, micro giây mỗi mức và triệu cạnh duyệt mỗi giây.

Hãy ghi ba con số trước khi đo.

1. Trên **grid**, phần thời gian tìm kiếm riêng mà `floor` chiếm, bằng số
   giây `floor` chia số giây `privatised`. Gần 1 nghĩa là chi phí cố định
   mỗi mức chi phối, như sách nói về đồ thị kiểu mạng đường bộ ở trang 445.
2. Trên **rmat**, dự đoán `privatised` nhanh gấp bao nhiêu lần `frontier`.
   Đó là mức giảm tranh chấp trên một bộ đếm chung khi dùng hàng đợi riêng
   (tr. 442).
3. Trên CUDA hoặc HIP, dự đoán `cooperative` nhanh gấp bao nhiêu lần
   `privatised` trên **grid** và trên **rmat**.

Trang lab lưu (1), (2) và phần **grid** của (3).

Chạy `--bench` nhiều lần. Tìm kiếm qua 2.046 mức nhỏ chủ yếu chờ máy chủ và
thiết bị trao đổi công việc, với thời gian thay đổi giữa các lần chạy. Nếu hai
tỉ số khác nhau, độ chênh đó cũng là một phần câu trả lời. Sách để việc đo cho
bạn. Các con số thu được mô tả thiết bị bạn dùng.
