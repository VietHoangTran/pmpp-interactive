import type { Section, Tier } from './types';

type VietnamesePlanRow = { title: string; why: string; milestone?: string };

export const vietnamesePlan: Record<string, VietnamesePlanRow> = {
  ch01: { title: 'Giới thiệu', why: 'Động lực học lập trình song song, định luật Amdahl và bốn thách thức.' },
  ch02: { title: 'Tính toán song song dữ liệu trên hệ thống không đồng nhất', why: 'Kernel đầu tiên, host và thiết bị, cú pháp khởi chạy.', milestone: 'M0 · Phép toán vector' },
  ch03: { title: 'Lưới và dữ liệu đa chiều', why: 'Ánh xạ luồng vào dữ liệu, nhân ma trận theo cách trực tiếp.', milestone: 'M1 · GEMM cơ bản' },
  ch04: { title: 'Kiến trúc tính toán và lập lịch', why: 'Mô hình thực thi qua warp, phân kỳ và mức chiếm dụng (occupancy).', milestone: 'M1 · Cấu hình chạy từ thông số thiết bị' },
  ch05: { title: 'Kiến trúc bộ nhớ và tính cục bộ của dữ liệu', why: 'FLOP trên mỗi byte, mô hình roofline, các loại bộ nhớ và kỹ thuật chia ô.', milestone: 'M2 · GEMM chia ô' },
  ch06: { title: 'Các yếu tố ảnh hưởng đến hiệu năng', why: 'Gộp truy cập bộ nhớ, xung đột bank và các bước tối ưu.', milestone: 'M2 · Tinh chỉnh hiệu năng' },
  ch07: { title: 'Tích chập', why: 'Bộ nhớ hằng và kỹ thuật chia ô có vùng biên (halo).' },
  ch08: { title: 'Tính toán theo mẫu láng giềng (stencil)', why: 'Giao thêm việc cho mỗi luồng và chia ô bằng thanh ghi.' },
  ch09: { title: 'Biểu đồ tần suất (histogram)', why: 'Phép toán nguyên tử, tranh chấp tài nguyên và dùng bản sao riêng.', milestone: 'M5 · Đếm token' },
  ch10: { title: 'Phép rút gọn (reduction)', why: 'Hệ số chuẩn hóa softmax, max và argmax.', milestone: 'M4 · Softmax và argmax' },
  ch11: { title: 'Quét tiền tố (scan)', why: 'Xác suất tích lũy cho top-p.', milestone: 'M5 · Top-p' },
  ch12: { title: 'Lọc', why: 'Gom các ứng viên còn lại sau khi lọc để lấy mẫu.', milestone: 'M5 · Top-k' },
  ch13: { title: 'Trộn dãy đã sắp xếp', why: 'Tập trung vào co-rank, cách xác định vị trí tương ứng trong hai dãy.' },
  ch14: { title: 'Sắp xếp', why: 'Radix sort và cách sắp xếp logits.', milestone: 'M5 · Sắp xếp ứng viên' },
  ch15: { title: 'Tối ưu nâng cao cho phép nhân ma trận', why: 'Từ GEMM chia ô đến kernel có thể dùng trong thư viện.', milestone: 'M3 · GEMM nhanh' },
  ch16: { title: 'Quy hoạch động và song song theo mặt sóng', why: 'Đồng bộ dựa trên quan hệ phụ thuộc.' },
  ch17: { title: 'Tính toán trên ma trận thưa', why: 'Đánh đổi khi chọn định dạng lưu trữ.' },
  ch18: { title: 'Duyệt đồ thị', why: 'Tập đỉnh đang xét (frontier) và hàng đợi riêng.' },
  ch19: { title: 'Mạng nơ-ron tích chập', why: 'Đưa tích chập về GEMM và cách framework dùng thư viện.' },
  ch20: { title: 'Mô hình ngôn ngữ lớn', why: 'Kernel attention, KV cache và FlashAttention.', milestone: 'M6 · Attention, M7 · KV cache' },
  ch21: { title: 'Bản đồ thế tĩnh điện', why: 'Hai cách tổ chức truy cập dữ liệu, scatter và gather.' },
  ch22: { title: 'Chọn thuật toán và mô hình hóa bài toán', why: 'Định luật Amdahl và đánh đổi giữa độ trễ với thông lượng khi gom lô.', milestone: 'M8 · Khảo sát kích thước lô' },
  ch23: { title: 'Lập trình đa GPU', why: 'Stream, sao chép bất đồng bộ và bộ nhớ ghim (pinned memory).' },
  ch24: { title: 'Kết luận và triển vọng', why: 'Tổng kết và định hướng.' },
  appA: { title: 'Các vấn đề về tính toán số', why: 'Thứ tự cộng và các định dạng có độ chính xác thấp.' },
  B: { title: 'Kiến thức cơ bản về học sâu', why: 'Phần kiến thức đầu vào của khóa học.' },
  appC: { title: 'Bộ nhớ CUDA, không gian địa chỉ và con trỏ', why: 'Các mô hình bộ nhớ và sự khác biệt với bộ nhớ hợp nhất.' },
  x1: { title: 'Kernel lấy mẫu', why: 'Greedy, top-k và top-p trên GPU.', milestone: 'M5' },
  x2: { title: 'Kernel lượng tử hóa', why: 'GEMV với trọng số int8 và 4 bit, cùng bước giải mã lượng tử hóa.', milestone: 'M9' },
  x3: { title: 'Đọc mã GPU trong các dự án thực tế', why: 'llama.cpp, MLX, PyTorch và quy trình chạy mô hình kiểu Llama từ đầu đến cuối.', milestone: 'M10' },
};

export const vietnameseTier: Record<Tier, string> = {
  Deep: 'Chuyên sâu',
  Standard: 'Tiêu chuẩn',
  Condensed: 'Rút gọn',
  Skipped: 'Bỏ qua',
};

export const vietnameseSections: Record<string, Pick<Section, 'title' | 'lede'>> = {
  'ch01/start': {
    title: 'Bắt đầu từ hai thiết kế có cùng ngân sách',
    lede: 'Giải thích vì sao GPU thắng CPU khi có nhiều phép toán độc lập nhưng thua khi chỉ có một chuỗi phụ thuộc. Dự đoán thiết kế nào sẽ hoàn thành trước với một khối lượng công việc cụ thể.',
  },
  'ch01/1.3': {
    title: 'Mức tăng tốc và giới hạn của nó',
    lede: 'Ước tính mức tăng tốc tối đa của cả chương trình trước khi viết kernel tối ưu, rồi chỉ ra bốn khó khăn mà cuốn sách sẽ nhiều lần quay lại.',
  },
  'ch01/1.7': {
    title: 'Cuốn sách, ấn bản này và lộ trình của bạn',
    lede: 'Lên thứ tự đọc phù hợp với mục tiêu của bạn và nhận ra khi một tài liệu trực tuyến đề cập đến đúng ấn bản này.',
  },
  'ch01/wrap': {
    title: 'Tóm tắt và tự kiểm tra',
    lede: 'Những điều cần nhớ trước khi sang chương 2, câu hỏi ôn tập cả chương, và những chỗ nội dung đã cũ hoặc bản PDF có lỗi.',
  },
  'ch02/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem chương này sẽ xây dựng chương trình gì, làm quen với kernel bạn sẽ tự viết và kiểm tra lại kiến thức cần dùng từ Chương 1.',
  },
  'ch02/2.1': {
    title: 'Song song dữ liệu',
    lede: 'Nhìn vào một phép toán và xác định các đầu ra có thể tính độc lập hay không. Mọi kernel trong chương này đều dựa vào tính chất đó.',
  },
  'ch02/2.2': {
    title: 'Host và thiết bị trong chương trình CUDA',
    lede: 'Đọc chương trình CUDA theo luồng host và các lưới luồng do nó khởi chạy. Xác định công việc đã đi đến đâu khi lệnh khởi chạy trả về.',
  },
  'ch02/2.3': {
    title: 'Cộng vector và hàm bao phía host',
    lede: 'Xác định ba phần của hàm host chuyển một vòng lặp sang thiết bị và tính chi phí của mỗi lượt chuyển dữ liệu qua lại.',
  },
  'ch02/2.4': {
    title: 'Bộ nhớ thiết bị và truyền dữ liệu',
    lede: 'Viết và kiểm tra các lời gọi cấp phát, sao chép và giải phóng. Xác định lời gọi nào có thể bỏ trên Apple silicon và công việc nào vẫn cần thực hiện.',
  },
  'ch02/2.5': {
    title: 'Hàm kernel và các luồng',
    lede: 'Viết kernel một chiều. Tính chỉ số phần tử từ chỉ số khối và luồng, dùng điều kiện kiểm tra biên để bỏ qua các luồng dư và xác định biến nào thuộc riêng từng luồng.',
  },
  'ch02/2.6': {
    title: 'Khởi chạy kernel',
    lede: 'Tính đúng số khối cho mọi n, kiểm tra lỗi khởi chạy và giải thích vì sao kết quả phải độc lập với thứ tự thực thi các khối.',
  },
  'ch02/2.7': {
    title: 'Biên dịch',
    lede: 'Theo dõi một tệp mã nguồn qua trình biên dịch trên từng backend. Xác định phần nào biên dịch, gọi và thực thi từng hàm.',
  },
  'ch02/labs': {
    title: 'Bài thực hành',
    lede: 'Bốn lab trên GPU của bạn. Viết phép cộng vector, đo thời gian từng bước, xây dựng các phép toán theo phần tử và sửa một hàm bao có lỗi cài sẵn.',
  },
  'ch02/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn tập cả chương, tìm phần giải thích tương ứng với từng bài tập của sách và đối chiếu những chỗ khác tài liệu hiện hành.',
  },
  'ch03/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem mục tiêu của chương, ba kernel sẽ viết và các kiến thức từ Chương 2 cần dùng.',
  },
  'ch03/3.1': {
    title: 'Tổ chức lưới đa chiều',
    lede: 'Chọn cấu hình dim3 hợp lệ cho công việc một, hai hoặc ba chiều và xác định bốn biến có sẵn mà mỗi luồng nhận được.',
  },
  'ch03/3.2': {
    title: 'Ánh xạ luồng vào dữ liệu đa chiều',
    lede: 'Tính hàng, cột và độ lệch trong mảng phẳng cho mỗi luồng, xác định luồng dư và viết kernel chuyển ảnh màu sang ảnh xám.',
  },
  'ch03/3.3': {
    title: 'Làm mờ ảnh',
    lede: 'Viết kernel cho mỗi luồng duyệt một vùng lân cận. Giải thích điều kiện chặn luồng dư và điều kiện kiểm tra mép ảnh.',
  },
  'ch03/3.4': {
    title: 'Nhân ma trận',
    lede: 'Viết kernel và lệnh khởi chạy cho ma trận kích thước bất kỳ. Theo dõi dữ liệu một luồng đọc và xác định cách lưu ma trận mà kernel sử dụng.',
  },
  'ch03/labs': {
    title: 'Bài thực hành',
    lede: 'Năm lab về ảnh xám, làm mờ ảnh, GEMM cơ bản của mốc M1, đo lượng việc mỗi luồng và tìm lỗi chỉ số.',
  },
  'ch03/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn lại kiến thức của chương, làm bài tổng hợp và đối chiếu những chỗ bản PDF khác mã đã kiểm thử.',
  },
  'ch04/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem mục tiêu của chương, các khái niệm xuất hiện trong lời gọi framework và kiến thức cần ôn từ ba chương đầu.',
  },
  'ch04/4.1': {
    title: 'Kiến trúc GPU hiện đại',
    lede: 'Nhận biết các cấp phần cứng thực thi kernel và xác định giới hạn nào có thể truy vấn từ thiết bị.',
  },
  'ch04/4.2': {
    title: 'Lập lịch khối luồng',
    lede: 'Dự đoán số khối đang chạy cùng lúc và giải thích điều gì xảy ra khi các luồng được giao theo nguyên khối.',
  },
  'ch04/4.3': {
    title: 'Đồng bộ và khả năng mở rộng trong suốt',
    lede: 'Đặt hàng rào đồng bộ sao cho mọi luồng trong khối đều tới được và giải thích vì sao cùng một lưới chạy trên các thiết bị có quy mô khác nhau.',
  },
  'ch04/4.4': {
    title: 'Warp và phần cứng SIMD',
    lede: 'Xác định luồng nào thuộc cùng một warp với hình dạng khối và độ rộng warp bất kỳ, rồi giải thích ý nghĩa của việc dùng chung warp.',
  },
  'ch04/4.5': {
    title: 'Phân kỳ luồng điều khiển',
    lede: 'Dự đoán các lượt thực thi của warp ở nhánh rẽ hoặc vòng lặp phụ thuộc dữ liệu, đếm warp bị chia ở điều kiện biên và đánh giá chi phí.',
  },
  'ch04/4.6': {
    title: 'Lập lịch warp và che giấu độ trễ',
    lede: 'Giải thích vì sao một SM giữ nhiều warp hơn số có thể thực thi cùng lúc và ước tính số warp cần để giữ phần cứng bận.',
  },
  'ch04/4.7': {
    title: 'Phân bổ tài nguyên và mức chiếm dụng',
    lede: 'Tính mức chiếm dụng từ giới hạn số khối, số luồng và thanh ghi, rồi tìm thay đổi nhỏ có thể làm mức chiếm dụng giảm mạnh.',
  },
  'ch04/4.8': {
    title: 'Truy vấn thuộc tính thiết bị',
    lede: 'Đọc các giới hạn cần dùng trên CUDA, HIP hoặc Metal và chọn cấu hình khởi chạy từ những giá trị đó.',
  },
  'ch04/labs': {
    title: 'Bài thực hành',
    lede: 'Bốn lab về truy vấn thiết bị để chọn cấu hình, đo chi phí phân kỳ, tìm ba lỗi quanh hàng rào đồng bộ và thử nhiều kích thước khối.',
  },
  'ch04/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn lại các ý cần nhớ và áp dụng vào những tình huống mới.',
  },
  'ch05/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Làm quen với kernel sẽ phân tích và ôn lại kiến thức cần dùng từ Chương 3 và 4.',
  },
  'ch05/5.1': {
    title: 'Giới hạn hiệu năng do băng thông bộ nhớ',
    lede: 'Xác định kernel bị giới hạn bởi tốc độ tính toán hay băng thông bộ nhớ và lượng hóa mức ảnh hưởng.',
  },
  'ch05/5.2': {
    title: 'Các loại bộ nhớ lưu dữ liệu',
    lede: 'Xác định từng biến của kernel nằm ở đâu, luồng nào truy cập được và có bao nhiêu bản sao.',
  },
  'ch05/5.3': {
    title: 'Chia ô để giảm lưu lượng bộ nhớ',
    lede: 'Nhận ra các lượt đọc lặp trong kernel cơ bản và cách giảm chúng bằng cách chia sẻ dữ liệu trong khối.',
  },
  'ch05/5.4': {
    title: 'Kernel nhân ma trận chia ô',
    lede: 'Viết kernel chia ô, đặt hai hàng rào đồng bộ và giải thích mỗi hàng rào bảo vệ điều gì.',
  },
  'ch05/5.5': {
    title: 'Kiểm tra biên',
    lede: 'Viết kernel đúng với ma trận chữ nhật và mọi kích thước.',
  },
  'ch05/5.6': {
    title: 'Sử dụng bộ nhớ và mức chiếm dụng',
    lede: 'Tính mức dùng bộ nhớ chia sẻ và số luồng thiết bị có thể giữ đồng thời.',
  },
  'ch05/labs': {
    title: 'Bài thực hành',
    lede: 'Năm lab về đo hiệu năng, chia ô, hỗ trợ nhiều kích thước, tìm lỗi và chọn dung lượng bộ nhớ chia sẻ khi chạy.',
  },
  'ch05/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn lại kiến thức cần nhớ và làm bài tập tổng hợp cả chương.',
  },
  'ch06/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem Chương 6 bổ sung gì cho GEMM chia ô, nó liên quan thế nào đến lớp tuyến tính và cần ôn gì từ Chương 3 đến 5.',
  },
  'ch06/6.1': {
    title: 'Gộp truy cập bộ nhớ toàn cục',
    lede: 'Tính số giao dịch bộ nhớ của một lượt đọc theo warp, rồi cải thiện cách ánh xạ luồng hoặc đổi hướng qua bộ nhớ chia sẻ.',
  },
  'ch06/6.2': {
    title: 'Che độ trễ bộ nhớ',
    lede: 'Giải thích vì sao DRAM cần nhiều yêu cầu đồng thời qua kênh và bank, và vì sao mức chiếm dụng giúp cả băng thông lẫn độ trễ.',
  },
  'ch06/6.3': {
    title: 'Đọc và ghi vectơ',
    lede: 'Di chuyển 16 byte mỗi lệnh với biên và căn chỉnh đúng, rồi xác định khi nào cách đó có lợi.',
  },
  'ch06/6.4': {
    title: 'Xung đột bank trong bộ nhớ chia sẻ',
    lede: 'Tính bank mà mỗi lane truy cập theo bước nhảy hoặc hình dạng ô, rồi bỏ xung đột bằng một cột đệm.',
  },
  'ch06/6.5': {
    title: 'Tăng lượng việc mỗi luồng',
    lede: 'Xác định khi nào giao thêm việc cho mỗi luồng giảm chi phí và chọn hệ số đủ để thiết bị còn việc chạy.',
  },
  'ch06/6.6': {
    title: 'Trải vòng lặp',
    lede: 'Dự đoán tác động lên lệnh rẽ nhánh, thời gian chờ và nơi lưu mảng cục bộ.',
  },
  'ch06/6.7': {
    title: 'Đệm kép',
    lede: 'Luân phiên hai buffer để bỏ hàng rào bảo vệ phụ thuộc giả và kiểm tra kết quả không tranh chấp dữ liệu.',
  },
  'ch06/6.8': {
    title: 'Danh sách kỹ thuật tối ưu',
    lede: 'Từ nút thắt, tìm tối ưu phù hợp, chi phí phải trả và nơi sách dùng lại kỹ thuật.',
  },
  'ch06/6.9': {
    title: 'Chiến lược tối ưu',
    lede: 'Tìm nút thắt, áp dụng một thay đổi, đo lại và dùng roofline để quyết định khi nào dừng.',
  },
  'ch06/labs': {
    title: 'Bài thực hành',
    lede: 'Năm lab về gộp truy cập, xung đột bank, lệnh vectơ, tinh chỉnh lớp tuyến tính và kiểm tra đệm kép bằng trình phát hiện tranh chấp.',
  },
  'ch06/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn kiến thức cần nhớ, làm bài tập tình huống mới và tìm mục tương ứng với từng bài tập của sách.',
  },
  'ch07/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem tích chập liên quan thế nào đến kernel suy luận LLM, làm quen với bốn kernel của chương và ôn kiến thức từ Chương 3 đến 5.',
  },
  'ch07/7.1': {
    title: 'Kiến thức nền về tích chập',
    lede: 'Tính tay một đầu ra của tích chập một hoặc hai chiều, kể cả ở mép, rồi đối chiếu định nghĩa trong sách với PyTorch Conv2d.',
  },
  'ch07/7.2': {
    title: 'Kernel tích chập song song cơ bản',
    lede: 'Giao mỗi đầu ra cho một luồng, viết kernel có kiểm tra biên và dự đoán warp nào phân kỳ ở mép ảnh.',
  },
  'ch07/7.3': {
    title: 'Băng thông bộ nhớ',
    lede: 'Tính số phép toán trên mỗi byte theo mức lý tưởng và theo kernel thực tế. Dùng kích thước bộ lọc để xác định liệu tích chập có thể bị giới hạn bởi tính toán.',
  },
  'ch07/7.4': {
    title: 'Bộ nhớ hằng và cache',
    lede: 'Đặt bảng nhỏ chỉ đọc ở nơi mọi luồng có thể đọc hiệu quả trên CUDA, HIP và Metal. Phân biệt khi nào lượt đọc dùng chung và khi nào bị tuần tự hóa.',
  },
  'ch07/7.5': {
    title: 'Tích chập chia ô có vùng biên',
    lede: 'Tính kích thước ô đầu vào và đầu ra theo bộ lọc, viết kernel nạp rồi đồng bộ trước khi tính và dự đoán cường độ tính toán.',
  },
  'ch07/7.6': {
    title: 'Tích chập chia ô đọc vùng biên qua cache',
    lede: 'Chỉ giữ phần trong của ô trong bộ nhớ chia sẻ, đọc vùng biên qua cache và tìm lỗi trong đoạn mã in trong sách.',
  },
  'ch07/labs': {
    title: 'Bài thực hành',
    lede: 'Hai lab về ba cách lưu bộ lọc trong bộ nhớ hằng và tích chập chia ô có vùng biên. Đối chiếu số đo trên GPU với công thức.',
  },
  'ch07/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn kiến thức cần nhớ, làm bài kiểm tra tổng hợp và tìm lời giải, mã minh họa cùng các chỗ có thể sai trong PDF.',
  },
  'ch08/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem hai kỹ thuật tối ưu mà chương bổ sung, stencil xuất hiện ở đâu trong suy luận, và ôn bốn ý từ Chương 4 đến 7.',
  },
  'ch08/8.4': {
    title: 'Ô 3D và vành biên',
    lede: 'Tính lưu lượng bộ nhớ của kernel stencil 3D và xem vì sao ô lập phương bị giới hạn bởi số luồng, phần vành biên lớn và lượt nạp trải ra nhiều hàng.',
  },
  'ch08/8.5': {
    title: 'Tiến dọc trục z và dùng thanh ghi',
    lede: 'Cho một mặt phẳng luồng đi dọc z với ba mặt phẳng dữ liệu luân phiên. Phân tích hai hàng rào và tác động của việc chuyển các giá trị chỉ một luồng đọc vào thanh ghi.',
  },
  'ch08/labs': {
    title: 'Bài thực hành',
    lede: 'Viết stencil 3D cơ bản và bản chia ô bằng thanh ghi, kiểm thử trên các backend và đối chiếu mô hình với số đo GPU.',
  },
  'ch08/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, tìm phần tương ứng của từng bài tập, đối chiếu những chỗ PDF có thể in sai và xem lý do chương này không có mốc dự án.',
  },
  'ch09/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem vì sao nhiều luồng phải ghi chung đầu ra, phân tích ví dụ một dòng trong MLX và ôn kiến thức từ Chương 4 đến 6.',
  },
  'ch09/9.1': {
    title: 'Histogram tính gì?',
    lede: 'Ánh xạ giá trị vào ô đếm, xem ảnh như mảng byte phẳng và đọc chiều cao mỗi cột như số luồng sẽ cùng cập nhật ô đó.',
  },
  'ch09/9.2': {
    title: 'Phép toán nguyên tử và kernel histogram cơ bản',
    lede: 'Thay đổi thứ tự chạy luồng để thấy một lượt cập nhật bị mất, rồi dùng cuda::atomic_ref hoặc API tương ứng trên HIP và Metal với phạm vi và thứ tự bộ nhớ phù hợp.',
  },
  'ch09/9.3': {
    title: 'Độ trễ và thông lượng của phép nguyên tử',
    lede: 'Ước lượng số lượt cập nhật nguyên tử mỗi giây tại một địa chỉ và dự đoán mức chậm của kernel cơ bản khi dữ liệu phân bố lệch.',
  },
  'ch09/9.4': {
    title: 'Dùng bản sao riêng theo khối',
    lede: 'Cho mỗi khối một histogram riêng, gộp với đúng phạm vi, tìm lỗi đồng bộ và xác định khi nào bản sao vừa bộ nhớ trên chip, kể cả khi đếm cả từ vựng.',
  },
  'ch09/9.5': {
    title: 'Giao thêm việc cho mỗi luồng',
    lede: 'Cho một luồng xử lý nhiều pixel và vẫn gộp lượt nạp. Đếm số bản sao riêng và lượt gộp có thể giảm.',
  },
  'ch09/9.6': {
    title: 'Dùng bản sao riêng theo luồng',
    lede: 'Gộp dãy liên tiếp cùng giá trị trong thanh ghi rồi dự đoán dạng dữ liệu và cách chia việc có lợi.',
  },
  'ch09/labs': {
    title: 'Bài thực hành',
    lede: 'Dùng bản sao riêng trong bộ nhớ chia sẻ và đo tác động của phân bố lệch, đếm token để phạt lặp, rồi thử tìm tranh chấp trong hai kernel nếu muốn.',
  },
  'ch09/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, tìm lời giải từng bài tập, đối chiếu những chỗ PDF có thể in sai và xem bước tiếp theo của dự án.',
  },
  'ch10/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem phép rút gọn dùng ở đâu trong softmax, tìm logit lớn nhất và argmax. Ôn kiến thức cần từ Chương 4 đến 9.',
  },
  'ch10/10.1': {
    title: 'Kiến thức nền về phép rút gọn',
    lede: 'Viết phép rút gọn thành một vòng lặp với phép toán hai ngôi và phần tử đơn vị. Chọn giá trị khởi tạo đúng với miền dữ liệu.',
  },
  'ch10/10.2': {
    title: 'Cây rút gọn',
    lede: 'Vẽ cây của phép rút gọn song song, tính tổng số phép và độ dài đường tới hạn, rồi xác định khi nào cây cho cùng kết quả với vòng lặp.',
  },
  'ch10/10.3': {
    title: 'Kernel rút gọn cơ bản',
    lede: 'Ánh xạ cây rút gọn vào một khối luồng, chạy từng bước tính tại chỗ và giải thích hàng rào bảo đảm điều gì.',
  },
  'ch10/10.4': {
    title: 'Giảm phân kỳ điều khiển',
    lede: 'Đếm warp phân kỳ và đo mức sử dụng tài nguyên của phép rút gọn. Sửa ba dòng để giảm phân kỳ và cải thiện mức sử dụng.',
  },
  'ch10/10.5': {
    title: 'Giảm phân tán khi truy cập bộ nhớ',
    lede: 'Tính số yêu cầu bộ nhớ của mỗi kernel từ các địa chỉ mà warp chạm vào, rồi xem vì sao kernel giảm phân kỳ gộp được truy cập.',
  },
  'ch10/10.6': {
    title: 'Giảm truy cập bộ nhớ toàn cục',
    lede: 'Chuyển cây vào bộ nhớ chia sẻ, đặt hàng rào đúng chỗ và đếm lưu lượng toàn cục còn lại.',
  },
  'ch10/10.7': {
    title: 'Giảm chi phí đồng bộ bằng phép toán cấp warp',
    lede: 'Dùng shuffle để trao đổi giá trị giữa các làn, viết phép rút gọn warp không cần bộ nhớ chia sẻ hay hàng rào, rồi biên dịch cho CUDA, HIP và Metal.',
  },
  'ch10/10.8': {
    title: 'Rút gọn trên các warp qua hai giai đoạn',
    lede: 'Rút gọn từng warp trong thanh ghi, chuyển kết quả đúng một lần qua bộ nhớ chia sẻ và giải thích vì sao cách dùng nhiều làn rảnh hơn vẫn có thể nhanh hơn.',
  },
  'ch10/10.9': {
    title: 'Rút gọn đầu vào có độ dài bất kỳ',
    lede: 'Dùng nhiều khối cho đầu vào có độ dài bất kỳ, gộp bằng phép nguyên tử và quyết định khi nào nên dùng lượt chạy thứ hai.',
  },
  'ch10/10.10': {
    title: 'Giao thêm việc cho mỗi luồng để giảm chi phí phụ',
    lede: 'Chọn hệ số theo đầu vào và thiết bị, rồi xem vì sao phương án tốt giữ lại vừa đủ khối để sử dụng hết phần cứng.',
  },
  'ch10/labs': {
    title: 'Bài thực hành',
    lede: 'Viết và đo ba cách tính tổng trên GPU của bạn, tìm lỗi trong phép rút gọn và hoàn thành cột mốc M4 với softmax và argmax trên logit.',
  },
  'ch10/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, tìm lời giải từng bài tập, đối chiếu những chỗ PDF có thể in sai và xem tiến độ cột mốc M4.',
  },
  'ch11/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Tìm hiểu vai trò của scan trong suy luận, xem các kernel sẽ xây dựng và ôn lại kiến thức từ Chương 4 đến 10.',
  },
  'ch11/11.1': {
    title: 'Khái niệm cơ bản',
    lede: 'Tính scan có và không gồm phần tử hiện tại, chuyển đổi giữa hai dạng và xác định cách giữ token làm tổng vượt ngưỡng p.',
  },
  'ch11/11.2': {
    title: 'Quét song song bằng thuật toán Kogge–Stone',
    lede: 'Theo dõi các bước nhảy nhân đôi, viết kernel quét cấp khối và tìm tranh chấp dữ liệu mà hàng rào thứ hai ngăn chặn.',
  },
  'ch11/11.3': {
    title: 'Dùng hai bộ đệm để giảm đồng bộ',
    lede: 'Phân biệt phụ thuộc thật và giả, loại bỏ phụ thuộc giả bằng hai bộ đệm và xác định bộ đệm chứa kết quả.',
  },
  'ch11/11.4': {
    title: 'Dùng lệnh cấp warp để giảm đồng bộ',
    lede: 'Dùng shuffle để quét một warp, ghép các warp thành phép quét cấp khối với hai hàng rào và xử lý khác biệt giữa CUDA, HIP và Metal.',
  },
  'ch11/11.5': {
    title: 'Hiệu quả về khối lượng công việc',
    lede: 'Đếm phép cộng và số bước của scan nối tiếp, Kogge–Stone và Brent–Kung, rồi dự đoán khi nào cách song song chậm hơn.',
  },
  'ch11/11.6': {
    title: 'Gộp việc để nâng hiệu quả',
    lede: 'Giao mỗi luồng một đoạn để quét nối tiếp, giữ lượt nạp và ghi hợp nhất, rồi đếm phần việc được tiết kiệm.',
  },
  'ch11/11.7': {
    title: 'Chia ô trong thanh ghi để giảm độ trễ bộ nhớ dùng chung',
    lede: 'Giữ đoạn của mỗi luồng trong thanh ghi, dùng bộ nhớ dùng chung để hợp nhất truy cập và tránh xung đột bank do bước nhảy.',
  },
  'ch11/11.8': {
    title: 'Băng thông bộ nhớ',
    lede: 'Tính số phép toán trên mỗi byte, từ băng thông đo được suy ra trần phần tử mỗi giây và đánh giá kernel theo mốc 80%.',
  },
  'ch11/11.9': {
    title: 'Ghép các đoạn theo khối để quét toàn bộ đầu vào',
    lede: 'Ghép kết quả của các khối để quét đầu vào có độ dài bất kỳ, đếm số byte mỗi phần tử và xác định backend nào bảo đảm kernel một lượt chạy an toàn.',
  },
  'ch11/11.10': {
    title: 'Quét song song bằng thuật toán Brent–Kung',
    lede: 'Theo dõi lượt quét lên và quét xuống, đếm 2N − 2 − log₂N phép cộng và giải thích vì sao Kogge–Stone vẫn có lợi trong một warp.',
  },
  'ch11/labs': {
    title: 'Bài thực hành',
    lede: 'Đo ba cách quét trong khối, so gộp việc với băng thông sao chép, tìm tranh chấp dữ liệu, quét độ dài bất kỳ theo tầng hoặc một lượt trên CUDA, và xây dựng mặt nạ top-p của mốc M5.',
  },
  'ch11/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, tìm lời giải từng bài, đối chiếu các chỗ PDF có vẻ in sai và xem phần đóng góp vào mốc M5.',
  },
  'ch12/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem bước nén danh sách trong bộ lấy mẫu LLM, lý do các framework tránh bước này và ôn kiến thức từ Chương 4, 6, 9, 10 và 11.',
  },
  'ch12/12.1': {
    title: 'Khái niệm cơ bản',
    lede: 'Xác định kết quả phép lọc cần tạo và khi nào phải giữ thứ tự đầu vào hoặc có thể làm tại chỗ.',
  },
  'ch12/12.2': {
    title: 'Phép lọc song song không ổn định đơn giản',
    lede: 'Viết phép lọc với một phép nguyên tử cho mỗi khóa giữ lại, giải thích vì sao thứ tự đầu ra thay đổi và ước lượng số phép nguyên tử dồn vào một bộ đếm.',
  },
  'ch12/12.3': {
    title: 'Gộp các phép nguyên tử bằng lệnh cấp warp',
    lede: 'Cấp vị trí đầu ra cho mọi làn đạt điều kiện bằng một lượt biểu quyết, một phép đếm bit 1 và một phép nguyên tử mỗi warp, trên CUDA, HIP và Metal.',
  },
  'ch12/12.4': {
    title: 'Tách dữ liệu riêng cho từng khối',
    lede: 'Cho mỗi khối một danh sách và bộ đếm riêng trong bộ nhớ dùng chung, đặt ba hàng rào rồi ghi các phần tử giữ lại bằng một phép nguyên tử và các lượt ghi hợp nhất.',
  },
  'ch12/12.5': {
    title: 'Phép lọc song song ổn định đơn giản',
    lede: 'Quét loại trừ các cờ giữ để tính vị trí đầu ra, tính các vị trí của một khối bằng biểu quyết warp và giải thích vì sao phép lọc ổn định cần giữ thứ tự.',
  },
  'ch12/12.6': {
    title: 'Hợp nhất truy cập bằng bộ nhớ dùng chung và gộp việc',
    lede: 'Đưa các phần tử giữ lại qua bộ nhớ dùng chung để các luồng kề nhau ghi vị trí liền nhau. Chọn hệ số gộp việc dựa trên độ dài đoạn, số lệnh ghi và chi phí quét.',
  },
  'ch12/12.7': {
    title: 'Phép lọc ổn định tại chỗ',
    lede: 'Xác định thứ tự cần cho lọc tại chỗ, xem vì sao phép quét một lượt đáp ứng thứ tự đó trên CUDA và chọn thiết kế có bảo đảm trên HIP và Metal.',
  },
  'ch12/12.8': {
    title: 'Các mẫu liên quan',
    lede: 'Nhận ra xóa trùng và xóa hoặc chèn hàng, cột là di chuyển dữ liệu một chiều. Tính vị trí trực tiếp khi chỉ số quyết định và xác định thứ tự làm tại chỗ.',
  },
  'ch12/labs': {
    title: 'Bài thực hành',
    lede: 'Đo ba cách lọc không ổn định qua nhiều tỷ lệ giữ, tìm lỗi, lọc ổn định bằng quét, nén danh sách ứng viên của mốc M5 và thử lọc tại chỗ một lượt.',
  },
  'ch12/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, tìm lời giải từng bài, đối chiếu những chỗ PDF có thể in sai và xem phần đóng góp vào mốc M5.',
  },
  'ch13/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Giải thích vì sao khi trộn, luồng phải tìm đầu vào dựa trên các giá trị, rồi ôn kiến thức cần dùng từ Chương 2, 5 và 6.',
  },
  'ch13/13.3': {
    title: 'Co-rank: chia đầu ra, tìm đầu vào',
    lede: 'Tìm nhị phân vị trí bắt đầu của mỗi dải đầu ra trong hai dãy nguồn, chia đều phép trộn cho các luồng và tính phần lợi cùng phần lãng phí khi đưa dữ liệu vào bộ nhớ dùng chung.',
  },
  'ch13/labs': {
    title: 'Bài thực hành',
    lede: 'Trộn hai dãy cặp khóa–giá trị đã sắp bằng co-rank, đọc trực tiếp rồi thử đọc qua bộ nhớ dùng chung. Dùng std::merge để kiểm tra tính ổn định trên các nền tảng.',
  },
  'ch13/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, tìm nơi thực hành bốn bài tập, đối chiếu các chỗ PDF có thể sai và xem chương này gắn với dự án thế nào.',
  },
  'ch14/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem sắp xếp nằm ở đâu trong bộ lấy mẫu top-p, vì sao top-k không cần sắp toàn bộ và ôn kiến thức cần dùng từ Chương 4, 6 và 10 đến 13.',
  },
  'ch14/14.1': {
    title: 'Kiến thức nền',
    lede: 'Xác định kết quả sắp xếp phải bảo đảm gì, khi nào cần giữ thứ tự các khóa bằng nhau và cách sắp xếp theo hàng bằng hai lượt ổn định.',
  },
  'ch14/14.2': {
    title: 'Sắp xếp chẵn–lẻ song song',
    lede: 'Chạy từng bước sắp xếp chẵn–lẻ giữa các luồng, giải thích vì sao các cặp không chồng nhau, dừng đúng lúc và đặt cờ mà không gây tranh chấp dữ liệu.',
  },
  'ch14/14.3': {
    title: 'Sắp xếp trộn song song',
    lede: 'Theo dõi cây trộn qua từng tầng và chia các khối của một lưới cho các phép trộn.',
  },
  'ch14/14.4': {
    title: 'Radix sort',
    lede: 'Chạy radix sort từ chữ số thấp nhất qua từng lượt, giải thích vì sao mỗi lượt cần ổn định và chuyển logit dấu phẩy động thành khóa để sắp đúng thứ tự giảm dần.',
  },
  'ch14/14.5': {
    title: 'Radix sort song song',
    lede: 'Tính vị trí đích của mỗi khóa trong một lượt radix bằng một phép quét loại trừ, rồi tách lượt dùng một kernel trong sách thành các kernel chạy trên mọi nền tảng.',
  },
  'ch14/14.6': {
    title: 'Tối ưu để hợp nhất truy cập bộ nhớ',
    lede: 'Đếm số dải truy cập bộ nhớ khi ghi theo vị trí đích trong lượt radix, rồi giảm số dải bằng sắp xếp cục bộ trong bộ nhớ dùng chung và quét bảng kích thước các nhóm.',
  },
  'ch14/14.7': {
    title: 'Chọn cơ số',
    lede: 'Chọn số bit mỗi chữ số bằng cách cân đối số lượt, số nhóm, khả năng hợp nhất truy cập và kích thước bảng cần quét.',
  },
  'ch14/14.8': {
    title: 'Gộp việc theo luồng để hợp nhất truy cập',
    lede: 'Chọn số khóa mỗi luồng sắp xếp, tính lợi ích về kích thước nhóm và kích thước bảng, cùng phần bộ nhớ dùng chung phải dùng thêm.',
  },
  'ch14/14.9': {
    title: 'Các cách sắp xếp song song khác',
    lede: 'Phân biệt mạng sắp xếp, sắp xếp lấy mẫu và radix sort từ chữ số cao nhất. Chọn hàm thư viện cho nền tảng của bạn và giải thích vì sao top-k chỉ cần phép chọn.',
  },
  'ch14/labs': {
    title: 'Bài thực hành',
    lede: 'Chạy ba lab trên GPU của bạn: sắp xếp chẵn–lẻ và radix một bit, radix nhiều bit có sắp xếp cục bộ để đo với std::stable_sort, và sắp ứng viên theo từng hàng cho mốc M5.',
  },
  'ch14/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, tìm nơi giải từng bài, đối chiếu các chỗ PDF có thể sai và xem tiến độ mốc M5.',
  },
  'ch15/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Đo xem kernel ở Chương 5 đạt bao nhiêu phần trăm tốc độ của thư viện trên thiết bị của bạn và ôn những kiến thức cần dùng trong chương này.',
  },
  'ch15/15.1': {
    title: 'Kiến thức nền về GEMM và bố cục ma trận',
    lede: 'Biểu diễn lớp tuyến tính hoặc phép nhân trong attention dưới dạng GEMM như trong sách, rồi gọi thư viện với dữ liệu lưu theo cột hoặc theo hàng.',
  },
  'ch15/15.2': {
    title: 'Phân tích tái sử dụng dữ liệu',
    lede: 'Tính cường độ tính toán cho ô đầu ra bất kỳ và giải thích vì sao tăng chiều sâu của ô không làm tăng tỷ lệ này, cũng như vì sao khi batch bằng 1, tỷ lệ này đạt trần.',
  },
  'ch15/15.3': {
    title: 'Ô lớn hơn nhờ gộp việc theo luồng',
    lede: 'Viết kernel ô 128 × 128, xác định mỗi luồng tính đầu ra nào, nạp phần tử nào và cần làm gì để giữ vùng kết quả trong thanh ghi.',
  },
  'ch15/15.4': {
    title: 'Chia ô đầu vào trong thanh ghi',
    lede: 'Đổi thứ tự các vòng lặp trong cùng để mỗi luồng chỉ đọc mỗi giá trị từ bộ nhớ dùng chung một lần, rồi tính số lượt đọc tiết kiệm được.',
  },
  'ch15/15.5': {
    title: 'Hợp nhất thao tác ghi ô đầu ra',
    lede: 'Ánh xạ lại các luồng vào bốn ô con 4 × 4 để hợp nhất các lệnh ghi vectơ của warp rộng 32 và 64 lane.',
  },
  'ch15/15.6': {
    title: 'Loại bỏ xung đột bank',
    lede: 'Tìm xung đột bank khi đọc một dải với kích thước dẫn bất kỳ và chọn phần đệm để loại bỏ xung đột.',
  },
  'ch15/15.7': {
    title: 'Độ chiếm dụng',
    lede: 'Tính lượng thanh ghi và bộ nhớ dùng chung cho một hình dạng ô, rồi giải thích vì sao kernel chủ động chạy với độ chiếm dụng thấp.',
  },
  'ch15/15.8': {
    title: 'Tạo đường ống bằng phần mềm',
    lede: 'Dùng bộ đệm kép và tạo đường ống cho vòng lặp xử lý ô với một điểm đồng bộ. Dự đoán khi nào việc nạp song song với tính toán giúp tăng tốc.',
  },
  'ch15/15.9': {
    title: 'Phần mềm và phần cứng chuyên dụng',
    lede: 'Xem lợi ích của lõi tensor, sao chép bất đồng bộ và thư viện của nhà cung cấp, các tính năng có trên mỗi nền tảng và chênh lệch tốc độ giữa kernel của bạn với thư viện.',
  },
  'ch15/labs': {
    title: 'Bài thực hành',
    lede: 'Hoàn thành mốc M3 qua bảy lab, đo từng bước so với Lab 5.3 và thư viện trên thiết bị của bạn, rồi tìm ba lỗi trong kernel.',
  },
  'ch15/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn kiến thức cần ghi nhớ, trả lời các câu hỏi tổng hợp, xem bài giải và đính chính của sách, rồi kiểm tra tiến độ mốc M3.',
  },
  'ch16/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Giải thích mặt sóng là gì và vì sao truy hồi dọc một dãy cần đến nó. Ôn lại các kiến thức từ Chương 2, 4, 5, 6 và 11.',
  },
  'ch16/16.3': {
    title: 'Mặt sóng và quan hệ phụ thuộc',
    lede: 'Đánh số các ô theo bước sớm nhất có thể chạy, giải thích vì sao Floyd-Warshall cập nhật được ngay trong bảng và chọn mức đồng bộ ít tốn kém nhất mà vẫn đủ cho các phụ thuộc.',
  },
  'ch16/16.6': {
    title: 'Chia ô và biến đổi trượt',
    lede: 'Ánh xạ khối vào ô chia, luồng vào phần tử theo đường chéo phụ, rồi biến đổi trượt ô để mọi luồng có việc ở mỗi bước. Tính cái giá về số lượt khởi chạy, mức song song và số bank bộ nhớ dùng chung.',
  },
  'ch16/labs': {
    title: 'Bài thực hành',
    lede: 'Điền bảng quy hoạch động bằng ô vuông và ô sau biến đổi trượt, kiểm tra từng phần tử với kết quả trên CPU và đo ảnh hưởng của số lượt khởi chạy, phần đệm và độ rộng ô trên GPU của bạn.',
  },
  'ch16/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn kiến thức cả chương, tìm nơi giải các bài tập, đối chiếu lỗi có thể có trong bản PDF và xem vì sao chương này không có mốc dự án.',
  },
  'ch17/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Tìm hiểu phép nhân ma trận thưa với vectơ, tính khi nào dạng thưa đọc ít byte hơn dạng đặc và ôn kiến thức từ Chương 4, 6, 9, 11 cùng Phụ lục A.',
  },
  'ch17/17.2': {
    title: 'Định dạng quyết định cách viết kernel',
    lede: 'Đổi một ma trận nhỏ sang COO, CSR, ELL và CSC. Với từng định dạng, xác định cách giao việc cho luồng, khi nào cần phép nguyên tử, lượt nạp nào hợp nhất và warp nào phân kỳ.',
  },
  'ch17/17.5': {
    title: 'Tạo bố cục đều bằng đệm, tách phần dư và sắp xếp',
    lede: 'Cân nhắc chi phí đệm trong ELL và phân kỳ trong CSR khi độ dài hàng khác nhau. Chọn cách chia hỗn hợp hoặc sắp xếp, tính khi nào tiền xử lý có lợi và nhận ra các kỹ thuật đó khi định tuyến đến chuyên gia.',
  },
  'ch17/labs': {
    title: 'Bài thực hành',
    lede: 'Viết CSR và ELL SpMV, kiểm thử với bản tham chiếu CPU, rồi dự đoán và đo trên các ma trận có độ dài hàng đồng đều, phân tán, đã sắp xếp hoặc bị lệch, kèm cách chia hỗn hợp.',
  },
  'ch17/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn kiến thức cả chương, tìm nơi giải năm bài tập của sách, đối chiếu các điểm bản PDF có thể sai và xem vì sao chương này không có mốc dự án.',
  },
  'ch18/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Đọc đồ thị lưu theo CSR, CSC hoặc COO, tự tính mức trong tìm kiếm theo chiều rộng và ôn kiến thức cần từ Chương 4, 9, 11, 12 và 17.',
  },
  'ch18/18.3': {
    title: 'Duyệt theo đỉnh, cạnh hoặc tập đỉnh biên',
    lede: 'Chạy một mức BFS bằng bốn cách trên bốn đồ thị nhỏ. Đếm công việc của từng cách và dùng compare-and-swap trên CUDA, HIP và Metal để mỗi đỉnh chỉ vào tập đỉnh biên kế tiếp một lần.',
  },
  'ch18/18.6': {
    title: 'Hàng đợi riêng và một lượt khởi chạy cho mọi mức',
    lede: 'Gom các đỉnh của từng block trong bộ nhớ dùng chung, xử lý khi hàng đợi đầy và công bố bằng một phép nguyên tử toàn cục. Sửa dòng mã có tranh chấp dữ liệu và so sánh cách chạy mọi mức trên CUDA, HIP và Metal.',
  },
  'ch18/labs': {
    title: 'Bài thực hành',
    lede: 'Viết BFS theo tập đỉnh biên với hàng đợi riêng, đối chiếu kết quả với CPU và chạy bộ phát hiện tranh chấp dữ liệu. Đo chi phí khởi chạy mỗi mức và thử bản khởi chạy một lần trên CUDA hoặc HIP.',
  },
  'ch18/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn kiến thức cả chương, xem lời giải ba bài tập, đối chiếu lỗi có thể có trong bản PDF và xem vì sao chương này không có mốc dự án.',
  },
  'ch19/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem vai trò của tích chập trong suy luận LLM, cách viết lại lớp thành GEMM và ôn kiến thức cần từ Chương 3, 5, 7 và 15.',
  },
  'ch19/19.1': {
    title: 'Mạng nơ-ron tích chập',
    lede: 'Tự tính từng đầu ra của lớp từ các bản đồ đầu vào và tập bộ lọc, rồi xác định kích thước X, F và Y khi có hoặc không có chiều lô.',
  },
  'ch19/19.2': {
    title: 'Kernel CUDA cho lớp tích chập',
    lede: 'Ánh xạ lưới 3D lên các mẫu, bản đồ đầu ra và ô, viết kernel trực tiếp có kiểm tra biên và giải thích vì sao nó khó tái sử dụng một ô đầu vào giữa các bản đồ đầu ra.',
  },
  'ch19/19.3': {
    title: 'Biểu diễn lớp tích chập bằng GEMM',
    lede: 'Dựng ma trận đầu vào đã trải, tính chi phí, lần một phần tử về đầu vào theo Công thức 19.5 và đọc kernel chia ô xử lý mà không lưu ma trận ấy.',
  },
  'ch19/19.4': {
    title: 'Thư viện cuDNN',
    lede: 'Mô tả phép tích chập cho cuDNN, MIOpen và framework Apple, đối chiếu các tên gọi với sách và xác định phần thư viện quyết định.',
  },
  'ch19/labs': {
    title: 'Bài thực hành',
    lede: 'Dự đoán rồi đo lớp tích chập tính trực tiếp và tính bằng trải đầu vào kết hợp GEMM của dự án trên năm kích thước lớp, gồm tích chập theo điểm và LeNet C3 với lô 64.',
  },
  'ch19/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn kiến thức cả chương, xem lời giải các bài tập, đối chiếu lỗi có thể có trong bản PDF và xem cách lab tái sử dụng GEMM của dự án.',
  },
  'ch20/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem các mốc được ghép thành attention, rồi ôn phép thu gọn, cách tính cường độ và bố trí dữ liệu cần dùng.',
  },
  'ch20/20.1': {
    title: 'Kiến trúc Transformer',
    lede: 'Đối chiếu mỗi khối của lớp giải mã với kernel và phân tích lượng phép tính khi ngữ cảnh dài lên.',
  },
  'ch20/20.2': {
    title: 'Attention nhiều head',
    lede: 'Xác định kích thước từng ma trận trong một head attention nhân quả, tác dụng của mặt nạ và lý do softmax trừ giá trị lớn nhất của hàng.',
  },
  'ch20/20.3': {
    title: 'Triển khai attention bằng CUDA',
    lede: 'Viết kernel mặt nạ nhân quả và softmax với mỗi hàng một khối, phân tích các hàng rào và đếm lượng dữ liệu S và P đi qua bộ nhớ toàn cục.',
  },
  'ch20/20.4': {
    title: 'Bộ nhớ đệm KV',
    lede: 'Dự đoán phần tử thay đổi khi thêm một token và phân tích chi phí của phép nhân ma trận với vectơ trong giải mã và GEMM trong prefill.',
  },
  'ch20/20.5': {
    title: 'FlashAttention',
    lede: 'Gộp softmax theo ô lát bằng giá trị lớn nhất và mẫu số đang tích lũy. Viết một kernel truyền xuôi, kiểm tra hàng rào, sửa các lỗi trong bản in và đối chiếu HIP, Metal.',
  },
  'ch20/20.6': {
    title: 'Cường độ tính toán và dung lượng KV cache',
    lede: 'Tính dung lượng KV cache theo mô hình, số mẫu và độ chính xác. Phân tích vì sao gom lô tăng cường độ của các phép chiếu trong khi attention lúc giải mã giữ nguyên.',
  },
  'ch20/20.7': {
    title: 'Giảm bộ nhớ cho attention',
    lede: 'So sánh MHA, GQA, MQA và MLA theo dung lượng cache và cường độ giải mã. Xem cách phân trang giảm bộ nhớ dự trữ chưa dùng.',
  },
  'ch20/labs': {
    title: 'Bài thực hành',
    lede: 'Năm lab xây các mốc M6 và M7, tìm lỗi tranh chấp trong kernel flash và đối chiếu phép đo giải mã với công thức cường độ tính toán.',
  },
  'ch20/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn kiến thức cả chương, xem bài tập và đính chính của sách, rồi đối chiếu các mốc M6 và M7.',
  },
  'ch21/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Nắm bốn quyết định về phép tính mọi cặp và ôn truy cập gộp, bộ nhớ hằng, atomic, giao nhiều phần tử mỗi luồng và phân kỳ.',
  },
  'ch21/21.2': {
    title: 'Ai ghi ở đâu: scatter, gather và giao nhiều đầu ra mỗi luồng',
    lede: 'Chọn gather để bỏ atomic, giao nhiều đầu ra cho mỗi luồng để tái sử dụng dữ liệu đã nạp và gán đầu ra để mỗi lệnh ghi truy cập gộp.',
  },
  'ch21/21.5': {
    title: 'Chia ô theo bán kính cắt',
    lede: 'Giới hạn phép tính theo bán kính, chia đầu vào thành ô, tính trước danh sách ô lân cận cho mỗi khối và xử lý riêng phần vượt sức chứa.',
  },
  'ch21/labs': {
    title: 'Bài thực hành',
    lede: 'Viết kernel scatter, gather và bản giao nhiều điểm lưới cho mỗi luồng. Kiểm thử trên các backend và đưa ra hai dự đoán trước khi đo trên GPU.',
  },
  'ch21/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, đối chiếu năm bài tập, xem các chỗ có thể sai trong PDF và lý do chương này không có mốc dự án.',
  },
  'ch22/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Nắm các quyết định thiết kế mà chương bàn tới và ôn kiến thức từ những chương trước.',
  },
  'ch22/22.1': {
    title: 'Chọn thuật toán',
    lede: 'So các thuật toán theo số bước, mức song song, tính tổng quát và độ chính xác trên phần cứng bạn dùng.',
  },
  'ch22/22.2': {
    title: 'Phân rã bài toán',
    lede: 'Quyết định mỗi luồng phụ trách đầu ra hay đầu vào bằng cách xét luồng nào ghi, nơi nào xung đột và khi nào cần atomic.',
  },
  'ch22/22.3': {
    title: 'Cấp ứng dụng: định luật Amdahl',
    lede: 'Tính mức tăng tốc cả ứng dụng khi một số mô-đun chạy trên GPU, có hoặc không có chồng lấp.',
  },
  'ch22/22.4': {
    title: 'Phát biểu bài toán',
    lede: 'Xem khi nào đổi cách đặt bài toán hiệu quả hơn tiếp tục tối ưu kernel và cách mới có chi phí gì.',
  },
  'ch22/22.5': {
    title: 'Gom lô: độ trễ và thông lượng',
    lede: 'Dự đoán bước giải mã vượt giới hạn băng thông ở kích thước lô nào và người dùng chờ thêm bao lâu khi tăng thông lượng.',
  },
  'ch22/labs': {
    title: 'Bài thực hành',
    lede: 'So hai cách phân rã tích ma trận–vectơ lúc giải mã rồi đo hiệu ứng gom lô ở mốc M8.',
  },
  'ch22/wrap': {
    title: 'Tóm tắt',
    lede: 'Ôn cả chương, xem các chỗ có thể sai trong PDF và đối chiếu tiến độ mốc M8.',
  },
  'ch23/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem phần nào thực hành được trên một GPU, theo dõi stencil chia dải hàng và ôn kiến thức cần dùng từ các chương trước.',
  },
  'ch23/23.3': {
    title: 'Stream, sao chép bất đồng bộ và bộ nhớ ghim',
    lede: 'Chia việc nạp dữ liệu, tính và ghi về theo stream để chồng lấp với kernel. Dự đoán thời gian và giải thích vì sao buffer host phải được ghim.',
  },
  'ch23/23.4': {
    title: 'Event, độ ưu tiên và các điểm chờ',
    lede: 'Dùng event đặt thứ tự giữa các stream, xem độ ưu tiên ảnh hưởng gì và đối chiếu điểm chờ trong MPI, NCCL và NVSHMEM.',
  },
  'ch23/labs': {
    title: 'Bài thực hành',
    lede: 'Chia việc sao chép và tính toán theo stream rồi so số đo với dự đoán. Trên Mac, dùng nhiều buffer để CPU chuẩn bị đoạn tiếp theo trong lúc GPU tính.',
  },
  'ch23/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn cả chương, tra nơi giải từng bài trong sách, đọc các đính chính và các nhận định theo thời điểm.',
  },
  'ch24/start': {
    title: 'Mục tiêu của sách và bảng số liệu cuối',
    lede: 'Xếp các chương theo ba bước học, đối chiếu phép tính của bảng cuối sách và dùng bảng để phân tích giới hạn của kernel.',
  },
  'ch24/wrap': {
    title: 'Tóm tắt và bước tiếp theo',
    lede: 'Ôn ba cách suy luận từ chương cuối, áp dụng vào số liệu mới và chọn mô-đun phù hợp với mục tiêu học tiếp.',
  },
  'appA/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xác định nơi làm tròn xuất hiện trong một bước suy luận, xem cách chọn bộ tích lũy và ôn kiến thức từ Chương 5, 10 và 20.',
  },
  'appA/A.1': {
    title: 'Biểu diễn dữ liệu dấu phẩy động',
    lede: 'Đổi mẫu bit của FP32, FP16, BF16 và các định dạng minh họa thành giá trị rồi đổi ngược, đồng thời giải thích vai trò của từng trường.',
  },
  'appA/A.2': {
    title: 'Các số biểu diễn được',
    lede: 'Vẽ các giá trị của một định dạng nhỏ, xem khoảng cách giữa chúng và ước lượng sai số làm tròn ở bất kỳ vị trí nào.',
  },
  'appA/A.3': {
    title: 'Độ chính xác và các mẫu bit đặc biệt trong IEEE',
    lede: 'Phân loại số 0, số dưới chuẩn, số chuẩn, vô cực và NaN. Dự đoán phép toán sinh vô cực hoặc NaN và tránh chúng trong softmax.',
  },
  'appA/A.4': {
    title: 'Sai số tính toán và làm tròn',
    lede: 'Theo dõi từng bước căn chỉnh và làm tròn của phép cộng, đo sai số bằng ULP với từng chế độ và xác định phép toán nào làm tròn đúng trên GPU.',
  },
  'appA/A.5': {
    title: 'Định dạng độ chính xác thấp',
    lede: 'Giải mã giá trị FP8 và FP4, lượng tử hóa một khối với hệ số tỉ lệ chung và tính lợi ích của ít bit hơn khi giải mã bị giới hạn bởi băng thông.',
  },
  'appA/A.6': {
    title: 'Ảnh hưởng của thuật toán',
    lede: 'Dự đoán ảnh hưởng của thứ tự cộng và độ rộng bộ tích lũy, rồi chọn cộng theo thứ tự đã sắp xếp, theo cặp hoặc có bù cho phép giảm.',
  },
  'appA/A.7': {
    title: 'Giải hệ tuyến tính và tính ổn định số',
    lede: 'Chạy từng bước khử Gauss với một luồng mỗi hàng và các hàng rào. Quan sát pivot bằng 0 hoặc rất nhỏ và giải thích chi phí chọn pivot.',
  },
  'appA/labs': {
    title: 'Bài thực hành',
    lede: 'Đo ảnh hưởng của thứ tự cộng, độ rộng bộ tích lũy và phép bù trên GPU, rồi so chi phí thời gian để đạt độ đúng cao hơn.',
  },
  'appA/wrap': {
    title: 'Tóm tắt và bài tập',
    lede: 'Ôn các yếu tố chi phối kết quả dấu phẩy động, tra bài tập và đính chính, rồi áp dụng cách chọn bộ tích lũy sang mô-đun X2.',
  },
  'appC/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Giải thích vì sao mô hình sao chép mọi thứ ở chương 2 có giới hạn, xem các giai đoạn bộ nhớ CUDA trên một bản đồ và ôn kiến thức cần dùng.',
  },
  'appC/C.1': {
    title: 'Không gian địa chỉ chung trên thiết bị',
    lede: 'Viết một hàm phụ trợ CUDA và HIP nhận con trỏ chung vào bộ nhớ chia sẻ hoặc toàn cục, rồi xem Metal cần nạp chồng theo không gian địa chỉ ra sao.',
  },
  'appC/C.2': {
    title: 'Truy cập bộ nhớ máy chủ không cần sao chép',
    lede: 'Ước lượng chi phí đọc trực tiếp qua kết nối CPU–GPU và quyết định khi nào một kernel giới hạn bởi bộ nhớ nên sao chép dữ liệu trước.',
  },
  'appC/C.3': {
    title: 'Không gian địa chỉ ảo hợp nhất',
    lede: 'Dùng giá trị con trỏ để nhận biết bộ nhớ nằm ở đâu và xác định khi nào mã được phép giải tham chiếu hoặc theo con trỏ.',
  },
  'appC/C.4': {
    title: 'Không gian địa chỉ ảo và vật lý lớn trên GPU',
    lede: 'Tính phạm vi một địa chỉ có thể truy cập, tìm hiểu giới hạn từng buộc GPU 32 bit dùng cách cấp phát riêng và nhận ra các giới hạn 32 bit vẫn ảnh hưởng đến kernel.',
  },
  'appC/C.5': {
    title: 'Không gian địa chỉ vật lý hợp nhất',
    lede: 'Xác định điều kiện để kernel đọc trực tiếp bộ nhớ GPU khác, cách này thay thế bước nào và áp dụng đến đâu.',
  },
  'appC/C.6': {
    title: 'Unified Memory của CUDA',
    lede: 'Chuyển hàm CPU sang bộ nhớ managed, theo dõi vị trí dữ liệu sau mỗi dòng trên từng hệ thống và phân biệt Unified Memory của CUDA với bộ nhớ hợp nhất của Apple.',
  },
  'appC/C.7': {
    title: 'Truy cập toàn bộ không gian địa chỉ ảo của máy chủ',
    lede: 'Dùng ba thuộc tính thiết bị để xác định liệu GPU có thể dịch địa chỉ máy chủ và có được phép truy cập bộ nhớ tương ứng hay không.',
  },
  'appC/C.8': {
    title: 'Xử lý lỗi trang',
    lede: 'Dự đoán số trang di chuyển khi CPU và GPU truy cập với các chế độ di chuyển hàng loạt, xử lý lỗi trang, ánh xạ và nhân bản, kể cả khi dữ liệu vượt bộ nhớ thiết bị.',
  },
  'appC/C.9': {
    title: 'Điều khiển không gian địa chỉ ảo',
    lede: 'Dành trước địa chỉ, ánh xạ dần bộ nhớ vật lý, cấp quyền truy cập rồi dùng các bước này để mở rộng bộ đệm KV mà không sao chép dữ liệu.',
  },
  'appC/labs': {
    title: 'Bài thực hành',
    lede: 'Dự đoán rồi đo cách cấp dữ liệu nào cho một kernel nhanh nhất khi truy cập dày, lặp lại hoặc thưa trên thiết bị của bạn.',
  },
  'appC/wrap': {
    title: 'Tóm tắt',
    lede: 'Ôn mỗi mô hình cho phép giải tham chiếu con trỏ nào và với chi phí gì, tự kiểm tra kiến thức rồi đối chiếu các chỗ có thể in sai trong PDF.',
  },
  'x1/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem bộ lấy mẫu nằm ở đâu sau phép nhân ma trận cuối, lab nào cung cấp từng bước, và ôn kiến thức cần dùng từ chương 9 đến 14.',
  },
  'x1/X1.1': {
    title: 'Chuỗi lấy mẫu',
    lede: 'Gọi tên từng bước từ logits đến một token, xác định bước nào phụ thuộc thứ tự và nêu quy tắc xử lý trường hợp hòa ở mốc M5.',
  },
  'x1/X1.2': {
    title: 'Nhiệt độ, softmax và greedy',
    lede: 'Gộp nhiệt độ vào softmax của lab 10.3, dự đoán phân phối thay đổi thế nào và xem mỗi backend chọn token nào khi greedy gặp các logits bằng nhau.',
  },
  'x1/X1.3': {
    title: 'Hình phạt từ số lần xuất hiện token',
    lede: 'Dùng kết quả đếm ở lab 9.3 để áp dụng hình phạt lặp, tần suất và xuất hiện qua các lượt xử lý từng phần tử có truy cập gộp, rồi so sánh quy tắc theo dấu của từng dự án.',
  },
  'x1/X1.4': {
    title: 'Tìm top-k bằng phép chọn',
    lede: 'Tìm k giá trị lớn nhất trong 150.000 logits bằng phép chọn theo cơ số 8 bit, rồi dự đoán số lượt đọc ghi tiết kiệm được so với sắp xếp cả hàng.',
  },
  'x1/X1.5': {
    title: 'Top-p trên hàng đã sắp xếp',
    lede: 'Kết hợp sắp xếp ở lab 14.3, softmax ở lab 10.3 và quét tiền tố ở lab 11.6 để chạy top-p. Xác định quy tắc tại ngưỡng, cách xử lý hòa và phần hàng thực sự cần sắp xếp.',
  },
  'x1/X1.6': {
    title: 'Bộ lọc min-p',
    lede: 'Đưa min-p về phép so sánh với max + ln p. Chạy bằng bộ lọc ổn định ở lab 12.4 hoặc đếm tiền tố của hàng đã sắp xếp, rồi dự đoán ảnh hưởng của thứ tự áp dụng nhiệt độ.',
  },
  'x1/X1.7': {
    title: 'Số ngẫu nhiên trùng khớp giữa các backend',
    lede: 'Dùng Philox4x32-10 để sinh một số phân phối đều cho mỗi hàng và bước từ (seed, stream, step). Đối chiếu vector kiểm thử rồi chuyển bit sang cùng một giá trị float trên CUDA, HIP, Metal và CPU.',
  },
  'x1/X1.8': {
    title: 'Lấy mẫu bằng hàm phân phối tích lũy ngược',
    lede: 'Tìm token chứa u trong tổng tích lũy của các ứng viên còn lại, với một khối mỗi hàng. Xử lý hai đầu khoảng [0, 1) và kiểm tra tính nhất quán giữa các backend khi có sai số dấu phẩy động.',
  },
  'x1/labs': {
    title: 'Bài thực hành',
    lede: 'Bốn lab trên GPU của bạn: so sánh phép chọn top-k với sắp xếp toàn bộ, kết hợp rồi gộp top-p với min-p, chạy chuỗi lấy mẫu M5 với seed cố định và tìm ba lỗi trong bộ lọc gộp.',
  },
  'x1/wrap': {
    title: 'Tóm tắt',
    lede: 'Ôn tập tổng hợp, xem nơi thực hành từng phần, đối chiếu chỗ các nguồn khác nhau và tổng kết mốc M5.',
  },
  'x2/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem kernel nào chạy bên dưới lớp tuyến tính lượng tử hóa trong torchao, MLX và llama.cpp, xem mô-đun triển khai gì trên GPU của bạn, rồi ôn kiến thức cần dùng từ chương 5, 6, 10, 20, 22 và phụ lục A.',
  },
  'x2/X2.1': {
    title: 'Số byte mỗi trọng số quyết định tốc độ giải mã',
    lede: 'Dự đoán mức tăng tốc của GEMV khi giải mã từ số byte mà từng định dạng truyền, xem vì sao giải lượng tử hóa riêng có thể chậm hơn float32 và tính phần băng thông đạt được từ số đo của bạn.',
  },
  'x2/X2.2': {
    title: 'Hệ số tỉ lệ, điểm không và khối',
    lede: 'Lượng tử hóa một khối trọng số theo đúng quy tắc của llama.cpp và MLX, dự đoán giá trị nào bị chặn và xem kích thước khối, số bit cùng giá trị ngoại lai ảnh hưởng thế nào đến sai số và số byte.',
  },
  'x2/X2.3': {
    title: 'Hai mã trong một byte',
    lede: 'Đóng gói và giải mã các mã 4 bit theo thứ tự của llama.cpp và MLX, đọc khối 18 byte mà không nạp lệch căn chỉnh, rồi xem từng backend hỗ trợ dữ liệu 4 bit thế nào.',
  },
  'x2/X2.4': {
    title: 'GEMV lượng tử hóa theo từng warp',
    lede: 'Ánh xạ warp, lane và lượt nạp lên các hàng khối lượng tử hóa, xem cách ánh xạ nào gộp được lượt đọc, lane nào rỗi ở cuối hàng, rồi đọc kernel cần xây dựng ở lab X2.2.',
  },
  'x2/X2.5': {
    title: 'Giải lượng tử hóa hoặc nhân bằng số nguyên',
    lede: 'Theo dõi tích vô hướng của một khối ở nhánh float dùng trên Metal và nhánh số nguyên của llama.cpp trên CUDA và HIP. Chứng minh có thể đưa phần bù ra ngoài vòng lặp rồi xem mỗi backend hỗ trợ tích vô hướng trên byte ra sao.',
  },
  'x2/X2.6': {
    title: 'Khi nào cần bộ tích lũy rộng',
    lede: 'Tính cận cho từng tổng riêng trong tích vô hướng lượng tử hóa, chọn kiểu tích lũy cho từng cấp và quan sát khi kiểu hẹp làm tổng cuộn vòng, tràn hoặc tích lũy sai số.',
  },
  'x2/X2.7': {
    title: 'Bước giải mã lượng tử hóa',
    lede: 'Đưa lớp tuyến tính lượng tử hóa vào bước giải mã ở mốc M8, dự đoán mức tăng tốc từ số byte của cả bước và đánh giá sai số qua logits cùng token được chọn bằng argmax.',
  },
  'x2/labs': {
    title: 'Bài thực hành',
    lede: 'Bốn lab trên GPU của bạn gồm GEMV trọng số int8 so với float32, GEMV 4 bit trên khối Q4_0 của llama.cpp, tìm bốn lỗi trong nhánh số nguyên và bước giải mã lượng tử hóa ở mốc M9.',
  },
  'x2/wrap': {
    title: 'Tóm tắt',
    lede: 'Ôn tập tổng hợp, xem nơi thực hành từng phần, đối chiếu chỗ các nguồn khác nhau và tổng kết mốc M9.',
  },
  'x3/start': {
    title: 'Trước khi bắt đầu',
    lede: 'Xem cách đọc mã backend thực tế, ba dự án và commit sẽ dùng, rồi ôn kiến thức cần thiết từ các chương 2 đến 22 và chuyên đề X1.',
  },
  'x3/X3.1': {
    title: 'Tìm kernel của một phép toán',
    lede: 'Bắt đầu tại nơi phép toán chuyển thành lời gọi backend, lần theo tên hàm và tìm kernel thực thi trên CUDA, HIP và Metal.',
  },
  'x3/X3.2': {
    title: 'Phép toán theo phần tử và phép tra bảng',
    lede: 'Đọc kernel theo phần tử và kernel embedding của ba dự án qua mô hình chương 2, cách gộp việc mỗi luồng và đọc vector ở chương 6. Xem từng dự án chọn biến thể CUDA và Metal ra sao.',
  },
  'x3/X3.3': {
    title: 'Rút gọn theo hàng với RMSNorm và softmax',
    lede: 'Nhận ra phép rút gọn theo khối của chương 10, so sánh hai lượt đọc của softmax trực tuyến với ba lượt đọc ở lab 10.3 và tìm hàm mũ mỗi kernel gọi.',
  },
  'x3/X3.4': {
    title: 'Kích thước ma trận quyết định kernel',
    lede: 'Dự đoán kernel mỗi dự án dùng cho một phép nhân, từ một token đến cả batch, rồi đối chiếu GEMV của MLX với lab 22.1.',
  },
  'x3/X3.5': {
    title: 'Attention qua kernel nội bộ, thư viện và submodule',
    lede: 'Tìm kernel attention mỗi dự án dùng khi nạp prompt và giải mã, kể cả khi kernel nằm ngoài cây mã nguồn, rồi đối chiếu kernel giải mã CUDA của MLX với lab 20.4.',
  },
  'x3/X3.6': {
    title: 'Lấy mẫu và giải mã tham lam',
    lede: 'Tìm bộ lấy mẫu và argmax của từng dự án, xem chúng mặc định chạy ở đâu và dự đoán token được chọn khi hai giá trị bằng nhau.',
  },
  'x3/X3.7': {
    title: 'Bước Llama với RMSNorm, RoPE và SwiGLU',
    lede: 'Ghép các lời gọi kernel của khóa học thành một bước giải mã Llama, bổ sung ba thành phần còn thiếu và phân biệt hai cách ghép cặp RoPE.',
  },
  'x3/X3.8': {
    title: 'Định dạng checkpoint và những lỗi dễ gặp khi chuyển đổi',
    lede: 'Đọc thủ công header .bin của llama2.c và header safetensors, kiểm tra kích thước tệp tải về và liệt kê các bước chuyển đổi checkpoint Llama từ Hugging Face.',
  },
  'x3/X3.9': {
    title: 'Kiểm thử với bản tham chiếu và đóng góp mã',
    lede: 'Đối chiếu kết quả GPU theo cách các dự án đang dùng, giải thích vì sao token tham lam có thể lệch ở các bước sau dù kernel vẫn chạy đúng, rồi chạy kernel của bạn trong MLX hoặc PyTorch và xem yêu cầu khi gửi thay đổi.',
  },
  'x3/labs': {
    title: 'Bài thực hành',
    lede: 'Viết RMSNorm, RoPE và SwiGLU trên GPU, rà soát một bản chuyển backend có lỗi và hoàn thành M10 bằng cách chạy mô hình kiểu Llama từ đầu đến cuối rồi đối chiếu từng token với bản CPU.',
  },
  'x3/wrap': {
    title: 'Tóm tắt',
    lede: 'Ôn tập tổng hợp, xem nơi thực hành từng phần, đối chiếu các điểm khác nhau giữa nguồn và tổng kết mốc M10.',
  },
};
