export const tourVi: Partial<Record<string, { name: string; why: string; pages?: string }>> = {
  matmul: {
    name: 'Nhân ma trận',
    why: 'Mỗi luồng thu gom đóng góp cho một phần tử đầu ra trong thanh ghi. Các tiêu chí còn lại đều ủng hộ cách này. Có nhiều đầu ra, đầu vào của mỗi phần tử xác định được từ một hàng và một cột, và chi phí mỗi đầu ra bằng nhau.',
  },
  conv: {
    name: 'Tích chập và stencil',
    why: 'Tương tự nhân ma trận. Cách chia theo đầu vào phải duyệt mọi đầu ra nhận đóng góp của từng đầu vào rồi cập nhật bằng atomic. Các tiêu chí khác cũng không tạo lợi thế cho cách này.',
  },
  hist: {
    name: 'Histogram',
    why: 'Chia theo đầu vào và dùng atomic. Giao một luồng mỗi ô tránh được atomic nhưng thua ở ba tiêu chí. Số ô ít hơn nhiều số đầu vào, mỗi luồng phải xét mọi đầu vào, và các ô nhận số lượng khác nhau.',
  },
  reduction: {
    name: 'Phép giảm (reduction)',
    why: 'Xét riêng từng vòng lặp. Mỗi luồng tạo một phần tử đầu ra bằng cách cộng hai đầu vào. Nếu phân tán, nhiều đầu vào sẽ cập nhật một đầu ra nên cần atomic.',
  },
  scan: {
    name: 'Scan',
    why: 'Giống phép giảm, mỗi vòng chia theo đầu ra để tránh atomic. Sách in “Chương 12” ở đây. Scan nằm ở Chương 11.',
  },
  filter: {
    name: 'Lọc ổn định và không ổn định',
    why: 'Mỗi luồng xét một đầu vào để quyết định giữ hay bỏ và xác định vị trí đích. Nếu giao mỗi luồng một vị trí đầu ra, nó phải xét nhiều phần tử để tìm đầu vào của mình. Bản lọc ổn định phối hợp hai cách: scan bên trong lại chia theo đầu ra.',
  },
  merge: {
    name: 'Trộn hai dãy đã sắp xếp',
    why: 'Mỗi đầu ra nhận đúng một đầu vào nên cả hai cách đều không cần atomic. Chia thành các đoạn đầu ra cho các luồng xử lý cùng số phần tử. Chia theo một đầu vào khiến mỗi luồng trộn số phần tử rất khác nhau, gây lệch tải và phân kỳ.',
  },
  oddeven: {
    name: 'Sắp xếp chẵn–lẻ',
    why: 'Mỗi luồng đọc rồi ghi lại cùng một cặp. Đầu vào và đầu ra tương ứng trực tiếp nên phân loại theo cách nào cũng được. Không có gather hay scatter.',
  },
  radix: {
    name: 'Một vòng radix sort',
    why: 'Mỗi luồng lấy một phần tử đầu vào và xác định vị trí đích, như phép lọc mà nó mở rộng. Nếu giao một vị trí đầu ra mỗi luồng, luồng phải tìm khóa nào đến vị trí đó.',
  },
  mergesort: {
    name: 'Một tầng merge sort',
    why: 'Mỗi tầng chủ yếu thực hiện phép trộn, nên dùng cách phân rã của phép trộn vì cùng lý do cân bằng tải.',
  },
  wavefront: {
    name: 'Quy hoạch động theo mặt sóng',
    why: 'Luồng của một ô thu gom các ô đã tính mà nó phụ thuộc. Phân tán từ mỗi ô đã tính sang các ô kế tiếp sẽ cần atomic vì nhiều ô đóng góp cho cùng một ô.',
  },
  csr: {
    name: 'SpMV với CSR, ELL hoặc JDS',
    why: 'Mỗi luồng phụ trách một phần tử đầu ra, duyệt các phần tử khác 0 trên hàng của nó và thu gom.',
  },
  coo: {
    name: 'SpMV với COO',
    why: 'Mỗi luồng phụ trách một phần tử khác 0 và dùng atomic cho mỗi cập nhật. Đổi lại, cách này tạo thêm song song và chia đều tải. Nếu giao một luồng mỗi hàng, luồng sẽ phải tìm phần tử của mình trong toàn bộ các phần tử khác 0.',
  },
  csc: {
    name: 'SpMV với CSC',
    why: 'CSC lưu theo cột. Một luồng mỗi phần tử vectơ đầu vào có thể duyệt cột tương ứng rồi phân tán bằng atomic. Một luồng mỗi hàng sẽ phải quét mọi cột để tìm phần tử khác 0 của hàng mình.',
  },
  'bfs-push': {
    name: 'BFS push theo đỉnh hoặc theo cạnh',
    why: 'Luồng phụ trách đỉnh hoặc cạnh rồi ghi mức của các đỉnh lân cận. Mọi luồng cùng ghi một giá trị nên ghi nhiều lần giữ nguyên kết quả và không cần atomic. Mức song song và cân bằng tải quyết định cách chia, tùy vào đồ thị.',
  },
  'bfs-pull': {
    name: 'BFS pull theo đỉnh',
    why: 'Mỗi luồng chỉ cập nhật mức của đỉnh mình phụ trách. Như với push, hai tiêu chí quyết định là mức song song và cân bằng tải, tùy vào đồ thị.',
  },
  epm: {
    name: 'Bản đồ thế tĩnh điện',
    why: 'Chia theo điểm lưới giao một luồng mỗi điểm và dùng gather. Chia theo nguyên tử phân tán vào các điểm lưới bằng atomic. Cả hai tạo được nhiều song song nên atomic quyết định. Bản tính theo bán kính dùng các ô để tìm nguyên tử gần từng điểm.',
  },
  embedding: {
    name: 'Tra cứu embedding',
    why: 'Với out[t][d] = table[token[t]][d], luồng phụ trách đầu ra tìm được đầu vào từ mã token. Nếu giao một luồng mỗi hàng của bảng, từng đầu ra vẫn chỉ có một nguồn, nhưng luồng sẽ phải tìm các token dùng hàng đó.',
    pages: '533 (các tiêu chí)',
  },
  gemv: {
    name: 'GEMV lúc giải mã, y = W x',
    why: 'Một warp mỗi đầu ra thu gom trong thanh ghi rồi đọc W theo các dãy liền nhau. Khi có quá ít đầu ra để giữ thiết bị bận, split-K đổi một số atomic lấy thêm song song, như trong Lab 22.1.',
    pages: '533–534 (như nhân ma trận)',
  },
  softmax: {
    name: 'Hệ số chuẩn hóa softmax (tổng theo hàng)',
    why: 'Tổng các hàm mũ trên một hàng là phép giảm. Theo lập luận của sách, mỗi vòng chia theo đầu ra. Nếu dùng atomic để cộng mọi phần tử vào cùng tổng, các cập nhật cùng địa chỉ sẽ chạy lần lượt.',
    pages: '534 (như phép giảm)',
  },
  tokencounts: {
    name: 'Đếm token cho hệ số phạt lặp (Lab 9.3)',
    why: 'Đây là histogram trên cả từ vựng. Số ô nhiều hơn số token nên lợi thế về số luồng đổi chiều. Tuy nhiên, một luồng mỗi mã trong từ vựng vẫn phải đọc mọi token để tìm token của mình. Chia theo đầu vào và dùng atomic.',
    pages: '534 (như histogram)',
  },
};
