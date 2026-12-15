const snippetComments: Record<string, string> = {
  "One llama.cpp Q4_0 block on the CPU: quantise, pack, dequantise, and the block's dot": "Một khối Q4_0 của llama.cpp trên CPU: lượng tử hóa, đóng gói, giải lượng tử hóa và tính",
  "product in the folded form the GPU kernels use. Plain host C++, ours, written from the": "tích vô hướng theo dạng rút gọn mà kernel GPU dùng. Bản C++ cho CPU của khóa học dựa vào",
  "reference rule llama.cpp uses to create model files (quantize_row_q4_0_ref and": "quy tắc tham chiếu mà llama.cpp dùng để tạo tệp mô hình (quantize_row_q4_0_ref và",
  "dequantize_row_q4_0 in ggml/src/ggml-quants.c, quoted in notes/today/x2-facts.md D1).": "dequantize_row_q4_0 trong ggml/src/ggml-quants.c, trích ở notes/today/x2-facts.md D1).",
  "The FP16 conversion is our own routine (round to nearest even). Nothing here runs on a GPU.": "Phép đổi FP16 tự triển khai, làm tròn đến số chẵn gần nhất. Mọi đoạn ở đây chạy trên CPU.",
  "the scale, as FP16 bits (llama.cpp's ggml_half)": "Hệ số tỉ lệ dưới dạng bit FP16 (ggml_half trong llama.cpp)",
  "byte j: weight j in the low nibble, weight j + 16 in the high one": "Byte j: trọng số j ở 4 bit thấp, trọng số j + 16 ở 4 bit cao",
  "NaN, infinity": "NaN hoặc vô cực",
  "65520 and above round to infinity": "Từ 65520 trở lên làm tròn thành vô cực",
  "below 2^-14: an FP16 subnormal or zero": "Dưới 2^-14: số dưới chuẩn FP16 hoặc số 0",
  "units of 2^-24": "Đơn vị 2^-24",
  "rebias the exponent, keep 10 mantissa bits": "Đổi độ lệch số mũ và giữ 10 bit phần trị",
  "the 13 bits dropped": "13 bit bị bỏ",
  "The reference rule: the scale is the value of largest magnitude, sign included, over -8.": "Quy tắc tham chiếu: lấy giá trị có độ lớn lớn nhất, giữ dấu rồi chia cho -8.",
  "the largest magnitude": "Độ lớn lớn nhất",
  "the value that has it": "Giá trị tương ứng với độ lớn đó",
  "the extreme lands exactly on code 0": "Cực trị rơi đúng vào mã 0",
  "codes come from the float d; the block keeps FP16(d)": "Tính mã từ d dạng float còn khối lưu FP16(d)",
  "add 8.5, truncate": "Cộng 8.5 rồi cắt phần thập phân",
  "+8 clips to +7": "Mức +8 bị chặn xuống +7",
  "Word i (0..3) of the quants, built from two 16-bit reads as llama.cpp's get_int_b2 does:": "Từ i (0..3) của các mã, ghép từ hai lần đọc 16 bit như get_int_b2 của llama.cpp.",
  "in an array of 18-byte blocks, every other block's qs starts 2 bytes past a 4-byte boundary.": "Trong mảng khối 18 byte, cứ cách một khối thì qs lại lệch 2 byte so với ranh giới 4 byte.",
  "Sum over the block of dequantised weight times activation, with the 8 taken out of the": "Tổng các tích của trọng số đã giải lượng tử hóa và giá trị kích hoạt. Đưa 8 ra ngoài",
  "loop: d * sum(q * y) - 8 * d * sum(y).": "vòng lặp, còn d * sum(q * y) - 8 * d * sum(y)."
};
export const localizeQ4Reference = (src: string) => src.replace(/\/\/ ([^\r\n]+)/g, (line, comment: string) =>
  Object.hasOwn(snippetComments, comment) ? '// ' + snippetComments[comment] : line);
