import { useLanguage } from '../../lib/language';
import vietnamese from './backend.vi.json';

const translations: Readonly<Record<string, string>> = vietnamese;

export function useBackendText() {
  const { t } = useLanguage();
  return (english: string) => t(english, translations[english] ?? english);
}

export function useLaunchText() {
  const { language } = useLanguage();
  const backendText = useBackendText();
  return (value: string) => {
    if (language !== 'vi') return value;
    return backendText(value)
      .replace(/ as (\d+) heads, cos and sin row /, ' gồm $1 đầu, hàng cos và sin ')
      .replace(' rotated in place', ' xoay tại chỗ')
      .replace('K, V cache row ', 'K, V ở hàng bộ đệm ')
      .replace(/ cached rows of K and V (.+) each/, ' hàng K và V trong bộ đệm, mỗi hàng $1')
      .replace(' (tied)', ' (dùng chung)')
      .replace('the next input token, pos and len + 1', 'token đầu vào tiếp theo, pos và len + 1');
  };
}

export function useCheckpointText() {
  const { language } = useLanguage();
  const backendText = useBackendText();
  return (value: string) => {
    if (language !== 'vi') return value;
    return backendText(value)
      .replace(' is not a multiple of ', ' không chia hết cho ')
      .replace(/^(.+) bytes short:.+$/, 'Thiếu $1 byte. Có thể tải chưa xong hoặc tệp không thuộc phiên bản 0.')
      .replace(/^(.+) bytes too many:.+$/, 'Thừa $1 byte. Có thể tệp không thuộc phiên bản 0 hoặc có phần đầu khác.')
      .replace(/^Grouped-query attention, (.+) over (.+)$/, 'Chú ý theo nhóm truy vấn, $1 đầu truy vấn dùng chung $2 đầu KV')
      .replace(/^Query head h reads KV head h \/ (.+)\. K and V projections have (.+) rows, not (.+)\.$/, 'Đầu truy vấn h đọc đầu KV h / $1. Ma trận chiếu K và V đều có $2 hàng thay vì $3.')
      .replace(/^(.+) heads, (.+) KV heads\.$/, '$1 đầu truy vấn, $2 đầu KV.')
      .replace(/^RoPE base /, 'Cơ số RoPE ')
      .replace(/^Head size /, 'Kích thước mỗi đầu là ')
      .replace(/^Not M7’s 128\. Lab 20\.4’s layout works with HEAD_DIM (.+): (.+) values? per lane\.$/, 'Khác 128 của M7. Bài thực hành 20.4 dùng được HEAD_DIM $1 với $2 giá trị mỗi lane.');
  };
}
