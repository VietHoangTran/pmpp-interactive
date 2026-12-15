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
