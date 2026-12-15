import { useLanguage } from '../../lib/language';
import vietnamese from './backend.vi.json';

const translations: Readonly<Record<string, string>> = vietnamese;

export function useBackendText() {
  const { t } = useLanguage();
  return (english: string) => t(english, translations[english] ?? english);
}
