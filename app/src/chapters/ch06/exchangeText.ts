import type { useLanguage } from '../../lib/language';
import { KIND_LABEL, isDouble, pointersAt, type Step, type Variant, type ViolationKind } from '../../sim/doublebuf';

export type Translate = ReturnType<typeof useLanguage>['t'];

const VI_KIND: Record<ViolationKind, string> = {
  'read-after-write': 'đọc sau ghi',
  'write-after-read': 'ghi sau đọc',
  'wrong-buffer': 'nhầm bộ đệm (không tranh chấp)',
};

export function failureKind(kind: ViolationKind, t: Translate) {
  return t(KIND_LABEL[kind], VI_KIND[kind]);
}

export function failureMessage({ read, violation, thread, iter }: Step, variant: Variant, t: Translate) {
  if (!read || !violation) return '';
  const { buf, slot, version } = read;
  const at = isDouble(variant) ? `ô ${slot} của đệm ${buf ? 'B' : 'A'}` : `ô ${slot}`;
  if (violation.kind === 'wrong-buffer') {
    const output = iter === 0 ? 0 : pointersAt(variant, iter - 1).outBuf;
    return t(violation.message, `Luồng ${thread} đọc ${at} ở lượt ${iter}, nhưng lượt ${iter - 1} ghi kết quả vào đệm ${output ? 'B' : 'A'}. Giá trị đó sẽ không đến ô này`);
  }
  if (violation.kind === 'read-after-write') {
    return t(violation.message, `Luồng ${thread} đọc ${at} ở lượt ${iter} trước khi luồng ${slot} kịp ghi giá trị cần đọc vào ô đó`);
  }
  const expected = iter === 0 ? 'giá trị ban đầu' : `giá trị của lượt ${iter - 1}`;
  return t(violation.message, `Luồng ${thread} vẫn cần ${expected} ở ${at}, nhưng luồng ${slot} đã ghi đè ô đó ở lượt ${version - 1}`);
}
