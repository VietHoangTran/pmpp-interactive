export const VI_PATTERNS: Record<string, string> = {
  'all A': 'tất cả chọn A',
  'all B': 'tất cả chọn B',
  'first half of the array A, second half B': 'nửa đầu mảng chọn A, nửa sau chọn B',
  'alternating warps': 'xen kẽ theo warp',
  'alternating SIMD-groups': 'xen kẽ theo nhóm SIMD',
  "half of each warp's lanes": 'chia đôi lane trong mỗi warp',
  "half of each SIMD-group's lanes": 'chia đôi lane trong mỗi nhóm SIMD',
  'alternating lanes': 'xen kẽ theo lane',
  'one lane per warp': 'mỗi warp một lane chọn B',
  'one lane per SIMD-group': 'mỗi nhóm SIMD một lane chọn B',
  'random half (seeded)': 'chia ngẫu nhiên theo hạt giống',
};
