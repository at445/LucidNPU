#ifndef LUCID_CONVERSION_EXPANDMICROMATMUL_H
#define LUCID_CONVERSION_EXPANDMICROMATMUL_H

namespace lucid::conversion {

/// Register --expand-micro-matmul: split macro perf.matmul ops into
/// array-sized micro-instructions (M/N/K loops with K-chain accumulate
/// semantics). With keep-micro-func=true, emit each expansion inside a
/// helper func.func and call it via func.call at the original site.
void registerExpandMicroMatmulPass();

} // namespace lucid::conversion

#endif // LUCID_CONVERSION_EXPANDMICROMATMUL_H
