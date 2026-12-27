// ExpandMicroMatmul rejects macro dimensions that are not divisible by the
// target array's instruction limits (16 here) instead of emitting ragged tiles.
// RUN: lucid-opt %s --expand-micro-matmul='target-file=%inputs/gemmini_target.mlir' --verify-diagnostics

func.func @bad_m(%A: memref<20x16xi8, #perf.space<"spad", 0, 20>>,
                 %B: memref<16x16xi8, #perf.space<"spad", 20, 16>>,
                 %C: memref<20x16xi32, #perf.space<"acc", 0, 20>>) {
  %t0 = perf.token.init
  // expected-error @+1 {{macro matmul dims (m=20, n=16, k=16) must be positive and divisible by array instruction limits (16, 16, 16)}}
  %r = perf.matmul %A, %B, %C[%t0] {
    m = 20 : i64, n = 16 : i64, k = 16 : i64,
    accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0>
  } : (memref<20x16xi8, #perf.space<"spad", 0, 20>>,
       memref<16x16xi8, #perf.space<"spad", 20, 16>>,
       memref<20x16xi32, #perf.space<"acc", 0, 20>>, !perf.token) -> !perf.token
  return
}
