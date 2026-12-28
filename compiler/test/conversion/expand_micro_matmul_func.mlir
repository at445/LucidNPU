// ExpandMicroMatmul (keep-micro-func=true): when requested, the micro
// expansion is placed in a private helper func.func and the original macro
// matmul site is replaced by a clean func.call. Identical macro matmuls share
// the same helper. Two sequential matmuls with identical shape but one without
// D use distinct helpers because their operand lists differ.
// RUN: lucid-opt %s --target-file=%inputs/gemmini_target.mlir --expand-micro-matmul='keep-micro-func=true' | FileCheck %s

func.func @caller(%A: memref<32x32xi8, #perf.space<"spad", 0, 64>>,
                  %B: memref<32x32xi8, #perf.space<"spad", 64, 64>>,
                  %C: memref<32x32xi32, #perf.space<"acc", 0, 16>>) {
  %t0 = perf.token.init
  // 32x32x32 -> 2x2 M/N tiles, 2 K-slices each: single micro K-chain of 2
  // slices (first slice is both fresh and last? No: numK=2 -> fresh(no wb) +
  // final continue(wb); numK=2 skips middle loop).
  %r1 = perf.matmul %A, %B, %C[%t0] {
    m = 32 : i64, n = 32 : i64, k = 32 : i64,
    accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0>
  } : (memref<32x32xi8, #perf.space<"spad", 0, 64>>,
       memref<32x32xi8, #perf.space<"spad", 64, 64>>,
       memref<32x32xi32, #perf.space<"acc", 0, 16>>, !perf.token) -> !perf.token
  %r2 = perf.matmul %A, %B, %C[%r1] {
    m = 32 : i64, n = 32 : i64, k = 32 : i64,
    accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0>
  } : (memref<32x32xi8, #perf.space<"spad", 0, 64>>,
       memref<32x32xi8, #perf.space<"spad", 64, 64>>,
       memref<32x32xi32, #perf.space<"acc", 0, 16>>, !perf.token) -> !perf.token
  perf.fence[%r2]
  return
}

// CHECK-LABEL: func.func @caller
// CHECK: [[T0:%[a-zA-Z0-9_]+]] = perf.token.init
// CHECK: [[C1:%[a-zA-Z0-9_]+]] = call @__micro_matmul_0(%arg0, %arg1, %arg2, [[T0]])
// CHECK: [[C2:%[a-zA-Z0-9_]+]] = call @__micro_matmul_0(%arg0, %arg1, %arg2, [[C1]])
// CHECK: perf.fence
// CHECK-NOT: perf.matmul
// CHECK-LABEL: func.func private @__micro_matmul_0
// CHECK: scf.for %{{[a-zA-Z0-9_]+}} = %{{[a-zA-Z0-9_]+}} to %{{[a-zA-Z0-9_]+}} step %{{[a-zA-Z0-9_]+}}
// CHECK: perf.matmul %{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}}[
// CHECK-SAME: accumulate = "fresh"
// CHECK: perf.matmul %{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}}[
// CHECK-SAME: accumulate = "continue"
// CHECK: return
// CHECK-NOT: func.func private @__micro_matmul_1
