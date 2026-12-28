// ExpandMicroMatmul leaves matmuls already within the array's instruction
// limits untouched (zero-seed, 16x16x16 stays a single micro instruction).
// RUN: lucid-opt %s --target-file=%inputs/gemmini_target.mlir --expand-micro-matmul | FileCheck %s

func.func @small_mm(%A: memref<16x16xi8, #perf.space<"spad", 0, 16>>,
                    %B: memref<16x16xi8, #perf.space<"spad", 16, 16>>,
                    %C: memref<16x16xi32, #perf.space<"acc", 0, 16>>) {
  %t0 = perf.token.init
  // CHECK-LABEL: func.func @small_mm
  // CHECK: %[[R:[0-9]+]] = perf.matmul %arg0, %arg1, %arg2[%{{[0-9]+}}] {accumulate = "fresh", k = 16 : i64, m = 16 : i64, n = 16 : i64, resource = #perf.res<"array", 0>, writeback = true}
  // CHECK: perf.fence[
  // CHECK-NOT: scf.for
  %r = perf.matmul %A, %B, %C[%t0] {
    m = 16 : i64, n = 16 : i64, k = 16 : i64,
    accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0>
  } : (memref<16x16xi8, #perf.space<"spad", 0, 16>>,
       memref<16x16xi8, #perf.space<"spad", 16, 16>>,
       memref<16x16xi32, #perf.space<"acc", 0, 16>>, !perf.token) -> !perf.token
  perf.fence[%r]
  return
}
