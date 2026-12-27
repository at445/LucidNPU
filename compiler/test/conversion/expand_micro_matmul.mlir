// ExpandMicroMatmul: a macro matmul larger than the array limit (16x16 here)
// is expanded in place into M/N tile loops with a K-chain per output tile:
// fresh slice at k=0 (with D preload), middle continue slices in a loop, and a
// final continue+writeback slice. Default mode emits no helper functions.
// RUN: lucid-opt %s --expand-micro-matmul='target-file=%inputs/gemmini_target.mlir' | FileCheck %s

func.func @macro_mm(
    %A: memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
    %B: memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
    %C: memref<128x64xi32, #perf.space<"acc", 0, 512>>,
    %t0: !perf.token, %t1: !perf.token) -> !perf.token {
  %r = perf.matmul %A, %B, %C, %C[%t0, %t1] {
    m = 128 : i64, n = 64 : i64, k = 512 : i64,
    accumulate = "fresh", writeback = true,
    resource = #perf.res<"array", 0>
  } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
       memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
       memref<128x64xi32, #perf.space<"acc", 0, 512>>,
       memref<128x64xi32, #perf.space<"acc", 0, 512>>,
       !perf.token, !perf.token) -> !perf.token
  perf.fence[%r]
  return %r : !perf.token
}

// CHECK-LABEL: func.func @macro_mm
// CHECK: [[M0:%[a-zA-Z0-9_]+]] = arith.constant 0 : index
// CHECK: [[ONE:%[a-zA-Z0-9_]+]] = arith.constant 1 : index
// CHECK: [[M8:%[a-zA-Z0-9_]+]] = arith.constant 8 : index
// CHECK: [[N4:%[a-zA-Z0-9_]+]] = arith.constant 4 : index
// CHECK: [[C16:%[a-zA-Z0-9_]+]] = arith.constant 16 : index
// CHECK: scf.for %{{[a-zA-Z0-9_]+}} = [[M0]] to [[M8]] step [[ONE]] iter_args(
// CHECK: scf.for %{{[a-zA-Z0-9_]+}} = [[M0]] to [[N4]] step [[ONE]] iter_args(
// K=0 slice: fresh, writeback=false, C preloaded from D subview (16,16 tile).
// CHECK: [[SV_C:%[a-zA-Z0-9_]+]] = memref.subview %arg2[
// CHECK: perf.matmul %{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}}, [[SV_C]], %{{[a-zA-Z0-9_]+}}[
// CHECK-SAME: accumulate = "fresh", k = 16 : i64, m = 16 : i64, n = 16 : i64
// CHECK-SAME: writeback = false
// Middle K-chain loop (slices 1..30): to 31, continue, no writeback, no D.
// CHECK: [[C31:%[a-zA-Z0-9_]+]] = arith.constant 31 : index
// CHECK: scf.for %{{[a-zA-Z0-9_]+}} = [[ONE]] to [[C31]] step [[ONE]] iter_args(
// CHECK: perf.matmul %{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}}, [[SV_C]][
// CHECK-SAME: accumulate = "continue", k = 16 : i64, m = 16 : i64, n = 16 : i64
// CHECK-SAME: writeback = false
// Last K slice (k = 31 * 16 = 496): continue + writeback.
// CHECK: [[C496:%[a-zA-Z0-9_]+]] = arith.constant 496 : index
// CHECK: perf.matmul %{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}}, [[SV_C]][
// CHECK-SAME: accumulate = "continue"
// CHECK-SAME: writeback = true
// CHECK-NOT: m = 128
// CHECK-NOT: func.call
