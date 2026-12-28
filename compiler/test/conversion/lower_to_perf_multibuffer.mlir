// LowerToPerf: pre-existing multibuffer slots (ordinary memref.allocs reused
// across then/else branches, not created by promote) keep their separate
// physical placements, keep scf.for/scf.if, and carry compact per-root tokens
// rather than exploding into two token iter_args per root per kind.
// RUN: lucid-opt %s --promote --target-file=%inputs/gemmini_target.mlir --lower-to-perf | FileCheck %s

func.func @preexisting_multibuffer(
    %A: memref<128x512xi8>, %B: memref<512x512xi8>, %C: memref<128x512xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c512 = arith.constant 512 : index
  %a_slot = memref.alloc() : memref<128x512xi8>
  %b_slot0 = memref.alloc() : memref<512x64xi8>
  %b_slot1 = memref.alloc() : memref<512x64xi8>
  %c_slot0 = memref.alloc() : memref<128x64xi32>
  %c_slot1 = memref.alloc() : memref<128x64xi32>
  scf.for %i = %c0 to %c512 step %c128 {
    %a_sub = memref.subview %A[%i, 0] [128, 512] [1, 1]
      : memref<128x512xi8> to memref<128x512xi8, strided<[512, 1], offset: ?>>
    linalg.copy ins(%a_sub : memref<128x512xi8, strided<[512, 1], offset: ?>>)
                outs(%a_slot : memref<128x512xi8>)
    scf.for %j = %c0 to %c512 step %c64 {
      %div = arith.divui %j, %c64 : index
      %rem = arith.remui %div, %c2 : index
      %cond = arith.cmpi eq, %rem, %c0 : index
      %b_sub = memref.subview %B[0, %j] [512, 64] [1, 1]
        : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: ?>>
      %c_sub = memref.subview %C[%i, %j] [128, 64] [1, 1]
        : memref<128x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      scf.if %cond {
        linalg.copy ins(%b_sub : memref<512x64xi8, strided<[512, 1], offset: ?>>)
                    outs(%b_slot0 : memref<512x64xi8>)
        linalg.copy ins(%c_sub : memref<128x64xi32, strided<[512, 1], offset: ?>>)
                    outs(%c_slot0 : memref<128x64xi32>)
        linalg.matmul ins(%a_slot, %b_slot0 : memref<128x512xi8>, memref<512x64xi8>)
            outs(%c_slot0 : memref<128x64xi32>)
        linalg.copy ins(%c_slot0 : memref<128x64xi32>)
                    outs(%c_sub : memref<128x64xi32, strided<[512, 1], offset: ?>>)
      } else {
        linalg.copy ins(%b_sub : memref<512x64xi8, strided<[512, 1], offset: ?>>)
                    outs(%b_slot1 : memref<512x64xi8>)
        linalg.copy ins(%c_sub : memref<128x64xi32, strided<[512, 1], offset: ?>>)
                    outs(%c_slot1 : memref<128x64xi32>)
        linalg.matmul ins(%a_slot, %b_slot1 : memref<128x512xi8>, memref<512x64xi8>)
            outs(%c_slot1 : memref<128x64xi32>)
        linalg.copy ins(%c_slot1 : memref<128x64xi32>)
                    outs(%c_sub : memref<128x64xi32, strided<[512, 1], offset: ?>>)
      }
    }
  }
  memref.dealloc %a_slot : memref<128x512xi8>
  memref.dealloc %b_slot0 : memref<512x64xi8>
  memref.dealloc %b_slot1 : memref<512x64xi8>
  memref.dealloc %c_slot0 : memref<128x64xi32>
  memref.dealloc %c_slot1 : memref<128x64xi32>
  return
}

// CHECK-LABEL: func.func @preexisting_multibuffer
// B slots must occupy distinct SPAD base_rows and C slots distinct ACC base_rows
// (else branch lifetimes overlap with then branch slots).
// CHECK: [[B0:%[0-9]+]] = perf.alloc : memref<512x64xi8, #perf.space<"spad", {{[0-9]+}}, 2048>>
// CHECK-NEXT: [[B1:%[0-9]+]] = perf.alloc : memref<512x64xi8, #perf.space<"spad", {{[0-9]+}}, 2048>>
// CHECK-NEXT: [[C0:%[0-9]+]] = perf.alloc : memref<128x64xi32, #perf.space<"acc", 0, 512>>
// CHECK-NEXT: [[C1:%[0-9]+]] = perf.alloc : memref<128x64xi32, #perf.space<"acc", 512, 512>>
// CHECK: scf.for %{{[a-zA-Z0-9_]+}} = %{{[a-zA-Z0-9_]+}} to %{{[a-zA-Z0-9_]+}} step %{{[a-zA-Z0-9_]+}} iter_args(
// CHECK: scf.for %{{[a-zA-Z0-9_]+}} = %{{[a-zA-Z0-9_]+}} to %{{[a-zA-Z0-9_]+}} step %{{[a-zA-Z0-9_]+}} iter_args(
// CHECK: scf.if %{{[a-zA-Z0-9_]+}} ->
// At most 6 token results on the inner scf.if (5 touched roots + 1 array token):
// a short result-type list fits on one line and the ')' is on the same line.
// CHECK-SAME: (!perf.token, !perf.token, !perf.token, !perf.token, !perf.token, !perf.token) {
// CHECK: perf.matmul [[ALLOCA:%[0-9]+]], [[B0]], [[C0]], [[C0]]
// CHECK: perf.matmul [[ALLOCA]], [[B1]], [[C1]], [[C1]]
