// Reuse dominating local A/B/C initializers, including an outer-loop A tile.
// RUN: lucid-opt %s --lucid-promote --lucid-promote | FileCheck %s

func.func @reuse_local_tiles(
    %A: memref<32x32xi8>, %B: memref<32x64xi8>, %C: memref<32x64xi32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  scf.for %i = %c0 to %c32 step %c16 {
    %a_view = memref.subview %A[%i, %c0] [16, 32] [1, 1]
      : memref<32x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
    %a_local = memref.alloc() : memref<16x32xi8>
    linalg.copy ins(%a_view : memref<16x32xi8, strided<[32, 1], offset: ?>>)
                outs(%a_local : memref<16x32xi8>)
    scf.for %j = %c0 to %c64 step %c16 {
      %b_view = memref.subview %B[%c0, %j] [32, 16] [1, 1]
        : memref<32x64xi8> to memref<32x16xi8, strided<[64, 1], offset: ?>>
      %b_local = memref.alloc() : memref<32x16xi8>
      linalg.copy ins(%b_view : memref<32x16xi8, strided<[64, 1], offset: ?>>)
                  outs(%b_local : memref<32x16xi8>)
      %c_view = memref.subview %C[%i, %j] [16, 16] [1, 1]
        : memref<32x64xi32> to memref<16x16xi32, strided<[64, 1], offset: ?>>
      %c_local = memref.alloc() : memref<16x16xi32>
      linalg.copy ins(%c_view : memref<16x16xi32, strided<[64, 1], offset: ?>>)
                  outs(%c_local : memref<16x16xi32>)
      linalg.matmul
        ins(%a_local, %b_local : memref<16x32xi8>, memref<32x16xi8>)
        outs(%c_local : memref<16x16xi32>)
      linalg.copy ins(%c_local : memref<16x16xi32>)
                  outs(%c_view : memref<16x16xi32, strided<[64, 1], offset: ?>>)
    }
  }
  return
}

// CHECK-LABEL: func.func @reuse_local_tiles
// CHECK-COUNT-3: memref.alloc()
// CHECK-NOT: memref.alloc()
// CHECK: linalg.matmul
// CHECK-NEXT: linalg.copy
// CHECK-NOT: perf.
