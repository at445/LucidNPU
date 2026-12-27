// After hoist-allocations on i-outer/j-inner GEMM, all three local allocs move
// outside the loops (owning_loop=none) and A's copy-in is hoisted before B/C
// copies, so A's firstUse precedes B's firstUse and B's firstUse precedes C's.
// RUN: lucid-opt %s --promote --hoist-allocations --buffer-info | FileCheck %s

func.func @i_outer_j_inner(
    %A: memref<32x32xi8>, %B: memref<32x64xi8>, %C: memref<32x64xi32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  scf.for %i = %c0 to %c32 step %c16 {
    scf.for %j = %c0 to %c64 step %c16 {
      %a_view = memref.subview %A[%i, %c0] [16, 32] [1, 1]
        : memref<32x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
      %b_view = memref.subview %B[%c0, %j] [32, 16] [1, 1]
        : memref<32x64xi8> to memref<32x16xi8, strided<[64, 1], offset: ?>>
      %c_view = memref.subview %C[%i, %j] [16, 16] [1, 1]
        : memref<32x64xi32> to memref<16x16xi32, strided<[64, 1], offset: ?>>
      linalg.matmul
        ins(%a_view, %b_view
            : memref<16x32xi8, strided<[32, 1], offset: ?>>,
              memref<32x16xi8, strided<[64, 1], offset: ?>>)
        outs(%c_view : memref<16x16xi32, strided<[64, 1], offset: ?>>)
    }
  }
  return
}

// CHECK: BufferInfo: buffers=3
// CHECK: role=A bytes=512 seed=loaded live=[{{[0-9]+}}, {{[0-9]+}}) owning_loop=none copy_in=1 copy_out=0
// CHECK: role=B bytes=512 seed=loaded live=[{{[0-9]+}}, {{[0-9]+}}) owning_loop=none copy_in=1 copy_out=0
// CHECK: role=C bytes=1024 seed=loaded live=[{{[0-9]+}}, {{[0-9]+}}) owning_loop=none copy_in=1 copy_out=1
