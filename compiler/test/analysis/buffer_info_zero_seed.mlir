// Zero-seeded C (produced by promote from a zero linalg.fill) has seed=zero and
// NO external copy-in, while loaded-seed C has seed=loaded and copy_in=1.
// RUN: lucid-opt %s --promote --buffer-info | FileCheck %s

func.func @zero_c(
    %A: memref<32x32xi8>, %B: memref<32x32xi8>,
    %C: memref<32x32xi32>) -> memref<16x16xi32> {
  %zero = arith.constant 0 : i32
  %c0 = arith.constant 0 : index
  %a_view = memref.subview %A[%c0, %c0] [16, 32] [1, 1]
    : memref<32x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
  %b_view = memref.subview %B[%c0, %c0] [32, 16] [1, 1]
    : memref<32x32xi8> to memref<32x16xi8, strided<[32, 1], offset: ?>>
  %c_view = memref.subview %C[%c0, %c0] [16, 16] [1, 1]
    : memref<32x32xi32> to memref<16x16xi32, strided<[32, 1], offset: ?>>

  %a_local = memref.alloc() : memref<16x32xi8>
  %b_local = memref.alloc() : memref<32x16xi8>
  %c_local = memref.alloc() : memref<16x16xi32>
  linalg.copy ins(%a_view : memref<16x32xi8, strided<[32, 1], offset: ?>>)
      outs(%a_local : memref<16x32xi8>)
  linalg.copy ins(%b_view : memref<32x16xi8, strided<[32, 1], offset: ?>>)
      outs(%b_local : memref<32x16xi8>)
  linalg.fill ins(%zero : i32) outs(%c_local : memref<16x16xi32>)
  linalg.matmul ins(%a_local, %b_local : memref<16x32xi8>, memref<32x16xi8>)
      outs(%c_local : memref<16x16xi32>)
  linalg.copy ins(%c_local : memref<16x16xi32>)
      outs(%c_view : memref<16x16xi32, strided<[32, 1], offset: ?>>)
  return %c_local : memref<16x16xi32>
}

// A=512B, B=512B, C=1024B. C is zero-seeded (fill) so it has copy_in=0 but
// still has writeback copy_out=1.
// CHECK: Function @zero_c: BufferInfo: buffers=3
// CHECK: role=A bytes=512 seed=loaded
// CHECK-SAME: copy_in=1 copy_out=0 initializers=1
// CHECK: role=B bytes=512 seed=loaded
// CHECK-SAME: copy_in=1 copy_out=0 initializers=1
// CHECK: role=C bytes=1024 seed=zero
// CHECK-SAME: copy_in=0 copy_out=1 initializers=2

func.func @loaded_c(
    %A: memref<32x32xi8>, %B: memref<32x32xi8>,
    %C: memref<32x32xi32>) {
  %c0 = arith.constant 0 : index
  %a_view = memref.subview %A[%c0, %c0] [16, 32] [1, 1]
    : memref<32x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
  %b_view = memref.subview %B[%c0, %c0] [32, 16] [1, 1]
    : memref<32x32xi8> to memref<32x16xi8, strided<[32, 1], offset: ?>>
  %c_view = memref.subview %C[%c0, %c0] [16, 16] [1, 1]
    : memref<32x32xi32> to memref<16x16xi32, strided<[32, 1], offset: ?>>
  linalg.matmul ins(%a_view, %b_view
      : memref<16x32xi8, strided<[32, 1], offset: ?>>,
        memref<32x16xi8, strided<[32, 1], offset: ?>>)
      outs(%c_view : memref<16x16xi32, strided<[32, 1], offset: ?>>)
  return
}

// CHECK: Function @loaded_c: BufferInfo: buffers=3
// CHECK: role=C bytes=1024 seed=loaded
// CHECK-SAME: copy_in=1 copy_out=1 initializers=1
