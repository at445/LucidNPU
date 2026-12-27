// BufferInfo requires promote to have run first: external subviews without a
// local memref.alloc are rejected with a diagnostic.
// RUN: lucid-opt %s --buffer-info --verify-diagnostics

func.func @not_promoted(
    %A: memref<32x32xi8>, %B: memref<32x16xi8>, %C: memref<32x16xi32>) {
  %c0 = arith.constant 0 : index
  %a_view = memref.subview %A[%c0, %c0] [16, 32] [1, 1]
    : memref<32x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
  %c_view = memref.subview %C[%c0, %c0] [16, 16] [1, 1]
    : memref<32x16xi32> to memref<16x16xi32, strided<[16, 1], offset: ?>>
  // expected-error @+1 {{run --promote before BufferInfo analysis}}
  linalg.matmul ins(%a_view, %B : memref<16x32xi8, strided<[32, 1], offset: ?>>,
                    memref<32x16xi8>)
      outs(%c_view : memref<16x16xi32, strided<[16, 1], offset: ?>>)
  return
}
