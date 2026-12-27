// Capacity overflow diagnostic on small_target (SPAD 4 KiB = 256 rows,
// ACC 1 KiB = 16 rows).
// RUN: lucid-opt %s --promote --capacity-plan='target-file=%inputs/small_target.mlir' --verify-diagnostics

func.func @acc_overflow(%A: memref<16x16xi8>, %B: memref<16x16xi8>,
                        %C: memref<32x64xi32>) {
  %c0 = arith.constant 0 : index
  // Two local C tiles of 16x16xi32 (1024B = 16 ACC rows each) are both live
  // -> peak ACC = 32 rows > 16 rows capacity of small_target.
  // expected-error @+3 {{capacity exceeded in space 'acc': peak requires 32 rows}}
  // expected-note @+3 {{peak active buffer #0: role C, 16 rows (1024 B)}}
  // expected-note @+6 {{peak active buffer #1: role C, 16 rows (1024 B)}}
  %c2 = memref.alloc() : memref<16x16xi32>
  %a1 = memref.alloc() : memref<16x16xi8>
  %b1 = memref.alloc() : memref<16x16xi8>
  %c1 = memref.alloc() : memref<16x16xi32>
  %cs1 = memref.subview %C[%c0, %c0] [16, 16] [1, 1]
    : memref<32x64xi32> to memref<16x16xi32, strided<[64, 1], offset: ?>>
  linalg.copy ins(%A : memref<16x16xi8>) outs(%a1 : memref<16x16xi8>)
  linalg.copy ins(%B : memref<16x16xi8>) outs(%b1 : memref<16x16xi8>)
  linalg.copy ins(%cs1 : memref<16x16xi32, strided<[64, 1], offset: ?>>)
      outs(%c1 : memref<16x16xi32>)
  linalg.copy ins(%cs1 : memref<16x16xi32, strided<[64, 1], offset: ?>>)
      outs(%c2 : memref<16x16xi32>)
  linalg.matmul ins(%a1, %b1 : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c1 : memref<16x16xi32>) {lucid.seed = "loaded"}
  linalg.matmul ins(%a1, %b1 : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c2 : memref<16x16xi32>) {lucid.seed = "loaded"}
  linalg.copy ins(%c1 : memref<16x16xi32>)
      outs(%cs1 : memref<16x16xi32, strided<[64, 1], offset: ?>>)
  linalg.copy ins(%c2 : memref<16x16xi32>)
      outs(%cs1 : memref<16x16xi32, strided<[64, 1], offset: ?>>)
  return
}
