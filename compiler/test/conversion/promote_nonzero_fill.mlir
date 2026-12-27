// A non-zero fill on local C is neither zero seed nor external copy-in and
// must be rejected with a clear diagnostic.
// RUN: lucid-opt %s --promote --verify-diagnostics

func.func @nonzero_fill_c(
    %A: memref<16x16xi8>, %B: memref<16x16xi8>) {
  %one = arith.constant 1 : i32
  %c_local = memref.alloc() : memref<16x16xi32>
  linalg.fill ins(%one : i32) outs(%c_local : memref<16x16xi32>)
  // expected-error @+1 {{non-zero fill initializer for C is not supported}}
  linalg.matmul ins(%A, %B : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c_local : memref<16x16xi32>)
  return
}
