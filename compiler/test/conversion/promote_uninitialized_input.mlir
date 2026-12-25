// An allocated but uninitialized A/B buffer is invalid input to promote.
// RUN: lucid-opt %s --lucid-promote --verify-diagnostics

func.func @uninitialized_a(
    %B: memref<32x8xi8>, %C: memref<16x8xi32>) {
  %a = memref.alloc() : memref<16x32xi8>
  // expected-error @+1 {{matmul input buffer is allocated but not initialized}}
  linalg.matmul
    ins(%a, %B : memref<16x32xi8>, memref<32x8xi8>)
    outs(%C : memref<16x8xi32>)
  return
}
