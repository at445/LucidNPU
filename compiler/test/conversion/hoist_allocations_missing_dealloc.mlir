// A local allocation without a deallocation violates the hoisting contract.
// RUN: lucid-opt %s --hoist-allocations --verify-diagnostics

func.func @missing_dealloc() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %i = %c0 to %c16 step %c1 {
    // expected-error @+1 {{local tile allocation has no deallocation}}
    %tile = memref.alloc() : memref<16x16xi8>
  }
  return
}
