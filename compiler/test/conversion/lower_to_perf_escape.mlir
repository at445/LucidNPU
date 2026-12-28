// LowerToPerf: a pre-existing local tile root that escapes (e.g. returned to
// caller) is not a local scratch slot and must be rejected with a clear error.
// RUN: lucid-opt %s --target-file=%inputs/gemmini_target.mlir --lower-to-perf --verify-diagnostics

func.func @escaping_tile(%A: memref<16x16xi8>, %B: memref<16x16xi8>,
                         %C: memref<16x16xi32>) -> memref<16x16xi8> {
  // expected-error @+1 {{local tile root escapes through unsupported op}}
  %a_loc = memref.alloc() : memref<16x16xi8>
  %b_loc = memref.alloc() : memref<16x16xi8>
  %c_loc = memref.alloc() : memref<16x16xi32>
  linalg.copy ins(%A : memref<16x16xi8>) outs(%a_loc : memref<16x16xi8>)
  linalg.copy ins(%B : memref<16x16xi8>) outs(%b_loc : memref<16x16xi8>)
  linalg.matmul ins(%a_loc, %b_loc : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c_loc : memref<16x16xi32>) {lucid.seed = "zero"}
  linalg.copy ins(%c_loc : memref<16x16xi32>) outs(%C : memref<16x16xi32>)
  return %a_loc : memref<16x16xi8>
}
