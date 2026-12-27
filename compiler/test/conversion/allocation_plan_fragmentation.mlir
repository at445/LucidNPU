// External fragmentation diagnostic: concurrent live demand fits the
// 128-row SPAD capacity, yet greedy placement cannot find a contiguous hole.
// RUN: lucid-opt %s --allocation-plan='target-file=%inputs/frag_target.mlir' --verify-diagnostics

func.func @frag(%extA0: memref<20x8xi8>, %extA1: memref<20x8xi8>, %extA2: memref<28x8xi8>, %extA3: memref<32x8xi8>, %extA4: memref<28x8xi8>, %extA5: memref<28x8xi8>, %inB: memref<8x16xi8>) {
  // expected-error @+1 {{external fragmentation: concurrent demand}}
  %bBuf = memref.alloc() : memref<8x16xi8>
  linalg.copy ins(%inB : memref<8x16xi8>) outs(%bBuf : memref<8x16xi8>)
  %a0 = memref.alloc() : memref<20x8xi8>
  %c0 = memref.alloc() : memref<20x16xi32>
  %a1 = memref.alloc() : memref<20x8xi8>
  %c1 = memref.alloc() : memref<20x16xi32>
  %a2 = memref.alloc() : memref<28x8xi8>
  %c2 = memref.alloc() : memref<28x16xi32>
  %a3 = memref.alloc() : memref<32x8xi8>
  %c3 = memref.alloc() : memref<32x16xi32>
  %a4 = memref.alloc() : memref<28x8xi8>
  %c4 = memref.alloc() : memref<28x16xi32>
  %a5 = memref.alloc() : memref<28x8xi8>
  %c5 = memref.alloc() : memref<28x16xi32>
  linalg.copy ins(%extA4 : memref<28x8xi8>) outs(%a4 : memref<28x8xi8>)
  linalg.copy ins(%extA4 : memref<28x8xi8>) outs(%a4 : memref<28x8xi8>)
  linalg.copy ins(%extA5 : memref<28x8xi8>) outs(%a5 : memref<28x8xi8>)
  linalg.copy ins(%extA5 : memref<28x8xi8>) outs(%a5 : memref<28x8xi8>)
  linalg.copy ins(%extA1 : memref<20x8xi8>) outs(%a1 : memref<20x8xi8>)
  linalg.copy ins(%extA3 : memref<32x8xi8>) outs(%a3 : memref<32x8xi8>)
  linalg.copy ins(%extA1 : memref<20x8xi8>) outs(%a1 : memref<20x8xi8>)
  linalg.copy ins(%extA3 : memref<32x8xi8>) outs(%a3 : memref<32x8xi8>)
  linalg.matmul ins(%a5, %bBuf : memref<28x8xi8>, memref<8x16xi8>) outs(%c5 : memref<28x16xi32>) {lucid.seed = "zero"}
  linalg.matmul ins(%a4, %bBuf : memref<28x8xi8>, memref<8x16xi8>) outs(%c4 : memref<28x16xi32>) {lucid.seed = "zero"}
  linalg.copy ins(%extA2 : memref<28x8xi8>) outs(%a2 : memref<28x8xi8>)
  linalg.copy ins(%extA2 : memref<28x8xi8>) outs(%a2 : memref<28x8xi8>)
  linalg.copy ins(%extA0 : memref<20x8xi8>) outs(%a0 : memref<20x8xi8>)
  linalg.copy ins(%extA0 : memref<20x8xi8>) outs(%a0 : memref<20x8xi8>)
  linalg.matmul ins(%a3, %bBuf : memref<32x8xi8>, memref<8x16xi8>) outs(%c3 : memref<32x16xi32>) {lucid.seed = "zero"}
  linalg.matmul ins(%a0, %bBuf : memref<20x8xi8>, memref<8x16xi8>) outs(%c0 : memref<20x16xi32>) {lucid.seed = "zero"}
  linalg.matmul ins(%a2, %bBuf : memref<28x8xi8>, memref<8x16xi8>) outs(%c2 : memref<28x16xi32>) {lucid.seed = "zero"}
  linalg.matmul ins(%a1, %bBuf : memref<20x8xi8>, memref<8x16xi8>) outs(%c1 : memref<20x16xi32>) {lucid.seed = "zero"}
  return
}
