// Self-contained planning stage 1 test: input, command, and expected structure.
// Macro-tiling targets 128 x 512 x 128 logical tiles, then one-shot
// bufferization converts the whole module, including function boundaries.
// No memory-space promotion, DMA, array-shape decision, or K split is done.
// RUN: lucid-opt %s --lucid-macro-tiling | FileCheck %s
module {
  func.func @matmul(
      %A: tensor<512x512xi8>,
      %B: tensor<512x512xi8>,
      %C: tensor<512x512xi32>) -> tensor<512x512xi32> {
    %zero = arith.constant 0 : i32
    %empty = tensor.empty() : tensor<512x512xi32>
    %init = linalg.fill ins(%zero : i32)
                        outs(%empty : tensor<512x512xi32>)
                        -> tensor<512x512xi32>
    %result = linalg.matmul
      ins(%A, %B : tensor<512x512xi8>, tensor<512x512xi8>)
      outs(%init : tensor<512x512xi32>) -> tensor<512x512xi32>
    return %result : tensor<512x512xi32>
  }
}

// CHECK-LABEL: func.func @matmul(
// CHECK-SAME: %[[A:arg[0-9]+]]: memref<512x512xi8>,
// CHECK-SAME: %[[B:arg[0-9]+]]: memref<512x512xi8>,
// CHECK-SAME: %[[C:arg[0-9]+]]: memref<512x512xi32>)
// CHECK-SAME: -> memref<512x512xi32>
// CHECK: %[[INIT:.*]] = memref.alloc() {{.*}} : memref<512x512xi32>
// CHECK: linalg.fill ins({{.*}}) outs(%[[INIT]] : memref<512x512xi32>)
// CHECK: %[[C0:c[0-9]+]] = arith.constant 0 : index
// CHECK: %[[M:c[0-9]+(_[0-9]+)?]] = arith.constant 512 : index
// CHECK: %[[N:c[0-9]+(_[0-9]+)?]] = arith.constant 512 : index
// CHECK: %[[TM:c[0-9]+(_[0-9]+)?]] = arith.constant 128 : index
// CHECK: %[[TN:c[0-9]+(_[0-9]+)?]] = arith.constant 128 : index
// CHECK: %[[OUTER:.*]] = scf.for %[[I:.*]] = %[[C0]] to %[[M]] step %[[TM]]
// CHECK-SAME: iter_args(%[[C_OUTER:.*]] = %[[INIT]]) -> (memref<512x512xi32>)
// CHECK: %[[A_TILE:.*]] = memref.subview %[[A]][%[[I]], %[[C0]]] [128, 512] [1, 1]
// CHECK: %[[ROW:.*]] = scf.for %[[J:.*]] = %[[C0]] to %[[N]] step %[[TN]]
// CHECK-SAME: iter_args(%[[C_INNER:.*]] = %[[C_OUTER]]) -> (memref<512x512xi32>)
// CHECK: %[[B_TILE:.*]] = memref.subview %[[B]][%[[C0]], %[[J]]] [512, 128] [1, 1]
// CHECK: %[[C_TILE:.*]] = memref.subview %[[C_INNER]][%[[I]], %[[J]]] [128, 128] [1, 1]
// CHECK: linalg.matmul ins(%[[A_TILE]], %[[B_TILE]] :
// CHECK-SAME: memref<128x512xi8, strided<[512, 1], offset: ?>>,
// CHECK-SAME: memref<512x128xi8, strided<[512, 1], offset: ?>>)
// CHECK-SAME: outs(%[[C_TILE]] : memref<128x128xi32, strided<[512, 1], offset: ?>>)
// CHECK: scf.yield %[[C_INNER]] : memref<512x512xi32>
// CHECK: scf.yield %[[ROW]] : memref<512x512xi32>
// CHECK: return %[[OUTER]] : memref<512x512xi32>
// CHECK-NOT: tensor.
// CHECK-NOT: perf.
