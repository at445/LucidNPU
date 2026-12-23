// Legacy tensor-only j-pipeline prototype, superseded by the memref plan.
// UNSUPPORTED: true
// A 16-tile N axis must use the generic N-2*TN steady-state bound.
// The public --lucid-macro-tiling output is now memref.
// RUN: lucid-opt %s --lucid-macro-tiling="tile-m=64 tile-n=32" --lucid-j-pipeline | FileCheck %s
module {
  func.func @matmul(
      %A: tensor<512x512xi8>, %B: tensor<512x512xi8>,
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

// CHECK-LABEL: func.func @matmul
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[N:.*]] = arith.constant 512 : index
// CHECK: %[[TM:.*]] = arith.constant 64 : index
// CHECK: %[[TN:.*]] = arith.constant 32 : index
// CHECK: %[[B0:.*]] = tensor.empty() : tensor<512x32xi8>
// CHECK: %[[B1:.*]] = tensor.empty() : tensor<512x32xi8>
// CHECK: %[[OUTER:.*]] = scf.for %[[I:.*]] = %[[C0]] to %[[N]] step %[[TM]]
// CHECK: %[[A:.*]] = tensor.extract_slice %arg0[%[[I]], %[[C0]]] [64, 512] [1, 1]
// CHECK: %[[TWO_TN:.*]] = arith.constant 64 : index
// CHECK: %[[LAST:.*]] = arith.constant 480 : index
// CHECK: %[[STEADY_UB:.*]] = arith.constant 448 : index
// CHECK: %[[B_SRC0:.*]] = tensor.extract_slice %arg1[%[[C0]], %[[C0]]] [512, 32]
// CHECK: %[[B_READY0:.*]] = linalg.copy ins(%[[B_SRC0]]
// CHECK: %[[B_SRC1:.*]] = tensor.extract_slice %arg1[%[[C0]], %[[TN]]] [512, 32]
// CHECK: %[[B_READY1:.*]] = linalg.copy ins(%[[B_SRC1]]
// CHECK: %[[TILE0:.*]] = linalg.matmul ins(%[[A]], %[[B_READY0]]
// CHECK: %[[STEADY:.*]]:4 = scf.for %[[J:.*]] = %[[C0]] to %[[STEADY_UB]] step %[[TN]]
// CHECK-SAME: iter_args(%[[B_CUR:.*]] = %[[B_READY1]], %[[B_NEXT:.*]] = %[[B_READY0]], %[[TILE_PREV:.*]] = %[[TILE0]], %[[C:.*]] =
// CHECK: %[[PREFETCH:.*]] = arith.addi %[[J]], %[[TWO_TN]] : index
// CHECK: tensor.extract_slice %arg1[%[[C0]], %[[PREFETCH]]] [512, 32]
// CHECK: %[[COMPUTE:.*]] = arith.addi %[[J]], %[[TN]] : index
// CHECK: tensor.extract_slice %[[C]][%[[I]], %[[COMPUTE]]] [64, 32]
// CHECK: tensor.insert_slice %[[TILE_PREV]] into %[[C]][%[[I]], %[[J]]] [64, 32]
// CHECK: tensor.extract_slice %[[STEADY]]#3[%[[I]], %[[LAST]]] [64, 32]
// CHECK: %[[LAST_TILE:.*]] = linalg.matmul ins(%[[A]], %[[STEADY]]#0
// CHECK: %[[PENDING:.*]] = tensor.insert_slice %[[STEADY]]#2 into %[[STEADY]]#3[%[[I]], %[[STEADY_UB]]] [64, 32]
// CHECK: %[[ROW:.*]] = tensor.insert_slice %[[LAST_TILE]] into %[[PENDING]][%[[I]], %[[LAST]]] [64, 32]
// CHECK: scf.yield %[[ROW]] : tensor<512x512xi32>
// CHECK: return %[[OUTER]] : tensor<512x512xi32>
