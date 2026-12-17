// Self-contained planning stage 1 test: input, command, and expected structure.
// Macro-tiling targets 128 x 512 x 128 logical tiles. It does not assign
// memory spaces, emit DMA, expose the systolic array shape, or split K.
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

// CHECK-LABEL: func.func @matmul
// CHECK: %[[C0:c[0-9]+]] = arith.constant 0 : index
// CHECK: %[[M:c[0-9]+(_[0-9]+)?]] = arith.constant 512 : index
// CHECK: %[[K:c[0-9]+(_[0-9]+)?]] = arith.constant 512 : index
// CHECK: %[[N:c[0-9]+(_[0-9]+)?]] = arith.constant 512 : index
// CHECK: %[[TM:c[0-9]+(_[0-9]+)?]] = arith.constant 128 : index
// CHECK: %[[TN:c[0-9]+(_[0-9]+)?]] = arith.constant 128 : index
// CHECK: %[[OUTER:.*]] = scf.for %[[I:.*]] = %[[C0]] to %[[M]] step %[[TM]]
// CHECK-SAME: iter_args(%[[C_OUTER:.*]] =
// CHECK: %[[A_TILE:.*]] = tensor.extract_slice %arg0[%[[I]], %[[C0]]] [128, 512] [1, 1]
// CHECK: %[[ROW:.*]] = scf.for %[[J:.*]] = %[[C0]] to %[[N]] step %[[TN]]
// CHECK-SAME: iter_args(%[[C_INNER:.*]] = %[[C_OUTER]])
// CHECK: %[[B_TILE:.*]] = tensor.extract_slice %arg1[%[[C0]], %[[J]]] [512, 128] [1, 1]
// CHECK: %[[C_TILE:.*]] = tensor.extract_slice %[[C_INNER]][%[[I]], %[[J]]] [128, 128] [1, 1]
// CHECK: %[[TILE:.*]] = linalg.matmul ins(%[[A_TILE]], %[[B_TILE]] :
// CHECK-SAME: tensor<128x512xi8>, tensor<512x128xi8>)
// CHECK-SAME: outs(%[[C_TILE]] : tensor<128x128xi32>)
// CHECK: %[[C_NEXT:.*]] = tensor.insert_slice %[[TILE]] into %[[C_INNER]][%[[I]], %[[J]]]
// CHECK-SAME: [128, 128] [1, 1]
// CHECK: scf.yield %[[C_NEXT]] : tensor<512x512xi32>
// CHECK: scf.yield %[[ROW]] : tensor<512x512xi32>
// CHECK: return %[[OUTER]] : tensor<512x512xi32>
