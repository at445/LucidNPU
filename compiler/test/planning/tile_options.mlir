// Planning stage 1 with non-default tile sizes along M and N.
// RUN: lucid-opt %s --lucid-macro-tiling="tile-m=256 tile-n=64" | FileCheck %s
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
// CHECK: %[[TM:c[0-9]+(_[0-9]+)?]] = arith.constant 256 : index
// CHECK: %[[TN:c[0-9]+(_[0-9]+)?]] = arith.constant 64 : index
// CHECK: %[[OUTER:.*]] = scf.for %[[I:.*]] = %[[C0]] to %[[M]] step %[[TM]]
// CHECK: %[[A_TILE:.*]] = tensor.extract_slice %arg0[%[[I]], %[[C0]]] [256, 512] [1, 1]
// CHECK: %[[ROW:.*]] = scf.for %[[J:.*]] = %[[C0]] to %[[N]] step %[[TN]]
// CHECK-SAME: iter_args(%[[C_INNER:.*]] = %[[C_OUTER:.*]])
// CHECK: %[[B_TILE:.*]] = tensor.extract_slice %arg1[%[[C0]], %[[J]]] [512, 64] [1, 1]
// CHECK: %[[C_TILE:.*]] = tensor.extract_slice %[[C_INNER]][%[[I]], %[[J]]] [256, 64] [1, 1]
// CHECK: %[[TILE:.*]] = linalg.matmul ins(%[[A_TILE]], %[[B_TILE]] :
// CHECK-SAME: tensor<256x512xi8>, tensor<512x64xi8>)
// CHECK-SAME: outs(%[[C_TILE]] : tensor<256x64xi32>)
// CHECK: tensor.insert_slice %[[TILE]] into %[[C_INNER]][%[[I]], %[[J]]]
// CHECK-SAME: [256, 64] [1, 1]
