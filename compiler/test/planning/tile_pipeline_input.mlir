// Planning stage 2 TDD: a three-stage software pipeline along the j axis.
// Stage 0 prepares B(j+256) in the alternate logical B buffer.
// Stage 1 computes the full-K A(i) x B(j+128) macro-tile.
// Stage 2 inserts the previously computed C(i,j) tile into the loop-carried C tensor.
// A is extracted once per macro-row. Only B has two logical buffers.
// RUN: lucid-opt %s --lucid-match-j-pipeline | FileCheck %s --check-prefix=MATCH
// MATCH: scf.for {{.*}} to {{.*}} step {{.*}} iter_args({{.*}}) -> (tensor<512x512xi32>) {
// MATCH: linalg.matmul
// MATCH: tensor.insert_slice
// MATCH: } {lucid.pipeline_candidate}
// The CHECK directives below are the next exercise: construct the pipeline.
module {
  func.func @matmul(
      %A: tensor<512x512xi8>,
      %B: tensor<512x512xi8>,
      %C: tensor<512x512xi32>) -> tensor<512x512xi32> {
    %zero = arith.constant 0 : i32
    %c_empty = tensor.empty() : tensor<512x512xi32>
    %init = linalg.fill ins(%zero : i32)
                        outs(%c_empty : tensor<512x512xi32>)
                        -> tensor<512x512xi32>
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c512 = arith.constant 512 : index

    %result = scf.for %i = %c0 to %c512 step %c128
        iter_args(%C_outer = %init) -> tensor<512x512xi32> {
      %a_tile = tensor.extract_slice %A[%i, %c0] [128, 512] [1, 1]
        : tensor<512x512xi8> to tensor<128x512xi8>

      %row = scf.for %j = %c0 to %c512 step %c128
          iter_args(%C_inner = %C_outer) -> tensor<512x512xi32> {
        %b_tile = tensor.extract_slice %B[%c0, %j] [512, 128] [1, 1]
          : tensor<512x512xi8> to tensor<512x128xi8>
        %c_tile = tensor.extract_slice %C_inner[%i, %j] [128, 128] [1, 1]
          : tensor<512x512xi32> to tensor<128x128xi32>
        %tile = linalg.matmul
          ins(%a_tile, %b_tile : tensor<128x512xi8>, tensor<512x128xi8>)
          outs(%c_tile : tensor<128x128xi32>) -> tensor<128x128xi32>
        %C_next = tensor.insert_slice %tile into %C_inner[%i, %j]
          [128, 128] [1, 1]
          : tensor<128x128xi32> into tensor<512x512xi32>
        scf.yield %C_next : tensor<512x512xi32>
      }
      scf.yield %row : tensor<512x512xi32>
    }
    return %result : tensor<512x512xi32>
  }
}

// CHECK-LABEL: func.func @matmul
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[STEP:.*]] = arith.constant 128 : index
// CHECK-DAG: %[[MID:.*]] = arith.constant 256 : index
// CHECK-DAG: %[[LAST:.*]] = arith.constant 384 : index
// CHECK-DAG: %[[BOUND:.*]] = arith.constant 512 : index

// Two logical B slots. A needs no double buffer in this version.
// CHECK: %[[B_INIT:.*]] = tensor.empty() : tensor<512x128xi8>
// CHECK-NEXT: %[[B_FREE:.*]] = tensor.empty() : tensor<512x128xi8>

// The outer i loop preserves the macro-tiling and current accumulator.
// CHECK: %[[OUTER:.*]] = scf.for %[[I:.*]] = %[[C0]] to %[[BOUND]] step %[[STEP]]
// CHECK-SAME: iter_args(%[[C_OUTER:.*]] =
// CHECK: %[[A_TILE:.*]] = tensor.extract_slice %arg0[%[[I]], %[[C0]]] [128, 512] [1, 1]

// Prologue: prepare B(0) and B(128), then compute C(0).
// CHECK: %[[B_SRC0:.*]] = tensor.extract_slice %arg1[%[[C0]], %[[C0]]] [512, 128] [1, 1]
// CHECK: %[[B0:.*]] = linalg.copy ins(%[[B_SRC0]]
// CHECK-SAME: outs(%[[B_INIT]]
// CHECK: %[[B_SRC1:.*]] = tensor.extract_slice %arg1[%[[C0]], %[[STEP]]] [512, 128] [1, 1]
// CHECK: %[[B1:.*]] = linalg.copy ins(%[[B_SRC1]]
// CHECK-SAME: outs(%[[B_FREE]]
// CHECK: %[[C_INIT0:.*]] = tensor.extract_slice %[[C_OUTER]][%[[I]], %[[C0]]] [128, 128] [1, 1]
// CHECK: %[[TILE0:.*]] = linalg.matmul ins(%[[A_TILE]], %[[B0]]
// CHECK-SAME: outs(%[[C_INIT0]] : tensor<128x128xi32>)

// Steady state also carries the C tile produced by the preceding iteration.
// CHECK: %[[STEADY:.*]]:4 = scf.for %[[J:.*]] = %[[C0]] to %[[MID]] step %[[STEP]]
// CHECK-SAME: iter_args(%[[B_CUR:.*]] = %[[B1]], %[[B_NEXT:.*]] = %[[B0]], %[[TILE_PREV:.*]] = %[[TILE0]], %[[C_INNER:.*]] = %[[C_OUTER]])

// Stage 0: prepare B(j+256) in the slot released by the preceding compute.
// CHECK: %[[J_PREFETCH:.*]] = arith.addi %[[J]], %[[MID]] : index
// CHECK: %[[B_SRC_NEXT:.*]] = tensor.extract_slice %arg1[%[[C0]], %[[J_PREFETCH]]] [512, 128] [1, 1]
// CHECK: %[[B_READY:.*]] = linalg.copy ins(%[[B_SRC_NEXT]]
// CHECK-SAME: outs(%[[B_NEXT]]

// Stage 1: compute C(j+128), not C(j).
// CHECK: %[[J_COMPUTE:.*]] = arith.addi %[[J]], %[[STEP]] : index
// CHECK: %[[C_INIT:.*]] = tensor.extract_slice %[[C_INNER]][%[[I]], %[[J_COMPUTE]]] [128, 128] [1, 1]
// CHECK: %[[TILE:.*]] = linalg.matmul ins(%[[A_TILE]], %[[B_CUR]]
// CHECK-SAME: tensor<128x512xi8>, tensor<512x128xi8>)
// CHECK-SAME: outs(%[[C_INIT]] : tensor<128x128xi32>)

// Stage 2: write the C(j) tile carried from the preceding iteration.
// CHECK: %[[C_NEXT:.*]] = tensor.insert_slice %[[TILE_PREV]] into %[[C_INNER]][%[[I]], %[[J]]] [128, 128] [1, 1]
// CHECK: scf.yield %[[B_READY]], %[[B_CUR]], %[[TILE]], %[[C_NEXT]]

// Epilogue: compute C(384), then store pending C(256) and C(384).
// CHECK: %[[C_LAST_INIT:.*]] = tensor.extract_slice %[[STEADY]]#3[%[[I]], %[[LAST]]] [128, 128] [1, 1]
// CHECK: %[[LAST_TILE:.*]] = linalg.matmul ins(%[[A_TILE]], %[[STEADY]]#0
// CHECK-SAME: outs(%[[C_LAST_INIT]] : tensor<128x128xi32>)
// CHECK: %[[C_PENDING:.*]] = tensor.insert_slice %[[STEADY]]#2 into %[[STEADY]]#3[%[[I]], %[[MID]]] [128, 128] [1, 1]
// CHECK: %[[C_ROW:.*]] = tensor.insert_slice %[[LAST_TILE]] into %[[C_PENDING]][%[[I]], %[[LAST]]] [128, 128] [1, 1]
// CHECK-NOT: linalg.copy
// CHECK: scf.yield %[[C_ROW]] : tensor<512x512xi32>
// CHECK: return %[[OUTER]] : tensor<512x512xi32>
