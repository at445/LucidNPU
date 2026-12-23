// Legacy tensor-only j-pipeline prototype, superseded by the memref plan.
// UNSUPPORTED: true
// PDL matches the data flow and rejects non-canonical loop coordinates.
// RUN: lucid-opt %s --lucid-j-pipeline | FileCheck %s
module {
  // This also checks that matching is not hard-coded to 512x512 tensors.
  func.func @generic_static_matmul(
      %A: tensor<32x32xi8>, %B: tensor<32x64xi8>,
      %C: tensor<32x64xi32>) -> tensor<32x64xi32> {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %result = scf.for %i = %c0 to %c32 step %c16
        iter_args(%outer = %C) -> tensor<32x64xi32> {
      %a = tensor.extract_slice %A[%i, %c0] [16, 32] [1, 1]
        : tensor<32x32xi8> to tensor<16x32xi8>
      %row = scf.for %j = %c0 to %c64 step %c16
          iter_args(%inner = %outer) -> tensor<32x64xi32> {
        %b = tensor.extract_slice %B[%c0, %j] [32, 16] [1, 1]
          : tensor<32x64xi8> to tensor<32x16xi8>
        %c = tensor.extract_slice %inner[%i, %j] [16, 16] [1, 1]
          : tensor<32x64xi32> to tensor<16x16xi32>
        %tile = linalg.matmul ins(%a, %b : tensor<16x32xi8>, tensor<32x16xi8>)
          outs(%c : tensor<16x16xi32>) -> tensor<16x16xi32>
        %next = tensor.insert_slice %tile into %inner[%i, %j] [16, 16] [1, 1]
          : tensor<16x16xi32> into tensor<32x64xi32>
        scf.yield %next : tensor<32x64xi32>
      }
      scf.yield %row : tensor<32x64xi32>
    }
    return %result : tensor<32x64xi32>
  }

  // The data-flow graph is similar, but B uses the wrong outer offset.
  func.func @wrong_b_offset(
      %A: tensor<32x32xi8>, %B: tensor<32x64xi8>,
      %C: tensor<32x64xi32>) -> tensor<32x64xi32> {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %result = scf.for %i = %c0 to %c32 step %c16
        iter_args(%outer = %C) -> tensor<32x64xi32> {
      %a = tensor.extract_slice %A[%i, %c0] [16, 32] [1, 1]
        : tensor<32x32xi8> to tensor<16x32xi8>
      %row = scf.for %j = %c0 to %c64 step %c16
          iter_args(%inner = %outer) -> tensor<32x64xi32> {
        %b = tensor.extract_slice %B[%i, %j] [32, 16] [1, 1]
          : tensor<32x64xi8> to tensor<32x16xi8>
        %c = tensor.extract_slice %inner[%i, %j] [16, 16] [1, 1]
          : tensor<32x64xi32> to tensor<16x16xi32>
        %tile = linalg.matmul ins(%a, %b : tensor<16x32xi8>, tensor<32x16xi8>)
          outs(%c : tensor<16x16xi32>) -> tensor<16x16xi32>
        %next = tensor.insert_slice %tile into %inner[%i, %j] [16, 16] [1, 1]
          : tensor<16x16xi32> into tensor<32x64xi32>
        scf.yield %next : tensor<32x64xi32>
      }
      scf.yield %row : tensor<32x64xi32>
    }
    return %result : tensor<32x64xi32>
  }
}

// CHECK-LABEL: func.func @generic_static_matmul
// CHECK: linalg.copy
// CHECK: %[[STEADY:.*]]:4 = scf.for
// CHECK-SAME: to %{{c32[^ ]*}} step %c16
// CHECK-LABEL: func.func @wrong_b_offset
// CHECK-NOT: linalg.copy
// CHECK: scf.for
// CHECK: linalg.matmul
// CHECK: tensor.insert_slice
