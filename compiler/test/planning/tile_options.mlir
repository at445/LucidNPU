// Planning stage 1 with non-default tile sizes along M and N.
// RUN: lucid-opt %s --macro-tiling="tile-m=256 tile-n=64" | FileCheck %s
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
// CHECK-SAME: memref<512x512xi8>
// CHECK-SAME: memref<512x512xi8>
// CHECK-SAME: memref<512x512xi32>) -> memref<512x512xi32>
// CHECK: %[[INIT:.*]] = memref.alloc() {{.*}} : memref<512x512xi32>
// CHECK: %[[C0:c[0-9]+]] = arith.constant 0 : index
// CHECK: %[[M:c[0-9]+(_[0-9]+)?]] = arith.constant 512 : index
// CHECK: %[[N:c[0-9]+(_[0-9]+)?]] = arith.constant 512 : index
// CHECK: %[[TM:c[0-9]+(_[0-9]+)?]] = arith.constant 256 : index
// CHECK: %[[TN:c[0-9]+(_[0-9]+)?]] = arith.constant 64 : index
// After bufferization the accumulator is written in place, so neither loop
// carries iter_args.
// CHECK: scf.for %[[I:.*]] = %[[C0]] to %[[M]] step %[[TM]] {
// CHECK-NOT: iter_args
// CHECK: %[[A_TILE:.*]] = memref.subview %arg0[%[[I]], %[[C0]]] [256, 512] [1, 1]
// CHECK: scf.for %[[J:.*]] = %[[C0]] to %[[N]] step %[[TN]] {
// CHECK-NOT: iter_args
// CHECK: %[[B_TILE:.*]] = memref.subview %arg1[%[[C0]], %[[J]]] [512, 64] [1, 1]
// CHECK: %[[C_TILE:.*]] = memref.subview %[[INIT]][%[[I]], %[[J]]] [256, 64] [1, 1]
// CHECK: linalg.matmul ins(%[[A_TILE]], %[[B_TILE]] :
// CHECK-SAME: memref<256x512xi8, strided<[512, 1], offset: ?>>,
// CHECK-SAME: memref<512x64xi8, strided<[512, 1], offset: ?>>)
// CHECK-SAME: outs(%[[C_TILE]] : memref<256x64xi32, strided<[512, 1], offset: ?>>)
// CHECK: return %[[INIT]] : memref<512x512xi32>
// CHECK-NOT: tensor.
// CHECK-NOT: perf.
