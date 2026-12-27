// A full zero-filled C seed becomes a local zero fill, not a C copy-in.
// RUN: lucid-opt %s --macro-tiling='tile-m=16 tile-n=16' --promote | FileCheck %s

module {
  func.func @matmul(
      %A: tensor<32x32xi8>, %B: tensor<32x64xi8>,
      %C: tensor<32x64xi32>) -> tensor<32x64xi32> {
    %zero = arith.constant 0 : i32
    %empty = tensor.empty() : tensor<32x64xi32>
    %init = linalg.fill ins(%zero : i32)
                        outs(%empty : tensor<32x64xi32>)
                        -> tensor<32x64xi32>
    %result = linalg.matmul
      ins(%A, %B : tensor<32x32xi8>, tensor<32x64xi8>)
      outs(%init : tensor<32x64xi32>) -> tensor<32x64xi32>
    return %result : tensor<32x64xi32>
  }
}

// CHECK-LABEL: func.func @matmul
// CHECK: %[[C_GLOBAL:.*]] = memref.alloc() {{.*}} : memref<32x64xi32>
// CHECK: linalg.fill ins(%{{.*}}) outs(%[[C_GLOBAL]] : memref<32x64xi32>)
// CHECK: %[[A:.*]] = memref.alloc() {{.*}} : memref<16x32xi8>
// CHECK: %[[B:.*]] = memref.alloc() {{.*}} : memref<32x16xi8>
// CHECK: %[[C:.*]] = memref.alloc() {{.*}} : memref<16x16xi32>
// CHECK: linalg.fill ins(%{{.*}}) outs(%[[C]] : memref<16x16xi32>)
// CHECK: linalg.matmul {lucid.seed = "zero"}
// CHECK-SAME: ins(%[[A]], %[[B]] : memref<16x32xi8>, memref<32x16xi8>)
// CHECK-SAME: outs(%[[C]] : memref<16x16xi32>)
// CHECK-DAG: memref.dealloc %[[A]] : memref<16x32xi8>
// CHECK-DAG: memref.dealloc %[[B]] : memref<32x16xi8>
// CHECK: linalg.copy ins(%[[C]] : memref<16x16xi32>) outs(%{{.*}})
// CHECK-NEXT: memref.dealloc %[[C]] : memref<16x16xi32>
// CHECK-NOT: perf.
