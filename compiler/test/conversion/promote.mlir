// Promote external tiles to independent local buffers and preserve C writeback.
// RUN: lucid-opt %s --promote | FileCheck %s

// CHECK-LABEL: func.func @loaded_seed(
func.func @loaded_seed(
    %A: memref<16x32xi8>, %B: memref<32x8xi8>, %C: memref<16x8xi32>) {
  %c0 = arith.constant 0 : index
  %a_view = memref.subview %A[%c0, %c0] [16, 32] [1, 1]
    : memref<16x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
  %b_view = memref.subview %B[%c0, %c0] [32, 8] [1, 1]
    : memref<32x8xi8> to memref<32x8xi8, strided<[8, 1], offset: ?>>
  %c_view = memref.subview %C[%c0, %c0] [16, 8] [1, 1]
    : memref<16x8xi32> to memref<16x8xi32, strided<[8, 1], offset: ?>>
  linalg.matmul
    ins(%a_view, %b_view
        : memref<16x32xi8, strided<[32, 1], offset: ?>>,
          memref<32x8xi8, strided<[8, 1], offset: ?>>)
    outs(%c_view : memref<16x8xi32, strided<[8, 1], offset: ?>>)
  return
}

// CHECK: %[[A:.*]] = memref.alloc() {{.*}} : memref<16x32xi8>
// CHECK-NEXT: linalg.copy ins(%{{.*}}) outs(%[[A]] : memref<16x32xi8>)
// CHECK: %[[B:.*]] = memref.alloc() {{.*}} : memref<32x8xi8>
// CHECK-NEXT: linalg.copy ins(%{{.*}}) outs(%[[B]] : memref<32x8xi8>)
// CHECK: %[[C:.*]] = memref.alloc() {{.*}} : memref<16x8xi32>
// CHECK-NEXT: linalg.copy ins(%{{.*}}) outs(%[[C]] : memref<16x8xi32>)
// CHECK: linalg.matmul {lucid.seed = "loaded"}
// CHECK-SAME: ins(%[[A]], %[[B]] : memref<16x32xi8>, memref<32x8xi8>)
// CHECK-SAME: outs(%[[C]] : memref<16x8xi32>)
// CHECK-DAG: memref.dealloc %[[A]] : memref<16x32xi8>
// CHECK-DAG: memref.dealloc %[[B]] : memref<32x8xi8>
// CHECK: linalg.copy ins(%[[C]] : memref<16x8xi32>) outs(%{{.*}})
// CHECK-NEXT: memref.dealloc %[[C]] : memref<16x8xi32>
// CHECK-NOT: linalg.fill
// CHECK-NOT: perf.
