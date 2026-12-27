// Hoist reusable local A/B/C storage while keeping loop-varying copies inside.
// RUN: lucid-opt %s --promote --hoist-allocations | FileCheck %s
// RUN: lucid-opt %s --promote --hoist-allocations --hoist-allocations | FileCheck %s

// i outer, j inner: A is invariant in the inner loop.
func.func @i_outer_j_inner(
    %A: memref<32x32xi8>, %B: memref<32x64xi8>, %C: memref<32x64xi32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  scf.for %i = %c0 to %c32 step %c16 {
    scf.for %j = %c0 to %c64 step %c16 {
      %a_view = memref.subview %A[%i, %c0] [16, 32] [1, 1]
        : memref<32x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
      %b_view = memref.subview %B[%c0, %j] [32, 16] [1, 1]
        : memref<32x64xi8> to memref<32x16xi8, strided<[64, 1], offset: ?>>
      %c_view = memref.subview %C[%i, %j] [16, 16] [1, 1]
        : memref<32x64xi32> to memref<16x16xi32, strided<[64, 1], offset: ?>>
      linalg.matmul
        ins(%a_view, %b_view
            : memref<16x32xi8, strided<[32, 1], offset: ?>>,
              memref<32x16xi8, strided<[64, 1], offset: ?>>)
        outs(%c_view : memref<16x16xi32, strided<[64, 1], offset: ?>>)
    }
  }
  return
}

// CHECK-LABEL: func.func @i_outer_j_inner
// CHECK: %[[A:.*]] = memref.alloc() {{.*}} : memref<16x32xi8>
// CHECK-NEXT: %[[B:.*]] = memref.alloc() {{.*}} : memref<32x16xi8>
// CHECK-NEXT: %[[C:.*]] = memref.alloc() {{.*}} : memref<16x16xi32>
// CHECK-NEXT: scf.for %[[I:.*]] =
// CHECK-NEXT: %[[A_SRC_I:.*]] = memref.subview
// CHECK-NEXT: linalg.copy ins(%[[A_SRC_I]]{{.*}}) outs(%[[A]] : memref<16x32xi8>)
// CHECK-NEXT: scf.for %[[J:.*]] =
// CHECK: linalg.copy ins(%{{.*}}) outs(%[[B]] : memref<32x16xi8>)
// CHECK: linalg.copy ins(%{{.*}}) outs(%[[C]] : memref<16x16xi32>)
// CHECK: linalg.matmul {{.*}}ins(%[[A]], %[[B]] : memref<16x32xi8>, memref<32x16xi8>)
// CHECK: linalg.copy ins(%[[C]] : memref<16x16xi32>) outs(%{{.*}})
// CHECK: memref.dealloc %[[C]] : memref<16x16xi32>
// CHECK-NEXT: memref.dealloc %[[B]] : memref<32x16xi8>
// CHECK-NEXT: memref.dealloc %[[A]] : memref<16x32xi8>

func.func @dependent_a(
    %A: memref<64x32xi8>, %B: memref<32x64xi8>, %C: memref<32x64xi32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  scf.for %i = %c0 to %c32 step %c16 {
    scf.for %j = %c0 to %c64 step %c16 {
      %a_view = memref.subview %A[%j, %c0] [16, 32] [1, 1]
        : memref<64x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
      %b_view = memref.subview %B[%c0, %j] [32, 16] [1, 1]
        : memref<32x64xi8> to memref<32x16xi8, strided<[64, 1], offset: ?>>
      %c_view = memref.subview %C[%i, %j] [16, 16] [1, 1]
        : memref<32x64xi32> to memref<16x16xi32, strided<[64, 1], offset: ?>>
      linalg.matmul
        ins(%a_view, %b_view
            : memref<16x32xi8, strided<[32, 1], offset: ?>>,
              memref<32x16xi8, strided<[64, 1], offset: ?>>)
        outs(%c_view : memref<16x16xi32, strided<[64, 1], offset: ?>>)
    }
  }
  return
}

// CHECK-LABEL: func.func @dependent_a
// CHECK: %[[DA:.*]] = memref.alloc() {{.*}} : memref<16x32xi8>
// CHECK: scf.for
// CHECK-NEXT: scf.for
// CHECK-NEXT: %[[DA_SRC:.*]] = memref.subview
// CHECK: linalg.copy ins(%[[DA_SRC]]{{.*}}) outs(%[[DA]] : memref<16x32xi8>)
// CHECK: linalg.matmul {{.*}}ins(%[[DA]], %{{.*}} : memref<16x32xi8>, memref<32x16xi8>)

func.func @direct_a_source(
    %A: memref<16x32xi8>, %B: memref<32x16xi8>, %C: memref<16x16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  scf.for %i = %c0 to %c16 step %c1 {
    linalg.matmul
      ins(%A, %B : memref<16x32xi8>, memref<32x16xi8>)
      outs(%C : memref<16x16xi32>)
  }
  return
}

// A direct loop-invariant source has no subview chain, but its copy is hoisted.
// CHECK-LABEL: func.func @direct_a_source
// CHECK: %[[DIRECT_A:.*]] = memref.alloc() {{.*}} : memref<16x32xi8>
// CHECK: linalg.copy ins(%{{.*}} : memref<16x32xi8>) outs(%[[DIRECT_A]] : memref<16x32xi8>)
// CHECK: scf.for
// CHECK: linalg.matmul {{.*}}ins(%[[DIRECT_A]], %{{.*}} : memref<16x32xi8>, memref<32x16xi8>)

func.func @copy_fill_input(
    %A: memref<16x32xi8>, %B: memref<32x16xi8>, %C: memref<16x16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0 : i8
  scf.for %i = %c0 to %c16 step %c1 {
    %a_view = memref.subview %A[%c0, %c0] [16, 32] [1, 1]
      : memref<16x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
    %b_view = memref.subview %B[%c0, %c0] [32, 16] [1, 1]
      : memref<32x16xi8> to memref<32x16xi8, strided<[16, 1], offset: ?>>
    %c_view = memref.subview %C[%c0, %c0] [16, 16] [1, 1]
      : memref<16x16xi32> to memref<16x16xi32, strided<[16, 1], offset: ?>>
    linalg.matmul
      ins(%a_view, %b_view : memref<16x32xi8, strided<[32, 1], offset: ?>>,
          memref<32x16xi8, strided<[16, 1], offset: ?>>)
      outs(%c_view : memref<16x16xi32, strided<[16, 1], offset: ?>>)
  }
  return
}

// Both writes form one invariant initialization group for a matmul input.
// CHECK-LABEL: func.func @copy_fill_input
// CHECK: %[[FILLED:.*]] = memref.alloc() {{.*}} : memref<16x32xi8>
// CHECK: linalg.copy ins(%{{.*}}) outs(%[[FILLED]] : memref<16x32xi8>)
// CHECK: scf.for
// CHECK: linalg.matmul {{.*}}ins(%[[FILLED]], %{{.*}} : memref<16x32xi8>, memref<32x16xi8>)

// j outer, i inner: B is invariant in the inner loop.
func.func @j_outer_i_inner(
    %A: memref<32x32xi8>, %B: memref<32x64xi8>, %C: memref<32x64xi32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  scf.for %j = %c0 to %c64 step %c16 {
    scf.for %i = %c0 to %c32 step %c16 {
      %a_view = memref.subview %A[%i, %c0] [16, 32] [1, 1]
        : memref<32x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
      %b_view = memref.subview %B[%c0, %j] [32, 16] [1, 1]
        : memref<32x64xi8> to memref<32x16xi8, strided<[64, 1], offset: ?>>
      %c_view = memref.subview %C[%i, %j] [16, 16] [1, 1]
        : memref<32x64xi32> to memref<16x16xi32, strided<[64, 1], offset: ?>>
      linalg.matmul
        ins(%a_view, %b_view
            : memref<16x32xi8, strided<[32, 1], offset: ?>>,
              memref<32x16xi8, strided<[64, 1], offset: ?>>)
        outs(%c_view : memref<16x16xi32, strided<[64, 1], offset: ?>>)
    }
  }
  return
}

// CHECK-LABEL: func.func @j_outer_i_inner
// CHECK: %[[IA:.*]] = memref.alloc() {{.*}} : memref<16x32xi8>
// CHECK-NEXT: %[[IB:.*]] = memref.alloc() {{.*}} : memref<32x16xi8>
// CHECK-NEXT: %[[IC:.*]] = memref.alloc() {{.*}} : memref<16x16xi32>
// CHECK-NEXT: scf.for
// CHECK: %[[IB_SRC:.*]] = memref.subview
// CHECK-NEXT: linalg.copy ins(%[[IB_SRC]]{{.*}}) outs(%[[IB]] : memref<32x16xi8>)
// CHECK-NEXT: scf.for
// CHECK: linalg.copy ins(%{{.*}}) outs(%[[IA]] : memref<16x32xi8>)
// CHECK-NEXT: linalg.copy ins(%{{.*}}) outs(%[[IC]] : memref<16x16xi32>)
// CHECK: linalg.matmul {{.*}}ins(%[[IA]], %[[IB]] : memref<16x32xi8>, memref<32x16xi8>)
// CHECK-NEXT: linalg.copy ins(%[[IC]] : memref<16x16xi32>) outs(%{{.*}})
