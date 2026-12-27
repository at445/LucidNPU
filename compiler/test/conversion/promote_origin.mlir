// Distinguish promote-created staging allocs (lucid.promoted = true) from
// pre-existing local allocations (no lucid.promoted attribute).
// RUN: lucid-opt %s --promote | FileCheck %s

// Pre-existing alloc initialized by a copy is reused as-is and is NOT tagged.
func.func @preexisting_local(
    %A: memref<16x16xi8>, %B: memref<16x16xi8>, %C: memref<16x16xi32>) {
  %a_local = memref.alloc() : memref<16x16xi8>
  linalg.copy ins(%A : memref<16x16xi8>) outs(%a_local : memref<16x16xi8>)
  linalg.matmul ins(%a_local, %B : memref<16x16xi8>, memref<16x16xi8>)
      outs(%C : memref<16x16xi32>)
  return
}

// CHECK-LABEL: func.func @preexisting_local
// CHECK-NEXT: %[[PRE_A:.*]] = memref.alloc() : memref<16x16xi8>
// CHECK-NEXT: linalg.copy
// CHECK: %[[NEW_B:.*]] = memref.alloc() {lucid.promoted = true} : memref<16x16xi8>
// CHECK: %[[NEW_C:.*]] = memref.alloc() {lucid.promoted = true} : memref<16x16xi32>
// CHECK: linalg.matmul {lucid.seed = "loaded"} ins(%[[PRE_A]], %[[NEW_B]]
