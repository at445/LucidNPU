// AllocationPlan: lifetime-aware base_row assignment; non-overlapping
// lifetimes reuse physical rows, overlapping ones receive disjoint intervals.
// RUN: lucid-opt %s --liveness-plan --allocation-plan='target-file=%inputs/gemmini_target.mlir' | FileCheck %s

// Three 16x16xi8 A/B-like local buffers: each 256B = 16 SPAD rows.
// B0 (role=A) live [0..4), A2 (role=A) live [4..8) -> disjoint, can share rows.
// Give two non-overlapping segments to buffer 0 so that A and A2 time-share.
func.func @reuse_rows(%s1: memref<16x16xi8>, %s2: memref<16x16xi8>,
                      %out: memref<16x16xi32>) {
  %x = memref.alloc() : memref<16x16xi8>   // buffer #0 role=A
  %y = memref.alloc() : memref<16x16xi8>   // buffer #1 role=A (used in gap)
  %b = memref.alloc() : memref<16x16xi8>   // buffer #2 role=B
  %c = memref.alloc() : memref<16x16xi32>  // buffer #3 role=C
  %z = arith.constant 0 : i32

  // pos 0: write x; pos 1: write b; pos 2: fill c; pos 3: matmul(x, b, c)
  linalg.copy ins(%s1 : memref<16x16xi8>) outs(%x : memref<16x16xi8>)
  linalg.copy ins(%s1 : memref<16x16xi8>) outs(%b : memref<16x16xi8>)
  linalg.fill ins(%z : i32) outs(%c : memref<16x16xi32>)
  linalg.matmul ins(%x, %b : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c : memref<16x16xi32>) {lucid.seed = "zero"}

  // pos 4: write y; pos 5: matmul(y, b, c) -- x is dead in pos 4! x can share y's rows.
  linalg.copy ins(%s2 : memref<16x16xi8>) outs(%y : memref<16x16xi8>)
  linalg.matmul ins(%y, %b : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c : memref<16x16xi32>) {lucid.seed = "zero"}

  linalg.copy ins(%c : memref<16x16xi32>) outs(%out : memref<16x16xi32>)
  return
}

// B is role=B (16 rows), A buffers x and y never overlap in time, so x and y
// share base_row=16 while b gets base_row=0 in SPAD.
// CHECK-LABEL: Function @reuse_rows: AllocationPlan: placements=4
// CHECK: buffer #0 space=spad base_row=16 rows=16
// CHECK: buffer #1 space=spad base_row=16 rows=16
// CHECK: buffer #2 space=spad base_row=0 rows=16
// CHECK: buffer #3 space=acc base_row=0 rows=16
