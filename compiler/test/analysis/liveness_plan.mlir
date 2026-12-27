// LivenessPlan built from BufferInfo: intervals, loop carries on promoted IR
// (positions are dense indices 0..M-1 over memory statements touching local
// tile roots; pure SSA ops do not create slots).
// RUN: lucid-opt %s --liveness-plan | FileCheck %s

// Basic promote output: A load (0), B load (1), C load (2), matmul (3), store C (4).
func.func @basic(%A: memref<16x16xi8>, %B: memref<16x16xi8>,
                 %C: memref<16x16xi32>) {
  %a = memref.alloc() : memref<16x16xi8>
  %b = memref.alloc() : memref<16x16xi8>
  %c = memref.alloc() : memref<16x16xi32>
  linalg.copy ins(%A : memref<16x16xi8>) outs(%a : memref<16x16xi8>)
  linalg.copy ins(%B : memref<16x16xi8>) outs(%b : memref<16x16xi8>)
  linalg.copy ins(%C : memref<16x16xi32>) outs(%c : memref<16x16xi32>)
  linalg.matmul ins(%a, %b : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c : memref<16x16xi32>) {lucid.seed = "loaded"}
  linalg.copy ins(%c : memref<16x16xi32>) outs(%C : memref<16x16xi32>)
  return
}

// CHECK-LABEL: Function @basic: LivenessPlan: buffers=3
// CHECK: role=A intervals={0..4} loop_carried=no
// CHECK: role=B intervals={1..4} loop_carried=no
// CHECK: role=C intervals={2..5} loop_carried=no

// Two separate uses of the same local root %a separated by a gap where an
// unrelated tile %a2 is loaded and computed. %a must split into two
// non-overlapping intervals, whereas a single min/max box would span the gap.
func.func @two_segments(%s1: memref<16x16xi8>, %s2: memref<16x16xi8>,
                        %out: memref<16x16xi32>) {
  %a = memref.alloc() : memref<16x16xi8>
  %a2 = memref.alloc() : memref<16x16xi8>
  %b = memref.alloc() : memref<16x16xi8>
  %c = memref.alloc() : memref<16x16xi32>
  %z = arith.constant 0 : i32
  // Seg 1 of %a (pos 0..3):
  linalg.copy ins(%s1 : memref<16x16xi8>) outs(%a : memref<16x16xi8>)
  linalg.copy ins(%s1 : memref<16x16xi8>) outs(%b : memref<16x16xi8>)
  linalg.fill ins(%z : i32) outs(%c : memref<16x16xi32>)
  linalg.matmul ins(%a, %b : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c : memref<16x16xi32>) {lucid.seed = "zero"}
  // Gap: unrelated %a2 loaded (pos 4) and matmul (pos 5):
  linalg.copy ins(%s2 : memref<16x16xi8>) outs(%a2 : memref<16x16xi8>)
  linalg.matmul ins(%a2, %b : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c : memref<16x16xi32>) {lucid.seed = "zero"}
  // Seg 2 of %a: reload (pos 6) and matmul (pos 7):
  linalg.copy ins(%s2 : memref<16x16xi8>) outs(%a : memref<16x16xi8>)
  linalg.matmul ins(%a, %b : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c : memref<16x16xi32>) {lucid.seed = "zero"}
  linalg.copy ins(%c : memref<16x16xi32>) outs(%out : memref<16x16xi32>)
  return
}

// CHECK-LABEL: Function @two_segments: LivenessPlan: buffers=4
// CHECK: intervals={0..4, 6..8} loop_carried=no
// CHECK: intervals={4..6} loop_carried=no

// Loop-carried accumulator: C is zero-initialized outside scf.for and
// read+written each iteration before redefinition on next iteration's
// back-edge -> loop_carried=yes and C stays live across the whole loop body.
// A and B are loop-invariant tiles loaded once outside -> no loop carry.
func.func @loop_carried_acc(%A: memref<16x16xi8>, %B: memref<16x16xi8>,
                            %Out: memref<16x16xi32>) {
  %al = memref.alloc() : memref<16x16xi8>
  %bl = memref.alloc() : memref<16x16xi8>
  %cl = memref.alloc() : memref<16x16xi32>
  %z = arith.constant 0 : i32
  linalg.fill ins(%z : i32) outs(%cl : memref<16x16xi32>)
  linalg.copy ins(%A : memref<16x16xi8>) outs(%al : memref<16x16xi8>)
  linalg.copy ins(%B : memref<16x16xi8>) outs(%bl : memref<16x16xi8>)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %j = %c0 to %c4 step %c1 {
    linalg.matmul ins(%al, %bl : memref<16x16xi8>, memref<16x16xi8>)
        outs(%cl : memref<16x16xi32>) {lucid.seed = "loaded"}
  }
  linalg.copy ins(%cl : memref<16x16xi32>) outs(%Out : memref<16x16xi32>)
  return
}

// C fill at pos 0, A load at 1, B load at 2, loop body matmul at 3, store at 4.
// CHECK-LABEL: Function @loop_carried_acc: LivenessPlan: buffers=3
// CHECK: intervals={1..4} loop_carried=no
// CHECK: intervals={2..4} loop_carried=no
// CHECK: intervals={0..5} loop_carried=yes
