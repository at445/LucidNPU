// BufferInfo on promote output: hardware-independent role, bytes, seed, live
// intervals, copy_in/copy_out and loop ownership. Row conversion and SPAD/ACC
// placement are deferred to capacity/address planning.
// RUN: lucid-opt %s --promote --buffer-info | FileCheck %s

// A 10x13xi8 tile is 130 bytes, B 13x8xi8 is 104 bytes, C 10x8xi32 is 320 bytes.
func.func @byte_sizes(%A: memref<10x13xi8>, %B: memref<13x8xi8>,
                      %C: memref<10x8xi32>) {
  linalg.matmul ins(%A, %B : memref<10x13xi8>, memref<13x8xi8>)
      outs(%C : memref<10x8xi32>)
  return
}

// CHECK: Function @byte_sizes: BufferInfo: buffers=3
// CHECK: root={{.*}} role=A bytes=130 seed=loaded
// CHECK-SAME: owning_loop=none copy_in=1 copy_out=0 initializers=1
// CHECK: root={{.*}} role=B bytes=104 seed=loaded
// CHECK-SAME: owning_loop=none copy_in=1 copy_out=0 initializers=1
// CHECK: root={{.*}} role=C bytes=320 seed=loaded
// CHECK-SAME: owning_loop=none copy_in=1 copy_out=1 initializers=1

// A local allocation inside a loop: owning_loop=scf.for, and local matmul A
// operand is a subview of that local root (still traced to one root).
func.func @in_loop_root(%A: memref<32x16xi8>, %B: memref<16x16xi8>,
                        %C: memref<16x16xi32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  scf.for %i = %c0 to %c32 step %c16 {
    %a = memref.alloc() : memref<32x16xi8>
    linalg.copy ins(%A : memref<32x16xi8>) outs(%a : memref<32x16xi8>)
    %a_sub = memref.subview %a[0, 0] [16, 16] [1, 1]
      : memref<32x16xi8> to memref<16x16xi8, strided<[16, 1]>>
    linalg.matmul
      ins(%a_sub, %B : memref<16x16xi8, strided<[16, 1]>>,
          memref<16x16xi8>)
      outs(%C : memref<16x16xi32>)
  }
  return
}

// CHECK: Function @in_loop_root: BufferInfo: buffers=3
// CHECK: root={{.*}} role=A bytes=256 seed=loaded
// CHECK-SAME: owning_loop=scf.for copy_in=1 copy_out=0 initializers=1
// CHECK: root={{.*}} role=B bytes=256 seed=loaded
// CHECK-SAME: owning_loop=scf.for copy_in=1 copy_out=0 initializers=1
// CHECK: root={{.*}} role=C bytes=1024 seed=loaded
// CHECK-SAME: owning_loop=scf.for copy_in=1 copy_out=1 initializers=1
