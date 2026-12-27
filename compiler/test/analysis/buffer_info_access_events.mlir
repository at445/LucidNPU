// AccessEvent table: per-root read/write classification and alias resolution
// via views/subviews, ordered by program-event pos.
// RUN: lucid-opt %s --promote --buffer-info='show-accesses' | FileCheck %s

func.func @loaded_c_accesses(%A: memref<32x16xi8>, %B: memref<16x16xi8>,
                             %C: memref<16x16xi32>) {
  %c0 = arith.constant 0 : index
  %av = memref.subview %A[%c0, %c0] [16, 16] [1, 1]
    : memref<32x16xi8> to memref<16x16xi8, strided<[16, 1], offset: ?>>
  linalg.matmul ins(%av, %B : memref<16x16xi8, strided<[16, 1], offset: ?>>,
                    memref<16x16xi8>)
      outs(%C : memref<16x16xi32>)
  return
}

// A is accessed via %av subview -> promoted local root (bytes=256);
// B promoted local root (bytes=256); C promoted local root (bytes=1024).
// CHECK-LABEL: Function @loaded_c_accesses: BufferInfo: buffers=3
// CHECK: AccessEvents: count=7
// CHECK: pos={{[0-9]+}} buf=0(role=A) kind=W op=linalg.copy
// CHECK: pos={{[0-9]+}} buf=1(role=B) kind=W op=linalg.copy
// CHECK: pos={{[0-9]+}} buf=2(role=C) kind=W op=linalg.copy
// CHECK: pos={{[0-9]+}} buf=0(role=A) kind=R op=linalg.matmul
// CHECK: pos={{[0-9]+}} buf=1(role=B) kind=R op=linalg.matmul
// CHECK: pos={{[0-9]+}} buf=2(role=C) kind=RW op=linalg.matmul
// CHECK: pos={{[0-9]+}} buf=2(role=C) kind=R op=linalg.copy

// Pre-existing local zero-filled C: the linalg.fill is a pure Write (W) that
// overwrites old C; the subsequent linalg.matmul still reads+writes C (RW).
func.func @zero_c_accesses(%A: memref<16x16xi8>, %B: memref<16x16xi8>) {
  %z = arith.constant 0 : i32
  %a = memref.alloc() : memref<16x16xi8>
  %b = memref.alloc() : memref<16x16xi8>
  %c = memref.alloc() : memref<16x16xi32>
  linalg.copy ins(%A : memref<16x16xi8>) outs(%a : memref<16x16xi8>)
  linalg.copy ins(%B : memref<16x16xi8>) outs(%b : memref<16x16xi8>)
  linalg.fill ins(%z : i32) outs(%c : memref<16x16xi32>)
  linalg.matmul ins(%a, %b : memref<16x16xi8>, memref<16x16xi8>)
      outs(%c : memref<16x16xi32>) {lucid.seed = "zero"}
  return
}

// CHECK: Function @zero_c_accesses: BufferInfo: buffers=3
// CHECK: AccessEvents: count=6
// CHECK: kind=W op=linalg.copy
// CHECK: kind=W op=linalg.copy
// CHECK: kind=W op=linalg.fill
// CHECK: buf=0(role=A) kind=R op=linalg.matmul
// CHECK: buf=1(role=B) kind=R op=linalg.matmul
// CHECK: buf=2(role=C) kind=RW op=linalg.matmul
