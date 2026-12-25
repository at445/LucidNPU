// Hoist the full numerical copy/fill initialization of a matmul input.
// RUN: lucid-opt %s --hoist-allocations | FileCheck %s

func.func @copy_fill_input(
    %A: memref<16x32xi8>, %B: memref<32x16xi8>, %C: memref<16x16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0 : i8
  scf.for %i = %c0 to %c16 step %c1 {
    %local = memref.alloc() : memref<16x32xi8>
    linalg.copy ins(%A : memref<16x32xi8>) outs(%local : memref<16x32xi8>)
    linalg.fill ins(%zero : i8) outs(%local : memref<16x32xi8>)
    linalg.matmul
      ins(%local, %B : memref<16x32xi8>, memref<32x16xi8>)
      outs(%C : memref<16x16xi32>)
    memref.dealloc %local : memref<16x32xi8>
  }
  return
}

// CHECK-LABEL: func.func @copy_fill_input
// CHECK: %[[LOCAL:.*]] = memref.alloc() : memref<16x32xi8>
// CHECK-NEXT: linalg.copy ins(%{{.*}}) outs(%[[LOCAL]] : memref<16x32xi8>)
// CHECK-NEXT: linalg.fill ins(%{{.*}}) outs(%[[LOCAL]] : memref<16x32xi8>)
// CHECK-NEXT: scf.for
// CHECK: linalg.matmul {{.*}}ins(%[[LOCAL]], %{{.*}} : memref<16x32xi8>, memref<32x16xi8>)
// CHECK: memref.dealloc %[[LOCAL]] : memref<16x32xi8>
