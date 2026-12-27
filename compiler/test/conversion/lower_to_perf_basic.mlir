// LowerToPerf: macro lowering of promote-tagged local tiles into perf.alloc /
// perf.dma_load / perf.matmul / perf.dma_store with token dependencies, keeping
// scf.for loops intact for downstream unrolling/expansion.
// RUN: lucid-opt %s --promote --lower-to-perf='target-file=%inputs/gemmini_target.mlir' | FileCheck %s

func.func @loaded_matmul(%A: memref<32x64xi8>, %B: memref<64x32xi8>,
                         %C: memref<32x32xi32>) -> memref<32x32xi32> {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  scf.for %k = %c0 to %c64 step %c8 {
    %a_view = memref.subview %A[0, %k] [32, 8] [1, 1]
      : memref<32x64xi8> to memref<32x8xi8, strided<[64, 1], offset: ?>>
    %b_view = memref.subview %B[%k, 0] [8, 32] [1, 1]
      : memref<64x32xi8> to memref<8x32xi8, strided<[32, 1], offset: ?>>
    %a_loc = memref.alloc() : memref<32x8xi8>
    %b_loc = memref.alloc() : memref<8x32xi8>
    linalg.copy ins(%a_view : memref<32x8xi8, strided<[64, 1], offset: ?>>)
                outs(%a_loc : memref<32x8xi8>)
    linalg.copy ins(%b_view : memref<8x32xi8, strided<[32, 1], offset: ?>>)
                outs(%b_loc : memref<8x32xi8>)
    linalg.matmul ins(%a_loc, %b_loc : memref<32x8xi8>, memref<8x32xi8>)
        outs(%C : memref<32x32xi32>)
    %c_loc = memref.alloc() : memref<32x32xi32>
    linalg.copy ins(%C : memref<32x32xi32>) outs(%c_loc : memref<32x32xi32>)
    linalg.copy ins(%c_loc : memref<32x32xi32>) outs(%C : memref<32x32xi32>)
  }
  return %C : memref<32x32xi32>
}

// CHECK-LABEL: func.func @loaded_matmul
// CHECK: [[FREE:%[0-9]+]] = perf.token.init
// SPAD: A tile 32*8=256B -> 16 rows, B tile 8*32=256B -> 16 rows.
// ACC:  C tile 32*32*4=4096B -> 64 rows.
// CHECK: [[ALLOCA:%[0-9]+]] = perf.alloc : memref<32x8xi8, #perf.space<"spad", {{[0-9]+}}, 16>>
// CHECK: [[ALLOCB:%[0-9]+]] = perf.alloc : memref<8x32xi8, #perf.space<"spad", {{[0-9]+}}, 16>>
// CHECK: [[ALLOCC:%[0-9]+]] = perf.alloc : memref<32x32xi32, #perf.space<"acc", 0, 64>>
// CHECK: scf.for %{{[a-zA-Z0-9_]+}} = %{{[a-zA-Z0-9_]+}} to %{{[a-zA-Z0-9_]+}} step %{{[a-zA-Z0-9_]+}} iter_args(
// CHECK: perf.dma_load %{{[a-zA-Z0-9_]+}}, [[ALLOCA]]
// CHECK: perf.dma_load %{{[a-zA-Z0-9_]+}}, [[ALLOCB]]
// CHECK: perf.dma_load %{{[a-zA-Z0-9_]+}}, [[ALLOCC]]
// Loaded seed passes C as the 4th operand (D = C).
// CHECK: perf.matmul [[ALLOCA]], [[ALLOCB]], [[ALLOCC]], [[ALLOCC]]
// CHECK: perf.dma_store [[ALLOCC]], %{{[a-zA-Z0-9_]+}}
// CHECK: perf.fence[
// CHECK: return %{{[a-zA-Z0-9_]+}} : memref<32x32xi32>
// CHECK-NOT: linalg.matmul
// CHECK-NOT: memref.dealloc
