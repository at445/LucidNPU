// LowerToPerf: zero-seeded local C tile omits both the C DMA load and the
// optional D operand on perf.matmul (hardware zero seed).
// RUN: lucid-opt %s --promote --lower-to-perf='target-file=%inputs/gemmini_target.mlir' | FileCheck %s

func.func @zero_seed_matmul(%A: memref<32x8xi8>, %B: memref<8x32xi8>,
                            %C: memref<32x32xi32>) {
  %zero = arith.constant 0 : i32
  %out_dram = memref.alloc() : memref<32x32xi32>
  linalg.fill ins(%zero : i32) outs(%out_dram : memref<32x32xi32>)
  %a_loc = memref.alloc() : memref<32x8xi8>
  %b_loc = memref.alloc() : memref<8x32xi8>
  linalg.copy ins(%A : memref<32x8xi8>) outs(%a_loc : memref<32x8xi8>)
  linalg.copy ins(%B : memref<8x32xi8>) outs(%b_loc : memref<8x32xi8>)
  linalg.matmul ins(%a_loc, %b_loc : memref<32x8xi8>, memref<8x32xi8>)
      outs(%out_dram : memref<32x32xi32>)
  linalg.copy ins(%out_dram : memref<32x32xi32>) outs(%C : memref<32x32xi32>)
  return
}

// CHECK-LABEL: func.func @zero_seed_matmul
// CHECK: [[ALLOCC:%[0-9]+]] = perf.alloc : memref<32x32xi32, #perf.space<"acc", 0, 64>>
// CHECK: [[ALLOCA:%[0-9]+]] = perf.alloc : memref<32x8xi8, #perf.space<"spad", {{[0-9]+}}, 16>>
// CHECK: [[ALLOCB:%[0-9]+]] = perf.alloc : memref<8x32xi8, #perf.space<"spad", {{[0-9]+}}, 16>>
// CHECK: perf.dma_load %{{[a-zA-Z0-9_]+}}, [[ALLOCA]]
// CHECK: perf.dma_load %{{[a-zA-Z0-9_]+}}, [[ALLOCB]]
// CHECK-NOT: perf.dma_load
// CHECK: perf.matmul [[ALLOCA]], [[ALLOCB]], [[ALLOCC]][%{{[a-zA-Z0-9_]+}}
// CHECK: perf.dma_store [[ALLOCC]]
// CHECK-NOT: linalg.fill
