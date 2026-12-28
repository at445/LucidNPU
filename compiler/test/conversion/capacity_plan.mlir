// CapacityPlan: converts bytes to rows using target geometry, separates SPAD
// and ACC pools, and computes peaks from LivenessPlan intervals.
// RUN: lucid-opt %s --promote --target-file=%inputs/gemmini_target.mlir --capacity-plan | FileCheck %s

func.func @matmul_tiles(%A: memref<32x32xi8>, %B: memref<32x64xi8>,
                        %C: memref<32x64xi32>) {
  linalg.matmul ins(%A, %B : memref<32x32xi8>, memref<32x64xi8>)
      outs(%C : memref<32x64xi32>)
  return
}

// A: 32*32=1024B -> 1024/16 = 64 SPAD rows.
// B: 32*64=2048B -> 2048/16 = 128 SPAD rows.
// C: 32*64*4=8192B -> 8192/64 = 128 ACC rows.
// Gemmini target capacities: SPAD 256 KiB / 16B = 16384 rows; ACC 64 KiB / 64B = 1024 rows.
// Peak active: all 3 live during matmul, so SPAD peak = 64+128 = 192 rows,
// ACC peak = 128 rows (separate pools).
// CHECK-LABEL: Function @matmul_tiles: CapacityPlan: spaces=2
// CHECK: space=acc peak_rows=128 capacity_rows=1024 peak_bytes=8192
// CHECK: space=spad peak_rows=192 capacity_rows=16384 peak_bytes=3072
// CHECK: buffer #0 space=spad bytes=1024 row_bytes=16 rows=64
// CHECK: buffer #1 space=spad bytes=2048 row_bytes=16 rows=128
// CHECK: buffer #2 space=acc bytes=8192 row_bytes=64 rows=128
