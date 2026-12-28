// The standalone top-level --target-file option is a CI convenience honored
// by every target-consuming pass, without appearing inside any pass option.
// RUN: lucid-opt %s --promote --target-file=%inputs/gemmini_target.mlir --capacity-plan | FileCheck %s

func.func @matmul_tiles(%A: memref<32x32xi8>, %B: memref<32x64xi8>,
                        %C: memref<32x64xi32>) {
  linalg.matmul ins(%A, %B : memref<32x32xi8>, memref<32x64xi8>)
      outs(%C : memref<32x64xi32>)
  return
}

// CHECK-LABEL: Function @matmul_tiles: CapacityPlan: spaces=2
// CHECK: space=spad peak_rows=192 capacity_rows=16384 peak_bytes=3072
