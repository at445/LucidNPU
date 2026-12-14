// RUN: lucid-opt %s | FileCheck %s

module {
  // CHECK-LABEL: func.func @matmul_tile
  func.func @matmul_tile(%A: memref<256xi8>, %B: memref<256xi8>, %C: memref<256xi32>) {
    %free = perf.token.init
    %a = perf.alloc : memref<256xi8, #perf.space<"spad", 0, 16>>
    %b = perf.alloc : memref<256xi8, #perf.space<"spad", 16, 16>>
    %c = perf.alloc : memref<256xi32, #perf.space<"acc", 0, 16>>
    %la = perf.dma_load %A, %a [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<256xi8>, memref<256xi8, #perf.space<"spad", 0, 16>>, !perf.token) -> !perf.token
    %lb = perf.dma_load %B, %b [%free] {bytes = 256, resource = #perf.res<"dma_read", 0>}
      : (memref<256xi8>, memref<256xi8, #perf.space<"spad", 16, 16>>, !perf.token) -> !perf.token
    // CHECK: perf.matmul
    // CHECK-SAME: accumulate = "fresh"
    // CHECK-SAME: writeback = true
    %done = perf.matmul %a, %b, %c [%la, %lb] {
      m = 16, n = 16, k = 16,
      accumulate = "fresh", writeback = true,
      resource = #perf.res<"array", 0>
    } : (memref<256xi8, #perf.space<"spad", 0, 16>>,
         memref<256xi8, #perf.space<"spad", 16, 16>>,
         memref<256xi32, #perf.space<"acc", 0, 16>>,
         !perf.token, !perf.token) -> !perf.token
    %stored = perf.dma_store %c, %C [%done] {bytes = 1024, resource = #perf.res<"dma_write", 0>}
      : (memref<256xi32, #perf.space<"acc", 0, 16>>, memref<256xi32>, !perf.token) -> !perf.token
    perf.fence [%stored]
    return
  }
}
