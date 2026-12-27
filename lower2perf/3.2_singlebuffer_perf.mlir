// Baseline macro Perf lowering of 3.1_singlebuffer_promoted.mlir (HAND-WRITTEN).
// One local A/B/C tile is reused for each macro-row. The synchronous loop
// reuses B/C after each tile's matmul and C store. No multibuffer or pipeline
// is required for a valid Perf lowering. Array instruction splitting is later.
//
// Minimal happens-before tokens (redundant transitive edges removed):
//   A reuses: next row's dma_load A waits for the last matmul that read A.
//   B reuses: dma_load B(k) waits for matmul(k-1) (WAR). dma_load B(k-1)
//             completes before matmul(k-1) (RAW), so B WAW is transitive.
//   C reuses: dma_load C(k) waits for dma_store C(k-1) (WAR). store(k) waits
//             for matmul(k) (RAW), so C WAW and matmul array ordering are
//             transitive through the store/load chain.

module {
  func.func @matmul(%A: memref<512x512xi8>,
                    %B: memref<512x512xi8>,
                    %C: memref<512x512xi32>) -> memref<512x512xi32> {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c512 = arith.constant 512 : index

    %a = perf.alloc : memref<128x512xi8, #perf.space<"spad", 0, 4096>>
    %b = perf.alloc : memref<512x64xi8, #perf.space<"spad", 4096, 2048>>
    %c = perf.alloc : memref<128x64xi32, #perf.space<"acc", 0, 512>>

    %done:2 = scf.for %i = %c0 to %c512 step %c128
        iter_args(%row_mm = %free, %row_st = %free)
        -> (!perf.token, !perf.token) {
      %a_src = memref.subview %A[%i, 0] [128, 512] [1, 1] : memref<512x512xi8> to memref<128x512xi8, strided<[512, 1], offset: ?>>
      %la = perf.dma_load %a_src, %a [%row_mm] { bytes = 65536, resource = #perf.res<"dma_read", 0> } : (memref<128x512xi8, strided<[512, 1], offset: ?>>, memref<128x512xi8, #perf.space<"spad", 0, 4096>>, !perf.token) -> !perf.token

      %row:2 = scf.for %j = %c0 to %c512 step %c64
          iter_args(%mm_tail = %la, %c_tail = %row_st)
          -> (!perf.token, !perf.token) {
        %b_src = memref.subview %B[0, %j] [512, 64] [1, 1] : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: ?>>
        %c_src = memref.subview %C[%i, %j] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
        %lb = perf.dma_load %b_src, %b [%mm_tail] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<512x64xi8, strided<[512, 1], offset: ?>>, memref<512x64xi8, #perf.space<"spad", 4096, 2048>>, !perf.token) -> !perf.token
        %lc = perf.dma_load %c_src, %c [%c_tail] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<128x64xi32, strided<[512, 1], offset: ?>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, !perf.token) -> !perf.token
        %mm = perf.matmul %a, %b, %c, %c [%lb, %lc] { m = 128, n = 64, k = 512, accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0> } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>, memref<512x64xi8, #perf.space<"spad", 4096, 2048>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, !perf.token, !perf.token) -> !perf.token
        %st = perf.dma_store %c, %c_src [%mm] { bytes = 32768, resource = #perf.res<"dma_write", 0> } : (memref<128x64xi32, #perf.space<"acc", 0, 512>>, memref<128x64xi32, strided<[512, 1], offset: ?>>, !perf.token) -> !perf.token
        scf.yield %mm, %st : !perf.token, !perf.token
      }
      scf.yield %row#0, %row#1 : !perf.token, !perf.token
    }
    perf.fence [%done#1]
    return %C : memref<512x512xi32>
  }
}
