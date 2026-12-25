// Baseline macro Perf lowering of 3.1_singlebuffer_promoted.mlir (HAND-WRITTEN).
// One local A/B/C tile is reused for each macro-row. The synchronous loop
// reuses B/C after each tile's matmul and C store. No multibuffer or pipeline
// is required for a valid Perf lowering. Array instruction splitting is later.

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

    %done:4 = scf.for %i = %c0 to %c512 step %c128
        iter_args(%prev_a = %free, %prev_b = %free,
                  %prev_c = %free, %prev_mm = %free)
        -> (!perf.token, !perf.token, !perf.token, !perf.token) {
      %a_src = memref.subview %A[%i, 0] [128, 512] [1, 1]
        : memref<512x512xi8>
          to memref<128x512xi8, strided<[512, 1], offset: ?>>
      %la = perf.dma_load %a_src, %a [%prev_a, %prev_mm] {
        bytes = 65536, resource = #perf.res<"dma_read", 0>
      } : (memref<128x512xi8, strided<[512, 1], offset: ?>>,
           memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
           !perf.token, !perf.token) -> !perf.token

      %row:3 = scf.for %j = %c0 to %c512 step %c64
          iter_args(%b_tail = %prev_b, %c_tail = %prev_c, %mm_tail = %la)
          -> (!perf.token, !perf.token, !perf.token) {
        %b_src = memref.subview %B[0, %j] [512, 64] [1, 1]
          : memref<512x512xi8>
            to memref<512x64xi8, strided<[512, 1], offset: ?>>
        %c_src = memref.subview %C[%i, %j] [128, 64] [1, 1]
          : memref<512x512xi32>
            to memref<128x64xi32, strided<[512, 1], offset: ?>>
        %lb = perf.dma_load %b_src, %b [%b_tail, %mm_tail] {
          bytes = 32768, resource = #perf.res<"dma_read", 0>
        } : (memref<512x64xi8, strided<[512, 1], offset: ?>>,
             memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
             !perf.token, !perf.token) -> !perf.token
        %lc = perf.dma_load %c_src, %c [%c_tail, %mm_tail] {
          bytes = 32768, resource = #perf.res<"dma_read", 0>
        } : (memref<128x64xi32, strided<[512, 1], offset: ?>>,
             memref<128x64xi32, #perf.space<"acc", 0, 512>>,
             !perf.token, !perf.token) -> !perf.token
        %mm = perf.matmul %a, %b, %c, %c [%la, %lb, %lc, %mm_tail] {
          m = 128, n = 64, k = 512,
          accumulate = "fresh", writeback = true,
          resource = #perf.res<"array", 0>
        } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
             memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
             memref<128x64xi32, #perf.space<"acc", 0, 512>>,
             memref<128x64xi32, #perf.space<"acc", 0, 512>>,
             !perf.token, !perf.token, !perf.token, !perf.token)
            -> !perf.token
        %st = perf.dma_store %c, %c_src [%mm] {
          bytes = 32768, resource = #perf.res<"dma_write", 0>
        } : (memref<128x64xi32, #perf.space<"acc", 0, 512>>,
             memref<128x64xi32, strided<[512, 1], offset: ?>>,
             !perf.token) -> !perf.token
        scf.yield %lb, %st, %mm : !perf.token, !perf.token, !perf.token
      }
      scf.yield %row#2, %row#0, %row#1, %row#2
        : !perf.token, !perf.token, !perf.token, !perf.token
    }
    perf.fence [%done#2]
    return %C : memref<512x512xi32>
  }
}
