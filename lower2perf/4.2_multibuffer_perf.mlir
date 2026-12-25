// Macro Perf lowering of 4.1_multibuffer_promoted.mlir (HAND-WRITTEN).
// A is single-buffered; B/C have independent double-buffer slots. This stage
// is still synchronous: L(t), K(t), S(t) complete before the next tile starts.
// Per-slot tokens preserve RAW/WAR/WAW without pretending this is a pipeline.
// Array instruction splitting is a later step. C uses 512 ACC rows per slot.

module {
  func.func @matmul(%A: memref<512x512xi8>,
                    %B: memref<512x512xi8>,
                    %C: memref<512x512xi32>) -> memref<512x512xi32> {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c512 = arith.constant 512 : index

    %b0 = perf.alloc : memref<512x64xi8, #perf.space<"spad", 4096, 2048>>
    %b1 = perf.alloc : memref<512x64xi8, #perf.space<"spad", 6144, 2048>>
    %cbuf0 = perf.alloc : memref<128x64xi32, #perf.space<"acc", 0, 512>>
    %cbuf1 = perf.alloc : memref<128x64xi32, #perf.space<"acc", 512, 512>>

    %done:5 = scf.for %i = %c0 to %c512 step %c128
        iter_args(%row_a = %free, %row_b0 = %free, %row_b1 = %free,
                  %row_c0 = %free, %row_c1 = %free)
        -> (!perf.token, !perf.token, !perf.token,
            !perf.token, !perf.token) {
      %a = perf.alloc : memref<128x512xi8, #perf.space<"spad", 0, 4096>>
      %a_src = memref.subview %A[%i, 0] [128, 512] [1, 1]
        : memref<512x512xi8>
          to memref<128x512xi8, strided<[512, 1], offset: ?>>
      %la = perf.dma_load %a_src, %a [%row_a] {
        bytes = 65536, resource = #perf.res<"dma_read", 0>
      } : (memref<128x512xi8, strided<[512, 1], offset: ?>>,
           memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
           !perf.token) -> !perf.token

      %tile:6 = scf.for %j = %c0 to %c512 step %c64
          iter_args(%prev_b0 = %row_b0, %prev_b1 = %row_b1,
                    %prev_c0 = %row_c0, %prev_c1 = %row_c1,
                    %prev_mm = %free, %prev_st = %free)
          -> (!perf.token, !perf.token, !perf.token,
              !perf.token, !perf.token, !perf.token) {
        %tile_index = arith.divui %j, %c64 : index
        %parity = arith.remui %tile_index, %c0 : index
        %use_b0 = arith.cmpi eq, %parity, %c0 : index
        %b_src = memref.subview %B[0, %j] [512, 64] [1, 1]
          : memref<512x512xi8>
            to memref<512x64xi8, strided<[512, 1], offset: ?>>
        %c_src = memref.subview %C[%i, %j] [128, 64] [1, 1]
          : memref<512x512xi32>
            to memref<128x64xi32, strided<[512, 1], offset: ?>>

        %b_done, %c_done, %mm, %st = scf.if %use_b0
            -> (!perf.token, !perf.token, !perf.token, !perf.token) {
          %lb = perf.dma_load %b_src, %b0 [%prev_b0] {
            bytes = 32768, resource = #perf.res<"dma_read", 0>
          } : (memref<512x64xi8, strided<[512, 1], offset: ?>>,
               memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
               !perf.token) -> !perf.token
          %lc = perf.dma_load %c_src, %cbuf0 [%prev_c0] {
            bytes = 32768, resource = #perf.res<"dma_read", 0>
          } : (memref<128x64xi32, strided<[512, 1], offset: ?>>,
               memref<128x64xi32, #perf.space<"acc", 0, 512>>,
               !perf.token) -> !perf.token
          %mm0 = perf.matmul %a, %b0, %cbuf0, %cbuf0
              [%la, %lb, %lc, %prev_mm] {
            m = 128, n = 64, k = 512,
            accumulate = "fresh", writeback = true,
            resource = #perf.res<"array", 0>
          } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
               memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
               memref<128x64xi32, #perf.space<"acc", 0, 512>>,
               memref<128x64xi32, #perf.space<"acc", 0, 512>>,
               !perf.token, !perf.token, !perf.token, !perf.token)
              -> !perf.token
          %st0 = perf.dma_store %cbuf0, %c_src [%mm0, %prev_st] {
            bytes = 32768, resource = #perf.res<"dma_write", 0>
          } : (memref<128x64xi32, #perf.space<"acc", 0, 512>>,
               memref<128x64xi32, strided<[512, 1], offset: ?>>,
               !perf.token, !perf.token) -> !perf.token
          scf.yield %lb, %lc, %mm0, %st0
            : !perf.token, !perf.token, !perf.token, !perf.token
        } else {
          %lb = perf.dma_load %b_src, %b1 [%prev_b1] {
            bytes = 32768, resource = #perf.res<"dma_read", 0>
          } : (memref<512x64xi8, strided<[512, 1], offset: ?>>,
               memref<512x64xi8, #perf.space<"spad", 6144, 2048>>,
               !perf.token) -> !perf.token
          %lc = perf.dma_load %c_src, %cbuf1 [%prev_c1] {
            bytes = 32768, resource = #perf.res<"dma_read", 0>
          } : (memref<128x64xi32, strided<[512, 1], offset: ?>>,
               memref<128x64xi32, #perf.space<"acc", 512, 512>>,
               !perf.token) -> !perf.token
          %mm1 = perf.matmul %a, %b1, %cbuf1, %cbuf1
              [%la, %lb, %lc, %prev_mm] {
            m = 128, n = 64, k = 512,
            accumulate = "fresh", writeback = true,
            resource = #perf.res<"array", 0>
          } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
               memref<512x64xi8, #perf.space<"spad", 6144, 2048>>,
               memref<128x64xi32, #perf.space<"acc", 512, 512>>,
               memref<128x64xi32, #perf.space<"acc", 512, 512>>,
               !perf.token, !perf.token, !perf.token, !perf.token)
              -> !perf.token
          %st1 = perf.dma_store %cbuf1, %c_src [%mm1, %prev_st] {
            bytes = 32768, resource = #perf.res<"dma_write", 0>
          } : (memref<128x64xi32, #perf.space<"acc", 512, 512>>,
               memref<128x64xi32, strided<[512, 1], offset: ?>>,
               !perf.token, !perf.token) -> !perf.token
          scf.yield %lb, %lc, %mm1, %st1
            : !perf.token, !perf.token, !perf.token, !perf.token
        }
        scf.yield %b_done, %c_done, %mm, %st, %mm, %st
          : !perf.token, !perf.token, !perf.token,
            !perf.token, !perf.token, !perf.token
      }
      scf.yield %tile#4, %tile#0, %tile#1, %tile#5, %tile#5
        : !perf.token, !perf.token, !perf.token, !perf.token, !perf.token
    }
    perf.fence [%done#3, %done#4]
    return %C : memref<512x512xi32>
  }
}
