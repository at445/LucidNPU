// Macro Perf lowering of 4.1_multibuffer_promoted.mlir (HAND-WRITTEN).
// A is single-buffered; B/C have independent double-buffer slots. No software
// pipelining (prologue/steady/epilogue retiming) is applied yet, but tokens
// already let S(t-1) overlap L(t)/K(t) on the other slot; stage 5 retimes it.
// Array instruction splitting is a later step. C uses 512 ACC rows per slot.
//
// Token chains (5 iter_args, named by what they guard):
//   - b{x}_pre_use: previous use of B slot x (last matmul reading b{x}).
//       Next dma_load B{x} waits on it (WAR); previous load B{x} -> matmul
//       makes the load's WAW transitive.
//   - c{x}_pre_write: previous writeback of C tile x (last dma_store writing
//       DRAM C; also the last reader of on-chip cbuf{x}). Next dma_load C{x}
//       waits on it (WAR on cbuf{x}); load C{x} -> matmul C{x} -> store C{x}
//       makes on-chip writes transitive (WAW).
//   - a_per_write: latest access to A before this iteration. Seeded with %la
//       (this row's A load) and advanced to this iteration's mm each step.
//       At t=0 it carries %la (RAW on A); at t>=1 it carries mm(t-1), which
//       is both R6 array ordering (mm(t-1) < mm(t)) and transitive RAW on A
//       (and on %la itself). Next row's dma_load A waits on %a_last_use,
//       the last mm of the previous j loop (WAR on A), independent of j
//       trip-count parity.
//   - Inside scf.for, pre_* means "as of before this iteration". For B and C,
//     the unused slot passes pre_* through scf.if unchanged, while a_per_write
//     is advanced on both branches (A is used by both). At row boundaries,
//     last_* holds the corresponding tail after the whole j loop.
//   - The final stores of slot 0 and slot 1 are mutually incomparable, so
//     perf.fence joins both C-slot store tails [%done#2, %done#3].

module {
  func.func @matmul(%A: memref<512x512xi8>,
                    %B: memref<512x512xi8>,
                    %C: memref<512x512xi32>) -> memref<512x512xi32> {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c512 = arith.constant 512 : index

    %b0 = perf.alloc : memref<512x64xi8, #perf.space<"spad", 4096, 2048>>
    %b1 = perf.alloc : memref<512x64xi8, #perf.space<"spad", 6144, 2048>>
    %cbuf0 = perf.alloc : memref<128x64xi32, #perf.space<"acc", 0, 512>>
    %cbuf1 = perf.alloc : memref<128x64xi32, #perf.space<"acc", 512, 512>>

    %done:5 = scf.for %i = %c0 to %c512 step %c128
        iter_args(%b0_last_use = %free, %b1_last_use = %free,
                  %c0_last_write = %free, %c1_last_write = %free,
                  %a_last_use = %free)
        -> (!perf.token, !perf.token, !perf.token, !perf.token, !perf.token) {
      %a = perf.alloc : memref<128x512xi8, #perf.space<"spad", 0, 4096>>
      %a_src = memref.subview %A[%i, 0] [128, 512] [1, 1] : memref<512x512xi8> to memref<128x512xi8, strided<[512, 1], offset: ?>>
      %la = perf.dma_load %a_src, %a [%a_last_use] { bytes = 65536, resource = #perf.res<"dma_read", 0> } : (memref<128x512xi8, strided<[512, 1], offset: ?>>, memref<128x512xi8, #perf.space<"spad", 0, 4096>>, !perf.token) -> !perf.token

      %tile:5 = scf.for %j = %c0 to %c512 step %c64
          iter_args(%b0_pre_use = %b0_last_use, %b1_pre_use = %b1_last_use,
                    %c0_pre_write = %c0_last_write, %c1_pre_write = %c1_last_write,
                    %a_per_write = %la)
          -> (!perf.token, !perf.token, !perf.token, !perf.token, !perf.token) {
        %tile_index = arith.divui %j, %c64 : index
        %parity = arith.remui %tile_index, %c2 : index
        %use_b0 = arith.cmpi eq, %parity, %c0 : index
        %b_src = memref.subview %B[0, %j] [512, 64] [1, 1] : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: ?>>
        %c_src = memref.subview %C[%i, %j] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>

        %next:5 = scf.if %use_b0
            -> (!perf.token, !perf.token, !perf.token, !perf.token, !perf.token) {
          %lb = perf.dma_load %b_src, %b0 [%b0_pre_use] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<512x64xi8, strided<[512, 1], offset: ?>>, memref<512x64xi8, #perf.space<"spad", 4096, 2048>>, !perf.token) -> !perf.token
          %lc = perf.dma_load %c_src, %cbuf0 [%c0_pre_write] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<128x64xi32, strided<[512, 1], offset: ?>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, !perf.token) -> !perf.token
          %mm0 = perf.matmul %a, %b0, %cbuf0, %cbuf0 [%lb, %lc, %a_per_write] { m = 128, n = 64, k = 512, accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0> } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>, memref<512x64xi8, #perf.space<"spad", 4096, 2048>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, !perf.token, !perf.token, !perf.token) -> !perf.token
          %st0 = perf.dma_store %cbuf0, %c_src [%mm0] { bytes = 32768, resource = #perf.res<"dma_write", 0> } : (memref<128x64xi32, #perf.space<"acc", 0, 512>>, memref<128x64xi32, strided<[512, 1], offset: ?>>, !perf.token) -> !perf.token
          scf.yield %mm0, %b1_pre_use, %st0, %c1_pre_write, %mm0
            : !perf.token, !perf.token, !perf.token, !perf.token, !perf.token
        } else {
          %lb = perf.dma_load %b_src, %b1 [%b1_pre_use] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<512x64xi8, strided<[512, 1], offset: ?>>, memref<512x64xi8, #perf.space<"spad", 6144, 2048>>, !perf.token) -> !perf.token
          %lc = perf.dma_load %c_src, %cbuf1 [%c1_pre_write] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<128x64xi32, strided<[512, 1], offset: ?>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, !perf.token) -> !perf.token
          %mm1 = perf.matmul %a, %b1, %cbuf1, %cbuf1 [%lb, %lc, %a_per_write] { m = 128, n = 64, k = 512, accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0> } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>, memref<512x64xi8, #perf.space<"spad", 6144, 2048>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, !perf.token, !perf.token, !perf.token) -> !perf.token
          %st1 = perf.dma_store %cbuf1, %c_src [%mm1] { bytes = 32768, resource = #perf.res<"dma_write", 0> } : (memref<128x64xi32, #perf.space<"acc", 512, 512>>, memref<128x64xi32, strided<[512, 1], offset: ?>>, !perf.token) -> !perf.token
          scf.yield %b0_pre_use, %mm1, %c0_pre_write, %st1, %mm1
            : !perf.token, !perf.token, !perf.token, !perf.token, !perf.token
        }
        scf.yield %next#0, %next#1, %next#2, %next#3, %next#4
          : !perf.token, !perf.token, !perf.token, !perf.token, !perf.token
      }
      scf.yield %tile#0, %tile#1, %tile#2, %tile#3, %tile#4
        : !perf.token, !perf.token, !perf.token, !perf.token, !perf.token
    }
    perf.fence [%done#2, %done#3]
    return %C : memref<512x512xi32>
  }
}
