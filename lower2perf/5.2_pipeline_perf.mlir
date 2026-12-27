// Macro Perf lowering of 5.1_pipeline_promoted.mlir (HAND-WRITTEN).
// The schedule and per-slot token dependences correspond to that promoted IR.
// Array instruction splitting is a later step.
//
// This is a design artifact, not the output of an implemented conversion pass.
// It deliberately preserves the C copy-in: the source linalg.matmul accumulates
// onto its initial output. perf.matmul therefore uses D = C = the same slot,
// with accumulate = "fresh" and writeback = true. Dropping LC would require a
// separate semantic decision to use seed = 0 instead.
//
// This version uses only existing #perf.space<name, base, rows> attributes
// and ordinary scf.for/scf.if; there are no cyclic/ring/token-distance
// extensions. B and C double buffers are four independent static allocations,
// not rings with dynamic-offset subviews. Physical rows assume 16-byte SPAD
// rows and 64-byte ACC rows:
//   A:     SPAD [0, 4096)
//   B0/B1: SPAD [4096, 6144) / [6144, 8192)
//   C0/C1: ACC  [0, 512) / [512, 1024)
// Every on-chip Perf buffer has a statically known physical interval.
//
// No perf.token_distances extension is used. All loop-carried arguments have
// the ordinary distance-one scf.for meaning. Tokens identify dynamic operation
// instances; their required release phases (input consumed versus op done) are
// a separate simulation issue.
//
// Schedule per i-row:
//   prologue: L(0); L(1) K(0)
//   kernel k = 0..5: S(k), K(k+1), L(k+2)
//   epilogue: K(7), S(6), S(7)
// where L(t) = LB(t) + LC(t), K(t) = MM(t), S(t) = ST(t).
//
// Kernel stages at iteration k ("store prev / compute cur / prefetch next"):
//   store prev    S(k)   = ST(k)     store C(k) from slot (k mod 2)
//   compute cur   K(k+1) = MM(k+1)   compute tile k+1 on the OTHER slot
//   prefetch next L(k+2) = L(k+2)    load B(k+2)/C(k+2) into slot (k mod 2)
//
// 3 loop-carried tokens (named after the event they carry, not just one user):
//   prev_mm_done = token of MM(k)     (initial: %mm0)
//       Event: previous matmul MM(k) finished. This means three things at once:
//       its C output is written, its B input is fully read, and the array is free.
//       Used by:
//         - st (store prev S(k))   -> RAW: C(k) result ready to store
//         - mm (compute cur)       -> R6: array is free for MM(k+1)
//         - lb (prefetch next B)   -> WAR: MM(k) has finished reading B[k mod 2]
//   cur_b_ready  = token of LB(k+1)   (initial: %lb1)
//       Event: B(k+1) is loaded. Used only by mm (compute cur K(k+1)).
//   cur_c_ready  = token of LC(k+1)   (initial: %lc1)
//       Event: C(k+1) initial value is loaded. Used only by mm (compute cur).
//
// Each iteration produces and yields (%mm, %lb, %lc) = (MM(k+1), LB(k+2), LC(k+2)),
// which feed the next iteration's (prev_mm_done, cur_b_ready, cur_c_ready).
// What about C slot reuse for LC(k+2)? LC(k+2) refills the SAME slot ST(k) just
// drained in this same branch, so it simply waits on the local token %st
// (WAR: ST(k) finished reading cbuf) without needing an iter_arg.
// Loop results after k = 0..5 are (MM(6), LB(7), LC(7)), consumed by epilogue.
//
// The epilogue directly knows which slot each remaining operation uses, so no
// dynamic token selection is needed. The outer loop keeps five distinct tails
// (same naming convention as 4.2):
//   b0_last_use   <- MM(6)   (%kernel_tail#0; last reader of B0)
//   b1_last_use   <- MM(7)   (mm7; last reader of B1)
//   c0_last_write <- ST(6)   (st6; last store writing DRAM C from cbuf0)
//   c1_last_write <- ST(7)   (st7; last store writing DRAM C from cbuf1)
//   a_last_use    <- MM(7)   (mm7; last reader of A this row -- own token)
// At the next row, LB(0), LB(1), LC(0), LC(1) and the A load each wait on their
// own slot's tail (dma_load A waits on a_last_use, not b1_last_use). b1_last_use
// and a_last_use happen to share %mm7 because MM(7) reads both B1 and A last.
// Redundant %la edges inside later matmuls are removed because prev_mm_done
// already orders all matmuls after %la transitively.

module {
  func.func @matmul(%A: memref<512x512xi8>,
                    %B: memref<512x512xi8>,
                    %C: memref<512x512xi32>) -> memref<512x512xi32> {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c384 = arith.constant 384 : index
    %c448 = arith.constant 448 : index
    %c512 = arith.constant 512 : index

    // Independent static allocations: no ring view or dynamic address is
    // needed anywhere in the program.
    %b0 = perf.alloc : memref<512x64xi8, #perf.space<"spad", 4096, 2048>>
    %b1 = perf.alloc : memref<512x64xi8, #perf.space<"spad", 6144, 2048>>
    %cbuf0 = perf.alloc : memref<128x64xi32, #perf.space<"acc", 0, 512>>
    %cbuf1 = perf.alloc : memref<128x64xi32, #perf.space<"acc", 512, 512>>

    %done:5 = scf.for %i = %c0 to %c512 step %c128
        iter_args(%b0_last_use = %free, %b1_last_use = %free,
                  %c0_last_write = %free, %c1_last_write = %free,
                  %a_last_use = %free)
        -> (!perf.token, !perf.token, !perf.token, !perf.token, !perf.token) {

      // A is single-buffered and invariant across the j pipeline.
      %a = perf.alloc : memref<128x512xi8, #perf.space<"spad", 0, 4096>>
      %a_src = memref.subview %A[%i, 0] [128, 512] [1, 1] : memref<512x512xi8> to memref<128x512xi8, strided<[512, 1], offset: ?>>
      %la = perf.dma_load %a_src, %a [%a_last_use] { bytes = 65536, resource = #perf.res<"dma_read", 0> } : (memref<128x512xi8, strided<[512, 1], offset: ?>>, memref<128x512xi8, #perf.space<"spad", 0, 4096>>, !perf.token) -> !perf.token

      // ==================== PROLOGUE: L(0) ====================
      %bs0 = memref.subview %B[0, 0] [512, 64] [1, 1] : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: 0>>
      %cs0 = memref.subview %C[%i, 0] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      %lb0 = perf.dma_load %bs0, %b0 [%b0_last_use] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<512x64xi8, strided<[512, 1], offset: 0>>, memref<512x64xi8, #perf.space<"spad", 4096, 2048>>, !perf.token) -> !perf.token
      %lc0 = perf.dma_load %cs0, %cbuf0 [%c0_last_write] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<128x64xi32, strided<[512, 1], offset: ?>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, !perf.token) -> !perf.token

      // ==================== PROLOGUE: L(1), K(0) ====================
      %bs1 = memref.subview %B[0, 64] [512, 64] [1, 1] : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: 64>>
      %cs1 = memref.subview %C[%i, 64] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      %lb1 = perf.dma_load %bs1, %b1 [%b1_last_use] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<512x64xi8, strided<[512, 1], offset: 64>>, memref<512x64xi8, #perf.space<"spad", 6144, 2048>>, !perf.token) -> !perf.token
      %lc1 = perf.dma_load %cs1, %cbuf1 [%c1_last_write] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<128x64xi32, strided<[512, 1], offset: ?>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, !perf.token) -> !perf.token

      // D and C intentionally alias: fresh seed = initial C, then write C.
      %mm0 = perf.matmul %a, %b0, %cbuf0, %cbuf0 [%la, %lb0, %lc0] { m = 128, n = 64, k = 512, accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0> } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>, memref<512x64xi8, #perf.space<"spad", 4096, 2048>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, !perf.token, !perf.token, !perf.token) -> !perf.token

      // ==================== KERNEL: six retimed iterations ====================
      // k = j/64 = 0..5: slot = k mod 2 is the slot being stored and refilled;
      // compute cur uses the other slot.
      %kernel_tail:3 = scf.for %j = %c0 to %c384 step %c64
          iter_args(%prev_mm_done = %mm0,
                    %cur_b_ready = %lb1,
                    %cur_c_ready = %lc1)
          -> (!perf.token, !perf.token, !perf.token) {
        %k = arith.divui %j, %c64 : index
        %slot = arith.remui %k, %c2 : index
        %slot_is_0 = arith.cmpi eq, %slot, %c0 : index
        %j_pf = arith.addi %j, %c128 : index  // prefetch column offset: j + 2*64

        %cs = memref.subview %C[%i, %j] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
        // Both branches have the same token shape, only slot 0 vs slot 1 differs:
        //   st  waits prev_mm_done (C result ready)
        //   mm  waits cur_b_ready, cur_c_ready (B/C inputs ready) and prev_mm_done
        //   lb  waits prev_mm_done (B slot freed by MM(k)), lc waits st (cbuf freed)
        %mm, %lb, %lc = scf.if %slot_is_0
            -> (!perf.token, !perf.token, !perf.token) {
          // slot == 0: store prev uses cbuf0; compute cur uses b1/cbuf1;
          // prefetch next refills b0/cbuf0.
          %st = perf.dma_store %cbuf0, %cs [%prev_mm_done] { bytes = 32768, resource = #perf.res<"dma_write", 0> } : (memref<128x64xi32, #perf.space<"acc", 0, 512>>, memref<128x64xi32, strided<[512, 1], offset: ?>>, !perf.token) -> !perf.token
          %mm = perf.matmul %a, %b1, %cbuf1, %cbuf1 [%cur_b_ready, %cur_c_ready, %prev_mm_done] { m = 128, n = 64, k = 512, accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0> } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>, memref<512x64xi8, #perf.space<"spad", 6144, 2048>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, !perf.token, !perf.token, !perf.token) -> !perf.token
          %bs = memref.subview %B[0, %j_pf] [512, 64] [1, 1] : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: ?>>
          %cs_pf = memref.subview %C[%i, %j_pf] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
          %lb = perf.dma_load %bs, %b0 [%prev_mm_done] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<512x64xi8, strided<[512, 1], offset: ?>>, memref<512x64xi8, #perf.space<"spad", 4096, 2048>>, !perf.token) -> !perf.token
          %lc = perf.dma_load %cs_pf, %cbuf0 [%st] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<128x64xi32, strided<[512, 1], offset: ?>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, !perf.token) -> !perf.token
          scf.yield %mm, %lb, %lc
            : !perf.token, !perf.token, !perf.token
        } else {
          // slot == 1: store prev uses cbuf1; compute cur uses b0/cbuf0;
          // prefetch next refills b1/cbuf1.
          %st = perf.dma_store %cbuf1, %cs [%prev_mm_done] { bytes = 32768, resource = #perf.res<"dma_write", 0> } : (memref<128x64xi32, #perf.space<"acc", 512, 512>>, memref<128x64xi32, strided<[512, 1], offset: ?>>, !perf.token) -> !perf.token
          %mm = perf.matmul %a, %b0, %cbuf0, %cbuf0 [%cur_b_ready, %cur_c_ready, %prev_mm_done] { m = 128, n = 64, k = 512, accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0> } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>, memref<512x64xi8, #perf.space<"spad", 4096, 2048>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, memref<128x64xi32, #perf.space<"acc", 0, 512>>, !perf.token, !perf.token, !perf.token) -> !perf.token
          %bs = memref.subview %B[0, %j_pf] [512, 64] [1, 1] : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: ?>>
          %cs_pf = memref.subview %C[%i, %j_pf] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
          %lb = perf.dma_load %bs, %b1 [%prev_mm_done] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<512x64xi8, strided<[512, 1], offset: ?>>, memref<512x64xi8, #perf.space<"spad", 6144, 2048>>, !perf.token) -> !perf.token
          %lc = perf.dma_load %cs_pf, %cbuf1 [%st] { bytes = 32768, resource = #perf.res<"dma_read", 0> } : (memref<128x64xi32, strided<[512, 1], offset: ?>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, !perf.token) -> !perf.token
          scf.yield %mm, %lb, %lc
            : !perf.token, !perf.token, !perf.token
        }

        scf.yield %mm, %lb, %lc : !perf.token, !perf.token, !perf.token
      }

      // Kernel tails produced by the last iteration k = 5:
      //   %kernel_tail#0 = MM(6), %kernel_tail#1 = LB(7), %kernel_tail#2 = LC(7).
      // ==================== EPILOGUE: K(7), S(6), S(7) ====================
      %mm7 = perf.matmul %a, %b1, %cbuf1, %cbuf1 [%kernel_tail#1, %kernel_tail#2, %kernel_tail#0] { m = 128, n = 64, k = 512, accumulate = "fresh", writeback = true, resource = #perf.res<"array", 0> } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>, memref<512x64xi8, #perf.space<"spad", 6144, 2048>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, memref<128x64xi32, #perf.space<"acc", 512, 512>>, !perf.token, !perf.token, !perf.token) -> !perf.token

      %cs6 = memref.subview %C[%i, %c384] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      %st6 = perf.dma_store %cbuf0, %cs6 [%kernel_tail#0] { bytes = 32768, resource = #perf.res<"dma_write", 0> } : (memref<128x64xi32, #perf.space<"acc", 0, 512>>, memref<128x64xi32, strided<[512, 1], offset: ?>>, !perf.token) -> !perf.token

      %cs7 = memref.subview %C[%i, %c448] [128, 64] [1, 1] : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      %st7 = perf.dma_store %cbuf1, %cs7 [%mm7] { bytes = 32768, resource = #perf.res<"dma_write", 0> } : (memref<128x64xi32, #perf.space<"acc", 512, 512>>, memref<128x64xi32, strided<[512, 1], offset: ?>>, !perf.token) -> !perf.token

      // Keep each operand/slot's history distinct across the i boundary.
      // b1_last_use and a_last_use both carry mm7 (its last reader of B1 and A).
      scf.yield %kernel_tail#0, %mm7, %st6, %st7, %mm7
        : !perf.token, !perf.token, !perf.token, !perf.token, !perf.token
    }

    // The final fence joins the two C-store tails. MM(7) is ordered before
    // ST(7); the A/B input lifetimes end after their respective last uses.
    perf.fence [%done#2, %done#3]
    return %C : memref<512x512xi32>
  }
}
