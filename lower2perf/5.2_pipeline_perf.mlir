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
// Kernel iter_args at iteration k:
//   prev_mm = MM(k)                  (K(0) seeds it)
//   next_lb = LB(k+1)                (L(1) seeds it)
//   next_lc = LC(k+1)                (L(1) seeds it)
// The body produces MM(k+1), ST(k), LB(k+2), LC(k+2):
//   ST(k)   waits for prev_mm        RAW: C writeback before store
//   K(k+1) waits for prev_mm         explicit array-state ordering
//           and next_lb/next_lc      RAW: prefetched B and C seed
//   LB(k+2) waits for prev_mm        WAR: MM(k) releases B[k mod 2]
//   LC(k+2) waits for ST(k)          WAR: ST(k) releases C[k mod 2]
// The next iteration consumes LB/LC(k+2) in K(k+2), and uses MM(k+1) for the
// following B-slot overwrite. The loop results are MM(6), LB(7), LC(7).
//
// The epilogue directly knows which slot each remaining operation uses, so no
// dynamic token selection is needed. The outer loop keeps separate tails:
//   row_b0 <- ST(6), row_b1 <- MM(7)
//   row_c0 <- ST(6), row_c1 <- ST(7)
// At the next row these are consumed by L(0) and L(1), respectively. MM(7)
// also protects the single A buffer. This avoids treating only the last inner
// yield as a join for both physical slots and preserves cross-row overlap.

module {
  func.func @matmul(%A: memref<512x512xi8>,
                    %B: memref<512x512xi8>,
                    %C: memref<512x512xi32>) -> memref<512x512xi32> {
    %free = perf.token.init
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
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
        iter_args(%row_a = %free,
                  %row_b0 = %free, %row_b1 = %free,
                  %row_c0 = %free, %row_c1 = %free)
        -> (!perf.token, !perf.token, !perf.token,
            !perf.token, !perf.token) {

      // A is single-buffered and invariant across the j pipeline.
      %a = perf.alloc : memref<128x512xi8, #perf.space<"spad", 0, 4096>>
      %a_src = memref.subview %A[%i, 0] [128, 512] [1, 1]
        : memref<512x512xi8>
          to memref<128x512xi8, strided<[512, 1], offset: ?>>
      %la = perf.dma_load %a_src, %a [%row_a] {
        bytes = 65536,
        resource = #perf.res<"dma_read", 0>
      } : (memref<128x512xi8, strided<[512, 1], offset: ?>>,
           memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
           !perf.token) -> !perf.token

      // ==================== PROLOGUE: L(0) ====================
      %bs0 = memref.subview %B[0, 0] [512, 64] [1, 1]
        : memref<512x512xi8>
          to memref<512x64xi8, strided<[512, 1], offset: 0>>
      %cs0 = memref.subview %C[%i, 0] [128, 64] [1, 1]
        : memref<512x512xi32>
          to memref<128x64xi32, strided<[512, 1], offset: ?>>
      %lb0 = perf.dma_load %bs0, %b0 [%row_b0] {
        bytes = 32768,
        resource = #perf.res<"dma_read", 0>
      } : (memref<512x64xi8, strided<[512, 1], offset: 0>>,
           memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
           !perf.token) -> !perf.token
      %lc0 = perf.dma_load %cs0, %cbuf0 [%row_c0] {
        bytes = 32768,
        resource = #perf.res<"dma_read", 0>
      } : (memref<128x64xi32, strided<[512, 1], offset: ?>>,
           memref<128x64xi32, #perf.space<"acc", 0, 512>>,
           !perf.token) -> !perf.token

      // ==================== PROLOGUE: L(1), K(0) ====================
      %bs1 = memref.subview %B[0, 64] [512, 64] [1, 1]
        : memref<512x512xi8>
          to memref<512x64xi8, strided<[512, 1], offset: 64>>
      %cs1 = memref.subview %C[%i, 64] [128, 64] [1, 1]
        : memref<512x512xi32>
          to memref<128x64xi32, strided<[512, 1], offset: ?>>
      %lb1 = perf.dma_load %bs1, %b1 [%row_b1] {
        bytes = 32768,
        resource = #perf.res<"dma_read", 0>
      } : (memref<512x64xi8, strided<[512, 1], offset: 64>>,
           memref<512x64xi8, #perf.space<"spad", 6144, 2048>>,
           !perf.token) -> !perf.token
      %lc1 = perf.dma_load %cs1, %cbuf1 [%row_c1] {
        bytes = 32768,
        resource = #perf.res<"dma_read", 0>
      } : (memref<128x64xi32, strided<[512, 1], offset: ?>>,
           memref<128x64xi32, #perf.space<"acc", 512, 512>>,
           !perf.token) -> !perf.token

      // D and C intentionally alias: fresh seed = initial C, then write C.
      %mm0 = perf.matmul %a, %b0, %cbuf0, %cbuf0 [%la, %lb0, %lc0] {
        m = 128,
        n = 64,
        k = 512,
        accumulate = "fresh",
        writeback = true,
        resource = #perf.res<"array", 0>
      } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
           memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
           memref<128x64xi32, #perf.space<"acc", 0, 512>>,
           memref<128x64xi32, #perf.space<"acc", 0, 512>>,
           !perf.token, !perf.token, !perf.token) -> !perf.token

      // ==================== KERNEL: six retimed iterations ====================
      // j = 64*k: ST(k) and LB/LC(k+2) use slot k mod 2; MM(k+1) uses
      // the other slot.
      %j_done:3 = scf.for %j = %c0 to %c384 step %c64
          iter_args(%prev_mm = %mm0,
                    %next_lb = %lb1,
                    %next_lc = %lc1)
          -> (!perf.token, !perf.token, !perf.token) {
        %tile_index = arith.divui %j, %c64 : index
        %slot_cur = arith.remui %tile_index, %c0 : index
        %use_b0 = arith.cmpi eq, %slot_cur, %c0 : index
        %j_pf = arith.addi %j, %c128 : index

        // S(k): the matmul that produced this C slot completed as prev_mm.
        %cd = memref.subview %C[%i, %j] [128, 64] [1, 1]
          : memref<512x512xi32>
            to memref<128x64xi32, strided<[512, 1], offset: ?>>
        // The three stages have independent token dependences even though
        // the static buffer selection makes this an scf.if region.
        %mm, %st, %lb, %lc = scf.if %use_b0
            -> (!perf.token, !perf.token, !perf.token, !perf.token) {
          // Even k: ST(k) reads C0, K(k+1) uses B1/C1, L(k+2) refills B0/C0.
          %st0 = perf.dma_store %cbuf0, %cd [%prev_mm] {
            bytes = 32768,
            resource = #perf.res<"dma_write", 0>
          } : (memref<128x64xi32, #perf.space<"acc", 0, 512>>,
               memref<128x64xi32, strided<[512, 1], offset: ?>>,
               !perf.token) -> !perf.token
          %mm_even = perf.matmul %a, %b1, %cbuf1, %cbuf1
              [%la, %next_lb, %next_lc, %prev_mm] {
            m = 128,
            n = 64,
            k = 512,
            accumulate = "fresh",
            writeback = true,
            resource = #perf.res<"array", 0>
          } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
               memref<512x64xi8, #perf.space<"spad", 6144, 2048>>,
               memref<128x64xi32, #perf.space<"acc", 512, 512>>,
               memref<128x64xi32, #perf.space<"acc", 512, 512>>,
               !perf.token, !perf.token, !perf.token, !perf.token)
              -> !perf.token

          // L(k+2): refill slot0 after its previous B read and C store.
          %bs = memref.subview %B[0, %j_pf] [512, 64] [1, 1]
            : memref<512x512xi8>
              to memref<512x64xi8, strided<[512, 1], offset: ?>>
          %cs = memref.subview %C[%i, %j_pf] [128, 64] [1, 1]
            : memref<512x512xi32>
              to memref<128x64xi32, strided<[512, 1], offset: ?>>
          %lb = perf.dma_load %bs, %b0 [%prev_mm] {
            bytes = 32768,
            resource = #perf.res<"dma_read", 0>
          } : (memref<512x64xi8, strided<[512, 1], offset: ?>>,
               memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
               !perf.token) -> !perf.token
          %lc = perf.dma_load %cs, %cbuf0 [%st0] {
            bytes = 32768,
            resource = #perf.res<"dma_read", 0>
          } : (memref<128x64xi32, strided<[512, 1], offset: ?>>,
               memref<128x64xi32, #perf.space<"acc", 0, 512>>,
               !perf.token) -> !perf.token
          scf.yield %mm_even, %st0, %lb, %lc
            : !perf.token, !perf.token, !perf.token, !perf.token
        } else {
          // Odd k: ST(k) reads C1, K(k+1) uses B0/C0, L(k+2) refills B1/C1.
          %st1 = perf.dma_store %cbuf1, %cd [%prev_mm] {
            bytes = 32768,
            resource = #perf.res<"dma_write", 0>
          } : (memref<128x64xi32, #perf.space<"acc", 512, 512>>,
               memref<128x64xi32, strided<[512, 1], offset: ?>>,
               !perf.token) -> !perf.token
          %mm1 = perf.matmul %a, %b0, %cbuf0, %cbuf0
              [%la, %next_lb, %next_lc, %prev_mm] {
            m = 128,
            n = 64,
            k = 512,
            accumulate = "fresh",
            writeback = true,
            resource = #perf.res<"array", 0>
          } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
               memref<512x64xi8, #perf.space<"spad", 4096, 2048>>,
               memref<128x64xi32, #perf.space<"acc", 0, 512>>,
               memref<128x64xi32, #perf.space<"acc", 0, 512>>,
               !perf.token, !perf.token, !perf.token, !perf.token)
              -> !perf.token

          // L(k+2): refill slot1 after its previous B read and C store.
          %bs = memref.subview %B[0, %j_pf] [512, 64] [1, 1]
            : memref<512x512xi8>
              to memref<512x64xi8, strided<[512, 1], offset: ?>>
          %cs = memref.subview %C[%i, %j_pf] [128, 64] [1, 1]
            : memref<512x512xi32>
              to memref<128x64xi32, strided<[512, 1], offset: ?>>
          %lb = perf.dma_load %bs, %b1 [%prev_mm] {
            bytes = 32768,
            resource = #perf.res<"dma_read", 0>
          } : (memref<512x64xi8, strided<[512, 1], offset: ?>>,
               memref<512x64xi8, #perf.space<"spad", 6144, 2048>>,
               !perf.token) -> !perf.token
          %lc = perf.dma_load %cs, %cbuf1 [%st1] {
            bytes = 32768,
            resource = #perf.res<"dma_read", 0>
          } : (memref<128x64xi32, strided<[512, 1], offset: ?>>,
               memref<128x64xi32, #perf.space<"acc", 512, 512>>,
               !perf.token) -> !perf.token
          scf.yield %mm1, %st1, %lb, %lc
            : !perf.token, !perf.token, !perf.token, !perf.token
        }

        scf.yield %mm, %lb, %lc : !perf.token, !perf.token, !perf.token
      }

      // After the last kernel iteration:
      //   j_done#0 = MM(6), j_done#1 = LB(7), j_done#2 = LC(7).
      // ==================== EPILOGUE: K(7), S(6), S(7) ====================
      %mm7 = perf.matmul %a, %b1, %cbuf1, %cbuf1
          [%la, %j_done#1, %j_done#2, %j_done#0] {
        m = 128,
        n = 64,
        k = 512,
        accumulate = "fresh",
        writeback = true,
        resource = #perf.res<"array", 0>
      } : (memref<128x512xi8, #perf.space<"spad", 0, 4096>>,
           memref<512x64xi8, #perf.space<"spad", 6144, 2048>>,
           memref<128x64xi32, #perf.space<"acc", 512, 512>>,
           memref<128x64xi32, #perf.space<"acc", 512, 512>>,
           !perf.token, !perf.token, !perf.token, !perf.token) -> !perf.token

      %cd6 = memref.subview %C[%i, %c384] [128, 64] [1, 1]
        : memref<512x512xi32>
          to memref<128x64xi32, strided<[512, 1], offset: ?>>
      %st6 = perf.dma_store %cbuf0, %cd6 [%j_done#0] {
        bytes = 32768,
        resource = #perf.res<"dma_write", 0>
      } : (memref<128x64xi32, #perf.space<"acc", 0, 512>>,
           memref<128x64xi32, strided<[512, 1], offset: ?>>,
           !perf.token) -> !perf.token

      %cd7 = memref.subview %C[%i, %c448] [128, 64] [1, 1]
        : memref<512x512xi32>
          to memref<128x64xi32, strided<[512, 1], offset: ?>>
      %st7 = perf.dma_store %cbuf1, %cd7 [%mm7] {
        bytes = 32768,
        resource = #perf.res<"dma_write", 0>
      } : (memref<128x64xi32, #perf.space<"acc", 512, 512>>,
           memref<128x64xi32, strided<[512, 1], offset: ?>>,
           !perf.token) -> !perf.token

      // Keep each physical slot's history distinct across the i boundary.
      scf.yield %mm7, %st6, %mm7, %st6, %st7
        : !perf.token, !perf.token, !perf.token, !perf.token, !perf.token
    }

    // The final fence joins the two C-store tails. MM(7) is ordered before
    // ST(7); the A/B input lifetimes end after their respective last uses.
    perf.fence [%done#3, %done#4]
    return %C : memref<512x512xi32>
  }
}
