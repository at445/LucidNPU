// Optional pipeline planning artifact (HAND-WRITTEN).
//
// WHY hand-written: transform.loop.pipeline needs a getScheduleFn / stage
// annotations; -test-scf-pipelining only rewrites annotated operations. This
// shows the intended schedule contract. Promote remains the common later
// step that materializes the chosen buffers, copies and lifetimes.
//
// Multibuffer and pipelining solve different problems. Independent B0/B1
// and C0/C1 allocations provide storage for overlapping operations;
// pipelining retimes distinct iterations so those operations occupy the same
// kernel iteration. Static allocations alone do not express this schedule.
//
// The original tile iteration is LB(j); LC(j); K(j); S(j). Keep the three
// logical stages L/K/S, but assign both B and C copy-in to L(j):
//   L(j) = LB(j) + LC(j)  (copy both inputs into slot j mod 2)
//   K(j) = matmul(j)      (read both inputs and write C)
//   S(j) = copy-out C(j)  (store behind)
// maxStage = 2, N = 8, so kernel trip = 6 (j = 0..320 step 64).
//
// Prologue: L(0); L(1) K(0)
// Kernel:   L(j+2) K(j+1) S(j), one scf.for, no unrolling
//           The final kernel iteration is L(7) K(6) S(5).
// Epilogue: K(7) S(6); S(7)
//
// In an even kernel iteration, S reads C0, K uses B1/C1, and L refills B0/C0;
// an odd iteration mirrors this with C1, B0/C0, and B1/C1. The parity is an
// ordinary scf.if over static allocations, not a dynamic on-chip address.
// Explicit Perf token dependences still order every buffer's reuse.
// C copy-in is retained because linalg.matmul consumes its initial output;
// the Perf endpoint uses D=C with accumulate=fresh, not a zero seed.

#map_mod2 = affine_map<(d0) -> ((d0 floordiv 64) mod 2)>

module
{
  func.func @matmul(%arg0: memref<512x512xi8>, %arg1: memref<512x512xi8>, %arg2: memref<512x512xi32>) -> memref<512x512xi32>
  {
    %c0   = arith.constant 0   : index
    %c1   = arith.constant 1   : index
    %c64  = arith.constant 64  : index
    %c128 = arith.constant 128 : index
    %c384 = arith.constant 384 : index
    %c448 = arith.constant 448 : index
    %c512 = arith.constant 512 : index

    // Four independent allocations forming B and C double-buffer pairs.
    %b0 = memref.alloc() : memref<512x64xi8>
    %b1 = memref.alloc() : memref<512x64xi8>
    %cbuf0 = memref.alloc() : memref<128x64xi32>
    %cbuf1 = memref.alloc() : memref<128x64xi32>

    scf.for %arg3 = %c0 to %c512 step %c128
    {
      // A tile: j-invariant, single buffer per i.
      %a_alloc = memref.alloc() : memref<128x512xi8>
      %a_src = memref.subview %arg0[%arg3, 0] [128, 512] [1, 1]
        : memref<512x512xi8> to memref<128x512xi8, strided<[512, 1], offset: ?>>
      linalg.copy ins(%a_src : memref<128x512xi8, strided<[512, 1], offset: ?>>)
                  outs(%a_alloc : memref<128x512xi8>)

      // ============ PROLOGUE: L(0); L(1) K(0) ============
      // L(0): copy B(0) and the initial C(0) into static B0/C0.
      %bsrc0 = memref.subview %arg1[0, 0] [512, 64] [1, 1]
        : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: 0>>
      linalg.copy ins(%bsrc0 : memref<512x64xi8, strided<[512, 1], offset: 0>>)
                  outs(%b0 : memref<512x64xi8>)
      %csrc0 = memref.subview %arg2[%arg3, 0] [128, 64] [1, 1]
        : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      linalg.copy ins(%csrc0 : memref<128x64xi32, strided<[512, 1], offset: ?>>)
                  outs(%cbuf0 : memref<128x64xi32>)

      // L(1): copy B(64) and the initial C(64) into static B1/C1.
      %bsrc1 = memref.subview %arg1[0, 64] [512, 64] [1, 1]
        : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: 64>>
      linalg.copy ins(%bsrc1 : memref<512x64xi8, strided<[512, 1], offset: 64>>)
                  outs(%b1 : memref<512x64xi8>)
      %csrc1 = memref.subview %arg2[%arg3, 64] [128, 64] [1, 1]
        : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      linalg.copy ins(%csrc1 : memref<128x64xi32, strided<[512, 1], offset: ?>>)
                  outs(%cbuf1 : memref<128x64xi32>)

      // K(0): matmul tile0 in B0/C0.
      linalg.matmul
        ins(%a_alloc, %b0 : memref<128x512xi8>, memref<512x64xi8>)
        outs(%cbuf0 : memref<128x64xi32>)

      // ============ KERNEL: L(j+2), K(j+1), S(j); j = 0..320 ============
      // No memref iter_args: the parity selects static buffers. Perf lowering
      // adds explicit token dependences for each independent buffer.
      scf.for %arg4 = %c0 to %c384 step %c64
      {
        %parity = affine.apply #map_mod2(%arg4)
        %use_b0 = arith.cmpi eq, %parity, %c0 : index
        %j_pf = arith.addi %arg4, %c128 : index

        %c_dst = memref.subview %arg2[%arg3, %arg4] [128, 64] [1, 1]
          : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
        %b_pf_src = memref.subview %arg1[0, %j_pf] [512, 64] [1, 1]
          : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: ?>>
        %c_pf_src = memref.subview %arg2[%arg3, %j_pf] [128, 64] [1, 1]
          : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>

        scf.if %use_b0 {
          // Even t: S(t) reads C0, K(t+1) uses B1/C1, L(t+2) refills B0/C0.
          linalg.copy ins(%cbuf0 : memref<128x64xi32>)
                      outs(%c_dst : memref<128x64xi32, strided<[512, 1], offset: ?>>)
          linalg.matmul
            ins(%a_alloc, %b1 : memref<128x512xi8>, memref<512x64xi8>)
            outs(%cbuf1 : memref<128x64xi32>)
          linalg.copy ins(%b_pf_src : memref<512x64xi8, strided<[512, 1], offset: ?>>)
                      outs(%b0 : memref<512x64xi8>)
          linalg.copy ins(%c_pf_src : memref<128x64xi32, strided<[512, 1], offset: ?>>)
                      outs(%cbuf0 : memref<128x64xi32>)
        } else {
          // Odd t: S(t) reads C1, K(t+1) uses B0/C0, L(t+2) refills B1/C1.
          linalg.copy ins(%cbuf1 : memref<128x64xi32>)
                      outs(%c_dst : memref<128x64xi32, strided<[512, 1], offset: ?>>)
          linalg.matmul
            ins(%a_alloc, %b0 : memref<128x512xi8>, memref<512x64xi8>)
            outs(%cbuf0 : memref<128x64xi32>)
          linalg.copy ins(%b_pf_src : memref<512x64xi8, strided<[512, 1], offset: ?>>)
                      outs(%b1 : memref<512x64xi8>)
          linalg.copy ins(%c_pf_src : memref<128x64xi32, strided<[512, 1], offset: ?>>)
                      outs(%cbuf1 : memref<128x64xi32>)
        }
      }

      // ============ EPILOGUE: K(7) S(6); S(7) ============
      // The last kernel iteration already performed L(7), K(6), S(5).
      // K(7): matmul tile7 in B1/C1.
      linalg.matmul
        ins(%a_alloc, %b1 : memref<128x512xi8>, memref<512x64xi8>)
        outs(%cbuf1 : memref<128x64xi32>)

      // S(6): store tile6 from C0.
      %dst6 = memref.subview %arg2[%arg3, %c384] [128, 64] [1, 1]
        : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      linalg.copy ins(%cbuf0 : memref<128x64xi32>)
                  outs(%dst6 : memref<128x64xi32, strided<[512, 1], offset: ?>>)

      // S(7): store tile7 from C1.
      %dst7 = memref.subview %arg2[%arg3, %c448] [128, 64] [1, 1]
        : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
      linalg.copy ins(%cbuf1 : memref<128x64xi32>)
                  outs(%dst7 : memref<128x64xi32, strided<[512, 1], offset: ?>>)

      memref.dealloc %a_alloc : memref<128x512xi8>
    }
    memref.dealloc %b0 : memref<512x64xi8>
    memref.dealloc %b1 : memref<512x64xi8>
    memref.dealloc %cbuf0 : memref<128x64xi32>
    memref.dealloc %cbuf1 : memref<128x64xi32>
    return %arg2 : memref<512x512xi32>
  }
}
