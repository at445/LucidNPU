// Optional multibuffer planning artifact (HAND-WRITTEN).
//
// This is a project-specific static form of multibuffering, not the literal
// output of transform.memref.multibuffer. It starts conceptually from
// 3_bufferized.mlir, not from an already-promoted single-buffer IR. The
// common promote step later materializes the selected slots and copy plan.
// No ring-shaped allocation or dynamic on-chip subview is used.
//
// Buffer analysis on the bufferized j-loop body:
//   A tile = A[i, :] depends only on i -> hoist out of j-loop, SINGLE buffer.
//   B tile = B[:, j] depends on j      -> independent B0/B1 double buffers.
//   C tile = C[i, j] depends on j      -> independent C0/C1 double buffers.
// Even tile t=j/64 uses B0/C0; odd t uses B1/C1. An ordinary scf.if selects
// the static buffers, preserving the ring's parity without a dynamic address.
//
// C copy-in is retained: linalg.matmul accumulates onto its initial output.
// The Perf endpoint preserves that value with D=C, not a zero seed.

#map_mod2 = affine_map<(d0) -> ((d0 floordiv 64) mod 2)>   // parity = (j/64) mod 2

module
{
  func.func @matmul(%arg0: memref<512x512xi8>, %arg1: memref<512x512xi8>, %arg2: memref<512x512xi32>) -> memref<512x512xi32>
  {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c512 = arith.constant 512 : index
    %c128 = arith.constant 128 : index
    %c64 = arith.constant 64 : index

    // Four independent static allocations, live across all i iterations.
    %b0 = memref.alloc() : memref<512x64xi8>
    %b1 = memref.alloc() : memref<512x64xi8>
    %cbuf0 = memref.alloc() : memref<128x64xi32>
    %cbuf1 = memref.alloc() : memref<128x64xi32>

    scf.for %arg3 = %c0 to %c512 step %c128
    {
      // A tile is j-invariant: single buffer, loaded once per i (hoisted out of j-loop).
      %a_alloc = memref.alloc() : memref<128x512xi8>
      %a_src = memref.subview %arg0[%arg3, 0] [128, 512] [1, 1]
        : memref<512x512xi8> to memref<128x512xi8, strided<[512, 1], offset: ?>>
      linalg.copy ins(%a_src : memref<128x512xi8, strided<[512, 1], offset: ?>>)
                  outs(%a_alloc : memref<128x512xi8>)

      scf.for %arg4 = %c0 to %c512 step %c64
      {
        %parity = affine.apply #map_mod2(%arg4)
        %use_b0 = arith.cmpi eq, %parity, %c0 : index

        %b_src = memref.subview %arg1[0, %arg4] [512, 64] [1, 1]
          : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: ?>>
        %c_src = memref.subview %arg2[%arg3, %arg4] [128, 64] [1, 1]
          : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>

        scf.if %use_b0 {
          // Even t: load, compute and store using B0/C0.
          linalg.copy ins(%b_src : memref<512x64xi8, strided<[512, 1], offset: ?>>)
                      outs(%b0 : memref<512x64xi8>)
          linalg.copy ins(%c_src : memref<128x64xi32, strided<[512, 1], offset: ?>>)
                      outs(%cbuf0 : memref<128x64xi32>)
          linalg.matmul
            ins(%a_alloc, %b0 : memref<128x512xi8>, memref<512x64xi8>)
            outs(%cbuf0 : memref<128x64xi32>)
          linalg.copy ins(%cbuf0 : memref<128x64xi32>)
                      outs(%c_src : memref<128x64xi32, strided<[512, 1], offset: ?>>)
        } else {
          // Odd t: load, compute and store using B1/C1.
          linalg.copy ins(%b_src : memref<512x64xi8, strided<[512, 1], offset: ?>>)
                      outs(%b1 : memref<512x64xi8>)
          linalg.copy ins(%c_src : memref<128x64xi32, strided<[512, 1], offset: ?>>)
                      outs(%cbuf1 : memref<128x64xi32>)
          linalg.matmul
            ins(%a_alloc, %b1 : memref<128x512xi8>, memref<512x64xi8>)
            outs(%cbuf1 : memref<128x64xi32>)
          linalg.copy ins(%cbuf1 : memref<128x64xi32>)
                      outs(%c_src : memref<128x64xi32, strided<[512, 1], offset: ?>>)
        }
      }
      memref.dealloc %a_alloc : memref<128x512xi8>
    }
    memref.dealloc %b0 : memref<512x64xi8>
    memref.dealloc %b1 : memref<512x64xi8>
    memref.dealloc %cbuf0 : memref<128x64xi32>
    memref.dealloc %cbuf1 : memref<128x64xi32>
    return %arg2 : memref<512x512xi32>
  }
}
