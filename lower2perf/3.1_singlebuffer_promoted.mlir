// Common local-tile preparation before Perf lowering (HAND-WRITTEN).
// This baseline uses one local buffer per operand. Multibuffering/pipelining
// is optional and may instead be planned before this step; promote remains
// responsible for materializing local allocations, copies and deallocations.
module
{
  func.func @matmul(%arg0: memref<512x512xi8>, %arg1: memref<512x512xi8>, %arg2: memref<512x512xi32>) -> memref<512x512xi32>
  {
    %c0 = arith.constant 0 : index
    %c512 = arith.constant 512 : index
    %c128 = arith.constant 128 : index
    %c64 = arith.constant 64 : index
    scf.for %arg3 = %c0 to %c512 step %c128
    {
      scf.for %arg4 = %c0 to %c512 step %c64
      {
        %subview = memref.subview %arg0[%arg3, 0] [128, 512] [1, 1]
          : memref<512x512xi8> to memref<128x512xi8, strided<[512, 1], offset: ?>>
        %subview_0 = memref.subview %arg1[0, %arg4] [512, 64] [1, 1]
          : memref<512x512xi8> to memref<512x64xi8, strided<[512, 1], offset: ?>>
        %subview_1 = memref.subview %arg2[%arg3, %arg4] [128, 64] [1, 1]
          : memref<512x512xi32> to memref<128x64xi32, strided<[512, 1], offset: ?>>
        %alloc = memref.alloc() : memref<65536xi8>
        %view = memref.view %alloc[%c0][] : memref<65536xi8> to memref<128x512xi8>
        %alloc_2 = memref.alloc() : memref<32768xi8>
        %view_3 = memref.view %alloc_2[%c0][] : memref<32768xi8> to memref<512x64xi8>
        %alloc_4 = memref.alloc() : memref<32768xi8>
        %view_5 = memref.view %alloc_4[%c0][] : memref<32768xi8> to memref<128x64xi32>
        linalg.copy
          ins(%subview : memref<128x512xi8, strided<[512, 1], offset: ?>>)
          outs(%view : memref<128x512xi8>)
        linalg.copy
          ins(%subview_0 : memref<512x64xi8, strided<[512, 1], offset: ?>>)
          outs(%view_3 : memref<512x64xi8>)
        linalg.copy
          ins(%subview_1 : memref<128x64xi32, strided<[512, 1], offset: ?>>)
          outs(%view_5 : memref<128x64xi32>)

        linalg.matmul
          ins(%view, %view_3 : memref<128x512xi8>, memref<512x64xi8>)
          outs(%view_5 : memref<128x64xi32>)

        linalg.copy
          ins(%view_5 : memref<128x64xi32>)
          outs(%subview_1 : memref<128x64xi32, strided<[512, 1], offset: ?>>)
        memref.dealloc %alloc : memref<65536xi8>
        memref.dealloc %alloc_2 : memref<32768xi8>
        memref.dealloc %alloc_4 : memref<32768xi8>
      }
    }
    return %arg2 : memref<512x512xi32>
  }
}

