// Expected output of planning stage 2: software pipelining along the j axis.
// A is prepared once per macro-row and uses one logical buffer. Only B uses
// logical double buffering; there is no cross-row A prefetch or A rotation.
//   prologue: prepare B(0).
//   steady:   prepare B(j+128), then compute A(i) x B(j).
//   epilogue: compute A(i) x B(384), without a nonexistent next B prefetch.
// Micro-tiling, K splitting, DMA, memory-space assignment, and Perf operations
// belong to subsequent target-specific lowering.
module {
  func.func @matmul(
      %A: tensor<512x512xi8>,
      %B: tensor<512x512xi8>,
      %C: tensor<512x512xi32>) -> tensor<512x512xi32> {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c384 = arith.constant 384 : index
    %c512 = arith.constant 512 : index
    %zero = arith.constant 0 : i32

    %a_empty = tensor.empty() : tensor<128x512xi8>
    %b_init = tensor.empty() : tensor<512x128xi8>
    %b_empty = tensor.empty() : tensor<512x128xi8>

    %result = scf.for %i = %c0 to %c512 step %c128
        iter_args(%C_outer = %C) -> tensor<512x512xi32> {
      // A(i) remains resident for the complete j-axis pipeline.
      %a_src = tensor.extract_slice %A[%i, %c0] [128, 512] [1, 1]
        : tensor<512x512xi8> to tensor<128x512xi8>
      %a_tile = linalg.copy ins(%a_src : tensor<128x512xi8>)
                            outs(%a_empty : tensor<128x512xi8>)
                            -> tensor<128x512xi8>

      // Pipeline prologue: prepare B(0) in the first logical B slot.
      %b_src0 = tensor.extract_slice %B[%c0, %c0] [512, 128] [1, 1]
        : tensor<512x512xi8> to tensor<512x128xi8>
      %b0 = linalg.copy ins(%b_src0 : tensor<512x128xi8>)
                        outs(%b_init : tensor<512x128xi8>)
                        -> tensor<512x128xi8>

      // Pipeline steady state: prepare B(j+128), then compute with B(j).
      // The yielded B values exchange the current and free logical slots.
      %steady:3 = scf.for %j = %c0 to %c384 step %c128
          iter_args(%b_cur = %b0, %b_next = %b_empty, %C_inner = %C_outer)
          -> (tensor<512x128xi8>, tensor<512x128xi8>, tensor<512x512xi32>) {
        %j_next = arith.addi %j, %c128 : index
        %b_src = tensor.extract_slice %B[%c0, %j_next] [512, 128] [1, 1]
          : tensor<512x512xi8> to tensor<512x128xi8>
        %b_next_ready = linalg.copy ins(%b_src : tensor<512x128xi8>)
                                    outs(%b_next : tensor<512x128xi8>)
                                    -> tensor<512x128xi8>

        %empty = tensor.empty() : tensor<128x128xi32>
        %init = linalg.fill ins(%zero : i32)
                            outs(%empty : tensor<128x128xi32>)
                            -> tensor<128x128xi32>
        %tile = linalg.matmul
          ins(%a_tile, %b_cur : tensor<128x512xi8>, tensor<512x128xi8>)
          outs(%init : tensor<128x128xi32>) -> tensor<128x128xi32>
        %C_next = tensor.insert_slice %tile into %C_inner[%i, %j]
          [128, 128] [1, 1]
          : tensor<128x128xi32> into tensor<512x512xi32>
        scf.yield %b_next_ready, %b_cur, %C_next
          : tensor<512x128xi8>, tensor<512x128xi8>, tensor<512x512xi32>
      }

      // Pipeline epilogue: compute B(384), then store C(i, 384).
      %empty_last = tensor.empty() : tensor<128x128xi32>
      %init_last = linalg.fill ins(%zero : i32)
                               outs(%empty_last : tensor<128x128xi32>)
                               -> tensor<128x128xi32>
      %tile_last = linalg.matmul
        ins(%a_tile, %steady#0 : tensor<128x512xi8>, tensor<512x128xi8>)
        outs(%init_last : tensor<128x128xi32>) -> tensor<128x128xi32>
      %C_row = tensor.insert_slice %tile_last into %steady#2[%i, %c384]
        [128, 128] [1, 1]
        : tensor<128x128xi32> into tensor<512x512xi32>
      scf.yield %C_row : tensor<512x512xi32>
    }
    return %result : tensor<512x512xi32>
  }
}
