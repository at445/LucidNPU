// Reference output for planning stage 2: a three-stage j-axis pipeline.
// This is a reference IR; the RUN line only checks parsing and verification.
// RUN: lucid-opt %s -o /dev/null
//
// Stage 0: prepare B(j+256) into the alternate logical B buffer.
// Stage 1: compute A(i) x B(j+128), retaining the full K reduction.
// Stage 2: write the previously computed C(i,j) into the loop-carried C tensor.
//
// A is extracted once per macro-row. Only B has two logical buffers.
// The Tensor/SCF IR expresses the logical pipeline structure; asynchronous
// DMA, physical memory assignment, and overlap are later lowering concerns.
module {
  func.func @matmul(
      %A: tensor<512x512xi8>,
      %B: tensor<512x512xi8>,
      %C: tensor<512x512xi32>) -> tensor<512x512xi32> {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c384 = arith.constant 384 : index
    %c512 = arith.constant 512 : index

    %b_init = tensor.empty() : tensor<512x128xi8>
    %b_free = tensor.empty() : tensor<512x128xi8>

    %result = scf.for %i = %c0 to %c512 step %c128
        iter_args(%C_outer = %C) -> tensor<512x512xi32> {
      // A(i) remains unchanged throughout the j-axis pipeline.
      %a_tile = tensor.extract_slice %A[%i, %c0] [128, 512] [1, 1]
        : tensor<512x512xi8> to tensor<128x512xi8>

      // Prologue: prepare B(0) and B(128), then compute C(0).
      %b_src0 = tensor.extract_slice %B[%c0, %c0] [512, 128] [1, 1]
        : tensor<512x512xi8> to tensor<512x128xi8>
      %b0 = linalg.copy ins(%b_src0 : tensor<512x128xi8>)
                        outs(%b_init : tensor<512x128xi8>)
                        -> tensor<512x128xi8>
      %b_src1 = tensor.extract_slice %B[%c0, %c128] [512, 128] [1, 1]
        : tensor<512x512xi8> to tensor<512x128xi8>
      %b1 = linalg.copy ins(%b_src1 : tensor<512x128xi8>)
                        outs(%b_free : tensor<512x128xi8>)
                        -> tensor<512x128xi8>
      %c_init0 = tensor.extract_slice %C_outer[%i, %c0] [128, 128] [1, 1]
        : tensor<512x512xi32> to tensor<128x128xi32>
      %tile0 = linalg.matmul
        ins(%a_tile, %b0 : tensor<128x512xi8>, tensor<512x128xi8>)
        outs(%c_init0 : tensor<128x128xi32>) -> tensor<128x128xi32>

      // Steady state: j = 0, 128. Prefetch B(j+256), compute C(j+128),
      // and write C(j), so the three stages belong to different tiles.
      %steady:4 = scf.for %j = %c0 to %c256 step %c128
          iter_args(%b_cur = %b1, %b_next = %b0,
                    %tile_prev = %tile0, %C_inner = %C_outer)
          -> (tensor<512x128xi8>, tensor<512x128xi8>,
              tensor<128x128xi32>, tensor<512x512xi32>) {
        // Stage 0: prepare B(j+256) in the slot used by the previous compute.
        %j_prefetch = arith.addi %j, %c256 : index
        %b_src_next = tensor.extract_slice %B[%c0, %j_prefetch] [512, 128] [1, 1]
          : tensor<512x512xi8> to tensor<512x128xi8>
        %b_next_ready = linalg.copy
          ins(%b_src_next : tensor<512x128xi8>)
          outs(%b_next : tensor<512x128xi8>) -> tensor<512x128xi8>

        // Stage 1: compute C(j+128) with the B tile prepared one iteration ago.
        %j_compute = arith.addi %j, %c128 : index
        %c_init = tensor.extract_slice %C_inner[%i, %j_compute] [128, 128] [1, 1]
          : tensor<512x512xi32> to tensor<128x128xi32>
        %tile = linalg.matmul
          ins(%a_tile, %b_cur : tensor<128x512xi8>, tensor<512x128xi8>)
          outs(%c_init : tensor<128x128xi32>) -> tensor<128x128xi32>

        // Stage 2: write C(j), computed in the preceding iteration.
        %C_next = tensor.insert_slice %tile_prev into %C_inner[%i, %j]
          [128, 128] [1, 1]
          : tensor<128x128xi32> into tensor<512x512xi32>
        scf.yield %b_next_ready, %b_cur, %tile, %C_next
          : tensor<512x128xi8>, tensor<512x128xi8>,
            tensor<128x128xi32>, tensor<512x512xi32>
      }

      // Epilogue: compute C(384), write C(256), then write C(384).
      %c_last_init = tensor.extract_slice %steady#3[%i, %c384] [128, 128] [1, 1]
        : tensor<512x512xi32> to tensor<128x128xi32>
      %tile_last = linalg.matmul
        ins(%a_tile, %steady#0 : tensor<128x512xi8>, tensor<512x128xi8>)
        outs(%c_last_init : tensor<128x128xi32>) -> tensor<128x128xi32>
      %C_pending = tensor.insert_slice %steady#2 into %steady#3[%i, %c256]
        [128, 128] [1, 1]
        : tensor<128x128xi32> into tensor<512x512xi32>
      %C_row = tensor.insert_slice %tile_last into %C_pending[%i, %c384]
        [128, 128] [1, 1]
        : tensor<128x128xi32> into tensor<512x512xi32>
      scf.yield %C_row : tensor<512x512xi32>
    }
    return %result : tensor<512x512xi32>
  }
}
