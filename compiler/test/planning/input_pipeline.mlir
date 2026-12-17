// Input to planning stage 2: the exact output of macro-tiling.
// Pipeline only along the j axis: A is prepared once per macro-row, while B
// uses two logical buffers. There is no micro-tiling or K reduction splitting.
module {
  func.func @matmul(
      %A: tensor<512x512xi8>,
      %B: tensor<512x512xi8>,
      %C: tensor<512x512xi32>) -> tensor<512x512xi32> {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c512 = arith.constant 512 : index
    %zero = arith.constant 0 : i32

    %result = scf.for %i = %c0 to %c512 step %c128
        iter_args(%C_outer = %C) -> tensor<512x512xi32> {
      %a_tile = tensor.extract_slice %A[%i, %c0] [128, 512] [1, 1]
        : tensor<512x512xi8> to tensor<128x512xi8>

      %row = scf.for %j = %c0 to %c512 step %c128
          iter_args(%C_inner = %C_outer) -> tensor<512x512xi32> {
        %b_tile = tensor.extract_slice %B[%c0, %j] [512, 128] [1, 1]
          : tensor<512x512xi8> to tensor<512x128xi8>
        %empty = tensor.empty() : tensor<128x128xi32>
        %init = linalg.fill ins(%zero : i32)
                            outs(%empty : tensor<128x128xi32>)
                            -> tensor<128x128xi32>
        %tile = linalg.matmul
          ins(%a_tile, %b_tile : tensor<128x512xi8>, tensor<512x128xi8>)
          outs(%init : tensor<128x128xi32>) -> tensor<128x128xi32>
        %C_next = tensor.insert_slice %tile into %C_inner[%i, %j]
          [128, 128] [1, 1]
          : tensor<128x128xi32> into tensor<512x512xi32>
        scf.yield %C_next : tensor<512x512xi32>
      }
      scf.yield %row : tensor<512x512xi32>
    }
    return %result : tensor<512x512xi32>
  }
}
