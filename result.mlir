module
{
  func.func @matmul(%arg0: tensor<512x512xi8>, %arg1: tensor<512x512xi8>, %arg2: tensor<512x512xi32>) -> tensor<512x512xi32>
  {
    %c0_i32 = arith.constant 0 : i32
    %0 = tensor.empty() : tensor<512x512xi32>
    %1 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<512x512xi32>) -> tensor<512x512xi32>
    %c0 = arith.constant 0 : index
    %c512 = arith.constant 512 : index
    %c512_0 = arith.constant 512 : index
    %c512_1 = arith.constant 512 : index
    %c16 = arith.constant 16 : index
    %c16_2 = arith.constant 16 : index
    %c0_i32_3 = arith.constant 0 : i32
    %2 = scf.for %arg3 = %c0 to %c512 step %c16 iter_args(%arg4 = %1) -> (tensor<512x512xi32>)
    {
      %extracted_slice = tensor.extract_slice %arg0[%arg3, %c0] [16, 512] [1, 1]
        : tensor<512x512xi8> to tensor<16x512xi8>
      %3 = scf.for %arg5 = %c0 to %c512_1 step %c16_2 iter_args(%arg6 = %arg4) -> (tensor<512x512xi32>)
      {
        %extracted_slice_4 = tensor.extract_slice %arg1[%c0, %arg5] [512, 16] [1, 1]
          : tensor<512x512xi8> to tensor<512x16xi8>
        %extracted_slice_5 = tensor.extract_slice %arg6[%arg3, %arg5] [16, 16] [1, 1]
          : tensor<512x512xi32> to tensor<16x16xi32>
        %4 = linalg.matmul
          ins(%extracted_slice, %extracted_slice_4
          : tensor<16x512xi8>, tensor<512x16xi8>)
          outs(%extracted_slice_5 : tensor<16x16xi32>) -> tensor<16x16xi32>
        %inserted_slice = tensor.insert_slice %4 into %arg6[%arg3, %arg5] [16, 16] [1, 1]
          : tensor<16x16xi32> into tensor<512x512xi32>
        scf.yield %inserted_slice : tensor<512x512xi32>
      }
      scf.yield %3 : tensor<512x512xi32>
    }
    return %2 : tensor<512x512xi32>
  }
}

