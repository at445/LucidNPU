module
{
  func.func @matmul(%arg0: tensor<512x512xi8>, %arg1: tensor<512x512xi8>, %arg2: tensor<512x512xi32>) -> tensor<512x512xi32>
  {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %c512 = arith.constant 512 : index
    %c512_1 = arith.constant 512 : index
    %c128 = arith.constant 128 : index
    %c64 = arith.constant 64 : index
    %0 = scf.for %arg3 = %c0 to %c512 step %c128 iter_args(%arg4 = %arg2) -> (tensor<512x512xi32>)
    {
      %1 = scf.for %arg5 = %c0_0 to %c512_1 step %c64 iter_args(%arg6 = %arg4) -> (tensor<512x512xi32>)
      {
        %extracted_slice = tensor.extract_slice %arg0[%arg3, 0] [128, 512] [1, 1]
          : tensor<512x512xi8> to tensor<128x512xi8>
        %extracted_slice_2 = tensor.extract_slice %arg1[0, %arg5] [512, 64] [1, 1]
          : tensor<512x512xi8> to tensor<512x64xi8>
        %extracted_slice_3 = tensor.extract_slice %arg6[%arg3, %arg5] [128, 64] [1, 1]
          : tensor<512x512xi32> to tensor<128x64xi32>
        %2 = linalg.matmul
          ins(%extracted_slice, %extracted_slice_2
          : tensor<128x512xi8>, tensor<512x64xi8>)
          outs(%extracted_slice_3 : tensor<128x64xi32>) -> tensor<128x64xi32>
        %inserted_slice = tensor.insert_slice %2 into %arg6[%arg3, %arg5] [128, 64] [1, 1]
          : tensor<128x64xi32> into tensor<512x512xi32>
        scf.yield %inserted_slice : tensor<512x512xi32>
      }
      scf.yield %1 : tensor<512x512xi32>
    }
    return %0 : tensor<512x512xi32>
  }
}

