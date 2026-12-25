// Step 1: high-level input — value semantics only (tensor + linalg).
// 512x512x512 matmul. No placement, no buffers, no loops yet.
// C = A * B   with A: 512x512, B: 512x512, C: 512x512 (i32 accumulation).
module {
  func.func @matmul(%A: tensor<512x512xi8>,
                    %B: tensor<512x512xi8>,
                    %C: tensor<512x512xi32>) -> tensor<512x512xi32> {
    %0 = linalg.matmul
        ins(%A, %B : tensor<512x512xi8>, tensor<512x512xi8>)
        outs(%C : tensor<512x512xi32>) -> tensor<512x512xi32>
    return %0 : tensor<512x512xi32>
  }
}
