module
{
    func.func @j_outer_i_inner(
        %A: memref<32x32xi8>, %B: memref<32x64xi8>, %C: memref<32x64xi32>) {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    scf.for %j = %c0 to %c64 step %c16 {
        scf.for %i = %c0 to %c32 step %c16 {
        %a_view = memref.subview %A[%i, %c0] [16, 32] [1, 1]
            : memref<32x32xi8> to memref<16x32xi8, strided<[32, 1], offset: ?>>
        %b_view = memref.subview %B[%c0, %j] [32, 16] [1, 1]
            : memref<32x64xi8> to memref<32x16xi8, strided<[64, 1], offset: ?>>
        %c_view = memref.subview %C[%i, %j] [16, 16] [1, 1]
            : memref<32x64xi32> to memref<16x16xi32, strided<[64, 1], offset: ?>>
        linalg.matmul
            ins(%a_view, %b_view
                : memref<16x32xi8, strided<[32, 1], offset: ?>>,
                memref<32x16xi8, strided<[64, 1], offset: ?>>)
            outs(%c_view : memref<16x16xi32, strided<[64, 1], offset: ?>>)
        }
    }
    return
    }
}

