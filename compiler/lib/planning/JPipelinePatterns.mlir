// Validate the pattern source independently of the native pass.
// RUN: lucid-opt %s -o /dev/null

// Match the SSA data flow produced by macro tiling. PDL does not describe
// loop regions or block arguments; the native constraint checks those.
pdl.pattern @macro_tiled_j_matmul : benefit(1) {
  %a_tile = pdl.operand
  %b_tile = pdl.operand
  %c_tile = pdl.operand
  %insert_operands = pdl.operands
  %c_type = pdl.type
  %result_type = pdl.type

  %matmul = pdl.operation "linalg.matmul"(
      %a_tile, %b_tile, %c_tile : !pdl.value, !pdl.value, !pdl.value)
      -> (%c_type : !pdl.type)
  %computed_tile = pdl.result 0 of %matmul
  %insert = pdl.operation "tensor.insert_slice"(
      %computed_tile, %c_tile, %insert_operands
      : !pdl.value, !pdl.value, !pdl.range<value>)
      -> (%result_type : !pdl.type)

  // The full macro-tile data flow, slice geometry and loop regions are
  // checked by the native constraint. No slice operation is assumed here.
  pdl.apply_native_constraint "is_macro_tiled_j_matmul"(
      %matmul, %insert : !pdl.operation, !pdl.operation)

  // Capture the validated data flow in JPipelineMatchAnalysis. The combined
  // j-pipeline pass consumes these handles in the subsequent transform.
  pdl.rewrite %insert {
    pdl.apply_native_rewrite "keep_matched_ir"(%insert : !pdl.operation)
  }
}
