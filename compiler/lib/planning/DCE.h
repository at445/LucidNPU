#ifndef LUCID_PLANNING_DCE_H
#define LUCID_PLANNING_DCE_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/Transforms/RegionUtils.h"

namespace lucid::planning {

/// Remove unused pure operations and region arguments, including dead chains.
inline void runDCE(mlir::IRRewriter &rewriter, mlir::Region &region) {
  (void)mlir::runRegionDCE(rewriter, region);
}

} // namespace lucid::planning

#endif // LUCID_PLANNING_DCE_H
