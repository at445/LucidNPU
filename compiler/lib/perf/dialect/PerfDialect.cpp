// PerfDialect.cpp - perf dialect implementation

#include "perf/dialect/PerfDialect.h"
#include "perf/dialect/PerfAttrs.h"
#include "perf/dialect/PerfOps.h"

#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace perf;

#include "perf/dialect/PerfOpsDialect.cpp.inc"

// registerAttributes lives in PerfAttrs.cpp because storage definitions
// are only visible there.
void PerfDialect::initialize() {
  registerAttributes();
  registerTypes();

  addOperations<
#define GET_OP_LIST
#include "perf/dialect/PerfOps.cpp.inc"
      >();
}
