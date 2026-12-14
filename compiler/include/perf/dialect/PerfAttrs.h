// PerfAttrs.h - perf dialect attribute declarations

#ifndef PERF_DIALECT_PERFATTRS_H
#define PERF_DIALECT_PERFATTRS_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"

#include "perf/dialect/PerfDialect.h"

#define GET_ATTRDEF_CLASSES
#include "perf/dialect/PerfAttrs.h.inc"

#endif // PERF_DIALECT_PERFATTRS_H
