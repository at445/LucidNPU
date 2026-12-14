// PerfOps.h - perf dialect op declarations

#ifndef PERF_DIALECT_PERFOPS_H
#define PERF_DIALECT_PERFOPS_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "perf/dialect/PerfDialect.h"
#include "perf/dialect/PerfAttrs.h"

#define GET_TYPEDEF_CLASSES
#include "perf/dialect/PerfOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "perf/dialect/PerfOps.h.inc"

#endif // PERF_DIALECT_PERFOPS_H
