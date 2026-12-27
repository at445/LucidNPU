#include "analysis/LivenessPlan.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <vector>

namespace {

using lucid::analysis::AccessEvent;
using lucid::analysis::BufferInfo;
using lucid::analysis::BufferInfoAnalysis;
using lucid::analysis::BufferLiveness;
using lucid::analysis::LiveInterval;

llvm::BitVector bitUnion(const llvm::BitVector &a, const llvm::BitVector &b) {
  llvm::BitVector r = a;
  r |= b;
  return r;
}

llvm::BitVector bitIntersect(const llvm::BitVector &a, const llvm::BitVector &b) {
  llvm::BitVector r = a;
  r &= b;
  return r;
}

llvm::BitVector bitSubtract(const llvm::BitVector &a, const llvm::BitVector &b) {
  llvm::BitVector r = a;
  r.reset(b);
  return r;
}

/// Structured execution-flow tree over promoted local tiles.
///
/// - Stmt: a single operation touching local roots at position `pos`
///         (`reads` and `writes` bitsets come from BufferInfo AccessEvents).
/// - Seq:  ordered list of child nodes executed sequentially.
/// - If:   branch node with child sequences (then, optional else).
/// - Loop: scf.for loop node with a single child body Seq. Back-edge routes
///         end-of-body liveness back into next iteration's body entry.
///
/// Backward dataflow equations solved to fixed point:
///   Stmt : liveIn = reads | (liveOut & ~writes)        (kill/gen transfer)
///   Seq  : child[i].liveOut = child[i+1].liveIn;  Seq.liveIn = front.liveIn
///   If   : each branchSeq exits with If.liveOut; If.liveIn = U branch.liveIn
///   Loop : bodyExit = bodySeq.liveIn | Loop.liveOut (back-edge + exit);
///          bodySeq solved with bodyExit; Loop.liveIn = bodySeq.liveIn.
struct FlowNode {
  enum Kind { Stmt, Seq, If, Loop } kind;

  // Stmt
  int64_t pos = -1;
  // If: dense position span [beginPos, endPos) covering all branch statements.
  int64_t beginPos = -1;
  int64_t endPos = -1;
  llvm::BitVector reads;
  llvm::BitVector writes;

  // Tree structure
  std::vector<FlowNode> children;
  mlir::Operation *op = nullptr; // set for If / Loop nodes

  // Dataflow state
  llvm::BitVector liveIn;
  llvm::BitVector liveOut;
  /// Local upward-exposed uses: buffers read inside this subtree before being
  /// overwritten by a pure Write inside the same subtree. Computed from IR
  /// structure/positions and never depends on liveness fixpoint.
  llvm::BitVector localUse;
  /// Local definitions: buffers written anywhere in this subtree.
  llvm::BitVector localDef;

  explicit FlowNode(Kind k, unsigned numRoots)
      : kind(k), reads(numRoots), writes(numRoots), liveIn(numRoots), liveOut(numRoots), localUse(numRoots),
        localDef(numRoots) {}
};

/// Accumulate localUse/localDef for a sequential sequence of child nodes in
/// forward order: a buffer is in localUse of the Seq if some child uses it
/// upward-exposed before any child locally defines (overwrites) it.
void updateSeqLocalFacts(FlowNode &seq) {
  unsigned n = seq.localUse.size();
  seq.localUse.clear();
  seq.localDef.clear();
  llvm::BitVector seenDef(n);
  for (FlowNode &child : seq.children) {
    // child->localUse computed for any child kind by its builder/solver below.
    llvm::BitVector useBeforeDef = child.localUse;
    useBeforeDef.reset(seenDef);
    seq.localUse |= useBeforeDef;
    seenDef |= child.localDef;
    seq.localDef |= child.localDef;
  }
}

FlowNode buildSeqNode(llvm::ArrayRef<mlir::Operation *> stmts, unsigned numRoots,
                      llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> &readsOf,
                      llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> &writesOf,
                      llvm::DenseMap<mlir::Operation *, int64_t> &posOf);

FlowNode buildOpNode(mlir::Operation *op, unsigned numRoots,
                     llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> &readsOf,
                     llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> &writesOf,
                     llvm::DenseMap<mlir::Operation *, int64_t> &posOf) {
  if (auto forOp = llvm::dyn_cast<mlir::scf::ForOp>(op)) {
    FlowNode loopNode(FlowNode::Loop, numRoots);
    loopNode.op = forOp.getOperation();
    llvm::SmallVector<mlir::Operation *, 16> bodyOps;
    for (mlir::Operation &inner : *forOp.getBody())
      bodyOps.push_back(&inner);
    loopNode.children.push_back(
        buildSeqNode(bodyOps, numRoots, readsOf, writesOf, posOf));
    loopNode.localUse = loopNode.children[0].localUse;
    loopNode.localDef = loopNode.children[0].localDef;
    return loopNode;
  }

  if (auto ifOp = llvm::dyn_cast<mlir::scf::IfOp>(op)) {
    FlowNode ifNode(FlowNode::If, numRoots);
    ifNode.op = ifOp.getOperation();
    llvm::SmallVector<mlir::Operation *, 16> thenOps, elseOps;
    for (mlir::Operation &inner : *ifOp.thenBlock())
      thenOps.push_back(&inner);
    ifNode.children.push_back(
        buildSeqNode(thenOps, numRoots, readsOf, writesOf, posOf));
    llvm::BitVector branchDefUnion = ifNode.children[0].localDef;
    if (ifOp.elseBlock() != nullptr) {
      for (mlir::Operation &inner : *ifOp.elseBlock())
        elseOps.push_back(&inner);
      ifNode.children.push_back(
          buildSeqNode(elseOps, numRoots, readsOf, writesOf, posOf));
      // Conservative "may carry": if any branch reads before overwriting, a
      // value from a prior iteration can flow into that read along back-edges.
      llvm::BitVector unionUse = bitUnion(ifNode.children[0].localUse,
                                          ifNode.children[1].localUse);
      ifNode.localUse = unionUse;
      branchDefUnion = bitUnion(branchDefUnion, ifNode.children[1].localDef);
    } else {
      // No else branch: still possible for control to enter `then` after a
      // back-edge, so `then` reads before writes may consume prior values.
      ifNode.localUse = ifNode.children[0].localUse;
    }
    ifNode.localDef = branchDefUnion;
    return ifNode;
  }

  FlowNode stmt(FlowNode::Stmt, numRoots);
  auto posIt = posOf.find(op);
  if (posIt != posOf.end()) {
    stmt.pos = posIt->second;
    for (unsigned idx : readsOf[op])
      stmt.reads.set(idx);
    for (unsigned idx : writesOf[op])
      stmt.writes.set(idx);
    stmt.localUse = stmt.reads; // Stmt-level upward-exposed use = its reads
    stmt.localDef = stmt.writes;
  }
  return stmt;
}

FlowNode buildSeqNode(llvm::ArrayRef<mlir::Operation *> stmts, unsigned numRoots,
                      llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> &readsOf,
                      llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> &writesOf,
                      llvm::DenseMap<mlir::Operation *, int64_t> &posOf) {
  FlowNode seq(FlowNode::Seq, numRoots);
  for (mlir::Operation *op : stmts) {
    // Skip pure SSA ops that touch no tracked roots (constants, subviews, etc.).
    if (!posOf.count(op) &&
        !llvm::isa<mlir::scf::ForOp, mlir::scf::IfOp>(op))
      continue;
    seq.children.push_back(buildOpNode(op, numRoots, readsOf, writesOf, posOf));
  }
  updateSeqLocalFacts(seq);
  return seq;
}

/// Solve `node` with the given `exitLiveOut` (liveness after this node).
/// Returns true if any liveIn/liveOut inside `node` changed.
bool solveNode(FlowNode &node, const llvm::BitVector &exitLiveOut);

bool solveSeq(FlowNode &seq, const llvm::BitVector &exitLiveOut) {
  bool changed = false;
  llvm::BitVector downstream = exitLiveOut;
  for (auto it = seq.children.rbegin(), e = seq.children.rend(); it != e; ++it) {
    if (solveNode(*it, downstream))
      changed = true;
    downstream = it->liveIn;
  }
  llvm::BitVector newIn = seq.children.empty() ? exitLiveOut : seq.children.front().liveIn;
  if (newIn != seq.liveIn) {
    seq.liveIn = newIn;
    changed = true;
  }
  return changed;
}

bool solveNode(FlowNode &node, const llvm::BitVector &exitLiveOut) {
  switch (node.kind) {
  case FlowNode::Stmt: {
    llvm::BitVector prevIn = node.liveIn;
    node.liveOut = exitLiveOut;
    // liveIn = reads | (liveOut & ~writes)
    llvm::BitVector surviving = node.liveOut;
    surviving.reset(node.writes);
    node.liveIn = bitUnion(surviving, node.reads);
    return node.liveIn != prevIn;
  }
  case FlowNode::Seq:
    return solveSeq(node, exitLiveOut);

  case FlowNode::If: {
    llvm::BitVector prevIn = node.liveIn;
    node.liveOut = exitLiveOut;
    llvm::BitVector joinedIn(node.liveIn.size());
    for (FlowNode &branchSeq : node.children) {
      solveSeq(branchSeq, exitLiveOut);
      joinedIn |= branchSeq.liveIn;
    }
    // If there is no else branch (only 1 child sequence), reaching the merge
    // point directly without entering then gives liveIn from exitLiveOut too.
    if (node.children.size() == 1)
      joinedIn |= exitLiveOut;
    node.liveIn = joinedIn;
    return node.liveIn != prevIn;
  }

  case FlowNode::Loop: {
    llvm::BitVector prevIn = node.liveIn;
    node.liveOut = exitLiveOut;
    FlowNode &bodySeq = node.children.front();
    // Inner fixed point for the loop back-edge given current exitLiveOut.
    bool innerChanged = true;
    while (innerChanged) {
      innerChanged = false;
      llvm::BitVector bodyExit = bitUnion(bodySeq.liveIn, exitLiveOut);
      llvm::BitVector prevBodyIn = bodySeq.liveIn;
      solveSeq(bodySeq, bodyExit);
      if (bodySeq.liveIn != prevBodyIn)
        innerChanged = true;
    }
    node.liveIn = bodySeq.liveIn;
    return node.liveIn != prevIn;
  }
  }
  llvm_unreachable("unknown flow node kind");
}

void solveToFixedPoint(FlowNode &rootSeq) {
  bool changed = true;
  while (changed)
    changed = solveSeq(rootSeq, llvm::BitVector(rootSeq.liveIn.size()));
}

/// Fill `slotActive[pos]` with buffers occupied during slot [pos, pos+1).
/// For a statement at position `pos`, buffers that must not be clobbered by an
/// unrelated buffer occupying the same slot are `liveIn` (values read by this
/// statement or passing through to future readers) plus `writes` (new values
/// written into this root during this slot).
///
/// Branch note: `then` and `else` execute at the SAME dynamic point in time
/// (mutually exclusive paths), NOT one after another. Numbering their
/// statements sequentially and assigning each branch disjoint positions would
/// make branch-local slots (e.g. multibuffer B0 in `then`, B1 in `else`) look
/// non-overlapping and let AllocationPlan alias them to the same rows. To avoid
/// that unsound aliasing, occupancy is unioned across all positions of an `If`
/// span so buffers live in different branches overlap over the whole `If`.
void collectSlotActivity(FlowNode &node,
                         llvm::SmallVectorImpl<llvm::BitVector> &slotActive) {
  if (node.kind == FlowNode::Stmt) {
    if (node.pos >= 0) {
      size_t p = static_cast<size_t>(node.pos);
      if (slotActive.size() <= p)
        slotActive.resize(p + 1, llvm::BitVector(node.liveIn.size()));
      llvm::BitVector active = bitUnion(node.liveIn, node.writes);
      slotActive[p] |= active;
    }
    return;
  }
  for (FlowNode &child : node.children)
    collectSlotActivity(child, slotActive);

  if (node.kind == FlowNode::If && node.beginPos >= 0 && node.endPos > node.beginPos) {
    llvm::BitVector merged(node.liveIn.size());
    for (int64_t p = node.beginPos; p < node.endPos; ++p) {
      if (static_cast<size_t>(p) < slotActive.size())
        merged |= slotActive[p];
    }
    for (int64_t p = node.beginPos; p < node.endPos; ++p) {
      if (static_cast<size_t>(p) >= slotActive.size())
        slotActive.resize(p + 1, llvm::BitVector(node.liveIn.size()));
      slotActive[p] |= merged;
    }
  }
}

/// Assign dense positions to leaf Stmt nodes. An `If` records the contiguous
/// position span covering all of its branch statements.
int64_t assignDensePositions(FlowNode &node, int64_t nextPos) {
  if (node.kind == FlowNode::Stmt) {
    if (node.pos >= 0 || node.localDef.any() || node.localUse.any()) {
      node.pos = nextPos;
      return nextPos + 1;
    }
    return nextPos;
  }
  int64_t begin = nextPos;
  for (FlowNode &child : node.children)
    nextPos = assignDensePositions(child, nextPos);
  if (node.kind == FlowNode::If) {
    node.beginPos = begin;
    node.endPos = nextPos;
  }
  return nextPos;
}

llvm::StringRef roleName(lucid::analysis::BufferRole role) {
  switch (role) {
  case lucid::analysis::BufferRole::A: return "A";
  case lucid::analysis::BufferRole::B: return "B";
  case lucid::analysis::BufferRole::C: return "C";
  }
  llvm_unreachable("unknown role");
}

} // namespace

namespace lucid::analysis {

mlir::FailureOr<LivenessPlanAnalysis>
LivenessPlanAnalysis::create(mlir::Operation *scope,
                             const BufferInfoAnalysis &bufferInfo) {
  LivenessPlanAnalysis result;
  result.bufferInfo = &bufferInfo;

  unsigned numRoots = bufferInfo.getBuffers().size();
  result.liveness.resize(numRoots);
  for (unsigned i = 0; i < numRoots; ++i) {
    result.liveness[i].bufferIndex = i;
    result.liveness[i].rootAlloc = bufferInfo.getBuffers()[i].alloc;
  }
  if (numRoots == 0)
    return result;

  // 1. Index BufferInfo's read/write AccessEvents by statement operation.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> readsOf;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> writesOf;
  llvm::DenseMap<mlir::Operation *, int64_t> posOf;
  for (const AccessEvent &ev : bufferInfo.getAccesses()) {
    if (ev.reads())
      readsOf[ev.op].push_back(ev.bufferIndex);
    if (ev.writes())
      writesOf[ev.op].push_back(ev.bufferIndex);
    posOf[ev.op] = ev.pos;
  }

  // 2. Build structured flow tree for scope's top-level blocks.
  FlowNode rootSeq(FlowNode::Seq, numRoots);
  for (mlir::Region &region : scope->getRegions()) {
    for (mlir::Block &block : region) {
      llvm::SmallVector<mlir::Operation *, 16> ops;
      for (mlir::Operation &op : block)
        ops.push_back(&op);
      rootSeq.children.push_back(
          buildSeqNode(ops, numRoots, readsOf, writesOf, posOf));
    }
  }

  // 3. Re-number statement positions densely (0..M-1) and solve dataflow.
  int64_t numStmtPositions = assignDensePositions(rootSeq, 0);
  solveToFixedPoint(rootSeq);

  // 4. Collect per-slot activity and derive disjoint contiguous intervals.
  llvm::SmallVector<llvm::BitVector> slotActive(
      static_cast<size_t>(numStmtPositions), llvm::BitVector(numRoots));
  collectSlotActivity(rootSeq, slotActive);

  for (unsigned r = 0; r < numRoots; ++r) {
    BufferLiveness &bl = result.liveness[r];
    bool inRun = false;
    int64_t start = 0;
    for (size_t p = 0; p < slotActive.size(); ++p) {
      bool active = slotActive[p].test(r);
      if (active && !inRun) {
        inRun = true;
        start = static_cast<int64_t>(p);
      } else if (!active && inRun) {
        bl.intervals.push_back(LiveInterval{start, static_cast<int64_t>(p)});
        inRun = false;
      }
    }
    if (inRun)
      bl.intervals.push_back(
          LiveInterval{start, static_cast<int64_t>(slotActive.size())});
  }

  // 5. Determine genuine cross-iteration dataflow carries per scf.for loop:
  //    a buffer is carried across a loop back-edge iff it is locally defined
  //    (written) inside the loop body AND is an upward-exposed use of the loop
  //    body (read before being overwritten in the next iteration).
  //    Traverse flow tree loop nodes to pair each with localUse/localDef.
  llvm::SmallVector<FlowNode *, 8> worklist;
  worklist.push_back(&rootSeq);
  while (!worklist.empty()) {
    FlowNode *node = worklist.pop_back_val();
    if (node->kind == FlowNode::Loop) {
      FlowNode &bodySeq = node->children.front();
      llvm::BitVector carried =
          bitIntersect(bodySeq.localDef, bodySeq.localUse);
      auto forOp = mlir::cast<mlir::scf::ForOp>(node->op);
      for (unsigned r = 0; r < numRoots; ++r)
        if (carried.test(r))
          result.liveness[r].carriedByLoops.push_back(forOp);
    }
    for (FlowNode &child : node->children)
      worklist.push_back(&child);
  }

  return result;
}

const BufferLiveness *
LivenessPlanAnalysis::getLiveness(unsigned bufferIndex) const {
  return bufferIndex < liveness.size() ? &liveness[bufferIndex] : nullptr;
}

const BufferLiveness *
LivenessPlanAnalysis::getLiveness(mlir::Operation *rootAlloc) const {
  if (!bufferInfo)
    return nullptr;
  std::optional<unsigned> idx = bufferInfo->getBufferIndex(rootAlloc);
  return idx ? getLiveness(*idx) : nullptr;
}

bool LivenessPlanAnalysis::mayBeCoLive(unsigned indexA, unsigned indexB) const {
  return !canShareMemory(indexA, indexB);
}

bool LivenessPlanAnalysis::canShareMemory(unsigned indexA,
                                          unsigned indexB) const {
  const BufferLiveness *a = getLiveness(indexA);
  const BufferLiveness *b = getLiveness(indexB);
  if (!a || !b || indexA == indexB)
    return true;
  for (const LiveInterval &ia : a->intervals)
    for (const LiveInterval &ib : b->intervals)
      if (ia.overlaps(ib))
        return false;
  return true;
}

bool LivenessPlanAnalysis::isLoopCarried(unsigned bufferIndex) const {
  const BufferLiveness *bl = getLiveness(bufferIndex);
  return bl && !bl->carriedByLoops.empty();
}

void LivenessPlanAnalysis::print(llvm::raw_ostream &os) const {
  os << "LivenessPlan: buffers=" << liveness.size() << '\n';
  if (!bufferInfo || liveness.empty())
    return;

  mlir::Operation *scopeRoot = liveness.front().rootAlloc;
  while (scopeRoot->getParentOp() &&
         !llvm::isa<mlir::func::FuncOp, mlir::ModuleOp>(scopeRoot))
    scopeRoot = scopeRoot->getParentOp();
  mlir::AsmState state(scopeRoot);

  llvm::ArrayRef<BufferInfo> buffers = bufferInfo->getBuffers();
  for (const BufferLiveness &bl : liveness) {
    os << "  root=";
    bl.rootAlloc->getResult(0).printAsOperand(os, state);
    os << " role=" << roleName(buffers[bl.bufferIndex].role) << " intervals={";
    for (size_t i = 0; i < bl.intervals.size(); ++i) {
      if (i > 0)
        os << ", ";
      os << bl.intervals[i].start << ".." << bl.intervals[i].end;
    }
    os << "} loop_carried=" << (bl.carriedByLoops.empty() ? "no" : "yes")
       << '\n';
  }
}

namespace {

class LivenessPlanInspectPass
    : public mlir::PassWrapper<LivenessPlanInspectPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LivenessPlanInspectPass)

  llvm::StringRef getArgument() const override { return "liveness-plan"; }

  llvm::StringRef getDescription() const override {
    return "Compute and print LivenessPlan intervals using BufferInfo";
  }

  void runOnOperation() override {
    for (mlir::func::FuncOp func : getOperation().getOps<mlir::func::FuncOp>()) {
      auto bufferInfo = BufferInfoAnalysis::create(func);
      if (mlir::failed(bufferInfo)) {
        signalPassFailure();
        return;
      }
      auto liveness = LivenessPlanAnalysis::create(func, *bufferInfo);
      if (mlir::failed(liveness)) {
        signalPassFailure();
        return;
      }
      llvm::outs() << "Function @" << func.getName() << ": ";
      liveness->print(llvm::outs());
    }
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createLivenessPlanPass() {
  return std::make_unique<LivenessPlanInspectPass>();
}

void registerLivenessPlanPass() {
  mlir::PassRegistration<LivenessPlanInspectPass>();
}

} // namespace lucid::analysis
