# Pattern Matching：PDL、AST 与 LLVM 指令选择

## 1. 核心问题

编译器中的 pattern matching 可以统一理解为：

> 在输入 IR 中寻找满足结构、类型和语义约束的局部模式，并把它交给后续变换。

常见形式包括：

- AST/树模式匹配：识别语法树或表达式树的局部形状。
- Operation/SSA 图匹配：识别 Operation 及其 Value 的 def-use 关系。
- 指令选择：在 SelectionDAG 或 Machine IR 上寻找可由目标指令覆盖的局部模式。

它们在概念上相似，但数据结构、候选空间和约束条件不同。

## 2. 从朴素匹配开始

设输入 IR 有 `n` 个节点，模式有 `m` 个节点。

最简单的思路是：

```text
for 输入中的每个节点:
    以它为 root，尝试递归匹配整个模式
```

若每个 root 的匹配都是一条简单路径、每次代价约为 `m`，则总代价为：

```text
O(n * m)
```

若一个模式有多个分支，每个节点有多个候选，盲目回溯可能更差。例如：

```text
       root
      /  |  \
     A   B   C
```

每个分支有 `d` 个候选时，简单组合可能产生：

```text
O(d^3)
```

因此匹配优化的核心不是单纯减少节点访问次数，而是减少：

```text
候选 root 数 × 每次匹配的候选组合数
```

通用子图匹配的最坏复杂度仍然很高，但编译器 IR 通常提供很强的结构约束。

## 3. AST/树匹配为什么通常更简单

考虑：

```text
    add
   /   \
  x     0
```

模式：

```text
add(x, 0) -> x
```

树匹配通常具有以下性质：

1. 每个节点只有一个 parent。
2. 子节点位置固定，如 `left`、`right`。
3. 子树通常不共享。
4. 子树可相对独立地递归匹配。

因此，从 root 出发检查一个固定大小的树模式，通常接近 `O(m)`。

“通常更快”来自树结构的约束，而不是因为它使用了某种魔法算法。若模式很多、存在大量共享或需要复杂回溯，树匹配也会变复杂。

## 4. Operation/SSA 图匹配多了什么

考虑：

```mlir
%tile = linalg.matmul
  ins(%a, %b : tensor<...>, tensor<...>)
  outs(%c : tensor<...>) -> tensor<...>

%next = tensor.insert_slice %tile into %c[%i, %j] ...
```

其关系为：

```text
       matmul
      /  |  \
     A   B   C
          ↓   \
        insert_slice
```

同一个 C Value 同时被 matmul 和 insert_slice 使用，因此这不是普通的树。

除了 Operation 类型，还要检查：

```text
matmul.result == insert_slice.source
matmul.init   == insert_slice.dest
```

这些共享 Value 等式是图模式中的连接约束。

一个匹配可以看成从模式节点到输入节点的绑定：

```text
pattern.matmul → 输入中的某个 linalg.matmul
pattern.insert → 输入中的某个 tensor.insert_slice
pattern.c      → 输入中的某个具体 SSA Value
```

绑定必须同时满足 Operation 类型、def-use 边、共享 Value、Type、Attribute 和额外语义约束。

## 5. PDL 模式的几个基本角色

PDL 常用原语可概括为：

| 原语 | 作用 |
|---|---|
| `pdl.operation` | 描述 Operation 类型、operands、attributes 和 result types |
| `pdl.operand` | 捕获一个具体 Value |
| `pdl.operands` | 捕获一组 Value |
| `pdl.result` | 取得已匹配 Operation 的指定 result |
| `pdl.type` | 捕获或约束 Type |
| `pdl.attribute` | 捕获或约束 Attribute |
| `pdl.apply_native_constraint` | 调用 C++ 做额外检查 |
| `pdl.rewrite` | 描述匹配成功后的变换 |

例如：

```mlir
%computed = pdl.result 0 of %matmul
%insert = pdl.operation "tensor.insert_slice"(
    %computed, %c : !pdl.value, !pdl.value) -> (%ty : !pdl.type)
```

这里 `%computed` 不是任意 operand，而要求：

```text
insert.source == matmul.result
```

如果改成独立的 `%some = pdl.operand`，就只是捕获 insert 的 source；若没有其他约束，便失去了它与该 matmul result 相等的连接关系。

## 6. Root 与候选空间缩减

匹配器通常从某个 root Operation 开始。首先检查 root 的 Operation 类型：

```text
当前 Operation 是 tensor.insert_slice 吗？
```

不匹配就立即失败，不继续检查其他关系。

若输入中有 `I` 个 insert_slice，匹配器主要处理这些候选，而不是把每种 Operation 都与整个模式做组合。

选择 root 时通常优先考虑：

1. 类型稀有、候选少的 Operation。
2. 能快速到达模式其他部分的节点。
3. 能通过唯一 producer 或少量 user 确定性扩展的节点。
4. 能尽早执行强约束、快速失败的节点。

root 是匹配计划的入口，不等同于程序或函数的根节点。

## 7. SSA 唯一 producer 为什么重要

对 OperationResult 来说，一个 SSA Value 只有一个 defining Operation。

若已经匹配 insert_slice：

```mlir
%next = tensor.insert_slice %tile into %c ...
```

则 `%tile` 的 producer 可以直接确定：

```cpp
mlir::Operation *producer = insert.getSource().getDefiningOp();
```

如果它是 matmul，就得到：

```text
insert_slice
    │ source
    ▼
   matmul
```

不需要枚举所有 matmul 与所有 insert_slice 的组合。

因此，从 insert 出发的一个典型检查是：

```text
1. 当前 op 是 insert_slice。
2. source 有 defining op。
3. defining op 是 linalg.matmul。
4. insert.dest 与 matmul.init 是同一个 Value。
5. 继续检查其余约束。
```

反向沿 user 边导航可能产生多个候选，因为一个 SSA Value 可以有多个 users。

```text
Value
  ├── user A
  ├── user B
  └── user C
```

所以从 producer 还是 user 出发，会影响分支数量和回溯成本。

## 8. 共享变量相当于 join/等式约束

模式中同一个实体变量重复出现，表示绑定必须一致。

例如：

```text
matmul(A, B, C)
insert(T, C)
T == matmul.result
```

要求：

```text
matmul.init == insert.dest
matmul.result == insert.source
```

这类似数据库查询中的 join condition：

```text
matmul JOIN insert
  ON matmul.result = insert.source
 AND matmul.init   = insert.dest
```

重要的是，在生成候选组合时就利用这些关系，而不是先枚举所有组合再过滤。

常见优化思路包括：

- 优先扩展已绑定节点的邻居。
- 用多条边求候选交集。
- 尽早检查共享 Value 等式。
- 尽早执行能快速拒绝的约束。
- 失败后立即回溯，不继续无意义的检查。

这些思想可归入 candidate filtering、constraint propagation 或 join-order 优化。

## 9. 图匹配不是简单 DFS，也不必是指数级

从概念上看，PDL 匹配是“带类型和等式约束的局部图查询”，不应只理解成在 DAG 上盲目 DFS。

对典型局部 Operation 模式：

- root opcode 快速筛选候选；
- SSA producer 提供确定性导航；
- shared Value 等式削减组合；
- Attribute/Type/native constraint 提前失败。

令输入 Operation 总数为 `N`，某类 root Operation 数量为 `R`，每个候选的局部检查代价近似常数，则典型成本可近似：

```text
O(R)
```

若 greedy driver 还需建立整个输入 worklist，则整体可近似为：

```text
O(N)
```

这不代表 PDL 解决了通用子图同构问题。若模式具有大量分支、候选和回溯，最坏情况仍可能指数级。

## 10. Region 与循环结构是另一类约束

PDL 的主要抽象围绕 Operation、Value、Type、Attribute 及其关系。

对于 `scf.for`，还需要描述：

- body Region 中有哪些 Operation；
- induction variable 属于哪个 loop；
- 哪个 BlockArgument 是 loop-carried value；
- init operand、region iter_arg、yield operand 和 loop result 如何对应；
- slice 的 offset 是否恰好是这些 IV。

这些关系不是普通 OperationResult def-use 边能直接表达的。

因此常见分工是：

```text
PDL：筛选核心 Operation/SSA 图模式。
C++ native constraint：检查 Region、BlockArgument、循环几何和其他语义。
```

这不是说有环就绝对不能匹配，而是 loop-carried 关系需要额外的结构语义。

## 11. 为什么把 PDL 编译成 bytecode

PDL 是声明式 MLIR。若每次直接遍历 PDL IR 来匹配，会反复承担：

- 遍历 PDL Operation；
- 解释 operand/result/attribute 关系；
- 查询类型和名称；
- 安排检查顺序；
- 查找 native callback。

典型路径是：

```text
PDL pattern IR
      ↓
pdl_interp IR
      ↓
PDL matcher/rewrite bytecode
      ↓
专用执行器
```

其收益包括：

1. 将声明式图转换为线性匹配计划。
2. 可提前选择 root、安排检查顺序和共享中间结果。
3. 编译一次后重复使用。
4. 用统一接口连接 native constraint 和 rewrite。
5. 避免每次匹配重新解析、分析 PDL。

概念上的指令类似：

```text
检查 op name
取得 operand
取得 defining op
比较 Value
检查 Attribute/Type
调用 native constraint
记录 match
执行 rewrite
```

bytecode 的主要目的不是增加表达能力，而是提供可缓存、可复用、适合执行的表示。

## 12. PDL bytecode 与 JVM/JIT 的类比

可类比为：

| JVM | PDL |
|---|---|
| Java 源码 | PDL pattern |
| JVM bytecode | PDL bytecode |
| JVM 执行引擎 | PDL 执行器 |
| native 方法 | C++ constraint/rewrite |

但 PDL bytecode 不是宿主 CPU 指令。它由专用解释器执行。

JIT 通常指：

```text
运行时表示 → 宿主 CPU 机器码 → CPU 直接执行
```

当前 PDL 是：

```text
PDL → 专用 bytecode → 解释器执行
```

编译不一定意味着生成机器码。理论上可为 PDL 做 JIT，将匹配计划特化为宿主代码，但这不是当前 PDL 的主要执行方式。

## 13. LLVM 指令选择与 PDL 的关系

Machine CodeGen 的 instruction selection 也是在图上寻找可替换模式：

```text
PDL：在 MLIR Operation/SSA 图上匹配模式。
ISel：在 SelectionDAG 或 Machine IR 上匹配目标指令模式。
```

但后端还有强目标约束：

- 内部节点能否被覆盖，常与 use 数有关。
- opcode、操作数位置和类型必须合法。
- immediate 必须能编码。
- register class、register bank 必须匹配。
- 内存和副作用顺序不能破坏。
- 浮点、溢出、扩展和未定义行为语义必须保持。
- 目标 feature 必须支持。
- 控制流边界可能限制匹配范围。

因此 ISel 不只是“图结构相同”，而是一个受目标语义约束的图覆盖问题。

### 13.1 SelectionDAG

SelectionDAG 大量使用 TableGen 描述目标模式，并生成目标相关的匹配逻辑。其传统实现更偏向生成专门的 C++ selector/matcher，不应简单等同于统一的 PDL bytecode 解释器。

### 13.2 GlobalISel

GlobalISel 明确采用 match table 与执行器：

```text
TableGen/GlobalISel 模式
        ↓
编码后的 GI match table
        ↓
GIMatchTableExecutor
        ↓
检查并生成 MachineInstr
```

其指令包括：

```text
GIM_SwitchOpcode
GIM_CheckOpcode
GIM_CheckType
GIM_CheckHasOneUse
GIM_CheckFeatures
GIM_CheckCxxInsnPredicate
```

这与 PDL 的执行架构很接近：

| PDL | GlobalISel |
|---|---|
| PDL pattern | TableGen/GlobalISel 模式 |
| PDL bytecode | GI match table |
| PDL 执行器 | GI match table executor |
| native constraint | C++ predicate |
| native rewrite | instruction renderer/builder |

二者数据模型不同：GlobalISel 面向 MachineInstr、MachineOperand、寄存器、内存操作数和目标特性，不能简单用现有 PDL 直接替换整个后端。

## 14. 实践中的匹配器设计原则

1. 从稀有且约束强的 Operation 作为 root。
2. 优先沿 SSA 唯一 producer 边导航。
3. 用共享 Value 等式尽早缩小候选。
4. 先做便宜的 opcode/type 检查，再做昂贵语义检查。
5. Region 和 loop-carried 语义可使用专用 C++ API 补充。
6. 不默认需要全局缓存；先证明匹配是性能瓶颈。
7. 不追求用一个完全通用的匹配器覆盖所有情况，明确受支持的规范 IR 形态。
8. 将匹配与改写分开：constraint 判断合法性，rewrite 创建或替换 IR。

核心记忆：

> **Pattern matching 的效率主要来自结构约束和候选空间缩减，而不是来自“图匹配”这个名称本身。SSA 唯一 producer、共享 Value 等式、Operation/Type 标签以及目标编码限制，都是降低搜索成本的关键。**
