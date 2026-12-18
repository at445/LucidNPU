# MLIR Block Argument：定义、本质与使用方式

## 1. 一句话定义

**BlockArgument 是定义在 Block 入口的 SSA Value。**

它不是某个 Operation 的 result，也不是 Operation 的 operand。它表示：控制进入某个 Block 时，这个 Block 可以使用的入口值。

MLIR 中 Value 的两种主要定义来源是：

```text
Value
├── OperationResult：由 Operation 的 result 定义
└── BlockArgument：由 Block 的入口定义
```

两者都遵守 SSA 的单定义原则，区别只在“定义点在哪里”。

## 2. 从普通 OperationResult 开始

先看最熟悉的 SSA Value：

```mlir
%c0 = arith.constant 0 : index
```

`%c0` 是 `arith.constant` 的 result：

```text
arith.constant
      │ result
      ▼
     %c0
```

在 C++ 中：

```cpp
value.getDefiningOp() // 返回 arith::ConstantOp
```

Value 的 uses 则是消费它的 Operation：

```mlir
%sum = arith.addi %x, %c0 : index
```

这里 `%c0` 是 `arith.addi` 的 operand。

## 3. BlockArgument 的定义点不是 Operation

考虑：

```mlir
^entry(%arg0: index, %arg1: index):
  %sum = arith.addi %arg0, %arg1 : index
```

`%arg0` 和 `%arg1` 在 `^entry` 的入口处定义。它们不是 `arith.addi` 的结果，也没有对应的 defining Operation。

因此：

```cpp
arg.getDefiningOp() // 对 BlockArgument 返回 nullptr
```

这不违反 SSA。它仍然只有一个静态定义点，即 Block 入口。

区分两类 Value：

```cpp
if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value)) {
  // Value 定义在 Block 入口。
} else if (auto result = mlir::dyn_cast<mlir::OpResult>(value)) {
  // Value 由 Operation 定义。
}
```

## 4. Operation、Region、Block 和 BlockArgument 的关系

可以把 Region 理解成 Operation 拥有的 IR 区域：

```text
Operation
└── Region
    └── Block
        ├── BlockArgument
        ├── Operation
        └── Terminator
```

例如 `scf.for`：

```mlir
%result = scf.for %i = %lb to %ub step %step
    iter_args(%state = %init) -> i32 {
  %next = arith.addi %state, %c1 : i32
  scf.yield %next : i32
}
```

`scf.for` 的 body Region 中有一个 Block，其入口参数是 `%i` 和 `%state`。

BlockArgument 的具体含义由拥有该 Region 的 Operation 决定，而不是由 BlockArgument 自身单独决定。

## 5. `scf.for` 中的两类 BlockArgument

### 5.1 Induction variable

```mlir
scf.for %i = %c0 to %c512 step %c128 {
  // 使用 %i
}
```

`%i` 是 induction variable，由 `scf.for` 的循环控制语义定义：

```text
第一次：i = 0
下一次：i = 128
再下一次：i = 256
...
```

对正 step，可写为：

```text
i(t) = lower + t * step
```

它不是通过 `iter_args` 传递的普通数据，也不能通过 `scf.yield` 任意指定下一次的值。

### 5.2 Loop-carried value

```mlir
%result = scf.for %i = %c0 to %cN step %c1
    iter_args(%acc = %init) -> i32 {
  %next = arith.addi %acc, %i : i32
  scf.yield %next : i32
}
```

这里 `%acc` 是 loop-carried value：

```text
第一次迭代：%acc = %init
后续迭代：  %acc = 上一次 scf.yield 的 %next
循环结束：  %result = 最后一次 yield 的值
```

`scf.for` 把四种不同角色区分开：

| API 或 IR 位置 | 含义 |
|---|---|
| `getInitArgs()[0]` / `%init` | 初始值 |
| `getRegionIterArg(0)` / `%acc` | 当前迭代 body 中的值 |
| `scf.yield` 的 operand / `%next` | 当前迭代结束时的值 |
| `getResult(0)` / `%result` | 循环最终结果 |

注意 `scf.for` 的操作数与 body 参数不同：

| Value | 类别 |
|---|---|
| `%c0`、`%cN`、`%c1` | `scf.for` 的 operands |
| `%init` | `scf.for` 的 init operand |
| `%i` | body 的 induction variable BlockArgument |
| `%acc` | body 的 iter_arg BlockArgument |

### 5.3 Loop-carried value 与 Phi 的关系

`%acc` 很像 Phi：

```text
初值来自 loop 入口；
后续值来自 loop backedge，即上一次迭代的 yield。
```

但静态 IR 中 `%acc` 和 `%next` 是不同的 SSA Value：

```text
%acc：Block 入口定义
%next：body 中 Operation 的 result
```

MLIR 通过 BlockArgument 参数化跨迭代反馈，不需要让某个 Value 自己定义自己。

## 6. `func.func` 中的 BlockArgument

```mlir
func.func @add(%arg0: i32, %arg1: i32) -> i32 {
  %sum = arith.addi %arg0, %arg1 : i32
  return %sum : i32
}
```

`%arg0`、`%arg1` 是函数入口 Block 的 BlockArgument，对应函数形参。

调用处：

```mlir
%result = func.call @add(%x, %y) : (i32, i32) -> i32
```

- `%arg0`、`%arg1`：callee 中的形参。
- `%x`、`%y`：caller 中的实参。
- `func.call` 的调用语义负责将实参与形参绑定。

一个函数可能有多个调用点：

```text
call site 1 ─┐
call site 2 ─┼─→ 同一份函数体中的 %arg0/%arg1
call site 3 ─┘
```

这仍不违反 SSA：静态函数体中形参只有一个定义点，即入口 Block；不同调用只是不同的动态执行实例。

## 7. 普通 CFG 中的 Phi-like 用法

考虑“根据条件选择两个值之一”：

```mlir
cf.cond_br %cond, ^then, ^else

^then:
  cf.br ^merge(%x : i32)

^else:
  cf.br ^merge(%y : i32)

^merge(%selected: i32):
  func.return %selected : i32
```

`^merge` 有两个前驱：

```text
^then → selected = x
^else → selected = y
```

`%selected` 是 `%x` 和 `%y` 在控制流合流处的选择结果，承担典型的 Phi 角色。

用传统 SSA 伪代码表示，类似：

```text
merge:
  selected = phi(x from then, y from else)
```

MLIR 不显式使用 `phi` operation，而是用：

```text
 successor operand + successor BlockArgument
```

表达相同的数据合流关系。

## 8. BlockArgument 不一定是 Phi

BlockArgument 是统一的入口参数机制，但不同场景的语义不同：

| 场景 | BlockArgument 的含义 | 是否典型 Phi-like |
|---|---|---|
| `func.func` | 函数形参 | 否 |
| `scf.for` induction variable | 循环控制产生的下标 | 否 |
| `scf.for` iter_arg | 跨迭代传递的 loop-carried value | 是 |
| 普通 CFG successor block | 多条前驱边带来的值合流 | 是 |
| 其他带 Region 的 Operation | 由该 Operation 定义的 Region 输入 | 视 Operation 而定 |

因此不能把所有 BlockArgument 都解释成 Phi。

## 9. BlockArgument 作为普通 Value 使用

BlockArgument 和 OperationResult 一样，可以成为 Operation 的 operand：

```mlir
scf.for %j = %c0 to %c512 step %c128
    iter_args(%C_inner = %C_outer) {
  %c_tile = tensor.extract_slice %C_inner[%i, %j] [128, 128] [1, 1]
    : tensor<512x512xi32> to tensor<128x128xi32>
}
```

这里：

- `%j` 是 slice offset 的输入。
- `%C_inner` 是 slice source 的输入。
- 它们都是 `tensor.extract_slice` 的 operands。

“不是 `scf.for` operand”与“可以作为其他 Operation 的 operand”并不矛盾。

## 10. 常用 C++ API

### 10.1 判断 Value 的来源

```cpp
if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value)) {
  mlir::Block *owner = arg.getOwner();
  unsigned index = arg.getArgNumber();
  mlir::Operation *parentOp = owner->getParentOp();
}

if (auto result = mlir::dyn_cast<mlir::OpResult>(value)) {
  mlir::Operation *definingOp = result.getDefiningOp();
  unsigned index = result.getResultNumber();
}
```

对 `BlockArgument` 调用 `getDefiningOp()` 返回 `nullptr`，不能据此认为 Value 无效。

### 10.2 遍历 Block 参数

```cpp
for (mlir::BlockArgument arg : block->getArguments()) {
  // 处理每个入口参数。
}
```

### 10.3 `scf.for` 的专用 API

```cpp
mlir::Value i = forOp.getInductionVar();
mlir::Value acc = forOp.getRegionIterArg(0);
mlir::Value init = forOp.getInitArgs()[0];
mlir::Value result = forOp.getResult(0);

mlir::scf::YieldOp yield = forOp.getYieldOp();
mlir::Value next = yield.getOperand(0);
```

`getInductionVar()` 和 `getRegionIterArg(0)` 都是 BlockArgument，但角色不同。

### 10.4 判断控制流中的实际传值

对带 successor operand 的 terminator，需要同时查看：

1. 它跳转到哪个 successor Block；
2. 这条边上的 operands；
3. successor Block 对应位置的 BlockArgument。

## 11. 常见误区

### 误区一：BlockArgument 没有定义，所以违反 SSA

错误。它的定义点是 Block 入口，只是不由 Operation result 定义。

### 误区二：BlockArgument 是拥有它的 Operation 的 operand

错误。它是 Region 内 Block 的入口参数；Operation 的普通 operands 是另一组 Value。

### 误区三：所有 BlockArgument 都是 Phi

错误。函数形参和 induction variable 就是明显的反例。

### 误区四：`getDefiningOp()` 返回空表示 IR 出错

错误。BlockArgument 正常返回空。应先判断 Value 的具体类型。

### 误区五：`scf.for` 的 `%i` 和 `%acc` 都由 yield 更新

错误。`%i` 由循环控制语义更新，只有 iter_arg 对应的 loop-carried value 由 yield 传递。

## 12. 阅读陌生 IR 的检查清单

遇到一个 Value 时，可以按以下顺序判断：

1. 它是 `OperationResult` 还是 `BlockArgument`？
2. 如果是 BlockArgument，它属于哪个 Block？
3. 该 Block 属于哪个 Region 和 Operation？
4. 拥有它的 Operation 如何定义这个参数的含义？
5. 若是 CFG successor 参数，各条前驱边分别传入什么值？
6. 若是 `scf.for` 参数，它是 induction variable 还是 iter_arg？
7. 若是 iter_arg，初值、yield 值和 loop result 分别是什么？

核心记忆：

> **BlockArgument 是 Block 的入口 SSA Value；它的“意义”来自拥有 Block 的 Operation 和控制流，而不是来自一个 defining Operation。**
