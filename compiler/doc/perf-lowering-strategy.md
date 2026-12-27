# Perf Lowering 策略与阶段性规划

## 1. 目标与基本原则

本文记录 LucidNPU 从 Linalg/MemRef 到 Perf IR 的分层策略，重点覆盖本地 buffer 的生命周期、SPAD/ACC 容量检查、地址分配，以及这些信息在后续 token 生成和阵列适配中的复用。

基本原则：

> **分析提供事实，容量检查验证方案，地址分配决定位置，token 表达依赖，阵列对齐决定指令粒度。**

各阶段应尽量独立，避免每个 pass 重复推导 buffer 来源、生命周期和依赖关系。

---

## 2. 总体分层

推荐流程：

```text
Linalg / Tensor
  ↓
Tiling + Bufferization
  ↓
Promote
  ↓
可选：Allocation Hoisting / Multibuffer / Pipeline
  ↓
BufferInfo + LivenessPlan 分析
  ↓
SPAD/ACC 容量检查
  ↓
AllocationPlan 地址分配
  ↓
宏观 Perf Lowering
  ↓
阵列对齐与微指令展开
```

其中：

- Promote 是通用的本地 tile 准备动作；
- Multibuffer/Pipeline 是可选优化，不是合法 Perf lowering 的必要条件；
- 容量检查与地址分配在阵列对齐之前完成；
- 阵列展开使用已分配根 buffer 的子视图，不为每条微指令重新分配容量。

---

## 3. 分析 pass：`BufferInfo`

### 3.1 目的

把 promote 后的本地 buffer 整理为统一、可复用的事实记录，避免容量检查、地址分配和 token 生成各自重复分析。

### 3.2 每个 buffer 记录的信息

```text
BufferInfo {
  root alloc
  role: A / B / C
  bytes
  firstUse
  lastUse
  owningLoop
  seedKind: zero / loaded
  copyIn / copyOut
}
```

> `BufferInfo` 只记录与硬件无关的程序事实，不读取 `perf.target_def`。
> 目标相关的换算（SPAD/ACC 池选择、`row_width_bytes` → `rows` 行数换算、
> `capacity_kib` 容量约束）留到 `CapacityPlan` / `AllocationPlan` 阶段进行。

### 3.3 为什么需要这些信息

- `root`：以真正的内存根为单位，避免把 view 当成独立容量。
- `role`：后续容量检查/地址分配据此决定 A/B 进入 SPAD，C 进入 ACC。
- `bytes`：硬件无关的字节数事实；容量检查阶段再按 target 行宽换算 `rows`，
  与 `#perf.space<base, rows>` 的分配单位一致。
- `firstUse/lastUse`：生命周期分析的依据。
- `owningLoop`：区分循环内临时实例和跨循环存活的 buffer。
- `seedKind`：复用 promote 已识别的 zero-seed 信息，避免重复反推。
- `copyIn/copyOut`：保留 DMA 方向和 C 写回关系。

此阶段不生成 `perf.alloc`、token 或阵列微指令。

---

## 4. 生命周期：`LivenessPlan`

### 4.1 定义

第一版采用保守活跃区间：

```text
首次使用 → 最后一次使用
```

在这段时间内，buffer 被视为需要保持有效。

它不是完整的 Perf token 偏序分析，但可作为安全的容量估算起点。

### 4.2 复用条件

两个 buffer 只有在生命周期不重叠时，才允许复用同一物理地址。

例如：

```text
A active [0, 2)
B active [2, 4)
```

A/B 可以复用；如果 B 在 A 最后使用前开始活跃，则不能复用。

### 4.3 循环中的分配

循环内的同一 alloc site 不等于每次迭代都需要一份新的容量。

当前同步单缓冲场景，通常按“同一时刻活跃的 tile 数”计算，而不是：

```text
tile bytes × 循环迭代次数
```

如果采用双缓冲，B0/B1 同时活跃，则需要分别计入。

### 4.4 输出

```text
LivenessPlan {
  每个 buffer 的活跃区间
  活跃区间重叠关系
  可复用 buffer 关系
  跨循环尾部状态
}
```

---

## 5. 容量检查：`CapacityPlan`

### 5.1 计算方式

按 firstUse/lastUse 形成事件点，扫描活跃 buffer 集合，分别统计：

```text
peakSpadBytes
peakAccBytes
峰值时的活跃 buffer 集合
```

SPAD 和 ACC 是独立的物理资源池，不能互相借用容量。

### 5.2 基本合法性

```text
peakSpadBytes <= SPAD capacity
peakAccBytes  <= ACC capacity
```

这只说明理论容量需求可能满足，不代表连续地址一定可分，也不代表 bank 峰值一定合法。

### 5.3 失败诊断

失败时报告：

- 峰值容量需求；
- 峰值时的活跃 buffer；
- 缺少的容量；
- 是否可能存在连续区间不足。

---

## 6. 地址分配：`AllocationPlan`

### 6.1 目标

为每个 root buffer 生成：

```text
memory space + base row + rows
```

并满足：

- 同时活跃的 buffer 地址不冲突；
- 生命周期不重叠的 buffer 可以复用地址；
- 分配区间满足行宽、对齐和 target 容量要求。

### 6.2 分配策略抽象

分析与策略分离：

```text
分析：buffer 大小、活跃区间、可复用关系
策略：分配顺序、空闲区间选择、是否 repack
```

第一版建议：

- 大 buffer、长生命周期 buffer 优先；
- 使用 best-fit，优先选择足够且剩余最小的空闲区间；
- 不为每次迭代重复分配独立容量；
- 找不到合法连续区间时保守报错。

`nextRow += rows` 的简单 bump allocator 可作为初始实现，但不能把它当成生命周期感知的最终方案。

---

## 7. 外部碎片与处理

### 7.1 问题

总空闲容量足够，不代表存在足够大的连续区间。

例如：

```text
A: [0, 256 KB)
B: [267 KB, 395 KB)
```

若空闲被分成 11 KB 和 117 KB，即使总量为 128 KB，也无法分配连续的 128 KB。

### 7.2 处理顺序

```text
生命周期复用
  ↓
Best-fit 快路径
  ↓
有限 repacking
  ↓
失败并交回 tile/slot 规划
```

### 7.3 Repacking 的约束

Repack 不是只改一个 `base`，而是改变整组 buffer 的地址映射。

必须同步更新：

- 所有相关 view；
- DMA 源/目的；
- matmul 访问；
- 其他使用者。

同时不能破坏原有生命周期和 token 依赖。

### 7.4 失败边界

一般的带生命周期、不同大小和连续地址要求的分配可能具有 NP-hard 特征。当前实现不承诺找到所有可行方案，但必须保证：

- 生成的方案一定合法；
- 失败时不错误放行；
- 诊断能够区分总容量不足、连续区间不足和生命周期冲突。

后续可通过调整 tile、减少 slot、缩短生命周期或重新规划解决。

---

## 8. 与后续阶段的关系

### 8.1 Token 生成

LivenessPlan 可辅助生成：

- load → matmul 的 RAW；
- matmul 读完输入后的 WAR；
- C store 读完后的复用依赖；
- 跨迭代和跨行的尾部 token。

但 LivenessPlan 只描述活跃区间，不直接替代 happens-before token。

### 8.2 宏观 Perf lowering

使用 AllocationPlan 生成 `perf.alloc`，避免 LowerToPerf 再次自行决定基址和行数。

### 8.3 阵列对齐

由 `--expand-micro-matmul`（`ExpandMicroMatmul`）在已分配的宏观根 buffer 上生成微指令子视图，处理：

- M/N/K 微指令拆分：上限取自 target `array` 的 `mesh_rows * tile_rows`（M/K）和 `mesh_cols * tile_cols`（N）；`m/n/k` 不能被上限整除时直接报错，暂不处理非对齐尾部；
- K-chain：每个输出 tile 第一片为 `fresh`（带 D 子块预加载或硬件零种子），中间片 `continue` 且无 writeback，最后一片 `continue` + `writeback=true`；
- token 连接：K-chain 内沿 `iter_args` 串接，外层 M/N 循环只带一个前序 tile 完成 token 以保证 R6 阵列状态顺序，其余输入依赖（A/B/C 的 DMA token）直接挂在每个 `fresh` 片上。

默认原位展开（不生成辅助函数）；传入 `keep-micro-func=true` 时将展开体放进私有 `func.func` 并在原位置生成 `func.call`，相同形状的宏 matmul 共享同一个辅助函数。

不在此阶段重新计算总容量。

### 8.4 执行资源分配

DMA/阵列资源绑定和调度属于后续阶段，不与 SPAD/ACC 地址分配混为一谈。

---

## 9. 当前阶段明确不做

- 不做阵列微指令尺寸检查；
- 不做 DMA channel 或阵列实例寻优；
- 不自动生成 `perf.schedule`；
- 不追求全局最优 repacking；
- 不把 target_def 自身的结构验证重复实现到容量检查中；
- 不把静态区间不重叠误当成完整的 R5 生命周期证明。

---

## 10. 建议的最小实现闭环

```text
BufferInfo
  ↓
LivenessPlan
  ↓
peak SPAD/ACC 容量检查
  ↓
简单 AllocationPlan
```

优先覆盖：

- 单 buffer 基本分配；
- 循环内 buffer 复用；
- A/B/C 活跃区间；
- zero-seed 与 loaded-seed；
- 容量不足诊断；
- 基础外部碎片诊断。

后续再逐步加入：

1. Allocation hoisting；
2. token-aware 提前释放；
3. per-bank peak；
4. 有限 repacking；
5. 阵列适配和执行资源分配。
