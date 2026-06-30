# Work7 - 质点弹簧布料模拟

## 学生信息

学号：202411081045
姓名：陈越
学院/专业：人工智能学院/人工智能

## 项目架构

- **main.py**：完整实验程序，包含布料质点初始化、结构弹簧构建、显式/半隐式/隐式欧拉积分、速度钳制和 Taichi GGUI 三维渲染。
- **work7_mass_spring_cloth.gif**：实验运行效果动图。

本实验用一个 `N x N` 的质点网格模拟布料，质点之间通过结构弹簧相连，上边两个角点固定，其余点在重力、弹簧力和阻尼共同作用下运动。

## 关键数据结构

布料质点位置、速度、受力和固定标记使用 Taichi field 保存：

```python
x = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)
v = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)
force = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)
is_fixed = ti.field(dtype=ti.i32, shape=POINT_COUNT)
```

弹簧由两个质点编号和一个静止长度表示：

```python
spring_pairs = ti.Vector.field(2, dtype=ti.i32, shape=MAX_SPRINGS)
spring_lengths = ti.field(dtype=ti.f32, shape=MAX_SPRINGS)
```

`spring_indices` 额外存储线段端点编号，供 `scene.lines()` 直接绘制弹簧线框。

## 代码逻辑

### 基础任务

1. **初始化网格**：`init_positions()` 将 `20 x 20` 个质点放置在三维空间中，形成一块水平布料。
2. **固定约束**：上边两个角点 `is_fixed=1`，积分时不会更新它们的位置和速度。
3. **构建结构弹簧**：`init_springs()` 为左右相邻、上下相邻的质点建立弹簧，并记录初始静止长度。
4. **计算受力**：`compute_forces_on()` 先写入重力和阻尼，再遍历每根弹簧，用胡克定律计算弹簧力。
5. **原子加法**：一根弹簧会同时影响两个质点，因此使用 `ti.atomic_add()` 将力累加到弹簧两端。

弹簧力核心代码如下：

```python
spring_force = -SPRING_K * (dist - spring_lengths[i]) * direction
ti.atomic_add(out_force[idx_a], spring_force)
ti.atomic_add(out_force[idx_b], -spring_force)
```

### 积分器实现

1. **显式欧拉**：`step_explicit()` 先用旧速度更新位置，再更新速度，方便观察高刚度弹簧下的不稳定现象。
2. **半隐式欧拉**：`step_semi_implicit()` 先更新速度再更新位置，是默认方法，稳定性更好。
3. **隐式欧拉近似**：`step_implicit_iter()` 使用未来位置和速度缓存做 3 次定点迭代，模拟隐式积分的阻尼稳定效果。
4. **速度钳制**：`clamp_velocity()` 限制最大速度，避免数值爆炸后画面快速飞散。
5. **GUI 切换**：控制面板可切换三种积分方式，也可以暂停、继续或重置布料。

## 实现功能

- 实现质点-弹簧布料模型。
- 实现结构弹簧连接和胡克定律受力计算。
- 实现重力、阻尼和固定点约束。
- 使用 Taichi GGUI 三维显示质点和弹簧线框。
- 支持显式欧拉、半隐式欧拉、隐式欧拉三种积分方式。
- 支持暂停/恢复和重置模拟。
- 加入速度钳制提升高刚度弹簧下的稳定性。

## 运行方式

```bash
python 作业/Work7/main.py
```

## 操作说明

- `Explicit Euler`：切换到显式欧拉，容易观察到不稳定趋势。
- `Semi-Implicit Euler`：切换到半隐式欧拉，默认稳定模拟。
- `Implicit Euler`：切换到隐式欧拉近似，阻尼更强。
- `Pause/Resume Simulation`：暂停或继续模拟。
- `Reset Cloth`：重置布料状态。
- 鼠标右键拖动：控制三维相机观察角度。

## 运行效果

![质点弹簧布料模拟演示](./work7_mass_spring_cloth.gif)
