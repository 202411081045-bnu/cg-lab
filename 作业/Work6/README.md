# Work6 - 可微渲染（低难度版）

## 学生信息

学号：202411081045
姓名：陈越
学院/专业：人工智能学院/人工智能

## 项目架构

- **main.py**：完整实验程序，包含 Taichi 自动微分、目标图像生成、可微 Lambertian 渲染、MSE Loss 计算、Adam 优化和 GUI 可视化。
- **work6_differentiable_light.gif**：实验运行效果动图，展示左侧目标图像和右侧优化图像逐步接近的过程。

本实验采用低难度版本，不依赖 PyTorch3D。核心思想是把三维光源位置设置为可求导变量，通过图像误差反向传播优化光源。

## 关键数据结构

目标图像、显示图像和优化变量都使用 Taichi field：

```python
target_pixels = ti.field(dtype=ti.f32, shape=(RES, RES))
display_pixels = ti.field(dtype=ti.f32, shape=(RES * 2, RES))

loss = ti.field(dtype=ti.f32, shape=(), needs_grad=True)
light_pos = ti.Vector.field(3, dtype=ti.f32, shape=(), needs_grad=True)
```

其中 `light_pos` 是本实验要优化的三维变量，`loss` 是自动微分追踪的标量目标。

## 代码逻辑

### 基础任务

1. **目标图生成**：`generate_target()` 使用固定目标光源 `TARGET_LIGHT = [0.8, 0.8, 0.2]` 渲染球体明暗图，作为 Ground Truth。
2. **球面重建**：对每个像素计算其是否落在球体投影内。若在球内，则由圆方程恢复球面上的 `z` 坐标。
3. **Lambertian 渲染**：根据球面法线 `normal` 和光照方向 `light_dir` 计算漫反射强度。
4. **Loss 计算**：`render_and_compute_loss()` 用当前 `light_pos` 渲染图像，并累加当前图像与目标图像之间的 MSE。
5. **自动微分**：主循环中使用 `ti.ad.Tape(loss=loss)` 包住正向渲染，Taichi 会自动计算 `light_pos.grad`。

核心求导流程如下：

```python
loss[None] = 0.0
with ti.ad.Tape(loss=loss):
    render_and_compute_loss()
adam_update(iteration, m, v)
```

### 选做任务

1. **Leaky Lambertian**：普通 `max(0, dot)` 在背光区域会造成梯度为 0，因此代码使用 `max(0.1 * dot, dot)` 保留弱梯度。
2. **Adam 优化器**：`adam_update()` 维护一阶矩 `m` 和二阶矩 `v`，比普通梯度下降更稳定。
3. **优化日志**：每 10 次迭代输出一次 `Loss` 和当前光源位置，便于观察收敛趋势。

Adam 更新逻辑如下：

```python
m[c] = beta1 * m[c] + (1.0 - beta1) * grad[c]
v[c] = beta2 * v[c] + (1.0 - beta2) * grad[c] * grad[c]
pos[c] -= lr * m_hat / (math.sqrt(v_hat) + eps)
```

## 实现功能

### 基础任务

- 使用 Taichi 自动微分实现可微渲染。
- 构建球体 Lambertian 明暗图作为目标图像。
- 优化三维光源位置，使当前渲染图像拟合目标图像。
- 使用 MSE Loss 衡量目标图和当前图的差异。
- GUI 左右并排显示目标图和当前图。

### 选做任务

- 使用 Leaky Lambertian 缓解梯度消失。
- 使用 Adam 优化器提升收敛稳定性。
- 输出 loss 与光源位置日志，展示优化过程。

## 运行方式

```bash
python 作业/Work6/main.py
```

## 操作说明

- 左侧：目标光源位置生成的 Ground Truth 图像。
- 右侧：当前优化光源位置生成的渲染图像。
- 控制台：输出迭代轮数、Loss 和当前光源位置。
- `ESC`：退出程序。

## 运行效果

![可微渲染光源优化演示](./work6_differentiable_light.gif)
