# Work1 - Taichi 粒子引力模拟

## 学生信息

学号：202411081045
姓名：陈越
学院/专业：人工智能学院/人工智能

## 项目架构

本实验使用 Taichi 实现一个可交互的 GPU 粒子系统。鼠标作为引力源，窗口中的大量粒子会被鼠标吸引，并在边界处发生反弹。

- **config.py**：实验参数配置文件，集中管理粒子数量、引力强度、阻力系数、反弹系数、窗口大小和粒子颜色。
- **physics.py**：物理计算模块，定义粒子位置 `pos`、速度 `vel`，并用 Taichi kernel 完成初始化和逐帧更新。
- **main.py**：程序入口和渲染模块，负责初始化 Taichi、创建 GUI、读取鼠标位置并绘制粒子。

## 关键数据结构

粒子状态保存在 Taichi 的 `Vector.field` 中，每个粒子拥有二维位置和二维速度：

```python
pos = ti.Vector.field(2, dtype=float, shape=NUM_PARTICLES)
vel = ti.Vector.field(2, dtype=float, shape=NUM_PARTICLES)
```

`NUM_PARTICLES` 在 `config.py` 中设置为 10000，所有粒子的更新都在 `update_particles()` 内并行执行。这样可以把同一套物理规则同时应用到大量粒子上。

## 代码逻辑

### 1. 参数配置

`config.py` 中的核心参数如下：

```python
NUM_PARTICLES = 10000
GRAVITY_STRENGTH = 0.001
DRAG_COEF = 0.98
BOUNCE_COEF = -0.8
WINDOW_RES = (800, 600)
```

其中 `GRAVITY_STRENGTH` 控制鼠标吸引强度，`DRAG_COEF` 用于模拟空气阻力，`BOUNCE_COEF` 让粒子碰到边界后反向并损失部分能量。

### 2. 粒子初始化

`init_particles()` 在 GPU kernel 中为每个粒子随机生成初始位置，并把速度设为 0：

```python
@ti.kernel
def init_particles():
    for i in range(NUM_PARTICLES):
        pos[i] = [ti.random(), ti.random()]
        vel[i] = [0.0, 0.0]
```

### 3. 物理更新

`update_particles(mouse_x, mouse_y)` 是本实验的核心。每一帧都会计算粒子到鼠标的方向向量，并根据距离决定是否施加吸引力：

```python
dir = mouse_pos - pos[i]
dist = dir.norm()
if dist > 0.05:
    vel[i] += dir.normalized() * GRAVITY_STRENGTH
```

随后速度乘以阻力系数，位置根据速度前进。若粒子超出 `[0, 1]` 的归一化窗口范围，就把位置夹回边界并反转对应方向速度。

### 4. GUI 渲染

`main.py` 中通过 `gui.get_cursor_pos()` 获取鼠标位置，并调用 `update_particles()` 更新物理状态。最后使用 `gui.circles()` 将 `pos.to_numpy()` 转换出的粒子坐标绘制到屏幕上。

## 实现功能

- 支持 10000 个粒子的实时并行更新。
- 鼠标移动时粒子会被吸引，形成动态聚集效果。
- 加入空气阻力，使粒子运动逐渐稳定。
- 加入边界碰撞检测，使粒子不会飞出窗口。
- 物理参数集中写在 `config.py`，便于调整实验效果。

## 运行方式

在项目根目录运行：

```bash
python -m 作业.Work1.main
```

## 操作说明

- 移动鼠标：改变引力源位置。
- 关闭窗口：结束程序。

## 运行效果

![粒子引力模拟演示](./屏幕录制%202026-03-12%20185102.gif)
