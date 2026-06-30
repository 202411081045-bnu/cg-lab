# Work5 - Whitted-style 光线追踪

## 学生信息

学号：202411081045
姓名：陈越
学院/专业：人工智能学院/人工智能

## 项目架构

- **main.py**：完整实验程序，包含 Taichi 初始化、场景定义、球体/平面求交、Whitted-style 迭代光线追踪、硬阴影、玻璃折射、MSAA 和 GGUI 控制面板。
- **屏幕录制_2026-06-29_204319.gif**：实验运行效果动图。

程序使用单文件结构，所有材质编号、几何体和光线追踪函数都集中在 `main.py` 中，提交页面可以直接查看本次实验的核心实现。

## 关键数据结构

渲染缓冲区使用 Taichi 向量场保存：

```python
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(RES_X, RES_Y))
```

材质通过整数编号区分：

```python
MAT_DIFFUSE = 0
MAT_MIRROR = 1
MAT_GLASS = 2
```

`scene_intersect()` 返回最近命中的距离、法线、颜色和材质编号，后续 `trace_ray()` 根据材质类型决定反射、折射或终止追踪。

## 代码逻辑

### 基础任务

1. **主射线生成**：`render()` 对每个像素从相机位置 `[0, 1, 5]` 发射 primary ray，方向由像素坐标转换得到。
2. **场景求交**：`intersect_sphere()` 处理两个球体，`intersect_plane()` 处理地面，`scene_intersect()` 选取最近交点。
3. **棋盘平面**：平面命中点根据 `floor(p.x * grid_scale)` 和 `floor(p.z * grid_scale)` 的奇偶性生成黑白棋盘格。
4. **直接光照**：`direct_light()` 计算环境光和 Lambert 漫反射，并从交点向光源发射 shadow ray 判断硬阴影。
5. **反射弹射**：`trace_ray()` 用 `for` 循环模拟递归追踪，镜面球命中后调用 `reflect()` 更新光线方向，并用 `throughput` 累积光线能量。

核心追踪结构如下：

```python
for _ in range(max_bounces[None]):
    t, normal, obj_color, mat_id = scene_intersect(ray_origin, ray_dir)
    if mat_id == MAT_MIRROR:
        ray_dir = reflect(ray_dir, normal)
    else:
        final_color += throughput * direct_light(...)
        break
```

### 选做任务

1. **玻璃折射**：`refract()` 根据斯涅尔定律计算折射方向。若判定为全反射，则退回到镜面反射方向。
2. **透明阴影**：当 shadow ray 命中玻璃球时，不完全遮挡光源，而是保留一部分 `visibility`，让玻璃材质有半透明效果。
3. **MSAA 抗锯齿**：`render()` 对每个像素最多使用 4 个子采样点，分别追踪 primary ray 后平均颜色，减少物体边缘锯齿。

MSAA 采样点在像素内部形成 2x2 分布：

```python
offset = ti.Vector([
    0.25 + 0.5 * ti.cast(sample_id % 2, ti.f32),
    0.25 + 0.5 * ti.cast(sample_id // 2, ti.f32),
])
```

## 实现功能

### 基础任务

- 实现球体和平面求交。
- 实现棋盘地面材质。
- 实现硬阴影判断。
- 实现理想镜面反射和多次迭代弹射。
- GUI 面板可控制光源位置和最大弹射次数。

### 选做任务

- 实现玻璃材质折射和全反射处理。
- 实现玻璃阴影的部分透光效果。
- 实现 MSAA 多重采样抗锯齿。
- GUI 面板可控制 MSAA 采样数、玻璃开关和折射率。

## 运行方式

```bash
python 作业/Work5/main.py
```

## 操作说明

基础任务：

- `Light X/Y/Z`：调整点光源位置，观察硬阴影变化。
- `Max Bounces`：调整最大光线弹射次数。

选做任务：

- `MSAA Samples`：调整每个像素的采样次数。
- `Glass Ball`：切换红色球体的玻璃折射效果。
- `Glass IOR`：调整玻璃球折射率。

## 运行效果

![光线追踪演示](./屏幕录制_2026-06-29_204319.gif)
