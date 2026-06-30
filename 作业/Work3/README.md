# Work3 - Bezier 曲线

## 学生信息

学号：202411081045
姓名：陈越
学院/专业：人工智能学院/人工智能

## 项目架构

- **main.py**：完整实验程序，包含控制点采集、De Casteljau 算法、曲线采样、像素绘制和 Taichi GUI 实时显示。
- **屏幕录制_2026-06-29_184825.gif**：实验运行效果动图。


## 关键数据结构

控制点使用 Python 列表保存，每个点是二维 `numpy` 向量：

```python
points.append(np.array([x * WIDTH, (1.0 - y) * HEIGHT], dtype=np.float32))
```

窗口坐标和图像像素坐标的 `y` 方向相反，因此加入控制点时使用 `(1.0 - y) * HEIGHT` 做坐标转换。绘制时使用 `numpy` 图像缓冲区 `canvas`，最后传给 Taichi GUI 显示。

## 代码逻辑

### 1. 像素画布与基础绘制

`make_canvas()` 创建 RGB 图像缓冲区，`draw_point()` 在缓冲区中绘制圆形点，`draw_line()` 用线性插值的方式在两点之间连续绘制点，从而得到线段。

```python
def draw_line(canvas, p0, p1, color=(20, 30, 50), width=1):
    steps = int(max(abs(x1 - x0), abs(y1 - y0), 1))
    for i in range(steps + 1):
        t = i / steps
        draw_point(canvas, (x0 * (1 - t) + x1 * t, y0 * (1 - t) + y1 * t), color=color, radius=width)
```

### 2. De Casteljau 算法

`de_casteljau(points, t)` 会把当前层的相邻点按参数 `t` 做线性插值，并把每一层中间结果保存下来：

```python
levels.append((1.0 - t) * current[:-1] + t * current[1:])
```

当最后一层只剩一个点时，该点就是 Bezier 曲线在参数 `t` 处的位置。保存所有 `levels` 的好处是可以同时绘制递归插值过程。

### 3. 曲线采样

`sample_bezier(points, count=240)` 将 `t` 从 0 到 1 均匀采样 240 次，每次调用 `de_casteljau()` 得到曲线点，再用 `draw_line()` 把相邻采样点连起来形成完整曲线。

### 4. 实时交互

`main()` 中监听鼠标左键、`C` 键和 `ESC` 键。每一帧将 `time` 从 0 到 1 循环推进，`render(points, time)` 会绘制控制多边形、Bezier 曲线、中间插值层级和当前运动点。

## 实现功能

- 鼠标左键添加任意数量控制点。
- 使用 De Casteljau 算法计算 Bezier 曲线。
- 动态展示不同层级的线性插值点和辅助线。
- 使用像素缓冲区手写点、线段和曲线绘制。
- 支持 `C` 键清空控制点，`ESC` 键退出程序。

## 运行方式

```bash
python 作业/Work3/main.py
```

## 操作说明

- 鼠标左键：添加控制点。
- `C` 键：清空全部控制点。
- `ESC` 键：退出程序。

## 运行效果

![Bezier 曲线演示](./屏幕录制_2026-06-29_184825.gif)
