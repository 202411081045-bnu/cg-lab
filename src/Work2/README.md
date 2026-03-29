# 3D 变换与投影系统 (Taichi)

## 项目架构

本项目基于 Taichi 框架实现了一个完整的 3D 到 2D 的投影变换系统，主要包含以下组件：

- **核心计算模块**：使用 Taichi 的并行计算能力实现 MVP 变换
- **GUI 交互模块**：提供可视化界面和用户交互
- **变换矩阵模块**：实现模型、视图和投影变换矩阵

## 代码逻辑

### 1. 初始化与数据结构

```python
import taichi as ti
import math

# 初始化 Taichi，指定使用 CPU 后端
ti.init(arch=ti.cpu)

# 声明 Taichi 的 Field 来存储顶点和转换后的屏幕坐标
vertices = ti.Vector.field(3, dtype=ti.f32, shape=3)
screen_coords = ti.Vector.field(2, dtype=ti.f32, shape=3)
```

### 2. 变换矩阵实现

- **模型变换矩阵**：实现绕 Z 轴的旋转变换
- **视图变换矩阵**：将相机移动到原点
- **透视投影矩阵**：实现透视投影效果，包含挤压和正交投影两个步骤

### 3. 并行计算内核

```python
@ti.kernel
def compute_transform(angle: ti.f32):
    """
    在并行架构上计算顶点的坐标变换
    """
    eye_pos = ti.Vector([0.0, 0.0, 5.0])
    model = get_model_matrix(angle)
    view = get_view_matrix(eye_pos)
    proj = get_projection_matrix(45.0, 1.0, 0.1, 50.0)
    
    # MVP 矩阵：右乘原则
    mvp = proj @ view @ model
    
    for i in range(3):
        v = vertices[i]
        # 补全齐次坐标
        v4 = ti.Vector([v[0], v[1], v[2], 1.0])
        v_clip = mvp @ v4
        
        # 透视除法，转化为 NDC 坐标 [-1, 1]
        v_ndc = v_clip / v_clip[3]
        
        # 视口变换：映射到 GUI 的 [0, 1] x [0, 1] 空间
        screen_coords[i][0] = (v_ndc[0] + 1.0) / 2.0
        screen_coords[i][1] = (v_ndc[1] + 1.0) / 2.0
```

### 4. 主函数与交互

- 初始化三角形顶点
- 创建 GUI 窗口
- 实现键盘交互（A/D 键控制旋转，ESC 键退出）
- 实时计算变换并绘制三角形

## 实现功能

1. **3D 到 2D 的完整变换 pipeline**
   - 模型变换（绕 Z 轴旋转）
   - 视图变换（相机定位）
   - 透视投影变换（实现近大远小效果）
   - 透视除法和视口变换

2. **交互式控制**
   - 使用 A 键顺时针旋转
   - 使用 D 键逆时针旋转
   - 使用 ESC 键退出程序

3. **可视化效果**
   - 绘制彩色三角形（红、绿、蓝三条边）
   - 实时响应旋转操作
   - 清晰的 3D 透视效果

## 运行环境

- Python 3.12+
- Taichi 1.7.4+
- 依赖库：numpy, colorama, dill, rich

## 运行方式

```bash
# 激活虚拟环境
conda activate cg_env

# 运行程序
python src/Work2/main.py
```

## 操作说明

- **A 键**：顺时针旋转三角形
- **D 键**：逆时针旋转三角形
- **ESC 键**：退出程序

## 运行效果

![运行效果](屏幕录制%202026-03-29%20113119.gif)