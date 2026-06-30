# Work8 - SMPL LBS 蒙皮实验

## 学生信息

学号：202411081045
姓名：陈越
学院/专业：人工智能学院/人工智能

## 项目架构

```text
Work8/
├── run_lbs_lab.py
├── models/
│   └── smpl/
│       └── SMPL_NEUTRAL.pkl
├── outputs/
│   ├── comparison_grid.png
│   ├── all_joint_weights.png
│   ├── stage_a_template_weights.png
│   ├── stage_b_shaped_joints.png
│   ├── stage_c_pose_offsets.png
│   ├── stage_d_lbs_result.png
│   └── summary.txt
└── README.md
```

`run_lbs_lab.py` 是本实验的主程序，读取 `models/smpl/SMPL_NEUTRAL.pkl`，手动复现 SMPL 的 LBS 前向过程，并把各阶段结果保存到 `outputs/`。

说明：`SMPL_NEUTRAL.pkl` 模型文件较大，本地运行时应放在 `models/smpl/SMPL_NEUTRAL.pkl`。当前仓库保留标准目录结构和已生成的实验输出图，提交到 Gitee 时不把大模型文件纳入版本管理。

## 关键数据结构

SMPL 模型加载后会提供以下核心数据：

- `v_template`：模板人体网格顶点，形状为 `[V, 3]`。
- `faces`：三角面片索引，形状为 `[F, 3]`。
- `shapedirs`：形状 blend shape 基，用于根据 `betas` 改变体型。
- `posedirs`：姿态修正基，用于补偿关节旋转造成的非刚性形变。
- `J_regressor`：从顶点回归关节位置的矩阵。
- `lbs_weights`：每个顶点对各个关节的蒙皮权重。

示例形状和姿态分别由 `build_demo_shape()` 与 `build_demo_pose()` 构造。`build_demo_pose()` 中设置了肩、肘、髋、膝等关节的 axis-angle 参数，使最终人体姿态更容易观察。

## 代码逻辑

### 基础任务

1. **模型加载**：`smplx.create()` 从 `models/smpl/SMPL_NEUTRAL.pkl` 加载 neutral SMPL 模型。
2. **形状 blend shape**：`blend_shapes(betas, shapedirs)` 根据形状参数得到 `v_shaped`。
3. **关节回归**：`vertices2joints(model.J_regressor, v_shaped)` 从形状后的网格计算关节位置 `J`。
4. **姿态旋转**：`batch_rodrigues()` 把 axis-angle 姿态参数转换为旋转矩阵。
5. **姿态校正**：用 `rot_mats[:, 1:] - I` 构造 pose feature，再乘以 `posedirs` 得到 `pose_offsets`。
6. **层级刚体变换**：`batch_rigid_transform()` 根据骨骼父子关系计算每个关节的变换矩阵。
7. **线性混合蒙皮**：对每个顶点，将多个关节变换矩阵按 `lbs_weights` 加权混合，再作用到齐次顶点坐标上。

LBS 的核心矩阵混合代码如下：

```python
W = model.lbs_weights.unsqueeze(0).expand(1, -1, -1)
T = torch.matmul(W, A.view(1, num_joints, 16)).view(1, -1, 4, 4)
v_homo = torch.matmul(T, v_posed_homo.unsqueeze(-1))
verts = v_homo[:, :, :3, 0]
```

### 结果验证与可视化

1. **手写 LBS 对比官方 forward**：`compare_with_official_forward()` 调用 `smplx` 官方模型输出顶点，并与手写结果计算平均绝对误差和最大绝对误差。
2. **关节权重热力图**：通过 `--joint-id` 指定要显示的关节编号，`get_face_colors_from_vertex_scalar()` 将该关节权重映射为颜色。
3. **全关节权重图**：`get_face_colors_from_joint_weights()` 根据每个面片的主导关节编号着色，生成 `all_joint_weights.png`。
4. **四阶段对比图**：`save_comparison_grid()` 同时展示模板权重、形状变形、姿态校正和最终 LBS 结果。

## 兼容性处理

部分旧版 SMPL pkl 文件会引用 `chumpy.ch.Ch`。本实验使用 `install_chumpy_pickle_shim()` 提供最小兼容类，使程序可以在不额外安装 `chumpy` 的情况下读取模型文件。

`prepare_posedirs()` 用于处理不同 SMPL 文件中 `posedirs` 可能转置存储的问题。如果第一维不是 pose feature 维度，就自动转置后再参与矩阵乘法。

## 实现功能

- 读取真实 `SMPL_NEUTRAL.pkl` 模型文件。
- 手动复现 SMPL 的形状校正、关节回归、姿态校正和 LBS 蒙皮。
- 与 `smplx` 官方 forward 做数值一致性验证。
- 支持指定关节编号输出权重热力图。
- 输出四阶段对比图和全部关节权重图。
- 将顶点数、面片数、关节数和误差写入 `outputs/summary.txt`。

## 运行方式

在 `Work8` 目录下执行：

```bash
python run_lbs_lab.py --model-dir ./models --out-dir ./outputs --joint-id 18
```

运行前请确认模型文件位于：

```text
Work8/models/smpl/SMPL_NEUTRAL.pkl
```

参数说明：

`--model-dir ./models` 指向模型根目录，内部应包含 `smpl/SMPL_NEUTRAL.pkl`。

`--out-dir ./outputs` 指定实验结果输出目录。

`--joint-id 18` 指定要可视化的关节权重编号；如果想观察其他关节，把数字改掉后重新运行即可。

## 运行结果

本次运行使用 `joint-id=18`，模型顶点数为 6890，面片数为 13776，关节数为 24。手写 LBS 与 `smplx` 官方 forward 的平均绝对误差和最大绝对误差均为 0。

![LBS 四阶段对比](./outputs/comparison_grid.png)

![全部关节蒙皮权重](./outputs/all_joint_weights.png)
