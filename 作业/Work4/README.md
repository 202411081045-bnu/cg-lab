# Work4 - Phong 光照模型

## 学生信息

学号：202411081045
姓名：陈越
学院/专业：人工智能学院/人工智能

## 项目架构

- **main.py**：完整实验程序，包含 Taichi 初始化、逐像素射线投射、球体/圆锥求交、Phong 光照、Blinn-Phong 选做、硬阴影选做和 GGUI 参数面板。
- **work4_phong_blinn_shadow.gif**：实验运行效果动图。

本实验使用一个单文件程序完成所有逻辑，所有几何体、材质参数和光照控制项都在 `main.py` 中定义，便于提交时直接打开查看。

## 关键数据结构

渲染结果保存在 Taichi 向量场 `pixels` 中，每个像素存储 RGB 三通道浮点颜色：

```python
RES_X, RES_Y = 800, 600
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(RES_X, RES_Y))
```

光照和材质参数使用标量 field 保存，GUI 滑块修改这些 field 后，下一帧 `render()` 会读取新值重新渲染：

```python
ka = ti.field(ti.f32, shape=())
kd = ti.field(ti.f32, shape=())
ks = ti.field(ti.f32, shape=())
shininess = ti.field(ti.f32, shape=())
```

## 代码逻辑

### 1. 射线生成

`render()` 对每个像素生成一条从相机出发的射线。像素坐标先转换到以画面中心为原点的归一化平面，再组成方向向量：

```python
u = (ti.cast(i, ti.f32) - RES_X * 0.5) / RES_Y * 2.0
v = (ti.cast(j, ti.f32) - RES_Y * 0.5) / RES_Y * 2.0
rd = normalize(ti.Vector([u, v, -1.0]))
```

### 2. 几何求交

`scene_intersect()` 会分别调用 `intersect_sphere()`、`intersect_cone()` 和 `intersect_cone_cap()`，得到红色球体、紫色圆锥侧面和圆锥底面的交点。函数始终保留距离相机最近的命中点，用来处理遮挡关系。

### 3. Phong 光照

`phong_color()` 计算环境光、漫反射和镜面高光：

```python
ambient = ka[None] * light_color * base_color
diffuse = kd[None] * max(dot(N, L), 0) * light_color * base_color
specular = ks[None] * pow(specular_strength, shininess[None]) * light_color
```

其中 `ka/kd/ks/shininess` 均可通过 GUI 调整，因此可以观察不同材质参数对物体明暗和高光范围的影响。

### 4. Blinn-Phong 选做

当 `use_blinn_phong` 为 1 时，高光项使用半程向量：

```python
half_vec = normalize(l + v)
specular_strength = pow(max(dot(N, H), 0), shininess)
```

当开关为 0 时，程序切回传统 Phong 的反射向量模型，用于对比两种高光计算方式。

### 5. 硬阴影选做

当 `enable_shadow` 为 1 时，程序从交点向光源发射 shadow ray。如果这条射线在到达光源前命中场景几何体，则该点只保留环境光：

```python
shadow_origin = point + normal * EPS * 8.0
shadow_t, _, _ = scene_intersect(shadow_origin, shadow_dir)
```

`EPS` 偏移用于避免阴影射线刚发出就与当前表面发生自相交。

## 实现功能

- 实现逐像素射线投射渲染。
- 实现球体、圆锥侧面和圆锥底面的解析求交。
- 实现 Phong 光照模型中的环境光、漫反射和镜面高光。
- 支持 GUI 实时调节材质参数和点光源位置。
- 完成选做：Blinn-Phong 高光模型。
- 完成选做：Hard Shadow 硬阴影。

## 运行方式

```bash
python 作业/Work4/main.py
```

## 操作说明

- `Ka Ambient`：调节环境光系数。
- `Kd Diffuse`：调节漫反射系数。
- `Ks Specular`：调节镜面高光系数。
- `Shininess`：调节高光指数。
- `Light X/Y/Z`：调节点光源位置。
- `Blinn-Phong`：`0` 为传统 Phong，`1` 为 Blinn-Phong。
- `Hard Shadow`：`0` 关闭硬阴影，`1` 开启硬阴影。

## 运行效果

![Phong 与 Blinn-Phong 光照演示](./work4_phong_blinn_shadow.gif)
