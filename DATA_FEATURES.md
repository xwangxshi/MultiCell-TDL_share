# MultiCell-TDL 数据特征说明

本文总结 `MultiCell.pkl` 中每个 `torch_geometric.data.Data` 图对象包含的主要字段、特征和标签。数据来自胚胎 live-imaging mesh 的预处理结果；每个时间帧是一张图。

## 图结构

`MultiCell.pkl` 的结构是：

```text
video_list: List[video]
video:      List[frame_graph]
frame_graph: torch_geometric.data.Data
```

每个 `frame_graph` 表示一个胚胎在某一帧的细胞邻接图：

| 图元素 | 含义 |
| --- | --- |
| node | 一个细胞 |
| edge | 两个相邻细胞共享的 junction/contact |
| face | 三个细胞围绕的 triple junction / junction endpoint |
| `x` | 节点特征 |
| `edge_index` | 细胞邻接关系 |
| `edge_attr` | junction length 特征 |
| `face` / `face_attr` | triple-junction face 及其纯 face 特征 |
| `face_edge_index` / `face_edge_attr` | face-edge incidence 及对应 opening angle |
| `node_pos` | 细胞 centroid 的 3D 坐标，主要用于可视化 |
| `node_type` | 细胞所在胚胎区域/domain |

一个典型 frame 的原始形状：

```text
x=[5365, 8]
edge_index=[2, 16054]
edge_attr=[16054, 2]
face=[3, num_faces]
face_attr=[num_faces, 4]
face_edge_index=[2, num_face_edge_incidence]
face_edge_attr=[num_face_edge_incidence, 2]
node_pos=[5365, 3]
node_type=[5365, 1]
time_until_invagination=[5365, 1]
time_until_division=[5365, 1]
time_until_rearrange=[16054, 1]
edge_lose_index=[2, 166]
```

## 节点特征 `x`

原始 `x` 有 8 维，由当前帧的细胞几何特征和 `lag` 帧之前的对应特征组成。

| index | 含义 |
| ---: | --- |
| 0 | 当前帧 cell area |
| 1 | 当前帧 cell perimeter |
| 2 | 当前帧 mean curvature |
| 3 | 当前帧 root Gaussian curvature |
| 4 | `lag` 帧之前的 cell area |
| 5 | `lag` 帧之前的 cell perimeter |
| 6 | `lag` 帧之前的 mean curvature |
| 7 | `lag` 帧之前的 root Gaussian curvature |

训练前，`loss_or_not` 和 `time_until_events` 任务会把节点特征改写为：

```text
[current 4 dims, (current 4 dims - previous 4 dims) / lag_time]
```

因此模型实际看到的是：

```text
当前细胞形态 + 细胞形态变化速率
```

其中 `lag_time = frame_rate * lag`，单位是分钟。

## 边特征 `edge_attr`

新预处理版本中，原始 `edge_attr` 有 2 维：

```text
[当前 junction length, lag 帧之前的 junction length]
```

| index | 含义 |
| ---: | --- |
| 0 | 当前帧 junction length |
| 1 | `lag` 帧之前的 junction length |

训练前，`loss_or_not` 和 `time_until_events` 任务会把边特征改写为：

```text
[当前 junction length, junction length change rate]
```

因此模型实际看到的是：

```text
当前 junction 长度 + junction 长度变化速率
```

## Face 特征 `cell_face_feature_lst`

这里的 `face` 指 cell adjacency dual graph 里的三角面；在原始组织 mesh 中对应一个 junction endpoint / triple junction。

每个 face 由 3 个细胞组成。MATLAB 保存为：

```text
cell_face_lst: [num_faces, 3]
cell_face_feature_lst: [num_faces, 4]
```

Python 转成 PyG 的标准字段：

```text
data.face: [3, num_faces]
data.face_attr: [num_faces, 4]
```

这样 PyG batching 时会自动对 cell/node index 做 offset。

原始 `cell_face_feature_lst` 有 4 维：

```text
[当前 face 2 维, lag 帧之前 face 2 维]
```

当前帧的 2 维 face 特征如下：

| index | 含义 |
| ---: | --- |
| 0 | local volume |
| 1 | local shear |

完整 4 维对应：

| index | 含义 |
| ---: | --- |
| 0 | 当前 local volume |
| 1 | 当前 local shear |
| 2 | previous local volume |
| 3 | previous local shear |

训练前，Python 中的 `data.face_attr` 会被改写为：

```text
[当前 2 维, (当前 2 维 - previous 2 维) / lag_time]
```

因此后续模型可以看到：

```text
当前 triple-junction / dual-face 几何 + face 几何变化速率
```

## Face-Edge Incidence 特征 `cell_face_edge_feature_lst`

`opening angle cos` 不再放在 `cell_face_feature_lst` 里，而是放在 face-edge incidence 上。这样做的原因是：一个 triple-junction face 对应三条 cell-cell edge，每条 incidence 都有自己的 opening angle。

MATLAB 保存为：

```text
cell_face_edge_lst: [num_face_edge_incidence, 2]
cell_face_edge_feature_lst: [num_face_edge_incidence, 2]
```

Python 转成：

```text
data.face_edge_index: [2, num_face_edge_incidence]
data.face_edge_attr: [num_face_edge_incidence, 2]
```

其中：

```text
face_edge_index[0, i] = 第 i 个 incidence 对应的 face id
face_edge_index[1, i] = 第 i 个 incidence 对应的 edge id
face_edge_attr[i, 0] = 当前 opening angle cos
face_edge_attr[i, 1] = lag 帧之前 opening angle cos
```

训练前会改写为：

```text
[当前 opening angle cos, opening angle cos change rate]
```

也就是说，如果后续做 `face -> edge` message passing，可以直接用：

```text
src_face = data.face_edge_index[0]
dst_edge = data.face_edge_index[1]
angle_feature = data.face_edge_attr
```

## 几何含义

### `junction length`

一条 junction 由两个 mesh vertex 组成。`junction length` 是这两个 vertex 的 3D 欧氏距离：

```text
||vertex1 - vertex2||
```

它直接描述两个相邻细胞之间接触边的长度。

### `opening angle cos`

对 junction 的两个端点分别计算局部 opening angle。代码保存的是角度余弦 `cos(theta)`，不是角度值本身。

新版本不再把两个端点的 opening angle 压成 edge-level mean/difference，也不把三个角度塞进纯 face feature。它们现在保存在 `cell_face_edge_feature_lst` 中。因此 angle 是 face-edge incidence feature：同一个 triple-junction face 对三条相邻 edge 会有三个不同的 angle。

### `local volume`

这里的 `volume` 不是单个细胞体积，而是 junction 端点附近局部细胞 centroid 构成的小邻域的尺度量。

新版本把它直接保存为 face-level feature，不再保存 edge-level mean/difference。

### `shear`

`shear` 不是直接沿 junction 边本身计算的，而是和 junction 两个端点附近的局部细胞邻域有关。

对每个 junction 端点：

1. 找到连接到该 mesh vertex 的细胞。
2. 如果正好有 3 个细胞，就取这 3 个细胞的 centroid。
3. 用这 3 个 centroid 构成局部三角形。
4. 与标准等边三角形比较，计算 deformation gradient。
5. 由 deformation tensor 得到 `vol` 和 `shear`。

新版本只为 3-cell vertex 生成 face；非 3-cell vertex 不会生成对应 face。

## `node_type`

`node_type` 是细胞所在区域/domain 标签。

| label | domain |
| ---: | --- |
| 0 | Not assigned |
| 1 | CF |
| 2 | VF |
| 3 | PMG |
| 4 | Dorsal |
| 5 | GBE |
| 6 | Head |

默认模型不会直接使用 `node_type`。只有运行时设置：

```bash
--node_type_mode use
```

模型才会把 `node_type` 通过 embedding 加到节点特征中。

## 边级标签

### `edge_lose_index`

`edge_lose_index` 表示当前帧存在、`lag` 帧之后消失的 junction。

生成逻辑：

```text
lost_pairs = 当前帧相邻细胞边 - 下一时刻相邻细胞边
```

在 `loss_or_not` 任务中：

| 样本 | 定义 |
| --- | --- |
| positive edge | `edge_lose_index` 中的边 |
| negative edge | 当前 `edge_index` 中不属于 `edge_lose_index` 的边 |

### `time_until_rearrange`

`time_until_rearrange` 是每条边多久后发生 rearrangement，单位是分钟。

特点：

- shape 是 `[num_edges, 1]`。
- 非零值表示未来会发生 rearrangement。
- 0 表示没有未来 rearrangement 或未标记事件。
- rearrangement 会排除靠近 invagination/division 的 lost pairs，因此比单纯 `lost_pairs` 更干净。

## 节点级标签

### `time_until_invagination`

每个细胞距离 invagination 事件还有多久，单位是分钟。

特点：

- shape 是 `[num_nodes, 1]`。
- 非零值表示未来会 invaginate。
- 0 表示没有事件或未标记。

### `time_until_division`

每个细胞距离 division 事件还有多久，单位是分钟。

特点：

- shape 是 `[num_nodes, 1]`。
- 非零值表示未来会 divide。
- 0 表示没有事件或未标记。

## 时间标签变换

训练 `time_until_events` 时，标签会被进一步变换。默认是 `clip`：

```text
如果原始 label == 0:
    label = cutoff_time
否则:
    label = 原始时间

label = label / cutoff_time
label = min(label, 1.0)
```

因此训练时：

| 变换后标签 | 含义 |
| --- | --- |
| `< 1.0` | cutoff 时间内会发生事件 |
| `= 1.0` | 没有事件，或事件时间超过 cutoff |

`cutoff_time` 由命令行参数控制：

```bash
--label_cutoff_time
```

## 全局时间字段

每个 frame graph 还保存以下时间相关字段：

| 字段 | 含义 |
| --- | --- |
| `t` | 当前 frame index |
| `frame_rate` | 每帧对应多少分钟 |
| `lag` | 用几帧前作为 previous state |
| `VFF_frame` | VFF onset frame |
| `key_event_frame` | 关键事件帧，例如 VFF/CF/PMI |

如果设置：

```bash
--input_time_scale 60
```

代码会生成节点级时间输入：

```text
t_vec = max((t - VFF_frame) * frame_rate, 0) / 60
```

如果同时设置：

```bash
--time_emb_type concat
```

则 `t_vec` 会拼接到每个节点的输入特征上。

## 数据规模概览

当前 `MultiCell.pkl` 的粗略统计：

```text
videos: 4
frames: 388
nodes per frame: about 3,700 - 6,100
edges per frame: about 11,000 - 18,000
```

原始标签范围：

| 标签 | 非零标签最小值 | 非零标签最大值 |
| --- | ---: | ---: |
| `time_until_rearrange` | 0.25 min | 56.0 min |
| `time_until_invagination` | 0.25 min | 62.0 min |
| `time_until_division` | 0.25 min | about 61.33 min |
