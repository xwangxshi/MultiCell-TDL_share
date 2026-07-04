# Current Model Architecture and Message Passing

This document summarizes the current higher-order model implementation in
`run/scripts/MC_model.py`.

## 1. Input Feature Groups

After preprocessing and `set_input`, the model receives four main feature groups:

| Tensor | Meaning | Current Dim |
| --- | --- | --- |
| `x` | cell/node features and their temporal rates | 8 |
| `edge_attr` | junction length and length rate | 2 |
| `face_attr` | local volume, shear, and their rates | 4 |
| `face_edge_attr` | opening angle and angle rate for each face-edge incidence | 2 |

Topology tensors:

| Tensor | Meaning |
| --- | --- |
| `edge_index` | cell-cell graph edges |
| `face_edge_index` | incidence table: row 0 is face id, row 1 is edge id |
| `edge_is_valid` | mask for non-distorted edges |

`previous_face_attr`, `previous_face_edge_index`, and `previous_face_edge_attr`
are saved for sanity checks, but they are not used by the model.

## 2. Input Projection to Latent Space

Each feature group is projected into a latent space by a residual MLP:

```text
x              -> in_mlp_node      -> node latent
edge_attr      -> in_mlp_edge      -> edge latent
face_attr      -> in_mlp_face      -> face latent
face_edge_attr -> in_mlp_face_edge -> face-edge latent
```

With the current default settings:

```text
hidden_channels = 24
HO_hidden_channels = 24
feature_num = hidden_channels = 24
heads = 4
num_layers = 6
```

the projected dimensions are:

```text
node latent      : 24
edge latent      : 24
face latent      : 24
face-edge latent : 24
```

`hidden_channels` controls the node-side hidden size. `HO_hidden_channels`
controls the edge/face/face-edge latent size used by the higher-order module.
When `HO_hidden_channels` is not provided, it defaults to `hidden_channels`.

The input MLP structure is:

```text
Block 1:
  main path:     Linear(input_dim -> 24) -> LayerNorm -> ReLU -> Dropout
  residual path: Linear(input_dim -> 24)
  output:        main + residual

Block 2:
  main path:     Linear(24 -> 24) -> LayerNorm -> ReLU -> Dropout
  residual path: Linear(24 -> 24)
  output:        main + residual

Output:
  Linear(24 -> 24)
```

The optional input `LayerNorm(input_dim)` inside the shared `MLP` class is not
used here because these calls use `add_in_norm=False`.

## 3. Higher-Order Encoder

The shared encoder is `HigherOrderGT`.

Each encoder layer has two steps:

```text
1. face -> edge update
2. edge -> node TransformerConv
```

The repeated structure is:

```text
for each layer:
  edge latent = FaceToEdgeUpdate(edge latent, face latent, face-edge latent)
  node latent = TransformerConv(node latent, edge_index, edge latent)
```

Face and face-edge latent tensors are fixed after input projection. Edge and
node latent tensors are updated layer by layer.

## 4. Face-to-Edge Update

`FaceToEdgeUpdate` is a lightweight MLP + scatter operation. It is not a
Transformer.

For each face-edge incidence `(f, e)`, the model builds an edge-conditioned
message:

```text
m_{f,e} = message_mlp([h_f, h_e, h_{f,e}])
```

where:

```text
h_f     = face latent
h_e     = current edge latent
h_{f,e} = face-edge incidence latent
```

With the default higher-order latent dimension `d = HO_hidden_channels = 24`,
the concatenated message input has dimension:

```text
3d = 72
```

The message MLP is:

```text
Linear(3d -> d) -> LayerNorm -> ReLU -> Dropout -> Linear(d -> d)
```

Then all messages sent to the same edge are aggregated by mean:

```text
m_e = mean_{f connected to e}(m_{f,e})
```

The edge update is:

```text
u_e  = update_mlp([h_e, m_e])
h'_e = LayerNorm(h_e + u_e)
```

The update MLP is:

```text
Linear(2d -> d) -> LayerNorm -> ReLU -> Dropout -> Linear(d -> d)
```

Edges without valid face-edge messages keep their old edge latent.

## 5. Distorted Edge Handling

Distorted edges are excluded from message passing by `edge_is_valid`.

Current behavior:

```text
face -> edge:
  incidences pointing to invalid edges are ignored

edge -> node:
  invalid edges are filtered out before TransformerConv
```

The invalid edges are still kept in the data object, so edge labels and original
edge ordering remain aligned.

## 6. Edge-to-Node Message Passing

After the face-to-edge update, node states are updated by PyG
`TransformerConv`:

```text
x' = TransformerConv(x, edge_index, edge_attr)
```

Here `edge_attr` is the updated edge latent. It is used as the edge condition in
attention-based message passing.

The node output dimension is:

```text
heads * hidden_channels = 4 * 24 = 96
```

So the final node embedding `z` is 96-dimensional under the default settings.

## 7. Task Heads

### `MC_binary`

Used for `loss_or_not` and `alignment`.

```text
input features
-> input latent projection
-> HigherOrderGT encoder
-> node embedding z
```

For edge prediction, the decoder uses elementwise products of endpoint node
embeddings:

```text
score(e_ij) = MLP(z_i * z_j)
```

### `MC2`

Used for `time_until_events`.

It uses the same `HigherOrderGT` shared encoder, then three task-specific output
heads:

```text
out_head1: rearrangement edge prediction
out_head2: invagination node prediction
out_head3: division node prediction
```

The output heads are standard `GT` modules, not higher-order modules.

## 8. Difference From the Original Model

Original model:

```text
endpoint geometry -> hand-crafted edge mean/diff features -> edge latent
```

Current model:

```text
face geometry + face-edge angle + edge state
-> learnable face-to-edge messages
-> updated edge latent at every encoder layer
```

The original model already had an edge latent. The main difference is that the
new model keeps face and incidence structure explicit and performs learnable,
layer-wise face-to-edge aggregation.
