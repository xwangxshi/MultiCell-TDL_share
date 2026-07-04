from torch_geometric.data import Data


class MulticellData(Data):
    """PyG Data with separate batching offsets for face-edge incidences."""

    @property
    def num_faces(self):
        face = getattr(self, "face", None)
        return 0 if face is None else face.size(1)

    @property
    def num_previous_faces(self):
        previous_face_attr = getattr(self, "previous_face_attr", None)
        return 0 if previous_face_attr is None else previous_face_attr.size(0)

    @property
    def num_cell_edges(self):
        edge_index = getattr(self, "edge_index", None)
        return 0 if edge_index is None else edge_index.size(1)

    def __inc__(self, key, value, *args, **kwargs):
        if key == "face_edge_index":
            return value.new_tensor([[self.num_faces], [self.num_cell_edges]])
        if key == "previous_face_edge_index":
            return value.new_tensor([[self.num_previous_faces], [self.num_cell_edges]])
        return super().__inc__(key, value, *args, **kwargs)
