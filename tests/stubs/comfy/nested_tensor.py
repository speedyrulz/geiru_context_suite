"""Stub of comfy.nested_tensor.NestedTensor: the parts the pack uses."""


class NestedTensor:
    def __init__(self, tensors):
        self.tensors = list(tensors)
        self.is_nested = True

    def unbind(self):
        return self.tensors

    def to(self, *args, **kwargs):
        return NestedTensor([t.to(*args, **kwargs) for t in self.tensors])

    def clone(self):
        return NestedTensor([t.clone() for t in self.tensors])

    def __getitem__(self, *args, **kwargs):
        return NestedTensor([t.__getitem__(*args, **kwargs) for t in self.tensors])

    @property
    def shape(self):
        return self.tensors[0].shape

    @property
    def device(self):
        return self.tensors[0].device

    @property
    def dtype(self):
        return self.tensors[0].dtype
