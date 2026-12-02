"""Stub of comfy.context_windows: enough for Geiru Hybrid Windows to import and build its handler."""


class ContextSchedules:
    STATIC_STANDARD = "standard_static"


class ContextFuseMethods:
    FLAT = "flat"
    PYRAMID = "pyramid"
    RELATIVE = "relative"
    OVERLAP_LINEAR = "overlap-linear"
    LIST = [PYRAMID, FLAT, OVERLAP_LINEAR]
    LIST_STATIC = [PYRAMID, RELATIVE, FLAT, OVERLAP_LINEAR]


class IndexListContextHandler:
    def __init__(self, context_schedule=None, fuse_method=None, context_length=1, context_overlap=0, context_stride=1,
                 closed_loop=False, dim=0, freenoise=False, cond_retain_index_list=[], split_conds_to_windows=False,
                 **kwargs):
        self.context_schedule = context_schedule
        self.fuse_method = fuse_method
        self.context_length = context_length
        self.context_overlap = context_overlap
        self.context_stride = context_stride
        self.closed_loop = closed_loop
        self.dim = dim
        self.freenoise = freenoise
        self.cond_retain_index_list = list(cond_retain_index_list)
        self.split_conds_to_windows = split_conds_to_windows


def get_matching_context_schedule(context_schedule):
    return context_schedule


def get_matching_fuse_method(fuse_method):
    return fuse_method


def create_prepare_sampling_wrapper(model):
    pass


def create_windows_static_standard(num_frames, handler, model_options):
    raise NotImplementedError("stub")
