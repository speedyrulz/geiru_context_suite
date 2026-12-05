"""Stub of comfy.model_management: CPU only."""
import torch

OOM_EXCEPTION = torch.cuda.OutOfMemoryError
in_training = False


def cast_to(weight, dtype=None, device=None, non_blocking=False, copy=False, stream=None, r=None):
    return weight.to(device=device, dtype=dtype if dtype is not None else weight.dtype)


def soft_empty_cache(force=False):
    pass


def free_memory(memory_required, device, keep_loaded=[]):
    return []


def get_torch_device():
    return torch.device("cpu")


def is_oom(e):
    return isinstance(e, OOM_EXCEPTION) or "out of memory" in str(e).lower()


class InterruptProcessingException(BaseException):
    pass


interrupt_processing = False


def interrupt_current_processing(value=True):
    global interrupt_processing
    interrupt_processing = value


def throw_exception_if_processing_interrupted():
    global interrupt_processing
    if interrupt_processing:
        interrupt_processing = False
        raise InterruptProcessingException()
