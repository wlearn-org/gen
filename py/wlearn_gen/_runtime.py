import ctypes as ct
from . import _native

_lib = ct.CDLL(_native.__file__)
_ptr = ct.c_void_p
_double_ptr = ct.POINTER(ct.c_double)
