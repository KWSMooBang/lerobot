"""EGL setup for headless MuJoCo rendering (stdlib only, shared by the LIBERO, VLABench and CALVIN code).

use_nvidia_egl(): this container ships libEGL_nvidia but glvnd only lists mesa, so MuJoCo would render on
llvmpipe (~100 ms per 360px frame vs <1 ms). Point glvnd at the NVIDIA vendor library via a user-level vendor
JSON; no system change. Must run before EGL is first loaded.

pin_device(): MuJoCo, robosuite and dm_control read MUJOCO_EGL_DEVICE_ID as an index into eglQueryDevicesEXT(),
and that order is not the CUDA / nvidia-smi (PCI bus) order on every server. On the 8-GPU server used for these
experiments it is GPU 0 → EGL 2, 1 → 3, 2 → 1, 3 → 0, 4 → 6, 5 → 7, 6 → 5, 7 → 4, so MUJOCO_EGL_DEVICE_ID=<gpu>
rendered on another GPU (a GPU 0 job drew its frames on GPU 3). With exactly one GPU in CUDA_VISIBLE_DEVICES,
the EGL device whose EGL_CUDA_DEVICE_NV is 0 is that GPU; MUJOCO_EGL_DEVICE_ID is set to its EGL index.
robosuite asserts at import that MUJOCO_EGL_DEVICE_ID is one of the CUDA_VISIBLE_DEVICES ids, so robosuite (when
installed) is imported first with the GPU id; it reads the variable again only when a render context is made.
Must run before the first render context (dm_control makes its display when dm_control.mujoco is imported).
Idempotent, and a child that inherits the translated value translates again from CUDA_VISIBLE_DEVICES.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path

EGL_CUDA_DEVICE_NV = 0x323A
NVIDIA_VENDOR = Path.home() / ".cache" / "shortcut_libero" / "10_nvidia.json"


def use_nvidia_egl() -> None:
    if "__EGL_VENDOR_LIBRARY_FILENAMES" in os.environ:
        return
    vendor_dirs = ("/usr/share/glvnd/egl_vendor.d", "/etc/glvnd/egl_vendor.d")
    if any(Path(d, "10_nvidia.json").exists() for d in vendor_dirs):
        return
    if not any(
        Path(d, "libEGL_nvidia.so.0").exists() for d in ("/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu")
    ):
        return
    if not NVIDIA_VENDOR.exists():
        NVIDIA_VENDOR.parent.mkdir(parents=True, exist_ok=True)
        NVIDIA_VENDOR.write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n')
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(NVIDIA_VENDOR)


def visible_gpu_egl_index() -> int | None:
    """EGL index of the one CUDA-visible GPU (EGL_CUDA_DEVICE_NV == 0), or None if not exactly one matches."""
    try:
        lib = ctypes.CDLL("libEGL.so.1")
    except OSError:
        return None
    get = lib.eglGetProcAddress
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.c_char_p]
    qd_ptr, qa_ptr = get(b"eglQueryDevicesEXT"), get(b"eglQueryDeviceAttribEXT")
    if not qd_ptr or not qa_ptr:
        return None
    query_devices = ctypes.CFUNCTYPE(
        ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)
    )(qd_ptr)
    query_attrib = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t))(
        qa_ptr
    )
    devices = (ctypes.c_void_p * 64)()
    n = ctypes.c_int(0)
    if not query_devices(64, devices, ctypes.byref(n)):
        return None
    hits = []
    for i in range(n.value):
        value = ctypes.c_ssize_t(-1)
        if query_attrib(devices[i], EGL_CUDA_DEVICE_NV, ctypes.byref(value)) and value.value == 0:
            hits.append(i)
    return hits[0] if len(hits) == 1 else None


def pin_device(robosuite: bool = True) -> int | None:
    """Set MUJOCO_EGL_DEVICE_ID to the EGL index of the CUDA-visible GPU; returns it (None = left as is).
    robosuite=False skips the robosuite import (VLABench / CALVIN processes never import robosuite)."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if os.environ.get("MUJOCO_GL") != "egl" or not gpu.isdigit() or os.environ.get("SC_EGL_PIN") == "0":
        return None
    egl = visible_gpu_egl_index()
    if egl is None:
        print(f"[egl] no unique EGL device for CUDA_VISIBLE_DEVICES={gpu}; MUJOCO_EGL_DEVICE_ID left as is", flush=True)
        return None
    os.environ["MUJOCO_EGL_DEVICE_ID"] = gpu
    if robosuite and importlib.util.find_spec("robosuite") is not None:
        import robosuite.utils.binding_utils  # noqa: F401  (its import-time check wants a CUDA id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl)
    return egl
