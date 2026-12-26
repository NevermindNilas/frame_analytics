"""How the core libraries are built, checked and fallen back from."""
import subprocess
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import frame_analytics as fa
from frame_analytics import _cabi, backend


@pytest.mark.parametrize("load,getter", [(_cabi.load_cpu, "fa_cpu_abi_version"),
                                         (_cabi.load_cuda, "fa_cuda_abi_version")])
def test_library_of_another_version_is_refused(monkeypatch, load, getter):
    """By its number, and not by the entry point it happens to lack."""
    monkeypatch.setattr(_cabi.sys, "platform", "linux")
    monkeypatch.setattr(_cabi, "_prebuilt", lambda stem: Path(f"lib{stem}.so"))
    monkeypatch.setattr(_cabi, "_dlopen", lambda path: SimpleNamespace(
        **{getter: lambda: _cabi.FA_ABI_VERSION - 1}))
    want = _cabi.FA_ABI_VERSION
    with pytest.raises(RuntimeError, match=f"reports ABI version {want - 1}, this build expects {want}"):
        load()


def test_exact_division_on_every_x86_target(monkeypatch):
    """-ffast-math estimates divisions and roots on x86, the Intel half of the
    macOS wheel included, and identical images then miss their exact score."""
    monkeypatch.setattr(_cabi, "_recip_flag_cache", {})
    monkeypatch.setattr(_cabi.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout="Apple clang version 17.0.0"))
    monkeypatch.setattr(_cabi.sys, "platform", "darwin")
    for machine in ("arm64", "x86_64"):
        monkeypatch.setattr(_cabi.platform, "machine", lambda m=machine: m)
        for avx2 in (False, True):
            cmd = _cabi.cpu_compile_command(Path("a.cpp"), Path("a.dylib"), avx2, Path("."))
            assert _cabi._NO_RECIP in cmd
        assert _cabi._no_recip_flags("c++") == ["-mrecip=none"]


@pytest.mark.skipif(backend.load() is None, reason="no native kernels")
def test_failing_kernel_falls_back_with_one_warning(monkeypatch):
    x = torch.rand(1, 3, 40, 50)
    y = (x + 0.1).clamp(0, 1)
    fa.set_compile_enabled(False)
    try:
        want = float(fa.ssim(x, y, backend_hint="torch"))
        monkeypatch.setattr(backend, "_warned", set())
        monkeypatch.setattr(backend, "_check", lambda *a: (_ for _ in ()).throw(MemoryError("no")))
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            got = [float(fa.ssim(x, y)) for _ in range(3)]
    finally:
        fa.set_compile_enabled(True)
    assert got == [want] * 3
    assert len([w for w in seen if "native" in str(w.message)]) == 1
