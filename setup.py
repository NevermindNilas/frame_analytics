"""Build hook.

Two shapes of wheel come out of this file.

**Default** -- a pure-Python (`py3-none-any`) wheel. The kernel sources ship
inside it and are compiled on first use by `frame_analytics._cabi`, which
caches the result. A machine with no compiler falls back to the portable
PyTorch path and still gets the same numbers.

**`FA_BUILD_EXT=1`** -- a platform wheel (`py3-none-win_amd64` and friends)
with the kernels already compiled into `frame_analytics/lib/`. This is what CI
publishes.

    FA_BUILD_EXT=1 pip install .

The tag on that platform wheel is deliberately `py3-none-<platform>` and not
`cp313-cp313-<platform>`. The libraries talk the C ABI in `csrc/fa_abi.h`:
raw pointers, an int dtype code, a stream handle, int return codes. No
libtorch, no pybind11, no Python C API. A torch C++ extension would instead be
locked to one {python} x {torch} x {CUDA} combination, and a wheel filename has
no field in which to encode "torch 2.6" -- pip would select on Python and
platform alone and hand somebody an `undefined symbol` ImportError. That is
why flash-attn and xformers run their own index instead of publishing to PyPI,
and why this package does not have to.

Set `FA_CUDA_ARCHS` (e.g. `"7.5 8.0 8.6 9.0 9.0+PTX"`) to pick the CUDA
architectures; a `+PTX` entry keeps the binary working on GPUs newer than the
toolkit that built it. Omitting it targets the local GPU only, which is fine
for a local build and wrong for a released wheel. Set `FA_SKIP_CUDA=1` to build
a CPU-only platform wheel -- the only option on macOS.
"""

import importlib.util
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).parent
CSRC = ROOT / "frame_analytics" / "csrc"
LIBDIR = ROOT / "frame_analytics" / "lib"


def _load_cabi():
    """Import `frame_analytics/_cabi.py` on its own.

    Importing it as `frame_analytics._cabi` would run the package `__init__`,
    which imports torch -- and the default build has to work in an isolated
    environment that has never heard of torch.
    """
    spec = importlib.util.spec_from_file_location(
        "_fa_cabi_build", ROOT / "frame_analytics" / "_cabi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "on", "true", "yes")


BUILD_EXT = _truthy("FA_BUILD_EXT")


# Every compiler call below is independent of the others, so they run at the
# same time: one after another, a released wheel spent minutes on one core.
_pool = ThreadPoolExecutor(max(1, os.cpu_count() or 1))
_compiles: list = []


def _compile(cabi, cmd) -> None:
    """Start one compiler call; `_finish_compiles` reports how it went."""
    if any(str(c).startswith("-gencode") for c in cmd):
        # nvcc builds one architecture after the other unless told otherwise
        cmd = [cmd[0], "--threads", str(os.cpu_count() or 1)] + cmd[1:]
    _compiles.append(_pool.submit(cabi._run_build, cmd, LIBDIR))


def _finish_compiles() -> None:
    """Wait for every started compile, then raise the first error, if any."""
    wait(_compiles)
    for job in _compiles:
        job.result()
    _compiles.clear()


def _objdir(stem: str) -> Path:
    # cl names the .obj after the source, and the baseline and AVX2 builds
    # share one: side by side, each needs a directory of its own
    path = LIBDIR / "obj" / stem
    path.mkdir(parents=True, exist_ok=True)
    return path


def _build_libraries() -> None:
    cabi = _load_cabi()
    cabi.ensure_host_compiler()
    LIBDIR.mkdir(parents=True, exist_ok=True)

    targets = [("fa_cpu", False)]
    # The AVX2 build is a second copy of the same source, not a second source.
    # One /arch:AVX2 binary would fault on pre-Haswell hardware; one baseline
    # binary would give up the vector width the reduction loops exist for, so
    # both ship and the loader picks at runtime.
    #
    # Whether to build it is a question about the *target*, not the host: an
    # arm64 macOS runner cross-compiling a universal2 binary still owes the
    # x86_64 slice its AVX2 sibling.
    mac_archs = os.environ.get("FA_MACOS_ARCHS", "").split()
    if cabi._is_x86() or "x86_64" in mac_archs:
        targets.append(("fa_cpu_avx2", True))

    for stem, avx2 in targets:
        out = LIBDIR / cabi.library_filename(stem)
        cmd = cabi.cpu_compile_command(CSRC / "fa_cpu.cpp", out, avx2, _objdir(stem))
        print(f"building {out.name}", flush=True)
        _compile(cabi, cmd)

    if sys.platform == "darwin" or _truthy("FA_SKIP_CUDA"):
        return
    out = LIBDIR / cabi.library_filename("fa_cuda")
    archs = cabi.cuda_arch_flags()
    if not archs:
        raise SystemExit(
            "FA_BUILD_EXT=1 needs CUDA architectures: set FA_CUDA_ARCHS "
            "(e.g. '7.5 8.0 8.6 9.0 9.0+PTX') or FA_SKIP_CUDA=1"
        )
    cmd = cabi.cuda_compile_command(CSRC / "fa_cuda.cu", out, archs)
    print(f"building {out.name}", flush=True)
    _compile(cabi, cmd)


class build_py(_build_py):
    def run(self):
        if BUILD_EXT:
            _build_libraries()
        super().run()


cmdclass = {"build_py": build_py}
distclass = Distribution

if BUILD_EXT:
    class BinaryDistribution(Distribution):
        """There are no `ext_modules`, but there *are* binaries.

        Without this the wheel is still tagged correctly but every file lands
        under `.data/purelib/`, because setuptools decides purelib-vs-platlib
        from `has_ext_modules()` rather than from the wheel tag.
        """

        def has_ext_modules(self):
            return True

    distclass = BinaryDistribution

    try:
        from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:  # setuptools < 70.1
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

    class bdist_wheel(_bdist_wheel):
        """Platform-specific, but not Python-specific.

        `root_is_pure = False` alone would tag the wheel `cp313-cp313-<plat>`,
        which is exactly the over-constraint this whole design exists to avoid:
        the binaries have no Python ABI in them at all.
        """

        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            _python, _abi, plat = super().get_tag()
            # inside a manylinux container the honest answer is `linux_x86_64`,
            # which PyPI rejects; CI supplies the policy tag it built against
            return "py3", "none", os.environ.get("FA_PLAT_TAG", plat)

    cmdclass["bdist_wheel"] = bdist_wheel

# --------------------------------------------------------------------------- #
# video-coding metrics (CAMBI, XPSNR, VMAF): their own fa_video_* libraries,
# built after the core ones with the same compilers but without -ffast-math
# and without FMA contraction (-ffp-contract=off, nvcc -fmad=false), so they
# round exactly as libvmaf does (the loader, frame_analytics/_video_native.py,
# compiles them the same way)
# --------------------------------------------------------------------------- #
_build_core_libraries = _build_libraries


def _build_libraries() -> None:  # noqa: F811 -- extends the definition above
    _build_core_libraries()
    cabi = _load_cabi()
    targets = [("fa_video_cpu", False)]
    mac_archs = os.environ.get("FA_MACOS_ARCHS", "").split()
    if cabi._is_x86() or "x86_64" in mac_archs:
        targets.append(("fa_video_cpu_avx2", True))
    for stem, avx2 in targets:
        out = LIBDIR / cabi.library_filename(stem)
        cmd = cabi.cpu_compile_command(CSRC / "fa_video_cpu.cpp", out, avx2, _objdir(stem))
        cmd = ["-ffp-contract=off" if c == "-ffast-math" else c for c in cmd]
        cmd = ["/fp:precise" if c == "/fp:fast" else c for c in cmd]
        print(f"building {out.name}", flush=True)
        _compile(cabi, cmd)
    if sys.platform != "darwin" and not _truthy("FA_SKIP_CUDA"):
        out = LIBDIR / cabi.library_filename("fa_video_cuda")
        cmd = cabi.cuda_compile_command(CSRC / "fa_video_cuda.cu", out, cabi.cuda_arch_flags())
        cmd = [cmd[0], "-fmad=false"] + cmd[1:]
        print(f"building {out.name}", flush=True)
        _compile(cabi, cmd)
    _finish_compiles()
    # cl leaves .obj/.lib/.exp behind; nothing but the dll belongs in the wheel
    shutil.rmtree(LIBDIR / "obj", ignore_errors=True)
    for junk in list(LIBDIR.glob("*.obj")) + list(LIBDIR.glob("*.exp")) + \
            list(LIBDIR.glob("*.lib")):
        junk.unlink()


# --------------------------------------------------------------------------- #
# the image-metric library (csrc/iqa/): one object per metric, linked into
# fa_iqa_cpu, fa_iqa_cpu_avx2 and fa_iqa_cuda
# --------------------------------------------------------------------------- #
_build_core_and_video = _build_libraries


def _build_libraries() -> None:  # noqa: F811 -- extends the definition above
    import tempfile

    _build_core_and_video()
    cabi = _load_cabi()
    targets = [("fa_iqa_cpu", dict())]
    if cabi._is_x86() or "x86_64" in os.environ.get("FA_MACOS_ARCHS", "").split():
        targets.append(("fa_iqa_cpu_avx2", dict(avx2=True)))
    if sys.platform != "darwin" and not _truthy("FA_SKIP_CUDA"):
        targets.append(("fa_iqa_cuda", dict(cuda=True, archs=cabi.cuda_arch_flags())))
    for stem, kw in targets:
        out = LIBDIR / cabi.library_filename(stem)
        print(f"building {out.name}", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            cabi.build_iqa(out, Path(tmp), **kw)
    for junk in list(LIBDIR.glob("*.exp")) + list(LIBDIR.glob("*.lib")):
        junk.unlink()


# everything else (name, version, deps, package data) lives in pyproject.toml
setup(cmdclass=cmdclass, distclass=distclass)
