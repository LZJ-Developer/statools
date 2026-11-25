"""The architecture, asserted: the host half imports where there is no card.

``kernels/core.py`` imports ``wgpu`` inside ``_wgpu()``, called from
``Device.__init__``/``buf``/``up``/``uniform`` and nowhere else, so importing
``statools.kernels.stamo`` never loads the Vulkan loader. That is what makes
this tier possible. Testing it in-process would prove only that nothing had
loaded ``wgpu`` yet, so the check runs the imports in a fresh interpreter and
reads ``sys.modules`` there.

The failure this is built to explain: a host helper that starts constructing a
``Device`` -- say a data loader that "needs" the adjacency on the card -- would
turn every unit test into a GPU test, and the error would surface as a missing
adapter rather than as the coupling it is. These tests name the property
instead.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The host halves the unit tier imports. ``statools`` itself pulls in
# ``errors``, ``_schema``, ``_registry`` and the entry points.
HOST_MODULES = (
    "statools",
    "statools.errors",
    "statools._schema",
    "statools.stadiffuser",
    "statools.stagate",
    "statools.staligner",
    "statools.stalocator",
    "statools.stamapper",
    "statools.stamarker",
    "statools.stamo",
    "statools.stax",
    "statools.kernels.core",
    "statools.kernels.mnn",
    "statools.kernels.stamo",
    "statools.kernels.stavag",
)


def test_host_modules_import_without_vulkan():
    code = "\n".join([
        "import sys",
        f"for name in {HOST_MODULES!r}:",
        "    __import__(name)",
        "print('wgpu' in sys.modules)",
    ])
    out = subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, (
        "the host modules must import without a device:\n" + out.stderr)
    assert out.stdout.strip() == "False", (
        "importing a host module loaded wgpu: a Device() or a module-level "
        "'import wgpu' has crept back in; keep it inside _wgpu() in "
        f"kernels/core.py (stdout={out.stdout!r}, stderr={out.stderr!r})")


def test_the_unit_tier_never_loaded_wgpu():
    assert "wgpu" not in sys.modules, (
        "the unit tier imported wgpu; it must run without a device")
