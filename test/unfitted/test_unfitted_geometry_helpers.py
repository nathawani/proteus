"""The standalone test of the small geometry helpers in proteus/Unfitted.h (unfitted_geometry_helpers_test.cpp).

The model kernels call these instead of writing the same lines in several places: the solution-jump lift of a cut
cell (solutionJumpLift), the orientation of a fitted normal (orientedNormal), and the two ways BranchBasis forms a
branch field with its lifts.
Like test_unfitted_kernels.py this compiles the test with the system C++ compiler and runs it: no proteus build, no
PETSc, no MPI. The build must give no warning from Unfitted.h itself (equivalent_polynomials_utils.h, which it
includes, has warnings of its own, so -Werror is not used).
"""
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
INCLUDE = os.path.join(HERE, os.pardir, os.pardir, "proteus")


def _compiler():
    for name in (os.environ.get("CXX", "").split() or [None])[:1] + ["c++", "g++", "clang++"]:
        if name and shutil.which(name):
            return shutil.which(name)
    return None


@pytest.mark.skipif(_compiler() is None, reason="no C++ compiler")
def test_unfitted_geometry_helpers_standalone(tmp_path):
    exe = str(tmp_path / "unfitted_geometry_helpers_test")
    cmd = [_compiler(), "-std=c++17", "-O2", "-Wall", "-Wextra", "-I" + INCLUDE,
           os.path.join(HERE, "unfitted_geometry_helpers_test.cpp"), "-o", exe]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    own = [line for line in out.stderr.splitlines()
           if "warning" in line and ("Unfitted.h" in line or "unfitted_geometry_helpers_test" in line)]
    assert not own, "\n".join(own)
    run = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout[-3000:]
    assert "ALL PASSED" in run.stdout
