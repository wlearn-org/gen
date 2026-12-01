from pathlib import Path
import shutil
import sys
from setuptools import Extension, setup

here = Path(__file__).resolve().parent
source = here.parent / "src"
# An sdist can itself be extracted into a directory named src (for example by uv).
if (source / "gen.c").is_file():
    (here / "csrc").mkdir(exist_ok=True)
    for name in ("gen.c", "gen.h", "gen_table.c", "gen_table.h", "gen_internal.h", "gen_cloud.c", "gen_cloud.h", "gen_math.c"):
        shutil.copyfile(source / name, here / "csrc" / name)
setup(options={'bdist_wheel': {'py_limited_api': 'cp39'}},
    ext_modules=[
        Extension(
            "wlearn_gen._native",
            py_limited_api=True, define_macros=[('Py_LIMITED_API', '0x03090000')],
            sources=["csrc/gen.c", "csrc/gen_table.c", "csrc/gen_cloud.c", "csrc/gen_math.c", "wlearn_gen/_native.c"],
            include_dirs=["csrc"],
            libraries=[] if sys.platform == "win32" else ["m"],
            extra_compile_args=["/O2", "/std:c11"]
            if sys.platform == "win32"
            else ["-O2", "-std=c11"],
        )
    ]
)
