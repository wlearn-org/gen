from pathlib import Path
import shutil
import sys
from setuptools import Extension, setup

here = Path(__file__).resolve().parent
source = here.parent / "src"
units = (
    "gen",
    "gen_controls",
    "gen_balance",
    "gen_table",
    "gen_cloud",
    "gen_math",
    "gen_tasks",
    "gen_series",
    "gen_benchmarks",
    "gen_function",
    "gen_designs",
)
headers = ("gen", "gen_process", "gen_table", "gen_cloud", "gen_internal", "gen_tasks", "gen_series", "gen_designs")
sources = [name + ".c" for name in units]
# An sdist can itself be extracted into a directory named src (for example by uv).
if (source / "gen.c").is_file():
    shutil.copyfile(source / "catalog.json", here / "wlearn_gen/catalog.json")
    (here / "csrc").mkdir(exist_ok=True)
    for name in sources + [h + ".h" for h in headers] + ["catalog.json"]:
        shutil.copyfile(source / name, here / "csrc" / name)
setup(
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
    ext_modules=[
        Extension(
            "wlearn_gen._native",
            py_limited_api=True,
            define_macros=[("Py_LIMITED_API", "0x03090000")],
            sources=["csrc/" + name for name in sources] + ["wlearn_gen/_native.c"],
            include_dirs=["csrc"],
            libraries=[] if sys.platform == "win32" else ["m"],
            extra_compile_args=["/O2", "/std:c11"]
            if sys.platform == "win32"
            else ["-O2", "-std=c11"],
        )
    ],
)
