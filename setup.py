import sys

from setuptools import Extension, setup


# 保留牛顿反解和颜色插值的浮点运算顺序。
floating_point_flags = ["/fp:strict"] if sys.platform == "win32" else ["-ffp-contract=off"]
setup(
    name="mls-lab",
    ext_modules=[
        Extension("src._grid_native", ["src/_grid_native.c"], extra_compile_args=floating_point_flags)
    ],
)
