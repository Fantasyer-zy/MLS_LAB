# MLS 交互式图像变形

本项目实现基于移动最小二乘（MLS）的二维图像变形。

### 构建网格渲染加速扩展

在 Notebook 使用的 Python 环境中安装常规依赖后，可在项目根目录运行以下命令。构建需要 setuptools 和 C 编译器，Windows 可使用 Visual Studio 的 C++ 生成工具。

```sh
python setup.py build_ext --inplace
```

构建后重启 Notebook 内核。RGB/RGBA 的 8 位图像会自动使用扩展。无扩展时以及浮点等其他像素类型继续使用 NumPy 渲染。遇到近奇异的反解或接近半整数的取样颜色时，也由 NumPy 计算该帧，以保持参考结果。
