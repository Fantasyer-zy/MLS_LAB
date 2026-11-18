# MLS 交互式图像变形

本项目实现基于移动最小二乘（MLS）的二维图像变形。

### Qt 网格演示

在项目的 Python 环境中安装 PyQt5，然后从项目根目录启动。

```sh
python -m pip install PyQt5
python -m src.qt_ui
```

默认打开 `image/test.png`。控制点和网格步长都以原图像素计。拖动时用步长 40 的网格生成最大 200 × 250 的预览，取色直接来自原图。松手后用步长 20 的网格和最终点位生成原尺寸图像。右图叠加当前用于变形的网格，两套网格共用原图四角的固定点和一个可拖动的控制点。也可以在启动命令末尾传入其他图像路径。

### 构建网格渲染加速扩展

在 Notebook 使用的 Python 环境中安装常规依赖后，可在项目根目录运行以下命令。构建需要 setuptools 和 C 编译器，Windows 可使用 Visual Studio 的 C++ 生成工具。

```sh
python setup.py build_ext --inplace
```

构建后重启 Notebook 内核。RGB/RGBA 的 8 位图像会自动使用扩展。无扩展时以及浮点等其他像素类型继续使用 NumPy 渲染。遇到近奇异的反解或接近半整数的取样颜色时，也由 NumPy 计算该帧，以保持参考结果。
