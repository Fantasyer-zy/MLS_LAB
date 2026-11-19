# MLS 交互式图像变形

本项目实现基于移动最小二乘（MLS）的二维图像变形。

### Qt 编辑器

在项目的 Python 环境中安装 PyQt5，然后从项目根目录启动。

```sh
python -m pip install PyQt5
python -m src.qt_ui
```

默认打开 `image/test.png`，也可以在命令末尾传入其他图像路径。窗口工具栏提供以下操作。

- **Open…**（`Ctrl+O`）载入一张图像或已保存的 `.npz` 项目。
- **Save project…**（`Ctrl+S`）保存原图、控制点与锁定状态、变换方法、`alpha` 和细网格步长。
- **Export PNG…**（`Ctrl+E`）另存原尺寸变形图，保留透明度。导出文件只含图像像素。
- **MLS** 可切换 Affine、Similarity 和 Rigid。用 **Show grid** 控制两侧网格叠加。

点击左图在两侧相同位置新增一对控制点。单击右图控制点，两侧会用金色描边标出对应点，按 `Delete` 键或点击 **Delete** 删除这一对。拖动右图红点可移动对应的目标点，右键单击可在当前位置锁定或解锁。右图用绿色方块标记锁定点和四个固定角。四角保留为固定边界，**Reset** 恢复原图和初始控制点。

两套网格都经过同一组源控制点。拖动预览默认用步长 40 的网格，由 CPU 计算顶点，OpenGL 3.3 在右图直接绘制三角网格及图像纹理。松手后保留最终点位的预览，并在后台用 CPU 和步长 20 的网格生成原尺寸图像。

OpenGL 不可用时自动改用最大 200 × 250 的 CPU 预览。运行 `python -m src.qt_ui --cpu-preview` 可以直接选用 CPU 预览，便于比较两种路径。GPU 预览使用三角形纹理插值，原尺寸结果与 PNG 导出使用四边形双线性反解。

### 构建网格渲染加速扩展

在 Notebook 使用的 Python 环境中安装常规依赖后，可在项目根目录运行以下命令。构建需要 setuptools 和 C 编译器，Windows 可使用 Visual Studio 的 C++ 生成工具。

```sh
python setup.py build_ext --inplace
```

构建后重启 Notebook 内核。RGB/RGBA 的 8 位图像会自动使用扩展。无扩展时以及浮点等其他像素类型继续使用 NumPy 渲染。遇到近奇异的反解或接近半整数的取样颜色时，也由 NumPy 计算该帧，以保持参考结果。
