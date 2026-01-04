# 附录。安装说明

## 安装 Anaconda

本书中的代码是在 Windows 10 计算机上使用 Jupyter Notebooks 和 Anaconda 运行的。我强烈推荐使用 Anaconda，尤其是如果你使用的是 Windows 机器，因为它会自动安装 Python 和本书中我们将使用的许多库，例如 `pandas`、`numpy`、`matplotlib`、`statsmodels` 等。你可以从他们的网站（[www.anaconda.com/products/individual](http://www.anaconda.com/products/individual)）免费安装 Anaconda 的个人版。它附带图形化安装程序，使得安装变得简单。请注意，在撰写本文时，Anaconda 安装的是 Python 3.9。

## Python

如果你遵循使用 Anaconda 的建议，你将不需要单独安装 Python。如果你需要单独安装 Python，你可以从官方网站（[www.python.org/downloads/](http://www.python.org/downloads/)）下载。本书中使用的代码是 Python 3.7，但任何后续版本的 Python 都可以工作。

## Jupyter Notebooks

本书中的代码是在 Jupyter Notebooks 上运行的。这允许你立即看到代码的输出，并且它是一个学习和探索的绝佳工具。它还允许你编写文本和显示方程式。

假设你已经安装了 Anaconda，Jupyter Notebook 也会安装在你的机器上。在 Windows 上，你可以按 Windows 键并开始键入 `Jupyter Notebook`。然后你可以启动应用程序，它将打开你的浏览器。它将显示文件夹结构，你可以导航到你想要保存笔记本的位置或你克隆的包含源代码的 GitHub 存储库的位置。

## GitHub 存储库

本书的所有源代码均可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython`](https://github.com/marcopeix/TimeSeriesForecastingInPython)。在存储库的根目录下，有一个数据文件夹，其中包含本书整个过程中使用的所有数据文件。

存储库按章节组织。每个文件夹都包含一个笔记本，该笔记本将运行该特定章节的所有代码并生成相应的图表。你还可以在那里找到练习的答案。如果已经安装了 Git，你可以克隆存储库并在本地机器上访问它：

```
git clone https://github.com/marcopeix/TimeSeriesForecastingInPython.git
```

如果没有安装 Git，你可以从 Git 网站（[`git-scm.com/downloads`](https://git-scm.com/downloads)）下载并安装它。我建议 Windows 用户使用 Git Bash 来运行前面的命令。

## 安装 Prophet

在本书中，我们使用 Prophet 库，这是一个流行的自动化大多数过程的预测库。Windows 用户可能会在即使使用 Anaconda 的情况下安装库时遇到一些麻烦。

要安装库，你可以在 Anaconda 提示符中运行以下命令：

```
conda install libpython m2w64-toolchain -c msys2
conda install numpy cython matplotlib scipy pandas -c conda-forge
conda install -c conda-forge pystan
conda install -c conda-forge fbprophet
```

## 在 Anaconda 中安装库

如果在使用 Anaconda 的过程中需要安装特定的库，你可以进行 Google 搜索：`conda <package name>`。第一个搜索结果应该会引导你到 [`anaconda.org/conda-forge/<package name>`](https://anaconda.org/conda-forge/) 网站，在那里你会看到一系列安装该包的命令。通常，第一个命令就会生效，其格式为 `conda install -c conda-forge <package name>`。

例如，要使用 Anaconda 安装 TensorFlow 2.6，你可以在 Anaconda 提示符中运行 `conda install -c conda-forge tensorflow`。
