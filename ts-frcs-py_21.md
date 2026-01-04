# 第十八章：预测家庭的电力消耗

本章涵盖

+   开发深度学习模型以预测家庭的电力消耗

+   比较各种多步深度学习模型

+   评估平均绝对误差并选择冠军模型

恭喜你走到了这一步！在第十二章到第十七章中，我们深入探讨了时间序列预测的深度学习。你了解到，当数据集很大时，统计模型变得低效或无法使用，这通常意味着超过 10,000 个数据点，并且具有许多特征。因此，我们必须转而使用深度学习模型，这些模型可以利用所有可用信息，同时保持计算效率，以产生预测模型。

正如我们在第六章开始使用 ARMA(*p*,*q*)模型建模时间序列时必须设计一个新的预测程序一样，使用深度学习技术建模需要我们使用另一种建模程序：使用`DataWindow`类创建数据窗口。这个类在深度学习建模中起着至关重要的作用，因为它允许我们适当地格式化我们的数据，为我们的模型创建一组输入和标签，如图 18.1 所示。

![图片](img/18-01.png)

图 18.1 数据窗口的示例。这个数据窗口有 24 个时间步作为输入和 24 个时间步作为输出。然后模型将使用 24 小时的输入来生成 24 小时的预测。数据窗口的总长度是输入和标签长度的总和。在这种情况下，我们总共有 48 个时间步。

这个数据窗口步骤使我们能够产生各种模型，从简单的线性模型到深度神经网络、长短期记忆（LSTM）网络和卷积神经网络（CNN）。此外，数据窗口可以用于不同的场景，使我们能够创建单步模型，其中我们只预测下一个时间步，多步模型，其中我们预测一系列未来的步骤，以及多输出模型，其中我们预测多个目标变量。

在过去几章中与深度学习合作后，现在是时候将我们的知识应用到综合项目中了。在本章中，我们将通过使用深度学习模型来指导预测项目的步骤。我们首先查看项目并描述我们将使用的数据。然后我们将涵盖数据整理和预处理步骤。尽管这些步骤与时间序列预测没有直接关系，但它们是任何机器学习项目中的关键步骤。然后我们将专注于建模步骤，我们将尝试一系列深度学习模型，以发现最佳表现者。

## 18.1 理解综合项目

在这个项目中，我们将使用一个追踪家庭电力消耗的数据集。UCI 机器学习仓库公开提供的“个人家庭电力消耗”数据集：[`archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption`](https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption)。

预测电能消耗是一个具有全球应用性的常见任务。在发展中国家，它可以帮助规划电网的建设。在电网已经发达的国家，预测能源消耗确保电网能够高效地为所有家庭提供足够的能源。有了准确的预测模型，能源公司可以更好地规划电网的负载，确保在高峰时段生产足够的能源，或者有足够的能源储备来满足需求。此外，它们可以避免生产过多的电力，如果电力没有被储存，可能会导致电网不平衡，从而面临断电的风险。因此，预测电能消耗是一个重要的日常生活中的问题，它具有深远的影响。

为了开发我们的预测模型，我们将使用之前提到包含法国 Sceaux 市一栋房屋在 2006 年 12 月至 2010 年 11 月之间电力消耗的数据集。数据跨度为 47 个月，并且每分钟记录一次，这意味着我们拥有超过两百万个数据点。

数据集包含总共九列，如表 18.1 所示。主要目标是全局有功功率，因为它代表了电路中实际使用的功率。这是电器使用的部分。另一方面，无功功率在电路的源和负载之间移动，因此它不会产生任何有用的功。

表 18.1 数据集中列的描述

| 列名 | 描述 |
| --- | --- |
| 日期 | 以下格式的日期：dd/mm/yyyy |
| 时间 | 以下格式的日期：hh:mm:ss |
| 全球有功功率 | 千瓦（kW）表示的全局有功功率 |
| 全球无功功率 | 千瓦（kW）表示的全局无功功率 |
| 电压 | 伏特（V）表示的电压 |
| 全球电流强度 | 安培（A）表示的电流强度 |
| 子计量 1 | 洗碗机、烤箱和微波炉在厨房消耗的电能，单位为瓦时（Wh） |
| 子计量 2 | 洗衣机、烘干机、冰箱和照明在洗衣房消耗的电能，单位为瓦时（Wh） |
| 子计量 3 | 热水器和空调在瓦时（Wh）表示的电能消耗 |

这个数据集不包含任何天气信息，这可能是能源消耗的强大预测因素。我们可以安全地预期，在炎热的夏日，空调将运行更长时间，从而需要更多的电力。在寒冷的冬日，供暖房屋也需要大量的能源。这些数据在这里不可用，但在专业环境中，我们可以请求这类数据来增强我们的数据集，并可能产生更好的模型。

现在你已经对问题和数据集有了总体了解，让我们定义这个项目的目标和我们将采取的步骤。

### 18.1.1 本综合项目的目标

这个综合项目的目标是创建一个可以预测未来 24 小时全球活跃功率的模型。如果你有信心，这个目标应该足以让你下载数据集，自己处理，并将你的过程与本章中展示的过程进行比较。

否则，以下是需要执行的步骤：

1.  数据处理和预处理。这一步是可选的。它并不直接与时间序列预测相关联，但在任何机器学习项目中都是一个重要的步骤。你可以安全地跳过这一步，从步骤 2 开始，使用干净的数据集：

    1.  计算缺失值的数量。

    1.  补充缺失值。

    1.  将每个变量表示为数值（所有数据最初都存储为字符串）。

    1.  将日期和时间列合并为一个`DateTime`对象。

    1.  确定每分钟采样的数据是否可用于预测。

    1.  按小时重采样数据。

    1.  移除任何不完整的小时。

1.  特征工程：

    1.  识别任何季节性。

    1.  使用正弦和余弦变换对时间进行编码。

    1.  缩放数据。

1.  分割数据：

    1.  进行 70:20:10 的分割以创建训练集、验证集和测试集。

1.  准备深度学习建模：

    1.  实现`DataWindow`类。

    1.  定义`compile_and_fit`函数。

    1.  创建一个包含列索引和列名称的字典。

1.  深度学习模型：

    1.  训练至少一个基线模型。

    1.  训练一个线性模型。

    1.  训练一个深度神经网络。

    1.  训练一个 LSTM。

    1.  训练一个 CNN。

    1.  训练 LSTM 和 CNN 的组合。

    1.  训练一个自回归 LSTM。

    1.  选择表现最好的模型。

你现在拥有了完成这个综合项目所需的所有步骤。我强烈建议你先自己尝试，因为这会揭示你已经掌握的内容和需要复习的内容。在任何时候，你都可以参考以下部分，以详细了解每个步骤。

整个解决方案可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH18`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH18)。请注意，数据文件太大，无法包含在存储库中，因此你需要单独下载数据集。祝你好运！

## 18.2 数据处理和预处理

数据清洗是将数据转换成易于建模使用的形式的过程。这一步通常涉及探索缺失数据、填充空白值，并确保数据具有正确的类型，这意味着数字是数值而不是字符串。这是一个复杂的步骤，可能是任何机器学习项目中最重要的一个。在预测项目开始时拥有质量较差的数据将保证你会有质量较差的预测。如果你只想专注于时间序列预测，你可以跳过本章的这一部分，但我强烈建议你阅读它，因为它真的会帮助你熟悉数据集。

注意：如果你还没有这样做，你可以从 UC Irvine 机器学习仓库下载“个人家庭电力消耗”数据集：[`archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption`](https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption)。

要执行此数据清洗，你可以从将用于数据操作和可视化的库导入 Python 脚本或 Jupyter Notebook 开始。

```
import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')
```

每当使用`numpy`和 TensorFlow 时，我喜欢设置一个随机种子以确保结果可以重现。如果你没有设置种子，你的结果可能会有所不同；如果你设置了一个与我不同的种子，你的结果将与这里显示的不同。

```
tf.random.set_seed(42)
np.random.seed(42)
```

下一步是将数据文件读入一个`DataFrame`。我们正在处理一个原始文本文件，但仍然可以使用`pandas`的`read_csv`方法。我们只需指定分隔符，在这种情况下是一个分号。

```
df = pd.read_csv('../data/household_power_consumption.txt', sep=';')   ❶
```

❶只要我们指定了分隔符，我们就可以使用这种方法来处理.txt 文件。

我们可以选择使用`df.head()`显示前五行，使用`df.tail()`显示最后五行。这将显示我们的数据从 2006 年 12 月 16 日下午 5:24 开始，到 2010 年 11 月 26 日下午 9:02 结束，并且数据是每分钟收集的。我们还可以使用`df.shape`显示我们数据的形状，这会显示我们有 2,075,529 行和 9 列。

### 18.2.1 处理缺失数据

现在我们来检查缺失值。我们可以通过将`isna()`方法与`sum()`方法链接起来来完成这项工作。这会返回我们数据集中每一列的缺失值总和。

```
df.isna().sum()
```

从图 18.2 所示的输出中，只有 Sub_metering_3 列有缺失值。实际上，根据数据文档，其大约 1.25%的值是缺失的。

![图片](img/18-02.png)

图 18.2 展示了我们数据集中缺失值的总数。您可以看到，只有 Sub_metering_3 列存在缺失值。

处理缺失值有两种可选方案。首先，我们可以简单地删除这一列，因为其他特征没有缺失值。其次，我们可以用某个特定值填充缺失值。这个过程被称为*插补*。

我们首先检查是否存在许多连续的缺失值。如果是这样，最好是删除这一列，因为插补许多连续的值可能会在我们的数据中引入一个不存在的趋势。否则，如果缺失值分散在时间上，填充它们是合理的。以下代码块输出了最长连续缺失值序列的长度：

```
na_groups = 
➥ df['Sub_metering_3'].notna().cumsum()[df['Sub_metering_3'].isna()]
len_consecutive_na = na_groups.groupby(na_groups).agg(len)

longest_na_gap = len_consecutive_na.max()
```

这输出了 7,226 分钟的连续缺失数据长度，相当于大约 5 天。在这种情况下，这个差距肯定太大，无法用缺失值填充，所以我们将从数据集中删除这一列。

```
df = df.drop(['Sub_metering_3'], axis=1)
```

我们的数据集中不再有任何缺失数据，因此我们可以继续下一步。

### 18.2.2 数据转换

现在我们来检查数据是否具有正确的类型。我们应该研究数值数据，因为我们的数据集是传感器读数的集合。

我们可以使用`df.dtypes`输出每一列的类型，这显示每一列都是`object`类型。在`pandas`中这意味着我们的数据主要是文本，或者数值和非数值值的混合。

我们可以使用`pandas`中的`to_numeric`函数将每一列转换为数值。这是非常重要的，因为我们的模型期望的是数值数据。请注意，我们不会将日期和时间列转换为数值——这些将在后续步骤中处理。

```
cols_to_convert = df.columns[2:]

df[cols_to_convert] = df[cols_to_convert].apply(pd.to_numeric, 
➥ errors='coerce')
```

我们可以选择再次使用`df.dtypes`检查每一列的类型，以确保值已正确转换。这将显示从 Global_active_power 到 Sub_metering_2 的每一列现在都是预期的`float64`类型。

### 18.2.3 数据重采样

下一步是检查每分钟采样的数据是否适合建模。有可能每分钟采样的数据太嘈杂，无法构建性能良好的预测模型。

为了检查这一点，我们将简单地绘制我们的目标值，看看它看起来像什么。结果图如图 18.3 所示。

```
fig, ax = plt.subplots(figsize=(13,6))

ax.plot(df['Global_active_power'])
ax.set_xlabel('Time')
ax.set_xlim(0, 2880)

fig.autofmt_xdate()
plt.tight_layout()
```

![图片](img/18-03.png)

图 18.3 记录的全球活动功率的第一天 24 小时，每分钟采样一次。你可以看到数据相当嘈杂。

图 18.3 显示数据非常嘈杂，每分钟都会出现大的波动或平坦序列。这种模式使用深度学习模型进行预测是困难的，因为它似乎是在随机移动。此外，我们也可以质疑是否需要每分钟预测电力消耗，因为电网的变化不可能在如此短的时间内发生。

因此，我们肯定需要重采样我们的数据。在这种情况下，我们将按小时重采样。这样，我们希望平滑数据并揭示一个可能更容易用机器学习模型预测的模式。

要做到这一点，我们需要一个`datetime`数据类型。我们可以将日期和时间列合并，创建一个新的列，该列包含与`datetime`数据类型相同的信息。

```
df.loc[:,'datetime'] = pd.to_datetime(df.Date.astype(str) + ' ' + 
➥ df.Time.astype(str))        ❶

df = df.drop(['Date', 'Time'], axis=1)
```

❶ 这个步骤将花费很长时间。如果您的代码看起来像是挂起了，请不要担心。

现在我们可以重采样我们的数据。在这种情况下，我们将对每个变量进行每小时的总和。这样我们就会知道家庭每小时消耗的总电力。

```
hourly_df = df.resample('H', on='datetime').sum()
```

记住，我们的数据从 2006 年 12 月 16 日下午 5:24 开始，到 2010 年 11 月 26 日下午 9:02 结束。通过新的重采样，我们现在每小时每列都有一个总和，这意味着我们的数据从 2006 年 12 月 16 日下午 5 点开始，到 2010 年 11 月 26 日下午 9 点结束。然而，数据的第一行和最后一行的总和没有完整的 60 分钟。第一行计算了从下午 5:24 到下午 5:59 的总和，这是 35 分钟。最后一行计算了从晚上 9:00 到晚上 9:02 的总和，只有 2 分钟。因此，我们将删除第一行和最后一行数据，这样我们只处理整个小时的总和。

```
hourly_df = hourly_df.drop(hourly_df.tail(1).index)
hourly_df = hourly_df.drop(hourly_df.head(1).index)
```

最后，这个过程已经改变了索引。我个人更喜欢将索引作为整数，将日期作为列，所以我们将简单地重置我们的`DataFrame`的索引。

```
hourly_df = hourly_df.reset_index()
```

我们可以可选地检查我们数据的形状，使用`hourly_df.shape`，我们会看到我们现在有 34,949 行数据。这比原始的两百万行有大幅减少。尽管如此，这样一个规模的数据集绝对适合深度学习方法。

让我们再次绘制我们的目标，看看重采样我们的数据是否生成了一个可辨别的模式，可以进行预测。这里我们将绘制全球有功功率的前 15 天每小时采样的数据：

```
fig, ax = plt.subplots(figsize=(13,6))

ax.plot(hourly_df['Global_active_power'])
ax.set_xlabel('Time')
ax.set_xlim(0, 336)

plt.xticks(np.arange(0, 360, 24), ['2006-12-17', '2006-12-18', 
➥ '2006-12-19', '2006-12-20', '2006-12-21', '2006-12-22', '2006-12-23', 
➥ '2006-12-24', '2006-12-25', '2006-12-26', '2006-12-27', '2006-12-28', 
➥ '2006-12-29', '2006-12-30', '2006-12-31'])

fig.autofmt_xdate()
plt.tight_layout()
```

如您在图 18.4 中看到的，我们现在有一个更平滑的全局有功功率模式。此外，我们可以辨别出日季节性，尽管它不如本书中之前的例子那么明显。

![图片](img/18-04.png)

图 18.4 每小时采样的总全球有功功率。我们现在有一个更平滑的模式，带有日季节性。这可以使用深度学习模型进行预测。

数据整理完成后，我们可以将我们的数据集保存为 CSV 文件，这样我们就有一个干净的数据版本。这将是下一节开始的文件。

```
hourly_df.to_csv('../data/clean_household_power_consumption.csv', 
header=True, index=False)
```

## 18.3 特征工程

到目前为止，我们有一个干净的数据集，没有缺失值，并且有一个平滑的模式，这将更容易使用深度学习技术进行预测。无论您是否跟随着上一节，您都可以阅读数据的干净版本，并开始进行特征工程。

```
hourly_df = pd.read_csv('../data/clean_household_power_consumption.csv')
```

### 18.3.1 移除不必要的列

特征工程的第一步是显示每个列的基本统计信息。这特别有助于检测是否有任何变量变化不大。这样的变量应该被移除，因为如果它们在时间上几乎保持不变，它们就不能预测我们的目标。

我们可以使用来自`pandas`的`describe`方法获取每列的描述：

```
hourly_df.describe().transpose()
```

如图 18.5 所示，Sub_metering_1 可能不是我们目标的良好预测因子，因为其恒定值无法解释全局活动功率的变化。我们可以安全地移除此列并保留其余部分。

```
hourly_df = hourly_df.drop(['Sub_metering_1'], axis=1)
```

![](img/18-05.png)

图 18.5 数据集中每列的描述。你会注意到 Sub_metering_1 有 75%的时间值为 0。因为这个变量随时间变化不大，所以可以从特征集中移除。

### 18.3.2 识别季节性周期

由于我们的目标是家庭的全局活动功率，我们可能会有些季节性。我们可以预期在夜间，将使用较少的电力。同样，在工作日人们下班回家时可能会出现消费高峰。因此，假设我们的目标将存在一些季节性是合理的。

我们可以绘制目标数据以查看是否可以直观地检测到周期。

```
fig, ax = plt.subplots(figsize=(13,6))

ax.plot(hourly_df['Global_active_power'])
ax.set_xlabel('Time')
ax.set_xlim(0, 336)

plt.xticks(np.arange(0, 360, 24), ['2006-12-17', '2006-12-18', 
➥ '2006-12-19', '2006-12-20', '2006-12-21', '2006-12-22', '2006-12-23', 
➥ '2006-12-24', '2006-12-25', '2006-12-26', '2006-12-27', '2006-12-28', 
➥ '2006-12-29', '2006-12-30', '2006-12-31'])

fig.autofmt_xdate()
plt.tight_layout()
```

在图 18.6 中，你可以看到我们的目标有一些周期性行为，但从图中很难确定季节性周期。虽然我们对每日季节性的假设是有道理的，但我们需要确保它在我们的数据中存在。一种方法是通过傅里叶变换来实现。

![](img/18-06.png)

图 18.6 前 15 天的总全局活动功率。虽然存在明显的周期性行为，但仅从图中很难确定季节性周期。

不深入细节，傅里叶变换基本上允许我们可视化信号的频率和振幅。因此，我们可以将我们的时间序列视为一个信号，应用傅里叶变换，并找到振幅大的频率。这些频率将决定季节性周期。这种方法的一个巨大优势是它独立于季节性周期。它可以识别年度、周度和日季节性，或我们希望测试的任何特定周期。

注意：有关傅里叶变换的更多信息，我建议阅读 Lakshay Akula 的“使用 Python & SciPy 分析季节性”博客文章，该文章很好地介绍了傅里叶变换以分析季节性：[`mng.bz/7y2Q`](http://mng.bz/7y2Q)。

对于我们的情况，让我们测试每周和每日的季节性。

```
fft = tf.signal.rfft(hourly_df['Global_active_power'])    ❶

f_per_dataset = np.arange(0, len(fft))                    ❷

n_sample_h = len(hourly_df['Global_active_power'])        ❸

hours_per_week = 24 * 7                                   ❹
weeks_per_dataset = n_sample_h / hours_per_week           ❺
f_per_week = f_per_dataset / weeks_per_dataset            ❻

plt.step(f_per_week, np.abs(fft))                         ❼
plt.xscale('log')
plt.xticks([1, 7], ['1/week', '1/day'])                   ❽
plt.xlabel('Frequency')
plt.tight_layout()
plt.show()
```

❶ 对我们的目标应用傅里叶变换。

❷ 获取傅里叶变换中的频率数。

❸ 查找数据集中的小时数。

❹ 获取一周中的小时数。

❺ 获取数据集中的周数。

❻ 获取数据集中一周的频率。

❼ 绘制频率和振幅。

❽ 标记每周和每日频率。

在图 18.7 中，你可以看到每周和每日频率的振幅。每周频率没有显示出任何明显的峰值，这意味着其振幅非常小。因此，不存在每周的季节性。

![](img/18-07.png)

图 18.7 展示了我们目标中每周和每日季节性的振幅。你可以看到，每周季节性的振幅接近 0，而每日季节性有一个明显的峰值。因此，我们的目标确实存在日季节性。

然而，从每日频率来看，你会在图中注意到一个明显的峰值。这告诉我们，我们的数据确实存在日季节性。因此，我们将使用正弦和余弦变换来编码时间戳，以表达时间的同时保留其日季节性信息。我们在第十二章准备数据用于深度学习建模时也做了同样的事情。

```
timestamp_s = 
➥ pd.to_datetime(hourly_df.datetime).map(datetime.datetime.timestamp)

day = 24 * 60 * 60

hourly_df['day_sin'] = (np.sin(timestamp_s * (2*np.pi/day))).values
hourly_df['day_cos'] = (np.cos(timestamp_s * (2*np.pi/day))).values

hourly_df = hourly_df.drop(['datetime'], axis=1)
```

我们的特征工程已完成，数据已准备好进行缩放并分割为训练集、验证集和测试集。

### 18.3.3 数据的分割和缩放

最后一步是将数据集分割为训练集、验证集和测试集，并对数据进行缩放。请注意，我们首先分割数据，因此我们将使用仅来自训练集的信息来缩放它，从而避免信息泄露。缩放数据将减少训练时间并提高我们模型的表现。

我们将分别将数据分割为 70%、20%和 10%用于训练集、验证集和测试集。

```
n = len(hourly_df)

# Split 70:20:10 (train:validation:test)
train_df = hourly_df[0:int(n*0.7)]
val_df = hourly_df[int(n*0.7):int(n*0.9)]
test_df = hourly_df[int(n*0.9):] 
```

接下来，我们将仅对训练集进行缩放器的拟合，并对每个单独的集合进行缩放。

```
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaler.fit(train_df)

train_df[train_df.columns] = scaler.transform(train_df[train_df.columns])
val_df[val_df.columns] = scaler.transform(val_df[val_df.columns])
test_df[test_df.columns] = scaler.transform(test_df[test_df.columns])
```

我们现在可以将每个集合保存下来，以便稍后用于建模。

```
train_df.to_csv('../data/ch18_train.csv', index=False, header=True)
val_df.to_csv('../data/ch18_val.csv', index=False, header=True)
test_df.to_csv('../data/ch18_test.csv', index=False, header=True)
```

我们现在可以继续进行建模步骤。

## 18.4 使用深度学习进行建模的准备

在上一节中，我们生成了训练深度学习模型所需的三个数据集。回想一下，这个项目的目标是预测未来 24 小时的全球活跃电力消耗。这意味着我们必须构建一个单变量多步模型，因为我们只预测一个目标 24 个时间步的未来。

我们将构建两个基线，一个线性模型，一个深度神经网络模型，一个长短期记忆（LSTM）模型，一个卷积神经网络（CNN），一个 CNN 和 LSTM 的组合，最后是一个自回归 LSTM。最后，我们将使用平均绝对误差（MAE）来确定哪个模型是最好的。在测试集上实现最低 MAE 的模型将是性能最好的模型。

注意，我们将使用平均绝对误差（MAE）作为评估指标，以及均方误差（MSE）作为损失函数，正如我们从第十三章开始所做的那样。

### 18.4.1 初始设置

在进行建模之前，我们首先需要导入所需的库，以及定义我们的`DataWindow`类和一个用于训练模型的函数。

我们将首先导入建模所需的 Python 库。

```
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import Model, Sequential

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.metrics import MeanAbsoluteError

from tensorflow.keras.layers import Dense, Conv1D, LSTM, Lambda, Reshape, 
➥ RNN, LSTMCell

import warnings
warnings.filterwarnings('ignore')
```

确保你已经安装了 TensorFlow 2.6，因为这是撰写时的最新版本。你可以使用`print(tf.__version__)`来检查 TensorFlow 的版本。

可选地，你可以为图表设置参数。在这种情况下，我更喜欢指定大小并移除坐标轴上的网格。

```
plt.rcParams['figure.figsize'] = (10, 7.5)
plt.rcParams['axes.grid'] = False
```

然后，你可以设置一个随机种子。这确保了在训练模型时结果的一致性。请记住，深度学习模型的初始化是随机的，因此连续两次训练相同的模型可能会得到略微不同的性能。因此，为了确保可重复性，我们设置了随机种子。

```
tf.random.set_seed(42)
np.random.seed(42)
```

接下来，我们需要读取训练集、验证集和测试集，以便它们为建模做好准备。

```
train_df = pd.read_csv('../data/ch18_train.csv')
val_df = pd.read_csv('../data/ch18_val.csv')
test_df = pd.read_csv('../data/ch18_test.csv')
```

最后，我们将构建一个字典来存储列名及其对应的索引。这将在构建基线模型和创建数据窗口时非常有用。

```
column_indices = {name: i for i, name in enumerate(train_df.columns)}
```

现在，我们将继续定义`DataWindow`类。

### 18.4.2 定义 DataWindow 类

`DataWindow`类允许我们快速创建用于训练深度学习模型的数据窗口。每个数据窗口包含一组输入和一组标签。然后模型被训练以使用输入产生尽可能接近标签的预测。

第十三章的一个整个部分都是专门用于逐步实现`DataWindow`类，自从那时起我们就一直在使用它，所以我们将直接进入其实现。这里唯一的改变将是当我们将预测与标签可视化时，默认要绘制的列名。

列表 18.1 创建数据窗口的类实现

```
class DataWindow():
    def __init__(self, input_width, label_width, shift, 
                 train_df=train_df, val_df=val_df, test_df=test_df, 
                 label_columns=None):

        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df
        self.label_columns = label_columns
        if label_columns is not None:
            self.label_columns_indices = {name: i for i, name in 
➥ enumerate(label_columns)}
        self.column_indices = {name: i for i, name in 
➥ enumerate(train_df.columns)}

        self.input_width = input_width
        self.label_width = label_width
        self.shift = shift

        self.total_window_size = input_width + shift

        self.input_slice = slice(0, input_width)
        self.input_indices = 
➥ np.arange(self.total_window_size)[self.input_slice]

        self.label_start = self.total_window_size - self.label_width
        self.labels_slice = slice(self.label_start, None)
        self.label_indices = 
➥ np.arange(self.total_window_size)[self.labels_slice]

    def split_to_inputs_labels(self, features):
        inputs = features[:, self.input_slice, :]
        labels = features[:, self.labels_slice, :]
        if self.label_columns is not None:
            labels = tf.stack(
                [labels[:,:,self.column_indices[name]] for name in 
➥ self.label_columns],
                axis=-1
            )
        inputs.set_shape([None, self.input_width, None])
        labels.set_shape([None, self.label_width, None])

        return inputs, labels

    def plot(self, model=None, plot_col='Global_active_power', 
➥ max_subplots=3):                                             ❶
        inputs, labels = self.sample_batch

        plt.figure(figsize=(12, 8))
        plot_col_index = self.column_indices[plot_col]
        max_n = min(max_subplots, len(inputs))

        for n in range(max_n):
            plt.subplot(3, 1, n+1)
            plt.ylabel(f'{plot_col} [scaled]')
            plt.plot(self.input_indices, inputs[n, :, plot_col_index],
                     label='Inputs', marker='.', zorder=-10)

            if self.label_columns:
              label_col_index = self.label_columns_indices.get(plot_col, 
➥ None)
            else:
              label_col_index = plot_col_index
            if label_col_index is None:
              continue

            plt.scatter(self.label_indices, labels[n, :, label_col_index],
                        edgecolors='k', marker='s', label='Labels', 
➥ c='green', s=64)
            if model is not None:
              predictions = model(inputs)
              plt.scatter(self.label_indices, predictions[n, :, 
➥ label_col_index],
                          marker='X', edgecolors='k', label='Predictions',
                          c='red', s=64)

            if n == 0:
              plt.legend()

        plt.xlabel('Time (h)')

    def make_dataset(self, data):
        data = np.array(data, dtype=np.float32)
        ds = tf.keras.preprocessing.timeseries_dataset_from_array(
            data=data,
            targets=None,
            sequence_length=self.total_window_size,
            sequence_stride=1,
            shuffle=True,
            batch_size=32
        )

        ds = ds.map(self.split_to_inputs_labels)
        return ds

    @property
    def train(self):
        return self.make_dataset(self.train_df)

    @property
    def val(self):
        return self.make_dataset(self.val_df)

    @property
    def test(self):
        return self.make_dataset(self.test_df)

    @property
    def sample_batch(self):
        result = getattr(self, '_sample_batch', None)
        if result is None:
            result = next(iter(self.train))
            self._sample_batch = result
        return result
```

❶ 将我们的目标默认名称设置为全局有功功率。

定义了`DataWindow`类后，我们只需要一个函数来编译和训练我们将开发的不同的模型。

### 18.4.3 训练我们模型的实用函数

在启动我们的实验之前，我们的最后一步是构建一个自动化训练过程的函数。这就是我们从第十三章开始使用的`compile_and_fit`函数。

请记住，这个函数接受一个模型和一个数据窗口。然后它实现了早停机制，意味着如果验证损失在连续三个 epoch 内没有变化，模型将停止训练。这也是我们指定损失函数为均方误差（MSE）和评估指标为平均绝对误差（MAE）的函数。

```
def compile_and_fit(model, window, patience=3, max_epochs=50):
    early_stopping = EarlyStopping(monitor='val_loss',
                                   patience=patience,
                                   mode='min')

    model.compile(loss=MeanSquaredError(),
                  optimizer=Adam(),
                  metrics=[MeanAbsoluteError()])

    history = model.fit(window.train,
                       epochs=max_epochs,
                       validation_data=window.val,
                       callbacks=[early_stopping])

    return history
```

到目前为止，我们已经拥有了开始开发预测未来 24 小时全球有功功率的模型所需的一切。

## 18.5 使用深度学习建模

训练集、验证集和测试集都已准备就绪，以及`DataWindow`类和训练我们模型的函数。一切准备就绪，我们可以开始构建深度学习模型。

我们首先将实现两个基线模型，然后我们将训练具有递增复杂性的模型：一个线性模型、一个深度神经网络、一个 LSTM、一个 CNN、一个 CNN 和 LSTM 模型，以及一个自回归 LSTM 模型。一旦所有模型都训练完毕，我们将通过比较测试集上的 MAE 来选择最佳模型。MAE 最低的模型将是我们的推荐模型。

### 18.5.1 基线模型

每个预测项目都必须从一个基线模型开始。基线模型作为我们更复杂模型的基准，因为它们只能与某个基准相比更好。构建基线模型还允许我们评估模型增加的复杂性是否真正产生了显著的收益。可能存在复杂模型的表现并不比基线模型好多少的情况，在这种情况下，实施复杂模型是难以证明其合理性的。在这种情况下，我们将构建两个基线模型：一个重复最后已知值，另一个重复最后 24 小时的数据。

我们首先创建将使用的数据窗口。记住，目标是预测未来 24 小时的全球活跃功率。因此，我们的标签序列长度为 24 个时间步，位移也将是 24 个时间步。我们还将使用 24 个时间步的输入长度。

```
multi_window = DataWindow(input_width=24, label_width=24, shift=24, 
➥ label_columns=['Global_active_power'])
```

接下来，我们将实现一个类，该类将重复输入序列的最后已知值作为对未来 24 小时的预测。

```
class MultiStepLastBaseline(Model):
    def __init__(self, label_index=None):
        super().__init__()
        self.label_index = label_index

    def call(self, inputs):
        if self.label_index is None:
            return tf.tile(inputs[:, -1:, :], [1, 24, 1])
        return tf.tile(inputs[:, -1:, self.label_index:], [1, 24, 1])
```

现在我们可以使用这个基线生成预测，并将其性能存储在字典中。这个字典将存储每个模型的性能，以便我们可以在最后进行比较。请注意，我们不会在构建模型时显示每个模型的 MAE。我们将在所有模型训练完毕后比较评估指标。

```
baseline_last = 
➥ MultiStepLastBaseline(label_index=column_indices['Global_active_power'])

baseline_last.compile(loss=MeanSquaredError(), 
➥ metrics=[MeanAbsoluteError()])

val_performance = {}
performance = {}

val_performance['Baseline - Last'] = 
➥ baseline_last.evaluate(multi_window.val)
performance['Baseline - Last'] = baseline_last.evaluate(multi_window.test, 
➥ verbose=0)
```

我们可以使用`DataWindow`类的`plot`方法来可视化预测结果，如图 18.8 所示。图中将显示三个图表，如`DataWindow`类中指定的。

```
multi_window.plot(baseline_last)
```

![图片](img/18-08.png)

图 18.8 基线模型的预测，简单地重复最后一个已知的输入值

在图 18.8 中，我们有一个工作基线——预测与最后一个输入值相同的水平线。你可能得到一个略有不同的图表，因为用于创建图表的缓存样本批次可能不同。然而，只要随机种子相同，模型的指标将与这里显示的相同。

接下来，让我们实现一个重复输入序列的基线模型。记住，我们在目标中识别出了日季节性，因此这相当于预测最后已知的季节。

```
class RepeatBaseline(Model):
    def __init__(self, label_index=None):
        super().__init__()
        self.label_index = label_index

    def call(self, inputs):
        return inputs[:, :, self.label_index:]
```

一旦定义了基线，我们就可以生成预测并存储基线的性能以进行比较。我们还可以可视化生成的预测，如图 18.9 所示。

```
baseline_repeat = 
➥ RepeatBaseline(label_index=column_indices['Global_active_power'])

baseline_repeat.compile(loss=MeanSquaredError(), 
➥ metrics=[MeanAbsoluteError()])

val_performance['Baseline - Repeat'] = 
➥ baseline_repeat.evaluate(multi_window.val)
performance['Baseline - Repeat'] = 
➥ baseline_repeat.evaluate(multi_window.test, verbose=0)
```

![图片](img/18-09.png)

图 18.9 作为基线预测的最后季节

在图 18.9 中，你会看到预测值等于输入序列，这是该基线模型预期的行为。在构建模型时，你可以随意打印出每个模型的 MAE。我将在本章末尾以条形图的形式展示它们，以确定哪个模型应该被选择。

在基线模型就绪后，我们可以继续到稍微复杂一点的线性模型。

### 18.5.2 线性模型

我们可以构建的最简单的模型之一是线性模型。这个模型仅由一个输入层和一个输出层组成。因此，仅计算一系列权重以生成尽可能接近标签的预测。

在这种情况下，我们将构建一个只有一个`Dense`输出层的模型，该层只有一个神经元，因为我们只预测一个目标。然后我们将训练模型并存储其性能。

```
label_index = column_indices['Global_active_power']
num_features = train_df.shape[1]

linear = Sequential([
    Dense(1, kernel_initializer=tf.initializers.zeros)
])

history = compile_and_fit(linear, multi_window)

val_performance['Linear'] = linear.evaluate(multi_window.val)
performance['Linear'] = linear.evaluate(multi_window.test, verbose=0)
```

和往常一样，我们可以使用`plot`方法可视化预测结果，如图 18.10 所示。

```
multi_window.plot(linear)
```

![图片](img/18-10.png)

图 18.10 线性模型生成的预测

现在让我们添加隐藏层并实现一个深度神经网络。

### 18.5.3 深度神经网络

之前的线性模型没有任何隐藏层；它只是一个输入层和一个输出层。现在我们将添加隐藏层，这将帮助我们模拟数据中的非线性关系。

在这里，我们将堆叠两个具有 64 个神经元的`Dense`层，并使用 ReLU 作为激活函数。然后我们将训练模型并存储其性能以供比较。

```
dense = Sequential([
    Dense(64, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1, kernel_initializer=tf.initializers.zeros),
])

history = compile_and_fit(dense, multi_window)

val_performance['Dense'] = dense.evaluate(multi_window.val)
performance['Dense'] = dense.evaluate(multi_window.test, verbose=0)
```

您可以选择使用`multi_window.plot(dense)`可视化预测结果。

我们接下来要实现的是长短期记忆模型。

### 18.5.4 长短期记忆（LSTM）模型

长短期记忆（LSTM）模型的主要优势是它能将过去的信息保存在记忆中。这使得它特别适合处理数据序列，如时间序列。它允许我们结合现在和过去的信息来做出预测。

我们将在将输入序列发送到输出层之前，通过一个`LSTM`层，输出层仍然是一个具有一个神经元的`Dense`层。然后我们将训练模型并将性能存储在字典中以供比较。

```
lstm_model = Sequential([
    LSTM(32, return_sequences=True),
    Dense(1, kernel_initializer=tf.initializers.zeros),
])

history = compile_and_fit(lstm_model, multi_window)

val_performance['LSTM'] = lstm_model.evaluate(multi_window.val)
performance['LSTM'] = lstm_model.evaluate(multi_window.test, verbose=0)
```

我们可以可视化 LSTM 的预测结果——它们在图 18.11 中展示。

```
multi_window.plot(lstm_model)
```

![图片](img/18-11.png)

图 18.11 LSTM 模型生成的预测

现在让我们实现一个卷积神经网络。

### 18.5.5 卷积神经网络（CNN）

卷积神经网络（CNN）使用卷积函数来减少特征空间。这有效地过滤了时间序列并执行了特征选择。此外，由于操作是并行化的，CNN 的训练速度比 LSTM 快，而 LSTM 必须一次处理序列中的一个元素。

由于卷积操作会减少特征空间，我们必须提供一个稍微长一点的输入序列，以确保输出序列包含 24 个时间步长。需要多长取决于执行卷积操作的核的长度。在这种情况下，我们将使用一个长度为 3 的核。这是一个任意的选择，所以您可以自由地尝试不同的值，尽管您的结果可能与这里展示的不同。鉴于我们需要 24 个标签，我们可以使用方程式 18.1 来计算输入序列。

输入长度 = 标签长度 + 核长度 - 1

方程式 18.1

这迫使我们为 CNN 模型定义一个特定的数据窗口。请注意，由于我们正在定义一个新的数据窗口，用于绘图的样本批次将与之前使用的不同。

我们现在有了为 CNN 模型定义数据窗口所需的所有必要信息。

```
KERNEL_WIDTH = 3
LABEL_WIDTH = 24
INPUT_WIDTH = LABEL_WIDTH + KERNEL_WIDTH - 1

cnn_multi_window = DataWindow(input_width=INPUT_WIDTH, 
➥ label_width=LABEL_WIDTH, shift=24, 
➥ label_columns=['Global_active_power'])
```

接下来，我们将输入通过一个`Conv1D`层，该层过滤输入序列。然后它被送入一个有 32 个神经元的`Dense`层进行学习，然后再进入输出层。像往常一样，我们将训练模型并存储其性能以供比较。

```
cnn_model = Sequential([
    Conv1D(32, activation='relu', kernel_size=(KERNEL_WIDTH)),
    Dense(units=32, activation='relu'),
    Dense(1, kernel_initializer=tf.initializers.zeros),
])

history = compile_and_fit(cnn_model, cnn_multi_window)

val_performance['CNN'] = cnn_model.evaluate(cnn_multi_window.val)
performance['CNN'] = cnn_model.evaluate(cnn_multi_window.test, verbose=0)
```

我们现在可以可视化预测结果了。

```
cnn_multi_window.plot(cnn_model)
```

你会在图 18.12 中注意到，输入序列与我们的先前方法不同，因为使用 CNN 涉及再次对数据进行窗口化以考虑卷积核长度。训练、验证和测试集保持不变，因此仍然可以比较所有模型的性能。

![](img/18-12.png)

图 18.12 CNN 模型生成的预测

现在让我们将 CNN 模型与 LSTM 模型结合起来。

### 18.5.6 将 CNN 与 LSTM 结合

我们知道 LSTM 擅长处理数据序列，而 CNN 可以过滤数据序列。因此，测试在将数据序列过滤后再输入到 LSTM 中是否会产生性能更好的模型是有趣的。

我们将输入序列送入一个`Conv1D`层，但这次使用 LSTM 层进行学习。然后我们将信息发送到输出层。再次，我们将训练模型并存储其性能。

```
cnn_lstm_model = Sequential([
    Conv1D(32, activation='relu', kernel_size=(KERNEL_WIDTH)),
    LSTM(32, return_sequences=True),
    Dense(1, kernel_initializer=tf.initializers.zeros),
])

history = compile_and_fit(cnn_lstm_model, cnn_multi_window)

val_performance['CNN + LSTM'] = 
➥ cnn_lstm_model.evaluate(cnn_multi_window.val)
performance['CNN + LSTM'] = cnn_lstm_model.evaluate(cnn_multi_window.test, 
➥ verbose=0)
```

预测结果如图 18.13 所示。

```
cnn_multi_window.plot(cnn_lstm_model)
```

![](img/18-13.png)

图 18.13 CNN 与 LSTM 模型结合的预测

最后，让我们实现一个自回归 LSTM 模型。

### 18.5.7 自回归 LSTM 模型

我们将实现的最终模型是一个自回归 LSTM（ARLSTM）模型。与一次生成整个输出序列不同，自回归模型将一次生成一个预测，并将该预测作为输入生成下一个预测。这种架构存在于最先进的预测模型中，但有一个缺点。如果模型生成一个非常糟糕的第一个预测，这个错误将会传递到下一个预测中，从而放大错误。尽管如此，测试这个模型以查看它在我们的情况下是否表现良好是值得的。

第一步是定义实现 ARLSTM 模型的类。这与我们在第十七章中使用的类相同。

列表 18.2 实现 ARLSTM 模型的类

```
class AutoRegressive(Model):
    def __init__(self, units, out_steps):
        super().__init__()
        self.out_steps = out_steps
        self.units = units
        self.lstm_cell = LSTMCell(units)
        self.lstm_rnn = RNN(self.lstm_cell, return_state=True)
        self.dense = Dense(train_df.shape[1])

    def warmup(self, inputs):
        x, *state = self.lstm_rnn(inputs)
        prediction = self.dense(x)

        return prediction, state

    def call(self, inputs, training=None):
        predictions = []
        prediction, state = self.warmup(inputs)

        predictions.append(prediction)

        for n in range(1, self.out_steps):
            x = prediction
            x, state = self.lstm_cell(x, states=state, training=training)

            prediction = self.dense(x)
            predictions.append(prediction)

        predictions = tf.stack(predictions)
        predictions = tf.transpose(predictions, [1, 0, 2])

        return predictions
```

然后，我们可以使用这个类来初始化我们的模型。我们将在`multi_window`上训练模型并存储其性能以供比较。

```
AR_LSTM = AutoRegressive(units=32, out_steps=24)

history = compile_and_fit(AR_LSTM, multi_window)

val_performance['AR - LSTM'] = AR_LSTM.evaluate(multi_window.val)
performance['AR - LSTM'] = AR_LSTM.evaluate(multi_window.test, verbose=0)
```

然后，我们可以可视化自回归 LSTM 模型的预测，如图 18.14 所示。

```
multi_window.plot(AR_LSTM)
```

![](img/18-14.png)

图 18.14 ARLSTM 模型的预测

现在我们已经构建了各种模型，让我们根据测试集上的 MAE 选择最佳模型。

### 18.5.8 选择最佳模型

我们为这个项目构建了许多模型，从线性模型到 ARLSTM 模型。现在让我们可视化每个模型的 MAE，以确定冠军。

我们将在验证集和测试集上绘制 MAE 图。结果如图 18.15 所示。

```
mae_val = [v[1] for v in val_performance.values()]
mae_test = [v[1] for v in performance.values()]

x = np.arange(len(performance))

fig, ax = plt.subplots()
ax.bar(x - 0.15, mae_val, width=0.25, color='black', edgecolor='black', 
➥ label='Validation')
ax.bar(x + 0.15, mae_test, width=0.25, color='white', edgecolor='black', 
➥ hatch='/', label='Test')
ax.set_ylabel('Mean absolute error')
ax.set_xlabel('Models')

for index, value in enumerate(mae_val):
    plt.text(x=index - 0.15, y=value+0.005, s=str(round(value, 3)), 
➥ ha='center')

for index, value in enumerate(mae_test):
    plt.text(x=index + 0.15, y=value+0.0025, s=str(round(value, 3)), 
➥ ha='center')
plt.ylim(0, 0.33)
plt.xticks(ticks=x, labels=performance.keys())
plt.legend(loc='best')
plt.tight_layout()
```

![图片](img/18-15.png)

图 18.15 比较所有测试模型的 MAE。ARLSTM 模型在测试集上实现了最低的 MAE。

图 18.15 显示，所有模型的表现都远远优于基线模型。此外，我们的冠军是 ARLSTM 模型，因为它在测试集上实现了 0.074 的 MAE，这是所有模型中最低的。因此，我们建议使用这个模型来预测未来 24 小时的全球有功功率。

## 18.6 下一步

恭喜您完成这个毕业设计项目！我希望您能够独立完成它，并且对使用深度学习模型进行时间序列预测的知识感到自信。

我强烈建议您将这个项目变成您自己的。您可以通过预测多个目标将这个项目转变为一个多元预测问题。您还可以更改预测范围。简而言之，进行更改并尝试不同的模型和数据，看看您能独立完成什么。

在下一章中，我们将开始这本书的最后一部分，我们将自动化预测过程。有许多库可以以最少的步骤生成准确的预测，并且它们在工业界中经常被使用，这使得它们成为时间序列预测的必备工具。我们将探讨一个广泛使用的库，称为 Prophet。
