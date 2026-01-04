# 5 建模自回归过程

本章涵盖

+   展示自回归过程

+   定义偏自相关函数（PACF）

+   使用 PACF 图确定自回归过程的阶数

+   使用自回归模型预测时间序列

在上一章中，我们介绍了移动平均过程，也称为 MA(*q*)，其中*q*是阶数。您了解到在移动平均过程中，当前值是线性依赖于当前和过去误差项的。因此，如果您预测超过*q*步，预测将变得平淡，只会返回序列的均值，因为误差项在数据中未观察到，必须递归估计。最后，您看到可以通过研究 ACF 图来确定平稳的 MA(*q*)过程的阶数；自相关系数将一直显著到滞后*q*。在自相关系数缓慢衰减或呈现正弦波模式的情况下，您可能处于自回归过程的存在。

在本章中，我们首先定义自回归过程。然后，我们将定义偏自相关函数，并使用它来找到数据集潜在自回归过程的阶数。最后，我们将使用 AR(*p*)模型进行预测。

## 5.1 预测零售店平均每周客流量

假设您想要预测零售店平均每周客流量，以便店长能更好地管理员工的工作时间表。如果预计很多人会来商店，应该有更多的员工在场提供帮助。如果预计来店的人较少，经理可以安排较少的员工工作。这样，商店可以优化其工资支出，并确保员工不会被商店的访客压倒或忽视。

对于这个例子，我们有 1,000 个数据点，每个数据点代表从 2000 年开始的零售店平均每周客流量。您可以在图 5.1 中看到数据随时间的变化。

![图片](img/05-01.png)

图 5.1 零售店平均每周客流量。数据集包含 1,000 个数据点，从 2000 年的第一周开始。请注意，这是虚构数据。

在图 5.1 中，我们可以看到一条带有沿途峰值和谷值的长期趋势。我们可以直观地说，这个时间序列不是一个平稳过程，因为我们观察到随着时间的推移存在趋势。此外，数据中没有任何明显的周期性模式，因此我们可以暂时排除任何季节性影响。

再次强调，为了预测平均每周客流量，我们需要识别潜在的过程。因此，我们必须应用我们在第四章中介绍的同一步骤。这样，我们可以验证是否存在随机游走或移动平均过程。步骤在图 5.2 中显示。

![图片](img/05-02.png)

图 5.2 识别平稳时间序列潜在过程的步骤。到目前为止，我们可以识别出随机游走或移动平均过程。

在这个例子中，数据已经收集完毕，因此我们可以继续测试平稳性。如前所述，时间序列中的趋势存在意味着我们的序列可能不是平稳的，因此我们必须应用转换使其平稳。然后我们将绘制自相关图。随着我们学习本章，您将看到不仅存在自相关，而且自相关图将有一个缓慢衰减的趋势。

这表明存在一个阶数为 *p* 的自回归过程，也称为 AR(*p*)。在这种情况下，我们必须绘制 *偏自相关函数* (PACF) 来找到阶数 *p*。就像 MA(*q*) 过程的 ACF 图上的系数一样，PACF 图上的系数在滞后 *p* 后会突然变得不显著，从而确定自回归过程的阶数。

再次强调，自回归过程的阶数决定了 AR(*p*) 模型中必须包含多少参数。然后我们将准备好进行预测。在这个例子中，我们希望预测下周的平均人流量。

## 5.2 定义自回归过程

自回归过程表明输出变量与其自身的先前值线性相关。换句话说，它是对变量自身的回归。

自回归过程表示为 AR(*p*) 过程，其中 *p* 是阶数。在这种情况下，当前值 *y[t]* 是一个常数 C、当前误差项 *ϵ[*t*]*（也是白噪声）以及序列的过去值 *y*[*t*–*p*] 的线性组合。过去值对当前值影响的大小用 ϕ[p] 表示，它代表 AR(*p*) 模型的系数。数学上，我们用方程 5.1 表达一个一般的 AR(*p*) 模型。

*y[t]* = C + ϕ[1]*y*[*t*–1] + ϕ[2]*y*[*t*–2] +⋅⋅⋅ ϕ[p]*y*[*t*–*p*] + *ϵ[*t*]*

方程 5.1

自回归过程

自回归过程是对一个变量对其自身的回归。在时间序列中，这意味着当前值线性依赖于其过去值。

自回归过程表示为 AR(*p*)，其中 *p* 是阶数。AR(*p*) 模型的一般表达式是

*y[t]* = C + ϕ[1]*y*[*t*–1] + ϕ[2]*y*[*t*–2] +⋅⋅⋅+ ϕ*[p]y*[*t*–*p*] + *ϵ[t]*

与移动平均过程类似，自回归过程的阶数 *p* 决定了影响当前值的过去值的数量。如果我们有一个一阶自回归过程，也称为 AR(1)，那么当前值 *y[t]* 只依赖于一个常数 C、前一个时间步的值 ϕ[1]*y*[*t*–1] 以及一些白噪声 *ϵ[*t*]*，如方程 5.2 所示。

*y[t]* = C + ϕ[1]*y*[*t*–1] + *ϵ[*t*]*

方程 5.2

观察方程式 5.2，你可能会注意到它与我们在第三章中讨论的随机游走过程非常相似。事实上，如果 ϕ[1] = 1，那么方程式 5.2 就变成了

*y[t]* = C + *y*[*t*–1] + *ϵ[*t*]*

这就是我们的随机游走模型。因此，我们可以说随机游走是自回归过程的一个特例，其中阶数 *p* 为 1，且 ϕ[1] 等于 1。注意，如果 C 不等于 0，那么我们有一个带有漂移的随机游走。

在二阶自回归过程或 AR(2)的情况下，当前值 *y[t]* 线性依赖于常数 C、前一个时间步的值 ϕ[1]*y*[*t*–1]、两个时间步之前的值 ϕ[2]*y*[*t*–2]，以及当前误差项 *ϵ[*t*]*，如方程式 5.3 所示。

*y[t]* = C + ϕ[1]*y*[*t*–1] + ϕ[2]*y*[*t*–2] + *ϵ[*t*]*

方程式 5.3

我们可以看到阶数 *p* 如何影响我们必须包含在模型中的参数数量。与移动平均过程一样，我们必须找到自回归过程的正确阶数，以便构建适当的模型。这意味着如果我们识别出一个 AR(3)过程，我们将使用三阶自回归模型进行预测。

## 5.3 寻找平稳自回归过程的阶数

就像移动平均过程一样，有一种方法可以确定平稳自回归过程的阶数 *p*。我们可以扩展识别移动平均阶数所需的步骤，如图 5.3 所示。

![](img/05-03.png)

图 5.3 识别自回归过程阶数的步骤

自然的第一步是收集数据。在这里，我们将使用本章开头看到的平均每周客流量数据集。我们将使用 `pandas` 读取数据并将其存储为 `DataFrame`。

注意：您可以随时在 GitHub 上查看本章的源代码：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH05`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH05)。

```
import pandas as pd

df = pd.read_csv('../data/foot_traffic.csv')    ❶

df.head()                                       ❷
```

❶ 将 CSV 文件读入 DataFrame。

❷ 显示数据的前五行。

你会看到我们的数据包含一个单独的 foot_traffic 列，其中记录了零售店的平均每周客流量。

如往常一样，我们将绘制数据以查看是否存在任何可观察的模式，例如趋势或季节性。到目前为止，你应该已经熟悉了时间序列的绘制，因此我们不会深入探讨生成图表的代码。结果如图 5.4 所示。

```
import matplotlib.pyplot as plt

fig, ax = plt.subplots()

ax.plot(df['foot_traffic'])                                      ❶
ax.set_xlabel('Time')                                            ❷
ax.set_ylabel('Average weekly foot traffic')                     ❸

plt.xticks(np.arange(0, 1000, 104), np.arange(2000, 2020, 2))    ❹

fig.autofmt_xdate()                                              ❺
plt.tight_layout()                                               ❻
```

❶ 绘制零售店的平均每周客流量图。

❷ 标注 x 轴。

❸ 标注 y 轴。

❹ 标注 x 轴的刻度。

❺ 将 x 轴刻度的标签倾斜，以便它们显示得更好。

❻ 移除图周围的多余空白。

观察图 5.4，你会发现没有周期性模式，因此我们可以排除季节性的存在。至于趋势，它在过去几年中有时为正，有时为负，最近的趋势自 2016 年以来一直是正的。

![](img/05-04.png)

图 5.4 零售店平均每周客流量。数据集包含 1,000 个数据点，始于 2000 年的第一周。

下一步是检查平稳性。如前所述，趋势的存在意味着我们的序列很可能是非平稳的。让我们使用 ADF 测试来验证这一点。再次强调，你应该能够运行这个测试而不需要详细解释代码。

```
from statsmodels.tsa.stattools import adfuller

ADF_result = adfuller(df['foot_traffic'])     ❶

print(f'ADF Statistic: {ADF_result[0]}')      ❷
print(f'p-value: {ADF_result[1]}')            ❸
```

❶ 对存储在 foot_traffic 列中的平均每周客流量运行 ADF 测试。

❷ 打印 ADF 统计量。

❸ 打印 p 值。

这将打印出 ADF 统计量为 –1.18 以及 p 值为 0.68。由于 ADF 统计量不是一个大的负数，并且它的 p 值大于 0.05，我们不能拒绝零假设，因此我们的序列是非平稳的。

因此，我们必须应用转换使其平稳。为了消除趋势的影响并稳定序列的均值，我们将使用差分。

```
import numpy as np
foot_traffic_diff = np.diff(df['foot_traffic'], n=1)     ❶
```

❶ 对数据进行一阶差分，并将结果存储在 foot_traffic_diff 中。

![](img/05-05.png)

图 5.5 零售店差分平均每周客流量。注意，趋势效应已被消除，因为序列开始和结束的大致值相同。

可选地，我们可以绘制我们的差分序列 `foot_traffic_diff` 来查看我们是否成功消除了趋势的影响。差分序列显示在图 5.5 中。我们可以看到我们确实消除了长期趋势，因为序列开始和结束的大致值相同。

你能重新创建图 5.5 吗？

虽然不是必须的，但在应用转换时绘制你的序列是一个好主意。这将帮助你更好地理解在特定转换后序列是否平稳。尝试自己重新创建图 5.5。

对序列应用转换后，我们可以通过在差分序列上运行 ADF 测试来验证序列是否平稳。

```
ADF_result = adfuller(foot_traffic_diff)      ❶

print(f'ADF Statistic: {ADF_result[0]}')
print(f'p-value: {ADF_result[1]}')
```

❶ 对差分时间序列运行 ADF 测试。

这将打印出 ADF 统计量为 –5.27 和 p 值为 6.36×10^(–6)。由于 p 值小于 0.05，我们可以拒绝零假设，这意味着我们现在有一个平稳序列。

下一步是绘制 ACF 图，看看是否存在自相关，以及系数在某个滞后后是否突然变得不显著。正如我们在前两个章节中所做的那样，我们将使用 `statsmodels` 中的 `plot_acf` 函数。结果显示在图 5.6 中。

```
from statsmodels.graphics.tsaplots import plot_acf

plot_acf(foot_traffic_diff, lags=20);    ❶

plt.tight_layout()
```

❶ 绘制差分序列的 ACF 图。

![](img/05-06.png)

图 5.6 零售店平均每周客流量差异的 ACF 图。注意该图是如何缓慢衰减的。这是我们以前没有观察到的一种行为，它表明了一个自回归过程。

观察图 5.6，你会注意到我们在滞后 0 之外有显著的自相关系数。因此，我们知道我们的过程不是一个随机游走。此外，你会注意到随着滞后的增加，系数呈指数衰减。这意味着不存在滞后使得系数突然变得不显著。这意味着我们没有一个移动平均过程，我们很可能在研究一个自回归过程。

当一个平稳过程的 ACF 图表现出指数衰减的模式时，我们可能有一个自回归过程在起作用，我们必须找到另一种方法来识别 AR(*p*)过程的阶数*p*。具体来说，我们必须将注意力转向*偏自相关函数*(PACF)图。

### 5.3.1 偏自相关函数 (PACF)

在尝试识别一个平稳自回归过程的阶数时，我们像移动平均过程一样使用了 ACF 图。不幸的是，ACF 图不能给我们提供这些信息，我们必须转向*偏自相关函数*(PACF)。

记住，自相关衡量的是时间序列滞后值之间的线性关系。因此，自相关函数衡量的是随着滞后的增加，两个值之间的相关性如何变化。

为了理解偏自相关函数，让我们考虑以下场景。假设我们有一个以下 AR(2)过程：

*y[t]* = 0.33*y*[*t*–1] + 0.50*y*[*t*–2]

方程 5.4

我们希望测量*y[t]*与*y*[*t*–2]之间的关系；换句话说，我们想要测量它们的关联性。这是通过自相关函数(ACF)来完成的。然而，从方程中我们可以看出*y*[*t*–1]也对*y[t]*有影响。更重要的是，它还对*y*[*t*–2]的值有影响，因为在 AR(2)过程中，每个值都依赖于前两个值。因此，当我们使用 ACF 测量*y[t]*与*y*[*t*–2]之间的自相关时，我们没有考虑到*y*[*t*–1]对*y[t]*和*y*[*t*–2]都有影响这一事实。这意味着我们并没有测量*y*[*t*–2]对*y[t]*的*真正*影响。为了做到这一点，我们必须消除*y*[*t*–1]的影响。因此，我们正在测量*y[t]*与*y*[*t*–2]之间的偏自相关。

在更正式的术语中，偏自相关衡量的是在去除中间相关滞后值影响的情况下，时间序列中滞后值之间的相关性。这些被称为*混杂变量*。偏自相关函数将揭示当滞后增加时，偏自相关如何变化。

偏自相关

部分自相关度衡量的是在移除介于相关滞后值之间的影响后，时间序列中滞后值之间的相关性。我们可以绘制部分自相关函数来确定平稳 AR(*p*)过程的阶数。在滞后*p*之后，系数将不显著。

让我们验证绘制 PACF 是否能够揭示方程 5.4 中所示过程的阶数。从方程 5.4 中我们知道我们有一个二阶自回归过程，即 AR(2)。我们将使用`statsmodels`库中的`ArmaProcess`函数来模拟它。该函数期望一个包含 MA(*q*)过程系数的数组和一个包含 AR(*p*)过程系数的数组。由于我们只对模拟 AR(2)过程感兴趣，我们将 MA(*q*)过程的系数设为 0。然后，根据`statsmodels`文档的说明，AR(2)过程的系数必须与我们希望模拟的系数符号相反。因此，数组将包含-0.33 和-0.50。此外，该函数要求我们包括滞后 0 的系数，即乘以*y[t]*的数字。在这里，这个数字是 1。

一旦定义了系数数组，我们就可以将它们输入到`ArmaProcess`函数中，并将生成 1,000 个样本。确保将随机种子设置为 42，以便重现这里显示的结果。

```
from statsmodels.tsa.arima_process import ArmaProcess
import numpy as np

np.random.seed(42)                                                   ❶

ma2 = np.array([1, 0, 0])                                            ❷
ar2 = np.array([1, -0.33, -0.50])                                    ❸

AR2_process = ArmaProcess(ar2, ma2).generate_sample(nsample=1000)    ❹
```

❶ 将随机种子设置为 42，以便重现这里显示的结果。

❷ 将 MA(q)过程的系数设为 0，因为我们只对模拟 AR(2)过程感兴趣。请注意，滞后 0 的第一个系数是 1，必须按照文档规定提供。

❸ 设置 AR(2)过程的系数。同样，滞后 0 的系数是 1。然后，按照文档规定，将系数写成与方程 5.4 中定义的相反的符号。

❹ 模拟 AR(2)过程并生成 1,000 个样本。

现在我们已经模拟了一个 AR(2)过程，让我们绘制 PACF 图，看看系数是否在滞后 2 后突然变得不显著。如果是这样，我们就知道我们可以使用 PACF 图来确定平稳自回归过程的阶数，就像我们可以使用 ACF 图来确定平稳移动平均过程的阶数一样。

`statsmodels`库允许我们快速绘制 PACF 图。我们可以使用`plot_pacf`函数，该函数只需要我们的序列和要在图上显示的滞后数。

```
from statsmodels.graphics.tsaplots import plot_pacf

plot_pacf(AR2_process, lags=20);    ❶

plt.tight_layout()
```

❶ 绘制我们模拟的 AR(2)过程的 PACF 图。

结果图如图 5.7 所示，它显示我们有一个阶数为 2 的自回归过程。

![图片](img/05-07.png)

图 5.7 模拟 AR(2)过程的 PACF 图。你可以清楚地看到，在滞后 2 之后，部分自相关系数与 0 没有显著差异。因此，我们可以使用 PACF 图来识别平稳 AR(*p*)模型的阶数。

我们现在知道我们可以使用 PACF 图来识别平稳 AR(*p*)过程的阶数。PACF 图中的系数将在滞后*p*之前是显著的。之后，它们应该不会与 0 显著不同。

让我们看看我们是否可以将相同的策略应用到我们的平均每周客流量数据集上。我们使序列平稳，并看到 ACF 图显示了缓慢衰减的趋势。让我们绘制 PACF 图，看看在特定的滞后之后滞后是否变得不显著。

这个过程与我们刚才做的是一样的，但这次我们将绘制存储在`foot_traffic_diff`中的差分序列的 PACF 图。你可以看到结果图在图 5.8 中。

```
plot_pacf(foot_traffic_diff, lags=20);    ❶

plt.tight_layout()
```

❶ 绘制差分序列的 PACF 图。

观察图 5.8，你可以看到在滞后 3 之后没有显著的系数。因此，差分的平均每周客流量是一个 3 阶的自回归过程，也可以表示为 AR(3)。

![](img/05-08.png)

图 5.8 零售店差分平均每周客流量的 PACF 图。你可以看到在滞后 3 之后系数不再显著。因此，我们可以说我们的平稳过程是一个三阶自回归过程，或者是一个 AR(3)过程。

## 5.4 预测自回归过程

一旦确定了阶数，我们就可以拟合一个自回归模型来预测我们的时间序列。在这种情况下，该模型也称为 AR(*p*)，其中*p*仍然是过程的阶数。

我们将使用我们一直在使用的相同数据集来预测下周零售店的平均客流量。为了评估我们的预测，我们将保留最后 52 周的数据作为测试集，其余的将用于训练。这样，我们就可以评估我们的预测在 1 年期间的表现。

```
df_diff = pd.DataFrame({'foot_traffic_diff': foot_traffic_diff})    ❶

train = df_diff[:-52]                                               ❷
test = df_diff[-52:]                                                ❸

print(len(train))                                                   ❹
print(len(test))                                                    ❺
```

❶ 从差分客流量数据创建一个 DataFrame。

❷ 训练集是除了最后 52 个数据点之外的所有数据。

❸ 测试集是最后 52 个数据点。

❹ 显示训练集中有多少个数据点。

❺ 显示测试集中有多少个数据点。

你可以看到，我们的训练集包含 947 个数据点，而测试集包含 52 个数据点，正如预期的那样。请注意，两个集合的总和为 999，比我们原始序列少一个数据点。这是正常的，因为我们应用了差分来使序列平稳，而且我们知道差分会从序列中移除第一个数据点。

接下来，我们将可视化我们场景的测试期，包括原始序列和差分序列。该图显示在图 5.9 中。

![](img/05-09.png)

图 5.9 原始序列和差分序列的预测测试期。记住，我们的差分序列已经失去了第一个数据点。

```
fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, sharex=True, 
➥ figsize=(10, 8))                   ❶

ax1.plot(df['foot_traffic'])
ax1.set_xlabel('Time')
ax1.set_ylabel('Avg. weekly foot traffic')
ax1.axvspan(948, 1000, color='#808080', alpha=0.2)

ax2.plot(df_diff['foot_traffic_diff'])
ax2.set_xlabel('Time')
ax2.set_ylabel('Diff. avg. weekly foot traffic')
ax2.axvspan(947, 999, color='#808080', alpha=0.2)

plt.xticks(np.arange(0, 1000, 104), np.arange(2000, 2020, 2))

fig.autofmt_xdate()
plt.tight_layout()
```

❶ 使用 figsize 参数指定图的大小。第一个数字是高度，第二个数字是宽度，两者都以英寸为单位。

由于我们的目标是预测下周零售店的平均客流量，我们将对测试集进行滚动预测。记住，我们的数据是在每周期间记录的，所以预测下一个时间步长意味着我们正在预测下周的平均客流量。

我们将使用三种不同的方法进行预测。历史平均方法和最后已知值方法将作为基线，我们将使用 AR(3) 模型，因为我们之前已经确定我们有一个三阶自回归过程。正如我们在上一章所做的那样，我们将使用均方误差 (MSE) 来评估每种预测方法的性能。

此外，我们将重复使用我们在上一章中定义的函数，在测试期间进行递归预测。然而，这次我们必须包括一个使用自回归模型的方法。

我们将再次使用 `statsmodels` 中的 SARIMAX 函数，因为它包含 AR 模型。如前所述，SARIMAX 是一个复杂的模型，它允许我们在一个单一模型中考虑季节效应、自回归过程、非平稳时间序列、移动平均过程和外生变量。现在，我们将忽略所有因素，除了移动自回归部分。

列表 5.1 用于在预测范围内进行滚动预测的函数

```
def rolling_forecast(df: pd.DataFrame, train_len: int, horizon: int, 
➥ window: int, method: str) -> list:

    total_len = train_len + horizon
    end_idx = train_len

    if method == 'mean':
        pred_mean = []

        for i in range(train_len, total_len, window):
            mean = np.mean(df[:i].values)
            pred_mean.extend(mean for _ in range(window))

        return pred_mean

    elif method == 'last':
        pred_last_value = []

        for i in range(train_len, total_len, window):
            last_value = df[:i].iloc[-1].values[0]
            pred_last_value.extend(last_value for _ in range(window))

        return pred_last_value

    elif method == 'AR':
        pred_AR = []

        for i in range(train_len, total_len, window):
            model = SARIMAX(df[:i], order=(3,0,0))      ❶
            res = model.fit(disp=False)
            predictions = res.get_prediction(0, i + window - 1)
            oos_pred = predictions.predicted_mean.iloc[-window:]
            pred_AR.extend(oos_pred)

        return pred_AR
```

❶ 指定 AR(3) 模型的阶数。

一旦我们的函数定义好了，我们就可以用它来根据每种方法生成预测。我们将它们分配给 `test` 中的各自列。

```
TRAIN_LEN = len(train)                      ❶
HORIZON = len(test)                         ❷
WINDOW = 1                                  ❸

pred_mean = rolling_forecast(df_diff, TRAIN_LEN, HORIZON, WINDOW, 'mean')
pred_last_value = rolling_forecast(df_diff, TRAIN_LEN, HORIZON, WINDOW, 
➥ 'last')    
pred_AR = rolling_forecast(df_diff, TRAIN_LEN, HORIZON, WINDOW, 'AR')

test['pred_mean'] = pred_mean               ❹
test['pred_last_value'] = pred_last_value   ❹
test['pred_AR'] = pred_AR                   ❹

test.head()
```

❶ 存储训练集的长度。注意，在 Python 中，常量通常用大写字母表示。

❷ 存储测试集的长度。

❸ 由于我们希望预测下一个时间步长，我们的窗口是 1。

❹ 将预测存储在测试的相应列中。

我们现在可以可视化我们的预测与测试集中的观测值。请注意，我们正在处理差分序列，因此我们的预测也是差分值。结果如图 5.10 所示。

```
fig, ax = plt.subplots()

ax.plot(df_diff['foot_traffic_diff'])                       ❶
ax.plot(test['foot_traffic_diff'], 'b-', label='actual')    ❷
ax.plot(test['pred_mean'], 'g:', label='mean')              ❸
ax.plot(test['pred_last_value'], 'r-.', label='last')       ❹
ax.plot(test['pred_AR'], 'k--', label='AR(3)')              ❺

ax.legend(loc=2)

ax.set_xlabel('Time')
ax.set_ylabel('Diff. avg. weekly foot traffic')

ax.axvspan(947, 998, color='#808080', alpha=0.2)

ax.set_xlim(920, 999)

plt.xticks([936, 988],[2018, 2019])

fig.autofmt_xdate()
plt.tight_layout()
```

❶ 绘制训练集的一部分，以便我们可以看到从训练集到测试集的过渡。

❷ 绘制测试集的值。

❸ 绘制历史平均方法预测的结果。

❹ 绘制最后已知值方法的预测结果。

❺ 绘制 AR(3) 模型的预测结果。

![图片](img/05-10.png)

图 5.10 零售店平均每周客流量差异的预测

观察图 5.10，你会看到，再次使用历史平均方法产生了一条直线，在图中以虚线表示。至于 AR(3) 模型和最后已知值方法的预测，曲线几乎与测试集混淆，因此我们必须测量 MSE 来评估哪种方法性能最好。同样，我们将使用 `sklearn` 库中的 `mean_squared_error` 函数。

```
ffrom sklearn.metrics import mean_squared_error

mse_mean = mean_squared_error(test['foot_traffic_diff'], test['pred_mean'])
mse_last = mean_squared_error(test['foot_traffic_diff'], 
➥ test['pred_last_value'])
mse_AR = mean_squared_error(test['foot_traffic_diff'], test['pred_AR'])

print(mse_mean, mse_last, mse_AR)
```

这会输出历史平均方法为 3.11 的均方误差（MSE），最后已知值为 1.45，AR(3)模型为 0.92。由于 AR(3)模型的 MSE 是三者中最低的，我们得出结论，AR(3)模型是预测下周平均客流量表现最好的方法。这是预期的，因为我们已经确定我们的平稳过程是一个三阶自回归过程。使用 AR(3)模型建模产生最佳预测是有意义的。

由于我们的预测是差分值，我们需要进行逆变换，以便将我们的预测值恢复到原始数据尺度；否则，我们的预测在商业环境中将没有意义。为此，我们可以取我们预测值的累积和，并将其加到原始序列训练集的最后一个值上。这个点发生在索引 948 处，因为我们在一个包含 1,000 个点的数据集中预测了最后 52 周。

```
df['pred_foot_traffic'] = pd.Series()
df['pred_foot_traffic'][948:] = df['foot_traffic'].iloc[948] + 
➥ pred_df['pred_AR'].cumsum()      ❶
```

❶ 将未微分预测分配给 df 中的 pred_foot_traffic 列。

现在我们可以将我们的未微分预测值与原始序列测试集中的观测值在其原始尺度下进行绘图。

```
fig, ax = plt.subplots()

ax.plot(df['foot_traffic'])
ax.plot(df['foot_traffic'], 'b-', label='actual')        ❶
ax.plot(df['pred_foot_traffic'], 'k--', label='AR(3)')   ❷

ax.legend(loc=2)

ax.set_xlabel('Time')
ax.set_ylabel('Average weekly foot traffic')

ax.axvspan(948, 1000, color='#808080', alpha=0.2)

ax.set_xlim(920, 1000)
ax.set_ylim(650, 770)

plt.xticks([936, 988],[2018, 2019])

fig.autofmt_xdate()
plt.tight_layout()
```

❶ 绘制实际值。

❷ 绘制未微分预测。

在图 5.11 中，你可以看到我们的模型（以虚线表示）遵循测试集中观测值的一般趋势。

![图片](img/05-11.png)

图 5.11 AR(3)模型的未微分预测

现在，我们可以对原始数据集测量平均绝对误差（MAE），以在商业环境中获得其意义。我们将简单地使用未微分预测来测量 MAE。

```
from sklearn.metrics import mean_absolute_error

mae_AR_undiff = mean_absolute_error(df['foot_traffic'][948:], 
➥ df['pred_foot_traffic'][948:])

print(mae_AR_undiff)
```

这会输出平均绝对误差为 3.45。这意味着我们的预测值平均偏离实际值 3.45 人，无论是高于还是低于每周客流量。请注意，我们报告 MAE 是因为它具有简单易懂的商业意义，易于理解和解释。

## 5.5 下一步

在本章中，我们介绍了自回归过程以及它如何通过 AR(*p*)模型进行建模，其中*p*是阶数，它决定了模型中包含多少滞后值。我们还看到了如何绘制 ACF 不能帮助我们确定平稳 AR(*p*)过程的阶数。相反，我们必须绘制 PACF，其中偏自相关系数将在滞后*p*时显著。

然而，可能存在一种情况，ACF 和 PACF 都无法提供信息。如果 ACF 和 PACF 图都表现出缓慢衰减或正弦波模式，那会怎样？在这种情况下，无法推断出 MA(*q*)或 AR(*p*)过程的阶数。这意味着我们面临的是一个更复杂的过程，它很可能是 AR(*p*)过程和 MA(*q*)过程的组合。这被称为*自回归移动平均*(ARMA)过程，或 ARMA(*p*,*q*)，它将是下一章的主题。

## 5.6 练习

通过这些练习测试你对 AR(*p*)模型的知识和掌握。所有练习的解决方案都可以在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH05`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH05)。

### 5.6.1 模拟 AR(2)过程并进行预测

模拟一个平稳的 AR(2)过程。使用`statsmodels`库中的`ArmaProcess`函数模拟此过程：

*y[t]* = 0.33*y*[*t*–1] + 0.50*y*[*t*–2]

1.  对于这个练习，生成 1,000 个样本。

    ```
    from statsmodels.tsa.arima_process import ArmaProcess
    import numpy as np

    np.random.seed(42)     ❶

    ma2 = np.array([1, 0, 0])
    ar2 = np.array([1, -0.33, -0.50])

    AR2_process = ArmaProcess(ar2, ma2).generate_sample(nsample=1000)
    ```

    ❶ 设置种子以实现可重复性。如果你想尝试不同的值，可以更改种子。

1.  绘制你的模拟自回归过程图。

1.  运行 ADF 测试，检查过程是否平稳。如果不平稳，则应用差分。

1.  绘制自相关函数（ACF）。它是缓慢衰减的吗？

1.  绘制 PACF。在滞后 2 之后有显著的系数吗？

1.  将你的模拟序列分为训练集和测试集。取前 800 个时间步长作为训练集，其余的分配给测试集。

1.  在测试集上进行预测。使用历史均值法、最后已知值法和 AR(2)模型。使用`rolling_forecast`函数，并使用窗口长度为 2。

1.  绘制你的预测图。

1.  测量 MSE，并确定你的冠军模型。

1.  在条形图中绘制你的 MSE。

### 5.6.2 模拟 AR(p)过程并进行预测

重新创建之前的练习，但模拟一个你选择的 AR(*p*)过程。尝试使用三阶或四阶自回归过程。我建议生成 10,000 个样本。

在预测时，尝试调整`rolling_forecast`函数的`window`参数的不同值。它如何影响模型的表现？是否存在一个值可以最小化均方误差（MSE）？

## 摘要

+   自回归过程表明当前值与其过去值和一个误差项线性相关。

+   如果一个平稳过程的 ACF 图显示缓慢衰减，那么你很可能有一个自回归过程。

+   部分自相关衡量的是在移除其他自相关滞后值的影响后，时间序列两个滞后值之间的相关性。

+   绘制一个平稳自回归过程的 PACF 将显示过程的阶数*p*。系数将仅在滞后*p*时显著。
