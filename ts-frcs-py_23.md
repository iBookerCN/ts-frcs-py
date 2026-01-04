# 19 使用 Prophet 自动化时间序列预测

本章节涵盖了

+   评估不同的自动化预测库

+   探索 Prophet 的功能

+   使用 Prophet 进行预测

在本书的整个过程中，我们构建了涉及许多手动步骤的模型。例如，对于 SARIMAX 模型的偏差，我们必须开发一个函数来根据赤池信息准则（AIC）选择最佳模型，以及一个函数来执行滚动预测。在本书的深度学习部分，我们必须构建一个类来创建数据窗口，以及定义所有深度学习模型，尽管这通过使用 Keras 得到了极大的简化。

虽然手动构建和调整我们的模型可以提供极大的灵活性并完全控制我们的预测技术，但自动化预测过程的大部分工作也是很有用的，这使得预测时间序列变得更加容易，并加速了实验。因此，了解自动化工具非常重要，因为它们是快速获得预测的一种方式，并且它们通常有助于使用最先进模型。

在本章中，我们将首先查看各种自动化时间序列预测过程的库。然后我们将专注于 Prophet 库，这可能是最知名和最广泛使用的预测库。我们将使用实际数据集来探索其功能。最后，我们将通过一个预测项目来结束本章，以便我们可以看到 Prophet 的实际应用。

## 19.1 自动化预测库概述

数据科学社区和公司已经开发了众多库来自动化预测过程并使其更加容易。以下列出了其中一些最受欢迎的库及其网站：

+   *Pmdarima* —[`alkaline-ml.com/pmdarima/modules/classes.xhtml`](http://alkaline-ml.com/pmdarima/modules/classes.xhtml)

+   *Prophet* —[`facebook.github.io/prophet`](https://facebook.github.io/prophet)

+   *NeuralProphet* —[`neuralprophet.com/html/index.xhtml`](https://neuralprophet.com/html/index.xhtml)

+   *PyTorch Forecasting* —[`pytorch-forecasting.readthedocs.io/en/stable`](https://pytorch-forecasting.readthedocs.io/en/stable)

这绝对不是一份详尽的列表，我希望在它们的使用上保持公正。作为一名数据科学家，你拥有知识和能力来评估在特定情境下某个库是否适合你的需求。

pmdarima 库是 R 中流行的 `auto.arima` 库的 Python 实现。Pmdarima 实质上是一个包装器，它概括了我们使用过的许多统计模型，例如 ARMA、ARIMA 和 SARIMA 模型。这个库的主要优势是它提供了一个易于使用的界面，可以自动使用我们讨论过的所有工具进行统计模型预测，例如使用增广迪基-富勒（ADF）测试来检验平稳性，以及选择 *p*、*q*、*P* 和 *Q* 的阶数以最小化 AIC。它还附带了一些玩具数据集，非常适合初学者在简单的时序数据上测试不同的模型。这个包是由社区构建和维护的，但最重要的是，在撰写本文时，它仍在积极维护中。

Prophet 是 Meta Open Source 的开源包，这意味着它是由 Meta 构建和维护的。这个库专门为大规模商业预测而构建。它起源于 Facebook 内部快速产生准确预测的需求，然后该库被免费提供给公众。Prophet 可以说是行业中最知名的预测库，因为它可以拟合非线性趋势，并结合多个季节性的影响。本章的剩余部分和下一章将完全专注于这个库，我们将在下一节中对其进行更详细的探讨。

NeuralProphet 是基于 Prophet 库构建的，用于自动化使用混合模型进行时间序列预测。这是一个相对较新的项目，在撰写本文时仍处于测试阶段。该库是由来自不同大学和 Facebook 的人合作开发的。这个包引入了经典模型（如 ARIMA）和神经网络相结合，以产生准确的预测。它使用 PyTorch 作为后端，这意味着有经验的用户可以轻松扩展库的功能。最重要的是，它使用与 Prophet 相似的 API，所以一旦你学会了如何使用 Prophet，就可以无缝过渡到使用 NeuralProphet。要了解更多信息，你可以阅读他们的论文，“NeuralProphet: Explainable Forecasting at Scale” ([`arxiv.org/abs/2111.15397`](https://arxiv.org/abs/2111.15397))。它提供了关于 NeuralProphet 内部功能和性能基准的更多细节，同时仍然是一篇易于阅读的文章。

最后，PyTorch Forecasting 促进了最先进的深度学习模型在时间序列预测中的应用。当然，它使用 PyTorch，并提供了一个简单的接口来实现 DeepAR、N-Beats、LSTM 等模型。这个包是由社区构建的，在撰写本文时，它正在积极维护中。

注意：有关 DeepAR 的更多信息，请参阅 David Salinas、Valentin Flunkert、Jan Gasthaus、Tim Januschowski 的文章，“DeepAR：使用自回归循环网络的概率预测”，*国际预测杂志* 36:3 (2020)，[`mng.bz/z4Kr`](http://mng.bz/z4Kr)。有关 N-Beats 的信息，请参阅 Boris N. Oreshkin、Dmitri Carpov、Nicolas Chapados、Yoshua Bengio 的文章，“N-BEATS：用于可解释时间序列预测的神经网络基础扩展分析”，arXiv:1905.10437 (2019)，[`arxiv.org/abs/1905.10437`](https://arxiv.org/abs/1905.10437)。

这为您提供了一个自动预测生态系统的简要概述。请注意，这份列表并不全面，因为还有许多更多用于自动时间序列预测的库。

您不需要学习如何使用我展示的每个库。这旨在概述可用的不同工具。每个时间序列预测问题可能需要不同的工具集，但知道如何使用其中一个库通常会使使用新的库变得更容易。因此，我们将专注于本书剩余部分的 Prophet 库。

正如我提到的，Prophet 是业界知名且广泛使用的库，任何进行时间序列预测的人很可能会遇到 Prophet。在下一节中，我们将更详细地探讨这个包，了解其优势、局限性和功能，然后再用它来进行预测。

## 19.2 探索 Prophet

Prophet 是由 Meta 创建的开源库，它实现了一个考虑多个季节性周期（如年度、月度、周度和日度）的非线性趋势预测过程。该包可用于与 Python 一起使用。它允许您快速预测，而无需进行大量手动工作。对于像我们这样的高级用户，可以微调模型以确保获得最佳结果。

在底层，Prophet 实现了一个通用加性模型，其中每个时间序列 *y*(*t*) 被建模为趋势 *g*(*t*)、季节性成分 *s*(*t*)、假日效应 *h*(*t*) 和误差项 *ϵ[*t*] 的线性组合，该误差项是正态分布的。数学上，这可以表示为方程式 19.1。

*y*(*t*) = *g*(*t*) + *s*(*t*) + *h*(*t*) + *ϵ[*t*]*

方程式 19.1

趋势成分模型时间序列的非周期性长期变化。季节性成分模型周期性变化，无论是年度、月度、周度还是日度。假日效应不规则地发生，可能发生在多天。最后，误差项代表任何无法由前三个成分解释的价值变化。

注意，这个模型没有考虑数据的时变性，与 ARIMA(*p*,*d*,*q*)模型不同，在 ARIMA 模型中，未来的值依赖于过去的值。因此，这个过程更接近于将曲线拟合到数据上，而不是寻找潜在的过程。虽然使用这种方法会有一些预测信息的损失，但它具有非常灵活的优点，因为它可以适应多个季节性周期和变化趋势。此外，它对异常值和缺失数据具有鲁棒性，这在商业环境中是一个明显的优势。

包含多个季节性周期是由观察到的现象所激发的，即人类行为产生了多周期季节性时间序列。例如，五天工作周可以产生每周重复一次的模式，而学校假期可以产生每年重复一次的模式。因此，为了考虑多个季节性周期，Prophet 使用傅里叶级数来模拟多个周期性效应。具体来说，季节性成分 *s*(*t*) 表示为方程 19.2，其中*P*是季节性周期的天数长度，*N*是傅里叶级数中的项数。

![方程 19.2](img/19-2_Equation.png)

方程 19.2

在方程 19.2 中，如果我们有一个年度季节性，*P* = 365.25，因为一年中有 365.25 天。对于每周季节性，*P* = 7。*N*简单地是我们希望用来估计季节性成分的参数数量。这还有一个额外的优点，即可以根据估计的参数数量*N*来调整季节性成分的敏感性。我们将在第 19.4 节中探讨这一点，当我们探索 Prophet 的不同功能时。默认情况下，Prophet 使用 10 个项来模拟年度季节性，使用 3 个项来模拟每周季节性。

最后，这个模型允许我们考虑节假日的影响。节假日是不规则事件，可以对时间序列产生明显的影响。例如，美国黑色星期五等事件可以显著增加商店的客流量或电子商务网站的销售额。同样，情人节可能是巧克力和鲜花销售额增加的强烈指标。因此，为了在时间序列中模拟节假日的影响，Prophet 允许我们为特定国家定义一个节假日列表。然后，将这些节假日效应纳入模型中，假设它们都是独立的。如果一个数据点落在节假日日期上，就会计算一个参数*K*[i]来表示该时间点时间序列的变化。变化越大，节假日的影响就越大。

注意：有关 Prophet 内部工作原理的更多信息，我强烈建议您阅读官方论文，Sean J. Taylor 和 Benjamin Letham，“大规模预测”，*PeerJ Preprints* 5:e3190v2 (2017)，[`peerj.com/preprints/3190/`](https://peerj.com/preprints/3190/)。它包含对库的更详细解释，包括数学表达式和测试结果，同时保持易于理解。

Prophet 的灵活性使其成为快速准确预测的有吸引力的选择。然而，不应将其视为一刀切解决方案。文档本身指定 Prophet 在具有强烈季节性效应和多个历史季节数据的时间序列上表现最佳。因此，可能存在 Prophet 不是理想选择的情况，但这没关系，因为您工具箱中有各种统计和深度学习模型来生成预测。

让我们现在更深入地了解 Prophet 并探索其功能。

## 19.3 使用 Prophet 进行基本预测

为了配合我们对 Prophet 功能的探索，我们将使用包含 1981 年至 1990 年间在澳大利亚墨尔本记录的历史每日最低温度的数据集。除了预测天气外，这个数据集还可以帮助我们识别长期气候趋势，并确定每日最低温度是否随着时间的推移而增加。我们的预测范围将是 1 年或 365 天。因此，我们希望构建一个模型来预测下一年每日最低温度。

注意：您随时可以查阅 GitHub 上本章的源代码：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH19`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH19)。

Prophet 的安装与任何其他 Python 包一样简单。然后，您可以使用与使用 `pandas` 或 `numpy` 相同的语法在 Jupyter Notebook 或 Python 脚本中导入它。

```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fbprophet import Prophet
```

关于在 Windows 上安装 Prophet 的注意事项

如果您使用的是 Windows 机器，强烈建议您使用 Anaconda 来执行任何数据科学任务。第一次尝试通过 Anaconda 安装 Prophet 可能会导致错误。这是因为为了使该包在 Windows 上正确运行，必须安装编译器。

如果您使用 Anaconda，您可以在您的 Anaconda 提示符中运行以下命令以成功安装 Prophet：

```
conda install libpython m2w64-toolchain -c msys2
conda install numpy cython matplotlib scipy pandas -c conda-forge
conda install -c conda-forge pystan
conda install -c conda-forge fbprophet
```

下一步当然是读取 CSV 文件。

```
df = pd.read_csv('../data/daily_min_temp.csv') 
```

我们现在可以绘制我们的时间序列图。

```
fig, ax = plt.subplots()

ax.plot(df['Temp'])
ax.set_xlabel('Date')
ax.set_ylabel('Minimum temperature (deg C)')

plt.xticks(np.arange(0, 3649, 365), np.arange(1981, 1991, 1))

fig.autofmt_xdate()
plt.tight_layout()
```

结果如图 19.1 所示。您将看到明显的年度季节性，这是预期的，因为温度通常在夏季较高，在冬季较低。因此，我们有一个相当大的数据集，包含 10 个季节的数据，这对于使用 Prophet 是一个完美的场景，因为当存在强烈的季节性效应和许多历史季节周期时，该库表现最佳。

![图片](img/19-01.png)

图 19.1 显示了 1981 年至 1991 年在墨尔本记录的每日最低温度。正如预期的那样，存在年度季节性，因为夏季更热，冬季更冷。

现在，我们可以继续使用 Prophet 进行预测。您将看到如何快速地使用 Prophet 获得准确的预测，而几乎不需要手动操作。

第一步是重命名我们的列。Prophet 预期有一个包含两列的 `DataFrame`：一列名为 ds 的日期列和一列名为 y 的值列。日期列必须使用 `pandas` 接受的格式——通常是 YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS。y 列包含要预测的值，这些值必须是数值型，无论是浮点数还是整数。在我们的案例中，数据集只有两列，格式已经正确，所以我们只需要重命名它们。

```
df.columns = ['ds', 'y']
```

接下来，我们将数据分为训练集和测试集。我们将保留最后 365 天作为测试集，因为这代表了一整年。然后我们将前 9 年的数据用于训练。

```
train = df[:-365]
test = df[-365:] 
```

Prophet 遵循 `sklearn` API，其中模型通过创建 `Prophet` 类的实例来初始化，使用 `fit` 方法训练模型，并使用 `predict` 方法生成预测。因此，我们将首先通过创建 `Prophet` 类的实例来初始化一个 Prophet 模型。注意，在本章中，我们将使用 Prophet 的命名约定进行编码。

```
m = Prophet() 
```

初始化完成后，我们将在训练集上拟合模型。

```
m.fit(train);
```

现在我们有一个模型，只需两行代码就可以生成预测。

下一步是创建一个 `DataFrame` 来存储 Prophet 的预测结果。我们将使用 `make_future_dataframe` 方法并指定周期数，即预测范围的天数。在这种情况下，我们想要 365 天的预测，这样它们可以与测试集中观察到的实际值进行比较。

```
future = m.make_future_dataframe(periods=365)
```

剩下的工作就是使用 `predict` 方法生成预测。

```
forecast = m.predict(future)
```

花点时间来欣赏这样一个事实：我们只用了四行代码就训练了一个模型并获得了预测。自动化预测库的主要好处之一是我们可以快速实验，并在以后调整模型以适应手头的任务。

然而，我们的工作还没有完成，因为我们希望评估模型并衡量其性能。`forecast DataFrame` 包含许多列，包含大量信息，如图 19.2 所示。

![图片](img/19-02.png)

图 19.2 显示了包含预测不同成分的 `forecast DataFrame`。注意，如果您将趋势与加性项一起添加，您将得到预测 yhat，它在图中被隐藏，因为 `DataFrame` 有太多列。还要注意，加性项是每周和每年的总和，这表明我们既有每周季节性也有年度季节性。

我们只对这四个列感兴趣：ds、yhat、yhat_lower 和 yhat_upper。ds 列简单地包含预测的日期戳。yhat 列包含预测的值。你可以看到 Prophet 如何使用 y 表示实际值，使用 yhat 表示预测值作为命名约定。然后，yhat_lower 和 yhat_upper 代表预测 80% 置信区间的下限和上限。这意味着有 80% 的可能性预测值将落在 yhat_lower 和 yhat_upper 之间，其中 yhat 是我们期望获得的价值。

我们现在可以将测试和预测合并在一起，创建一个包含实际值和预测值的单个 `DataFrame`。

```
test[['yhat', 'yhat_lower', 'yhat_upper']] = forecast[['yhat', 
➥ 'yhat_lower', 'yhat_upper']]
```

在评估我们的模型之前，让我们先实现一个基线，因为我们的模型只有在与某个基准相比时才能变得更好。在这里，我们将应用上一个季度的简单预测方法，这意味着训练集的最后一年将被重复作为下一年的预测。

```
test['baseline'] = train['y'][-365:].values
```

所有的设置都是为了轻松评估我们的模型。我们将使用平均绝对误差（MAE）来评估其易于解释性。请注意，平均绝对百分比误差（MAPE）在这种情况下不适用，因为我们有接近 0 的值，在这种情况下，MAPE 会被放大。

```
from sklearn.metrics import mean_absolute_error

prophet_mae = mean_absolute_error(test['y'], test['yhat'])
baseline_mae = mean_absolute_error(test['y'], test['baseline'])
```

这返回了一个基线 MAE 为 2.87，而 Prophet 模型实现的 MAE 为 1.94。因此，我们使用 Prophet 实现了更低的 MAE，这意味着它确实比基线更好。这意味着，平均而言，我们的模型预测的每日最低温度与观察值之间的差异为 1.94 摄氏度，要么高于，要么低于观察值。

我们可以选择绘制预测图，以及 Prophet 的置信区间。结果如图 19.3 所示。

```
fig, ax = plt.subplots()

ax.plot(train['y'])
ax.plot(test['y'], 'b-', label='Actual')
ax.plot(test['yhat'], color='darkorange', ls='--', lw=3, label='Predictions')
ax.plot(test['baseline'], 'k:', label='Baseline')

ax.set_xlabel('Date')
ax.set_ylabel('Minimum temperature (deg C)')

ax.axvspan(3285, 3649, color='#808080', alpha=0.1)

ax.legend(loc='best')

plt.xticks(
    [3224, 3254, 3285, 3316, 3344, 3375, 3405, 3436, 3466, 3497, 3528, 
➥ 3558, 3589, 3619],
    ['Nov', 'Dec', 'Jan 1990', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 
➥ 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
plt.fill_between(x=test.index, y1=test['yhat_lower'], y2=test['yhat_upper'], 
➥ color='lightblue')
plt.xlim(3200, 3649)

fig.autofmt_xdate()
plt.tight_layout()
```

![图片](img/19-03.png)

图 19.3 预测 1990 年的每日最低温度。我们可以看到，Prophet 的预测（以虚线表示）比基线更平滑，这清楚地展示了 Prophet 的曲线拟合特性。

你会看到 Prophet 的预测看起来更像是一个曲线拟合过程，因为其预测（如图 19.3 中的虚线所示）是一条平滑的曲线，似乎过滤了数据中的噪声波动。

使用 Prophet 允许我们用很少的代码行生成准确的预测。然而，我们在 Prophet 的功能方面只是触及了皮毛。这仅仅是使用 Prophet 的基本工作流程。在下一节中，我们将探索更多高级的 Prophet 功能，例如可视化技术和微调过程，以及交叉验证和评估方法。

## 19.4 探索 Prophet 的高级功能

现在，我们将探索 Prophet 的更高级功能。这些高级功能可以分为三个类别：可视化、性能诊断和超参数调整。我们将使用与上一节相同的 dataset，并且我强烈建议你在之前的 Jupyter Notebook 或 Python 脚本中继续工作。

### 19.4.1 可视化功能

Prophet 提供了许多方法，使我们能够快速可视化模型预测或其不同成分。

首先，我们可以通过简单地使用`plot`方法快速生成我们的预测图表。结果如图 19.4 所示。

```
fig1 = m.plot(forecast)
```

![](img/19-04.png)

图 19.4 使用 Prophet 绘制我们的预测。黑色点代表训练数据，而实线代表模型的预测。围绕线的阴影带代表 80%的置信区间。

我们还可以使用`plot_components`方法显示我们模型中使用的不同成分。

```
fig2 = m.plot_components(forecast)
```

最终的图表显示在图 19.5 中。顶部图表显示了趋势成分以及预测期间趋势的不确定性。仔细观察，你会发现趋势随时间变化，共有六个不同的趋势。我们将在稍后更详细地探讨这一点。

![](img/19-05.png)

图 19.5 显示了我们的模型成分。在这里，我们的模型使用了一个趋势成分和两个不同的季节成分——一个具有每周周期，另一个具有年度周期。

图 19.5 的底部两个图表显示了两个不同的季节成分：一个具有每周周期，另一个具有年度周期。年度季节性是有意义的，因为夏季月份（12 月至 2 月，因为澳大利亚位于南半球）比冬季月份（6 月至 8 月）更热。然而，每周的季节性成分相当奇怪。虽然这可能有助于模型产生更好的预测，但我怀疑没有气象现象可以解释每日最低温度的每周季节性。因此，这个成分可能有助于模型达到更好的拟合和更好的预测，但很难解释其存在。

或者，Prophet 允许我们仅绘制季节成分。具体来说，我们可以使用`plot_weekly`方法绘制每周的季节性，或者使用`plot_yearly`方法绘制年度季节性。后者的结果如图 19.6 所示。

```
from fbprophet.plot import plot_yearly, plot_weekly

fig4 = plot_yearly(m)
```

![](img/19-06.png)

图 19.6 展示了我们数据的年度季节成分。这相当于图 19.5 中的第三个图表。

你会认出我们数据的年度季节性成分，因为它与图 19.5 中的第三个图是相同的。然而，这种方法允许我们可视化改变估计季节性成分的项数如何影响我们的模型。回想一下，Prophet 使用傅里叶级数中的 10 个项来估计年度季节性。现在让我们可视化如果使用 20 个项进行估计的季节性成分。

```
m2 = Prophet(yearly_seasonality=20).fit(train)

fig6 = plot_yearly(m2)
```

在图 19.7 中，年度季节性成分的波动比图 19.6 中更大，这意味着它更敏感。如果使用过多的项，调整此参数可能导致过度拟合；如果我们减少傅里叶级数中的项数，则可能导致欠拟合。这个参数很少改变，但有趣的是看到 Prophet 附带这种微调功能。

![图片](img/19-07.png)

图 19.7 使用 20 个项来估计我们数据中的年度季节性成分。与图 19.6 相比，这种季节性成分的视图更敏感，因为它显示了更多的时间变化。这可能导致过度拟合。

最后，我们在图 19.5 中看到趋势随时间变化，并且我们可以识别出六个独特趋势。Prophet 可以识别这些趋势的*变化点*。我们可以使用`add_changepoints_to_plot`方法来可视化它们。

```
from fbprophet.plot import add_changepoints_to_plot

fig3 = m.plot(forecast)
a = add_changepoints_to_plot(fig3.gca(), m, forecast)
```

结果如图 19.8 所示。请注意，Prophet 识别出趋势变化的时间点。

![图片](img/19-08.png)

图 19.8 展示了模型中的趋势变化点。每个趋势变化点都由一条垂直虚线标识。请注意，有六条垂直虚线，与图 19.5 顶部图中的六个不同的趋势斜率相匹配。

我们已经探讨了 Prophet 最重要的可视化功能，现在让我们继续使用交叉验证来更详细地诊断我们的模型。

### 19.4.2 交叉验证和性能指标

Prophet 附带一个重要的交叉验证功能，允许我们在数据集的多个时期进行预测，以确保我们有一个稳定的模型。这类似于滚动预测程序。

![图片](img/19-09.png)

图 19.9 展示了 Prophet 中的交叉验证过程。整个矩形代表训练集，并确定集合的一个初始子集来拟合模型。在某个截止日期，模型在一定的预测范围内进行预测。在下一步中，更多的数据被添加到训练子集中，模型在另一个时间段内进行预测。然后重复此过程，直到预测范围超过训练集的长度。

记住，对于时间序列，数据的顺序必须保持不变。因此，交叉验证是通过在训练数据的一个子集上训练模型并在一定预测期限上进行预测来进行的。图 19.9 显示了我们是怎样首先在训练集中定义一个子集，并使用它来拟合模型和生成预测。然后我们向初始子集添加更多数据，并预测另一个时间段。这个过程会重复进行，直到整个训练集都被使用。

你会注意到这与滚动预测相似，但这次我们使用这种技术进行交叉验证，以确保我们有一个稳定的模型。一个稳定的模型是指在每个预测期间，评估指标相对恒定，保持预测期限不变。换句话说，无论模型必须从 1 月还是从 7 月开始预测 365 天，我们的模型性能都应该保持恒定。

Prophet 的`cross_validation`函数需要一个已经拟合到训练数据的 Prophet 模型。然后我们必须在交叉验证过程中指定训练集的初始长度，表示为`initial`。下一个参数是每个截止日期之间的时间长度，表示为`period`。最后，我们必须指定预测期限，表示为`horizon`。这三个参数必须与`pandas.Timedelta`类的单位兼容([`pandas.pydata.org/docs/reference/api/pandas.Timedelta.xhtml`](https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.xhtml))。换句话说，最大的单位是天，最小的单位是纳秒。介于两者之间的任何单位，如小时、分钟、秒或毫秒，都可以正常工作。

默认情况下，Prophet 使用`horizon`来确定`initial`和`period`的长度。它将`initial`设置为`horizon`长度的三倍，将`period`设置为`horizon`长度的一半。当然，我们可以调整这种行为以满足我们的需求。

让我们从 730 天的初始训练期开始，这代表了两年的数据。预测的期限将是 365 天，每个截止日期之间相隔 180 天，大约是半年。考虑到我们的训练集大小，我们的交叉验证过程有 13 个步骤。该过程的输出是一个包含日期戳、预测值、上下限、实际值和截止日期的`DataFrame`，如图 19.10 所示。

```
from fbprophet.diagnostics import cross_validation

df_cv = cross_validation(m, initial='730 days', period='180 days', 
➥ horizon='365 days')    ❶

df_cv.head()
```

❶ 初始训练集包含 2 年的数据。每个截止日期之间相隔 180 天，即半年。预测期限是 365 天，即一年。

![图片](img/19-10.png)

图 19.10 我们交叉验证`DataFrame`的前五行。我们可以看到预测值、上下限以及截止日期。

交叉验证完成后，我们可以使用`performance_metrics`函数评估模型在多个预测周期内的性能。我们传入交叉验证的输出，即`df_cv`，并设置`rolling_window`参数。此参数确定我们想要计算误差度量数据的一部分。将其设置为 0 表示为每个预测点计算每个评估指标。将其设置为 1 表示在整个时间跨度上平均评估指标。在这里，让我们将其设置为 0。

```
from fbprophet.diagnostics import performance_metrics

df_perf = performance_metrics(df_cv, rolling_window=0)

df_perf.head()
```

此过程的输出如图 19.11 所示。MAPE 不包括在内，因为 Prophet 自动检测到我们有一些接近 0 的值，这使得 MAPE 成为一个不合适的评估指标。

![图片 19-11](img/19-11.png)

图 19.11 评估`DataFrame`的前五行。我们可以看到在不同时间跨度上的不同性能指标，这使我们能够可视化性能如何随时间跨度而变化。

最后，我们可以可视化评估指标随时间跨度的演变。这使我们能够确定误差是否会随着模型预测时间的进一步增加而增加，或者它是否保持相对稳定。再次，我们将使用 MAE，因为这是我们最初评估模型的方式。

```
from fbprophet.plot import plot_cross_validation_metric

fig7 = plot_cross_validation_metric(df_cv, metric='mae')
```

结果如图 19.12 所示。理想情况下，我们将看到一条相当平坦的线，如图 19.12 所示，这意味着我们的预测误差不会随着模型预测时间的进一步增加而增加。如果误差增加，我们应该修改预测时间跨度或确保我们能够接受误差的增加。

![图片 19-12](img/19-12.png)

图 19.12 预测时间跨度上 MAE 的演变。每个点代表 13 个预测周期中的一个预测期的绝对误差，而实线则是随时间平均这些误差。线相当平坦，这意味着我们有一个稳定的模型，其中误差不会随着预测时间的进一步增加而增加。

现在您已经看到了 Prophet 的交叉验证能力，我们将探讨超参数调整。将这两者结合起来将为我们找到问题的最佳模型提供一种稳健的方法。

### 19.4.3 超参数调整

我们可以在 Prophet 中将超参数调整和交叉验证结合起来，设计一个健壮的过程，该过程可以自动识别最佳的参数组合以适应我们的数据。

Prophet 附带了许多参数，这些参数可以通过更高级的用户进行微调以产生更好的预测。通常调整四个参数：`changepoint_prior_scale`、`seasonality_prior_scale`、`holidays_prior_scale`和`seasonality_mode`。技术上可以更改其他参数，但它们通常是前面参数的冗余形式：

+   `changepoint_prior_scale`—据说`changepoint_prior_scale`参数是 Prophet 中最有影响力的参数。它决定了趋势的灵活性，特别是趋势变化点处的趋势变化程度。如果参数太小，趋势将欠拟合，数据中观察到的方差将被视为噪声。如果设置得太高，趋势将过度拟合噪声波动。使用范围[0.001, 0.01, 0.1, 0.5]就足以得到一个拟合良好的模型。

+   `seasonality_prior_scale`—`seasonality_prior_scale`参数设置季节性的灵活性。大值允许季节性成分拟合较小的波动，而小值将导致更平滑的季节性成分。使用范围[0.01, 0.1, 1.0, 10.0]通常可以找到良好的模型。

+   `holidays_prior_scale`—`holidays_prior_scale`参数设置假日效应的灵活性，它的工作方式与`seasonality_prior_scale`相同。它可以使用相同的范围进行微调，即[0.01, 0.1, 1.0, 10.0]。

+   `seasonality_mode`—`seasonality_mode`参数可以是`additive`或`multiplicative`。默认情况下，它是加性的，但如果您发现季节性波动随时间增大，则可以将其设置为乘法。这可以通过绘制时间序列来观察，但在有疑问的情况下，您可以将它包含在超参数调整过程中。我们当前的历史每日最低温度数据集是一个很好的加性季节性示例，因为年波动随时间不会增加。图 19.13 展示了乘性季节性的一个示例。

![图片](img/19-13.png)

图 19.13 示例：乘法季节性。此图取自第十一章的终期项目，其中我们预测了澳大利亚抗糖尿病药物处方的月度数量。我们不仅看到了年度季节性，而且还注意到随着时间的推移，波动幅度越来越大。

让我们将超参数调整和交叉验证结合起来，以找到预测每日最低温度的最佳模型参数。在这个例子中，我们只使用`changepoint_prior_scale`和`seasonality_prior_scale`，因为我们没有假日效应，我们的季节性成分是加性的。

我们首先定义每个参数尝试的值范围，并生成一个参数唯一组合列表。然后，对于每个唯一的参数组合，我们将训练一个模型并执行交叉验证。我们将使用 1 个`rolling_window`来评估模型，以加快过程并在整个预测期间平均评估指标。最后，我们将存储参数组合及其相关的 MAE，以找到最佳参数组合。MAE 最低的组合将被认为是最佳的。我们将使用 MAE，因为我们从项目开始就一直使用它。

```
from itertools import product

param_grid = {
    'changepoint_prior_scale': [0.001, 0.01, 0.1, 0.5],
    'seasonality_prior_scale': [0.01, 0.1, 1.0, 10.0]
}

all_params = [dict(zip(param_grid.keys(), v)) for v in 
➥ product(*param_grid.values())]                            ❶

maes = []

for params in all_params:                                    ❷
    m = Prophet(**params).fit(train)                         ❸
    df_cv = cross_validation(m, initial='730 days', period='180 days', 
➥ horizon='365 days', parallel='processes')                 ❹
    df_p = performance_metrics(df_cv, rolling_window=1)      ❺
    maes.append(df_p['mae'].values[0])

tuning_results = pd.DataFrame(all_params)                    ❻
tuning_results['mae'] = maes
```

❶ 创建一个唯一参数组合列表。

❷ 对于每个独特的组合，执行接下来的三个步骤。

❸ 拟合模型。

❹ 执行交叉验证。我们可以通过使用并行化来加速这个过程。

❺ 使用 1 的滚动窗口评估模型。这将在整个预测范围内平均性能。

❻ 将结果组织到 DataFrame 中。

现在可以找到实现最低 MAE 的参数：

```
best_params = all_params[np.argmin(maes)]
```

在这种情况下，`changepoint_prior_scale` 和 `seasonality_prior_scale` 都应设置为 0.01。

这标志着我们对 Prophet 高级功能的探索结束。我们主要在发现模式下使用它们，因此让我们通过设计和实施一个使用 Prophet 更高级功能的预测来巩固你所学的知识，例如交叉验证和超参数调整，以自动化预测流程。

## 19.5 使用 Prophet 实现稳健的预测流程

探索了 Prophet 的高级功能后，我们现在将使用 Prophet 设计一个强大且自动化的预测流程。这个逐步的系统将使我们能够自动找到 Prophet 为特定问题构建的最佳模型。

请记住，找到最佳的 Prophet 模型并不意味着 Prophet 是解决所有问题的最佳解决方案。这个过程只是在使用 Prophet 时确定最佳可能的结果。建议您测试各种模型，无论是深度学习还是统计技术，当然，还包括基线模型，以确保您找到解决预测问题的最佳解决方案。

![](img/19-14.png)

图 19.14 使用 Prophet 的预测过程。首先，我们将确保数据集具有 Prophet 正确的列名，并且日期以日期戳或时间戳正确表达。然后，我们将超参数调整与交叉验证结合起来，以获得我们模型的最佳参数。最后，我们将使用最佳参数拟合模型，并在测试集上评估它。

图 19.14 展示了使用 Prophet 的预测过程，以确保我们获得最佳的 Prophet 模型。我们首先确保列名和格式正确，以便 Prophet 使用。然后，我们将交叉验证和超参数调整结合起来，以获得最佳参数组合，拟合模型，并在测试集上评估它。这是一个相当直接的过程，这是可以预料的。Prophet 为我们做了很多繁重的工作，使我们能够快速实验并制定出模型。

让我们将这个程序应用到另一个预测项目上。该项目涉及月度数据，Prophet 以特定方式处理这些数据。此外，我们将处理可能受节假日影响的数据，这为我们提供了一个机会，去探索我们尚未探索过的 Prophet 的一个函数。

### 19.5.1 预测项目：预测 Google 上“巧克力”搜索的热度

对于这个项目，我们将尝试预测谷歌上搜索词“巧克力”的流行度。预测搜索词的流行度可以帮助营销团队更好地优化特定关键词的出价，这当然会影响广告的点击成本，最终影响整个营销活动的投资回报率。它还可以提供对消费者行为的洞察。例如，如果我们知道下个月可能会看到人们搜索巧克力的激增，那么巧克力店提供折扣并确保有足够的供应来满足需求是有意义的。

这个项目的数据直接来自谷歌趋势（[`trends.google.com/trends/explore?date=all&geo=US&q=chocolate`](https://trends.google.com/trends/explore?date=all&geo=US&q=chocolate)），它显示了从 2004 年到今天美国“巧克力”关键词的月度流行度。请注意，本章是在 2021 年底之前编写的，所以现在访问该链接不会得到完全相同的数据库。我已经在 GitHub 上包含了我使用的 CSV 文件，以确保您可以重现这里展示的工作。

我们将从这个项目开始，读取数据。

```
df = pd.read_csv('../data/monthly_chocolate_search_usa.csv')
```

该数据集包含从 2014 年 1 月到 2021 年 12 月的 215 行数据。数据集还包括两列：一列是年份和月份，另一列是“巧克力”搜索的测量流行度。我们可以绘制关键词搜索随时间演化的图表——结果如图 19.15 所示。该图表显示了具有每年重复峰值的高度季节性数据。我们还可以看到明显的趋势，因为随着时间的推移，数据在增加。

```
fig, ax = plt.subplots()

ax.plot(df['chocolate'])
ax.set_xlabel('Date')
ax.set_ylabel('Proportion of searches using the keyword "chocolate"')

plt.xticks(np.arange(0, 215, 12), np.arange(2004, 2022, 1))

fig.autofmt_xdate()
plt.tight_layout()
```

![图 19.15](img/19-15.png)

图 19.15 展示了从 2004 年 1 月到 2021 年 12 月美国谷歌搜索中“巧克力”关键词的流行度。数值表示相对于搜索词在 2020 年 12 月最流行的时期（值为 100）的比例。因此，特定月份的值为 50 意味着相对于 2020 年 12 月，“巧克力”关键词的搜索频率减半。

这个数据集有两个元素使得它非常适合用 Prophet 进行建模。首先，我们可能存在假日效应。例如，圣诞节在美国是一个假日，而且提供巧克力作为圣诞礼物是很常见的。下一个元素是我们有月度数据。虽然 Prophet 可以用来建模月度数据，但必须进行一些调整以确保我们得到好的结果。Prophet 默认可以处理日和亚日数据，但月度数据需要一些额外的工作。

在 Prophet 的预测流程中，如前图 19.14 所示，我们首先将根据 Prophet 的命名约定重命名我们的列。回想一下，Prophet 期望日期列命名为 ds，而值列必须命名为 y。

```
df.columns = ['ds', 'y'] 
```

我们现在可以继续验证日期是否正确格式化。在这种情况下，我们只有年份和月份，这不符合 Prophet 期望的 YYYY-MM-DD 格式。因此，我们将向我们的日期列添加一天。在这种情况下，我们拥有月度数据，这些数据只能在月底获得，所以我们将月底的最后一天添加到日期戳中。

```
from pandas.tseries.offsets import MonthEnd

df['ds'] = pd.to_datetime(df['ds']) + MonthEnd(1)
```

在我们深入超参数调整之前，我们首先将数据分为训练集和测试集，这样我们就可以只在训练集上执行超参数调整，避免数据泄露。在这种情况下，我们将保留最后十二个月作为测试集。

```
train = df[:-12]
test = df[-12:]
```

现在，我们将进入下一步，我们将结合超参数调整和交叉验证来找到我们模型的最佳参数组合。就像我们之前做的那样，我们将为每个我们希望调整的参数定义一个值范围，并构建一个包含每个唯一值组合的列表。

```
param_grid = {
    'changepoint_prior_scale': [0.001, 0.01, 0.1, 0.5],
    'seasonality_prior_scale': [0.01, 0.1, 1.0, 10.0]
}

params = [dict(zip(param_grid.keys(), v)) for v in product(*param_grid.values())]
```

注意：在这里，我们将不会优化`holidays_prior_scale`以节省时间，但您可以将它作为一个具有以下值范围的可调整参数添加：[0.01, 0.1, 1.0, 10.0]。

接下来，我们将创建一个列表来保存我们将使用的评估指标，以决定最优参数集。我们将使用均方误差（MSE），因为它在拟合过程中惩罚大误差。

```
mses = []
```

现在，因为我们正在处理月度数据，我们必须定义我们自己的截止日期。回想一下，截止日期在交叉验证期间定义了训练期和测试期，如图 19.16 所示。因此，当我们处理月度数据时，我们必须定义我们自己的截止日期列表，以指定交叉验证过程中每一步的初始训练期和预测期。这是一个允许我们使用 Prophet 处理月度数据的解决方案。

![](img/19-16.png)

图 19.16 截止日期在交叉验证期间设置了训练期和预测期之间的边界。通过定义一个截止日期列表，我们可以指定交叉验证过程中每一步的初始训练期和预测期。

在这里，我们将初始训练期设置为数据的前 5 年。因此，我们的第一个截止日期将是 2009-01-31。最后一个截止日期可以设置为训练集的最后一行，我们将每 12 个月分隔一个截止日期，以便我们有一个可以预测整年的模型。

```
cutoffs = pd.date_range(start='2009-01-31', end='2020-01-31', freq='12M')  ❶
```

❶ 第一个截止日期是 2009-01-31，为我们提供了交叉验证第一步的 5 年初始训练数据。每个截止日期之间相隔 12 个月，直到训练集的末尾，从而实现了 1 年的预测期。

完成这一步后，我们可以使用交叉验证测试每个参数组合，并将它们的均方误差（MSEs）存储在一个`DataFrame`中。请注意，我们将使用简单的`add_country_holidays`方法添加节假日效应，并且我们将指定国家，在这种情况下是美国。

```
for param in params:
    m = Prophet(**param)
    m.add_country_holidays(country_name='US')     ❶
    m.fit(train)

    df_cv = cross_validation(model=m, horizon='365 days', cutoffs=cutoffs)
    df_p = performance_metrics(df_cv, rolling_window=1)
    mses.append(df_p['mse'].values[0])

tuning_results = pd.DataFrame(params)
tuning_results['mse'] = mses
```

❶ 添加美国的节假日日期。

超参数调整的完整代码如下所示。

列表 19.1 使用月度数据在 Prophet 中进行超参数调整

```
param_grid = {
    'changepoint_prior_scale': [0.001, 0.01, 0.1, 0.5],
    'seasonality_prior_scale': [0.01, 0.1, 1.0, 10.0]
}

params = [dict(zip(param_grid.keys(), v)) for v in 
➥ product(*param_grid.values())]

mses = []

cutoffs = pd.date_range(start='2009-01-31', end='2020-01-31', freq='12M')

for param in params:
    m = Prophet(**param)
    m.add_country_holidays(country_name='US')
    m.fit(train)

    df_cv = cross_validation(model=m, horizon='365 days', cutoffs=cutoffs)
    df_p = performance_metrics(df_cv, rolling_window=1)
    mses.append(df_p['mse'].values[0])

tuning_results = pd.DataFrame(params)
tuning_results['mse'] = mses
```

一旦这个过程完成，我们就可以提取最佳参数组合。

```
best_params = params[np.argmin(mses)]
```

结果是`changepoint_prior_scale`必须设置为 0.01，而`seasonality_prior_scale`也必须设置为 0.01。

现在我们已经得到了每个参数的最佳值，我们可以在整个训练集上拟合模型，以便稍后在测试集上评估它。

```
m = Prophet(**best_params)
m.add_country_holidays(country_name='US')
m.fit(train);
```

下一步是获取与测试集相同时期的模型预测，并将它们与测试集合并，以便更容易评估和绘图。

```
future = m.make_future_dataframe(periods=12, freq='M')
forecast = m.predict(future)
test[['yhat', 'yhat_lower', 'yhat_upper']] = forecast[['yhat', 
➥ 'yhat_lower', 'yhat_upper']]
```

在评估我们的模型之前，我们必须有一个基准，因此我们将使用上一个季节作为基线模型。

```
test['baseline'] = train['y'][-12:].values
```

我们现在可以评估 Prophet 模型了。我们将使用 MAE 来评估其易于解释性。

```
prophet_mae = mean_absolute_error(test['y'], test['yhat'])
baseline_mae = mean_absolute_error(test['y'], test['baseline'])
```

Prophet 实现了 7.42 的 MAE，而我们的基线模型实现了 10.92 的 MAE。由于 Prophet 的 MAE 较低，因此模型优于基线。

我们可以选择绘制预测图，如图 19.17 所示。请注意，此图还显示了 Prophet 模型的置信区间。

```
fig, ax = plt.subplots()

ax.plot(train['y'])
ax.plot(test['y'], 'b-', label='Actual')
ax.plot(test['baseline'], 'k:', label='Baseline')
ax.plot(test['yhat'], color='darkorange', ls='--', lw=3, label='Predictions')

ax.set_xlabel('Date')
ax.set_ylabel('Proportion of searches using the keyword "chocolate"')

ax.axvspan(204, 215, color='#808080', alpha=0.1)

ax.legend(loc='best')

plt.xticks(np.arange(0, 215, 12), np.arange(2004, 2022, 1))
plt.fill_between(x=test.index, y1=test['yhat_lower'], 
➥ y2=test['yhat_upper'], color='lightblue')          ❶
plt.xlim(180, 215)

fig.autofmt_xdate()
plt.tight_layout()
```

❶ 绘制 Prophet 模型的 80%置信区间。

在图 19.17 中，很明显，Prophet 的预测（以虚线表示）比基线模型的预测（以虚线表示）更接近实际值。这转化为 Prophet 的 MAE 更低。

![图片](img/19-17.png)

图 19.17 预测美国 Google 上“巧克力”搜索的流行度。Prophet 的预测，以虚线表示，比以虚线表示的基线模型更接近实际值。

我们可以通过绘制模型组件，如图 19.18 所示，进一步了解 Prophet 如何模拟我们的数据。

```
prophet_components_fig = m.plot_components(forecast)
```

![图片](img/19-18.png)

图 19.18 Prophet 模型的组成部分。趋势成分随时间增加，正如预期的那样。我们还可以看到节假日成分，它显示出负面的信号。这很有趣，因为它意味着 Prophet 使用了节假日来确定“巧克力”不是一个流行的搜索词。最后，我们有年度季节性成分，在 1 月份有峰值。

在图 19.18 中，您将看到第一个图中的趋势成分随时间增加，正如我们在首次绘制数据时所指出的。第二个图显示了节假日效应，这很有趣，因为负值中有低谷。这意味着 Prophet 使用了节假日列表来确定“巧克力”搜索可能减少的时间。这与我们最初的直觉相反，当时我们认为节假日可能决定巧克力更受欢迎的时间。最后，第三个图显示了年度季节性，峰值出现在年初和年末，这与圣诞节、新年和情人节相对应。

### 19.5.2 实验：SARIMA 能否做得更好？

在上一节中，我们使用 Prophet 来预测美国涉及关键词“巧克力”的 Google 搜索的流行度。我们的模型比基线模型表现更好，但看到 SARIMA 模型在这种情况下与 Prophet 相比如何会很有趣。本节是可选的，但这是一个很好的机会，用统计模型回顾我们的建模技能，最终也是一个有趣的实验。

让我们先导入我们需要的库。

```
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from tqdm import tqdm_notebook
from itertools import product
from typing import Union
```

接下来，我们将使用增强迪基-富勒（ADF）测试来检查数据是否平稳。

```
ad_fuller_result = adfuller(df['y'])

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

我们得到了一个 ADF 统计量为-2.03 和一个 p 值为 0.27。由于 p 值大于 0.05，我们未能拒绝零假设，并得出结论，我们的序列不是平稳的。

让我们再次对时间序列进行差分，并测试其平稳性。

```
y_diff = np.diff(df['y'], n=1)

ad_fuller_result = adfuller(y_diff)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

现在，我们得到了一个 ADF 统计量为-7.03，p 值远小于 0.05，因此我们拒绝零假设，并得出结论，我们的序列现在是平稳的。由于我们只差分了一次，没有进行季节差分，我们设置*d* = 1 和*D* = 0。由于我们有月度数据，频率是*m* = 12。正如你所看到的，有季节数据并不意味着我们必须进行季节差分来使其平稳。

现在我们将使用`optimize_SARIMAX`函数，如列表 19.2 所示，来找到使赤池信息准则（AIC）最小化的*p*，*q*，*P*和*Q*的值。请注意，尽管该函数的名称中有 SARIMAX，但我们可以使用它来优化 SARIMAX 模式的任何变体。在这种情况下，我们将通过将外生变量设置为`None`来优化一个 SARIMA 模型。

列表 19.2 最小化 SARIMAX 模型 AIC 的函数

```
def optimize_SARIMAX(endog: Union[pd.Series, list], 
➥ exog: Union[pd.Series, list], 
➥ order_list: list, d: int, D: int, s: int) -> pd.DataFrame:

    results = []
    for order in tqdm_notebook(order_list):
        try: 
            model = SARIMAX(
                endog,
                exog,
                order=(order[0], d, order[1]),
                seasonal_order=(order[2], D, order[3], s),
                simple_differencing=False).fit(disp=False)
        except:
            continue

        aic = model.aic
        results.append([order, model.aic])

    result_df = pd.DataFrame(results)
    result_df.columns = ['(p,q,P,Q)', 'AIC']

    result_df = result_df.sort_values(by='AIC', 
➥ ascending=True).reset_index(drop=True)

    return result_df
```

为了找到最佳参数，我们首先为每个参数定义一个值范围，并创建一个唯一组合的列表。然后我们可以将此列表传递给`optimize_SARIMAX`函数。

```
ps = range(0, 4, 1)
qs = range(0, 4, 1)
Ps = range(0, 4, 1)
Qs = range(0, 4, 1)

order_list = list(product(ps, qs, Ps, Qs))

d = 1
D = 0
s = 12

SARIMA_result_df = optimize_SARIMAX(train['y'], None, order_list, d, D, s)
SARIMA_result_df
```

结果的`DataFrame`（如图 19.19 所示）很有趣。最低的 AIC 是 143.51，第二低的 AIC 是 1,127.75。差异非常大，这表明第一组*p*，*d*，*P*，*Q*值有问题。

![图片](img/19-19.png)

图 19.19 按 AIC 升序排列参数（*p*，*d*，*P*，*Q*）。我们可以看到`DataFrame`的前两个条目之间存在很大差异。这表明第一组参数有问题，我们应该选择第二组。

因此，我们将使用第二组值，将*p*，*q*，*P*和*Q*的值设置为 1，得到 SARIMA(1,1,1)(1,0,1)[12]模型。我们可以使用这些值在训练集上拟合模型，并研究其残差，如图 19.20 所示。

```
SARIMA_model = SARIMAX(train['y'], order=(1,1,1), 
➥ seasonal_order=(1,0,1,12), simple_differencing=False)
SARIMA_model_fit = SARIMA_model.fit(disp=False)

SARIMA_model_fit.plot_diagnostics(figsize=(10,8));
```

![图片](img/19-20.png)

图 19.20 SARIMA(1,1,1)(1,0,1)[12]模型的残差。在左上角，你可以看到残差是随机的，没有趋势。在右上角，分布接近正态分布，但在右侧有一些偏差。这一点在左下角的 Q-Q 图中得到了进一步的支持，我们看到了一条相当直的线，它位于*y* = *x*上，但末端有明显的偏离。最后，右下角的 correlogram 显示在滞后 0 之后没有显著系数，就像白噪声一样。

在这一点上，很难确定残差是否足够接近白噪声，因此我们将使用 Ljung-Box 测试来确定残差是否独立且不相关。

```
residuals = SARIMA_model_fit.resid

lbvalue, pvalue = acorr_ljungbox(residuals, np.arange(1, 11, 1))
```

返回的 p 值都大于 0.05，除了第一个，它为 0.044。由于其他九个 p 值都大于 0.05，我们可以假设我们可以拒绝零假设，并得出结论，这是我们残差接近白噪声所能达到的极限。

接下来，让我们从测试集的时期生成 SARIMA 模型的预测。

```
SARIMA_pred = SARIMA_model_fit.get_prediction(204, 215).predicted_mean

test['SARIMA_pred'] = SARIMA_pred
```

最后，我们将测量 SARIMA 模型的 MAE。记住，我们的 Prophet 模型 MAE 为 7.42，基线模型的 MAE 为 10.92。

```
SARIMA_mae = mean_absolute_error(test['y'], test['SARIMA_pred'])
```

在这里，SARIMA 模型实现了 10.09 的 MAE。它比基线模型好，但在这个情况下并不比 Prophet 模型表现更好。

## 19.6 下一步

在本章中，我们探讨了使用 Prophet 库进行自动时间序列预测的应用。Prophet 使用一个组合趋势成分、季节成分和假日效应的广义加性模型。

这个库的主要优势在于它允许我们快速实验并生成预测。许多函数可用于可视化和理解我们的模型，而且还有更多高级功能，允许我们执行交叉验证和超参数调整。

虽然 Prophet 在业界被广泛使用，但它不能被视为一种万能的解决方案。Prophet 特别适用于具有许多历史季节的强季节性数据。因此，它应该被视为我们预测工具包中的另一个工具，可以与其他统计或深度学习模型一起测试。

在这本书中，我们探讨了时间序列预测的基础，现在你已经看到了一种自动化我们使用统计和深度学习模型所做的大部分手动工作的方法。我强烈建议你浏览 Prophet 的文档以获取更详细的信息，并探索其他自动预测库。现在你已经知道如何使用一个库，转向另一个库是非常容易的。

在下一章中，我们将完成一个最终的综合项目，并预测加拿大牛肉的价格。这是一个很好的机会来应用我们使用 Prophet 开发的预测程序，以及尝试你迄今为止学到的其他模型，以开发最佳解决方案。

## 19.7 练习

在这里，我们将回顾前几章的问题，但使用 Prophet 进行预测。然后我们可以比较 Prophet 与之前构建的模型的性能。一如既往，解决方案可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH19`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH19)。

### 19.7.1 预测航空乘客数量

在第八章中，我们使用了一个追踪 1949 年至 1960 年间每月航空乘客数量的数据集。我们开发了一个 SARIMA 模型，实现了 2.85% 的 MAPE。

使用 Prophet 预测数据集的最后 12 个月：

1.  添加节假日效应是否有意义？

1.  观察数据，季节性是加性的还是乘性的？

1.  使用超参数调整和交叉验证来寻找最佳参数。

1.  使用最佳参数拟合模型，并评估其对过去 12 个月的预测。是否实现了更低的 MAPE？

### 19.7.2 预测抗糖尿病药物处方的数量

在第十一章中，我们完成了一个综合项目，预测澳大利亚每月抗糖尿病药物处方的月度数量。我们开发了一个 SARIMA 模型，实现了 7.9% 的 MAPE。

使用 Prophet 预测数据集的最后 36 个月：

1.  添加节假日效应是否有意义？

1.  观察数据，季节性是加性的还是乘性的？

1.  使用超参数调整和交叉验证来寻找最佳参数。

1.  使用最佳参数拟合模型，并评估其对过去 36 个月的预测。是否实现了更低的 MAPE？

### 19.7.3 预测 Google Trends 上关键词的流行度

Google Trends ([`trends.google.com/trends/`](https://trends.google.com/trends/)) 是生成时间序列数据集的好地方。这里你可以看到全球范围内在 Google 上流行的搜索。

选择一个关键词和您选择的任何国家，生成一个时间序列数据集。然后使用 Prophet 预测其未来的流行度。这是一个非常开放的项目，没有解决方案。利用这个机会探索 Google Trends 工具，并实验 Prophet 来了解什么有效，什么无效。

## 摘要

+   有许多库可以自动化预测过程，例如 pmdarima、Prophet、NeuralProphet 和 PyTorch Forecasting。

+   Prophet 是行业内最广为人知且广泛使用的自动时间序列预测库之一。了解如何使用它对于任何进行时间序列预测的数据科学家来说都很重要。

+   Prophet 使用一个组合趋势成分、季节成分和节假日效应的通用加性模型。

+   Prophet 并不是所有问题的最优解决方案。它在具有多个历史季节训练数据的强季节性数据上表现最佳。因此，它必须被视为预测的几种工具之一。
