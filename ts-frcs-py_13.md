# 11 综合项目：预测澳大利亚抗糖尿病药物处方的数量

本章涵盖了

+   开发一个预测模型来预测澳大利亚抗糖尿病药物处方的数量

+   使用 SARIMA 模型应用建模程序

+   将我们的模型与基线进行比较

+   确定冠军模型

我们已经涵盖了大量的时间序列预测的统计模型。在第四章和第五章中，你学习了如何建模移动平均过程和自回归过程。然后我们将这些模型结合起来形成 ARMA 模型，并添加一个参数来预测非平稳时间序列，从而得到 ARIMA 模型。然后我们通过 SARIMA 模型添加季节性成分。添加外生变量的影响最终导致了 SARIMAX 模型。最后，我们介绍了使用 VAR 模型进行多元时间序列预测。因此，你现在可以访问许多统计模型，这些模型允许你预测各种时间序列，从简单到更复杂。现在是巩固你的学习并将你的知识应用于一个综合项目的好时机。

本章项目的目标是预测 1991 年至 2008 年澳大利亚抗糖尿病药物处方的数量。在专业环境中，解决这个问题将使我们能够衡量抗糖尿病药物的生产，例如，生产足够的药物以满足需求，同时避免过度生产。我们将使用的数据是由澳大利亚健康保险委员会记录的。我们可以在图 11.1 中可视化时间序列。

![图片](img/11-01.png)

图 11.1 1991 年至 2008 年澳大利亚每月抗糖尿病药物处方的数量。

在图 11.1 中，你会看到时间序列中有一个明显的趋势，因为处方的数量随着时间的推移而增加。此外，你还会观察到强烈的季节性，因为每年的开始似乎都是低值，而结束则是高值。到现在为止，你应该直觉地知道哪个模型可能是解决这个问题的最佳选择。

要解决这个问题，请参考以下步骤：

1.  目标是预测 12 个月的抗糖尿病药物处方。使用数据集的最后 36 个月作为测试集，以便进行滚动预测。

1.  可视化时间序列。

1.  使用时间序列分解来提取趋势和季节性成分。

1.  根据你的探索，确定最合适的模型。

1.  使用常规步骤对序列进行建模：

    1.  应用转换使其平稳

    1.  设置*d*和*D*的值。设置*m*的值。

    1.  找到最优的(*p*,*d*,*q*)(*P*,*D*,*Q*)[m]参数。

    1.  执行残差分析以验证你的模型。

1.  在测试集上执行 12 个月的滚动预测。

1.  可视化你的预测。

1.  将模型的性能与基线进行比较。选择一个合适的基线和误差指标。

1.  判断模型是否应该被使用。

为了充分利用这个综合项目，强烈建议您根据自己的步骤独立完成它。这将帮助您评估自己在建模过程中的自主性和理解程度。

如果您遇到困难或想要验证您的推理，本章的其余部分将指导您完成这个项目。此外，如果您想直接查看代码，完整的解决方案可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH11`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH11)。

祝您在这个项目中好运！

## 11.1 导入所需的库和加载数据

第一步自然的步骤是导入完成项目所需的所有库。然后我们可以加载数据并将其存储在 `DataFrame` 中，以便在整个项目中使用。

因此，我们将导入以下库并指定魔法函数 `%matplotlib inline` 以在笔记本中显示图表：

```
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose, STL
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.graphics.gofplots import qqplot
from statsmodels.tsa.stattools import adfuller
from tqdm import tqdm_notebook
from itertools import product
from typing import Union

import matplotlib.pyplot as plt
import statsmodels.api as sm
import pandas as pd
import numpy as np

import warnings
warnings.filterwarnings('ignore')

%matplotlib inline
```

库导入完成后，我们可以读取数据并将其存储在 `DataFrame` 中。我们还可以显示 `DataFrame` 的形状以确定数据点的数量。

```
df = pd.read_csv('data/AusAnti-diabeticDrug.csv')
print(df.shape)                                    ❶
```

❶ 显示 DataFrame 的形状。第一个值是行数，第二个值是列数。

数据现在可以用于整个项目。

## 11.2 可视化序列及其组成部分

数据加载完成后，我们现在可以轻松地可视化这些序列。这本质上是在重现图 11.1。

```
fig, ax = plt.subplots()

ax.plot(df.y)
ax.set_xlabel('Date')
ax.set_ylabel('Number of anti-diabetic drug prescriptions')

plt.xticks(np.arange(6, 203, 12), np.arange(1992, 2009, 1))

fig.autofmt_xdate()
plt.tight_layout()
```

接下来，我们可以进行分解以可视化时间序列的不同组成部分。记住，时间序列分解使我们能够可视化趋势成分、季节成分和残差。

```
decomposition = STL(df.y, period=12).fit()     ❶

fig, (ax1, ax2, ax3, ax4) = plt.subplots(nrows=4, ncols=1, sharex=True, 
➥ figsize=(10,8))

ax1.plot(decomposition.observed)
ax1.set_ylabel('Observed')

ax2.plot(decomposition.trend)
ax2.set_ylabel('Trend')

ax3.plot(decomposition.seasonal)
ax3.set_ylabel('Seasonal')

ax4.plot(decomposition.resid)
ax4.set_ylabel('Residuals')

plt.xticks(np.arange(6, 203, 12), np.arange(1992, 2009, 1))

fig.autofmt_xdate()
plt.tight_layout()
```

❶ 列 y 存放每月抗糖尿病处方的数量。此外，周期设置为 12，因为我们有月度数据。

结果如图 11.2 所示。一切似乎都表明，SARIMA(*p*,*d*,*q*) (*P*,*D*,*Q*)*[m]* 模型将是预测这个时间序列的最佳解决方案。我们有一个趋势以及明显的季节性。此外，我们没有外生变量可以操作，因此不能应用 SARIMAX 模型。最后，我们只想预测一个目标，这意味着在这个情况下，VAR 模型也不相关。

![](img/11-02.png)

图 11.2 抗糖尿病药物处方数据集的时间序列分解。第一个图显示了观测数据。第二个图显示了趋势成分，它告诉我们抗糖尿病药物处方的数量随时间增加。第三个图显示了季节成分，我们可以看到随时间重复的模式，表明存在季节性。最后一个图显示了残差，这些残差是趋势和季节成分无法解释的变异。

## 11.3 建模数据

我们已经决定 SARIMA(*p*,*d*,*q*) (*P*,*D*,*Q*)*[m]* 模型是最适合建模和预测这个时间序列的。因此，我们将遵循 SARIMAX 模型的通用建模过程，因为 SARIMA 模型是 SARIMAX 模型的特例。建模过程如图 11.3 所示。

![](img/11-03.png)

图 11.3 SARIMA 模型过程。这个过程是最通用的建模过程，它可以用于 SARIMA、ARIMA 或 ARMA 模型，因为它们只是 SARIMAX 模型的特例。

按照图 11.3 中概述的建模过程，我们首先将使用增强型迪基-富勒（ADF）测试确定序列是否平稳。

```
ad_fuller_result = adfuller(df.y)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

这返回了一个 p 值为 1.0，意味着我们不能拒绝零假设，我们得出结论，该序列是非平稳的。因此，我们必须应用变换使其平稳。

我们首先对数据进行一阶差分，并再次进行平稳性测试。

```
y_diff = np.diff(df.y, n=1)

ad_fuller_result = adfuller(y_diff)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

这返回了一个 p 值为 0.12。同样，p 值大于 0.05，意味着序列是非平稳的。由于我们注意到数据中存在强烈的季节性模式，让我们尝试应用季节差分。回想一下，我们有月度数据，这意味着 *m* = 12。因此，季节差分会减去相隔 12 个时间步长的值。

```
y_diff_seasonal_diff = np.diff(y_diff, n=12)      ❶

ad_fuller_result = adfuller(y_diff_seasonal_diff)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

❶ 我们有月度数据，所以 n = 12。

返回的 p 值为 0.0。因此，我们可以拒绝零假设，并得出结论，我们的时间序列是平稳的。

由于我们对序列进行了一次差分并取了一个季节差分，*d* = 1 和 *D* = 1。另外，由于我们有月度数据，我们知道 *m* = 12。因此，我们知道我们的最终模型将是一个 SARIMA(*p*,1,*q*)(*P*,1,*Q*)[12] 模型。

### 11.3.1 执行模型选择

我们已经确定我们的模型将是一个 SARIMA(*p*,1,*q*)(*P*,1,*Q*)[12] 模型。现在我们需要找到 *p*、*q*、*P* 和 *Q* 的最佳值。这是模型选择步骤，我们选择最小化赤池信息准则（AIC）的参数。

为了做到这一点，我们首先将数据分为训练集和测试集。如章节引言中所述的步骤，测试集将包括最后 36 个月的数据。

```
train = df.y[:168]
test = df.y[168:]

print(len(test))      ❶
```

❶ 打印测试集的长度以确保它包含最后 36 个月。

在完成分割后，我们现在可以使用 `optimize_SARIMAX` 函数找到使 AIC 最小的 *p*、*q*、*P* 和 *Q* 的值。请注意，我们可以在这里使用 `optimize_SARIMAX`，因为 SARIMA 是更通用 SARIMAX 模型的特例。该函数在以下列表中显示。

列表 11.1 寻找使 AIC 最小的 *p*、*q*、*P* 和 *Q* 值的函数

```
from typing import Union
from tqdm import tqdm_notebook
from statsmodels.tsa.statespace.sarimax import SARIMAX

def optimize_SARIMAX(endog: Union[pd.Series, list], exog: Union[pd.Series, 
➥ list], order_list: list, d: int, D: int, s: int) -> pd.DataFrame:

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

    #Sort in ascending order, lower AIC is better
    result_df = result_df.sort_values(by='AIC', 
➥ ascending=True).reset_index(drop=True)

    return result_df
```

函数定义后，我们现在可以决定尝试*p*，*q*，*P*和*Q*的值范围。然后我们将生成参数的唯一组合列表。您可以自由地测试与我这里使用的不同范围的值。请注意，范围越大，运行`optimize_SARIMAX`函数所需的时间就越长。

```
ps = range(0, 5, 1)
qs = range(0, 5, 1)
Ps = range(0, 5, 1)
Qs = range(0, 5, 1)

order_list = list(product(ps, qs, Ps, Qs))

d = 1
D = 1
s = 12
```

我们现在可以运行`optimize_SARIMAX`函数。在这个例子中，测试了 625 个独特的组合，因为我们有 4 个参数的 5 个可能的值。

```
SARIMA_result_df = optimize_SARIMAX(train, None, order_list, d, D, s)
SARIMA_result_df
```

一旦函数完成，结果显示，最小 AIC 值是在*p* = 2，*q* = 3，*P* = 1 和*Q* = 3 时达到的。因此，最优模型是一个 SARIMA(2,1,3)(1,1,3)[12]模型。

### 11.3.2 进行残差分析

现在我们已经得到了最优模型，我们必须分析其残差以确定该模型是否可以使用。这将取决于残差，它们应该表现为白噪声。如果是这样，该模型可用于预测。

我们可以拟合模型并使用`plot_diagnostics`方法对其残差进行定性分析。

```
SARIMA_model = SARIMAX(train, order=(2,1,3), 
➥ seasonal_order=(1,1,3,12), simple_differencing=False)
SARIMA_model_fit = SARIMA_model.fit(disp=False)

SARIMA_model_fit.plot_diagnostics(figsize=(10,8));
```

结果如图 11.4 所示，我们可以从这种定性分析中得出结论，残差非常接近白噪声。

![图片](img/11-04.png)

图 11.4 残差的视觉诊断。在左上角的图中，残差在时间上没有趋势，方差似乎保持恒定。在右上角，残差的分布非常接近正态分布。这一点进一步得到了左下角 Q-Q 图的支撑，该图显示了一条相当直的线，位于*y* = *x*上。最后，右下角的自相关图在滞后 0 之后没有显示出显著的系数，就像白噪声一样。

下一步是执行 Ljung-Box 测试，该测试确定残差是否独立且不相关。Ljung-Box 测试的零假设是残差是不相关的，就像白噪声一样。因此，我们希望测试返回的 p 值大于 0.05。在这种情况下，我们不能拒绝零假设，并得出结论，我们的残差是独立的，因此表现为白噪声。

```
residuals = SARIMA_model_fit.resid

lbvalue, pvalue = acorr_ljungbox(residuals, np.arange(1, 11, 1))

print(pvalue)
```

在这种情况下，所有 p 值都高于 0.05，因此我们无法拒绝零假设，我们得出结论，残差是独立且不相关的。我们可以得出结论，该模型可用于预测。

## 11.4 预测和评估模型性能

我们有一个可用于预测的模型，因此我们现在将在 36 个月测试集上进行 12 个月的滚动预测。这样，我们将更好地评估模型的表现，因为在对较少的数据点进行测试时可能会得到偏颇的结果。我们将使用简单的季节性预测作为基线；它将简单地取最后 12 个月的数据，并将它们用作未来 12 个月的预测。

我们首先定义`rolling_forecast`函数，以 12 个月为一个窗口，在整个测试集上生成预测。该函数如下所示。

列表 11.2 执行滚动预测的函数

```
def rolling_forecast(df: pd.DataFrame, train_len: int, horizon: int, 
➥ window: int, method: str) -> list:

    total_len = train_len + horizon
    end_idx = train_len

    if method == 'last_season':
        pred_last_season = []

        for i in range(train_len, total_len, window):
            last_season = df['y'][i-window:i].values
            pred_last_season.extend(last_season)

        return pred_last_season

    elif method == 'SARIMA':
        pred_SARIMA = []

        for i in range(train_len, total_len, window):
            model = SARIMAX(df['y'][:i], order=(2,1,3), 
➥ seasonal_order=(1,1,3,12), simple_differencing=False)
            res = model.fit(disp=False)
            predictions = res.get_prediction(0, i + window - 1)
            oos_pred = predictions.predicted_mean.iloc[-window:]
            pred_SARIMA.extend(oos_pred)

        return pred_SARIMA
```

接下来，我们将创建一个`DataFrame`来存储预测值以及实际值。这仅仅是测试集的一个副本。

```
pred_df = df[168:]
```

现在我们可以定义用于`rolling_forecast`函数的参数。数据集包含 204 行，测试集包含 36 个数据点，这意味着训练集的长度是 204 - 36 = 168。预测范围是 36，因为我们的测试集包含 36 个月的数据。最后，窗口是 12 个月，因为我们一次预测 12 个月。

设置这些值后，我们可以记录来自基线的预测，基线是一个简单的季节性预测。它只是简单地取最后 12 个月的观测数据，并将它们用作未来 12 个月的预测。

```
TRAIN_LEN = 168
HORIZON = 36
WINDOW = 12

pred_df['last_season'] = rolling_forecast(df, TRAIN_LEN, HORIZON, WINDOW, 
➥ 'last_season')
```

接下来，我们将计算 SARIMA 模型的预测。

```
pred_df['SARIMA'] = rolling_forecast(df, TRAIN_LEN, HORIZON, WINDOW, 
➥ 'SARIMA')
```

到目前为止，`pred_df`包含实际值、来自简单季节性方法的预测以及来自 SARIMA 模型的预测。我们可以使用这些数据来可视化我们的预测与实际值。为了清晰起见，我们将*x*轴限制在测试期间以进行放大。结果图如图 11.5 所示。

```
fig, ax = plt.subplots()

ax.plot(df.y)
ax.plot(pred_df.y, 'b-', label='actual')
ax.plot(pred_df.last_season, 'r:', label='naive seasonal')
ax.plot(pred_df.SARIMA, 'k--', label='SARIMA')
ax.set_xlabel('Date')
ax.set_ylabel('Number of anti-diabetic drug prescriptions')
ax.axvspan(168, 204, color='#808080', alpha=0.2)

ax.legend(loc=2)

plt.xticks(np.arange(6, 203, 12), np.arange(1992, 2009, 1))
plt.xlim(120, 204)

fig.autofmt_xdate()
plt.tight_layout()
```

![图片](img/11-05.png)

图 11.5 澳大利亚抗糖尿病药物处方的数量预测。基线模型的预测以虚线表示，而 SARIMA 模型的预测以虚线表示。

在图 11.5 中，你可以看到 SARIMA 模型的预测（虚线）比简单的季节性预测（虚线）更接近实际值。因此，我们可以直观地预期 SARIMA 模型的表现优于基线方法。

为了定量评估性能，我们将使用平均绝对百分比误差（MAPE）。MAPE 易于解释，因为它返回一个百分比误差。

```
def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

mape_naive_seasonal = mape(pred_df.y, pred_df.last_season)
mape_SARIMA = mape(pred_df.y, pred_df.SARIMA)

print(mape_naive_seasonal, mape_SARIMA)
```

这输出了基线模型的 MAPE 为 12.69%，SARIMA 模型的 MAPE 为 7.90%。我们可以选择性地将每个模型的 MAPE 以条形图的形式绘制出来，以便于可视化，如图 11.6 所示。

```
fig, ax = plt.subplots()

x = ['naive seasonal', 'SARIMA(2,1,3)(1,1,3,12)']
y = [mape_naive_seasonal, mape_SARIMA]

ax.bar(x, y, width=0.4)
ax.set_xlabel('Models')
ax.set_ylabel('MAPE (%)')
ax.set_ylim(0, 15)

for index, value in enumerate(y):
    plt.text(x=index, y=value + 1, s=str(round(value,2)), ha='center')

plt.tight_layout()
```

![图片](img/11-06.png)

图 11.6 简单季节性预测和 SARIMA 模型的 MAPE。由于 SARIMA 模型的 MAPE 低于基线的 MAPE，我们可以得出结论，应该使用 SARIMA 模型来预测抗糖尿病药物处方的数量。

由于 SARIMA 模型实现了最低的 MAPE，我们可以得出结论，应该使用 SARIMA(2,1,3)(1,1,3)[12]模型来预测澳大利亚每月抗糖尿病药物处方的数量。

## 下一步

恭喜你完成了这个顶点项目。我希望你能够独立完成它，并且你现在对自己的技能和时间序列预测的统计模型知识感到自信。

当然，熟能生巧，所以我强烈建议你寻找其他时间序列数据集并练习对它们进行建模和预测。这将帮助你建立你的直觉并磨练你的技能。

在下一章中，我们将开始一个新的部分，在那里我们将使用深度学习模型来模拟和预测具有高维度的复杂时间序列。
