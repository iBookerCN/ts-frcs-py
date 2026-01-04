# 20 综合项目：预测加拿大牛肉的月平均零售价格

本章涵盖

+   开发预测模型以预测加拿大牛肉的月平均零售价格

+   使用 Prophet 的交叉验证功能

+   开发 SARIMA 模型，并将其性能与 Prophet 进行比较，以确定冠军模型

再次，恭喜你走到这一步！自从本书开始以来，我们已经走了很长的路。我们首先定义了时间序列，并学习了如何使用 SARIMAX 模型这类统计模型来预测它们。然后我们转向大型、高维数据集，并使用深度学习进行时间序列预测。在前一章中，我们介绍了一个用于自动化整个预测过程的流行库：Prophet。我们使用 Prophet 开发了两个预测模型，并看到了如何通过少量手动步骤快速轻松地生成准确的预测。

在这个最后的综合项目中，我们将利用本书中学到的所有知识来预测加拿大牛肉的月平均零售价格。到目前为止，我们拥有一个稳健的方法论和一系列广泛的工具来开发一个性能良好的预测模型。

## 20.1 理解综合项目

对于这个项目，我们将使用从 1995 年到今天的加拿大食品历史月平均零售价格。请注意，在撰写本文时，2021 年 12 月及以后的数据尚未可用。数据集名为“食品和其他选定产品的月平均零售价格”，可以从加拿大统计局下载：[www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1810000201](http://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1810000201)。

一篮子商品的价格是一个重要的宏观经济指标。这是消费者价格指数（CPI）的组成部分，用于确定是否存在通货膨胀或通货紧缩时期。这反过来又允许分析师评估经济政策的有效性，当然，它还可以影响政府援助计划，如社会保障。如果预计商品价格将上涨，社会保障的预留金额在技术上应该增加。

原始数据集包含 52 种商品的月平均零售价格，从 1 公斤圆牛肉到一打鸡蛋，60 克除臭剂，以及汽油等。价格以加拿大元为单位，从 1995 年开始到 2021 年 11 月。对于这个项目，我们将专注于预测 1 公斤圆牛肉的价格。

### 20.1.1 综合项目的目标

这个综合项目的目标是创建一个模型，可以预测未来 36 个月内 1 公斤圆牛肉的月平均零售价格。如果你有信心，可以下载数据集并开发一个预测模型。请随意使用 Prophet。

如果你觉得自己需要更多指导，以下是需要完成的步骤：

1.  清洗数据，以便您只有关于 1 公斤圆牛排的信息。

1.  根据 Prophet 的约定重命名列。

1.  正确格式化日期。日期戳只有年和月，所以必须添加日。回想一下，我们正在处理月平均数，那么添加月初还是月末更有意义呢？

1.  使用 Prophet 进行超参数调整的交叉验证。

1.  使用最佳参数拟合 Prophet 模型。

1.  在测试集上进行预测。

1.  使用平均绝对误差（MAE）评估您的模型。

1.  将您的模型与基线进行比较。

还有另一个可选但强烈推荐的步骤：

1.  开发一个 SARIMA 模型，并将其性能与 Prophet 进行比较。它做得更好吗？

您现在拥有了成功完成此项目所需的所有步骤。我强烈建议您先自己尝试。在任何时候，您都可以参考以下部分以获取详细说明。此外，整个解决方案在 GitHub 上可用：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH20`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH20)。祝您好运！

## 20.2 数据预处理和可视化

我们将首先预处理数据以训练 Prophet 模型。同时，我们将可视化我们的时间序列以推断其一些属性。

首先，我们将导入所需的库。

```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fbprophet import Prophet
from fbprophet.plot import plot_cross_validation_metric
from fbprophet.diagnostics import cross_validation, performance_metrics

from sklearn.metrics import mean_absolute_error

from itertools import product

import warnings
warnings.filterwarnings('ignore')
```

我还喜欢为图形设置一些通用参数。在这里，我们将指定大小并从图中移除网格。

```
plt.rcParams['figure.figsize'] = (10, 7.5)
plt.rcParams['axes.grid'] = False
```

接下来，我们将读取数据。您可以从这里下载它（[www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1810000201](http://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1810000201)），尽管您很可能会得到一个更新版本的数据库，因为我在写这本书时只有到 2021 年 11 月的数据。如果您想重现这里显示的结果，我建议您使用 GitHub 仓库中该章节的 CSV 文件（[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH20`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH20)）。

```
df = pd.read_csv('../data/monthly_avg_retail_price_food_canada.csv')
```

在其原始形式中，该数据库包含从 1995 年 1 月到 2021 年 11 月的 52 种产品的月平均零售价。我们希望特别预测 1 公斤圆牛排的零售价，因此我们可以相应地筛选数据。

```
df = df[df['Products'] == 'Round steak, 1 kilogram']
```

下一步是删除不必要的列，只保留包含数据点的月份和年份的 REF_DATE 列，以及包含该月平均零售价的 VALUE 列。

```
cols_to_drop = ['GEO', 'DGUID', 'Products', 'UOM', 'UOM_ID',
       'SCALAR_FACTOR', 'SCALAR_ID', 'VECTOR', 'COORDINATE', 'STATUS',
       'SYMBOL', 'TERMINATED', 'DECIMALS']

df = df.drop(cols_to_drop, axis=1)
```

现在我们有一个 2 列和 323 行的数据集。这是可视化我们的时间序列的好时机。结果如图 20.1 所示。

```
fig, ax = plt.subplots()

ax.plot(df['VALUE'])
ax.set_xlabel('Date')
ax.set_ylabel('Average retail price of 1kg of round steak (CAD')

plt.xticks(np.arange(0, 322, 12), np.arange(1995, 2022, 1))

fig.autofmt_xdate()
```

![图片](img/20-01.png)

图 20.1 展示了从 1995 年 1 月到 2021 年 11 月加拿大 1 公斤圆牛排的月度平均零售价格。数据随时间增加呈现出明显的趋势。然而，这里似乎没有季节性。这可能表明 Prophet 不是解决这个问题的最佳工具。

图 20.1 显示了我们的数据中的明显趋势，但在这个时间序列中没有明显的季节性。因此，Prophet 可能不是解决这类问题的最佳工具。然而，这纯粹是直觉，所以我们将对其进行基准测试，看看我们是否可以成功预测我们的目标。

## 20.3 使用 Prophet 进行建模

我们已经预处理了数据并对其进行了可视化。下一步是根据 Prophet 的命名约定重命名列。时间列必须命名为 ds，值列必须命名为 y。

```
df.columns = ['ds', 'y']
```

接下来，我们必须正确地格式化日期。目前我们的日期戳只有年份和月份，但 Prophet 还期望日期以 YYYY-MM-DD 的格式包含一天。由于我们处理的是月度平均值，我们必须将月份的最后一天添加到日期戳中，因为我们不能在 1 月的最后一天之前报告 1 月的平均零售价格。

```
from pandas.tseries.offsets import MonthEnd

df['ds'] = pd.to_datetime(df['ds']) + MonthEnd(1)
```

我们的数据现在格式正确，因此我们将数据集分为训练集和测试集。我们的目标是预测未来的 36 个月，因此我们将最后 36 个数据点分配给测试集。其余的用于训练。

```
train = df[:-36]
test = df[-36:]
```

现在我们可以处理超参数调整。我们首先定义一个可能的`changepoint_prior_scale`和`seasonality_prior_scale`值的列表。我们不会包括任何假日效应，因为它们可能不会影响商品的价格。然后我们将创建一个包含所有唯一组合的列表。在这里，我们将使用均方误差（MSE）作为选择标准，因为它惩罚大误差，我们希望得到最佳拟合模型。

```
param_grid = {
    'changepoint_prior_scale': [0.01, 0.1, 1.0],
    'seasonality_prior_scale': [0.1, 1.0, 10.0]
}

params = [dict(zip(param_grid.keys(), v)) for v in 
➥ product(*param_grid.values())]

mses = []
```

现在我们必须定义一个截止日期列表。回想一下，这是使用 Prophet 处理月度数据的一个解决方案。截止日期指定了初始训练集和交叉验证期间测试期的长度。

在这种情况下，我们将允许使用前 5 年的数据作为初始训练集。然后每个测试周期必须长度为 36 个月，因为这是我们的目标陈述中的范围。因此，我们的截止日期从 2001-01-31 开始，到训练集的结束，即 2018-11-30，每个截止日期之间相隔 36 个月。

```
cutoffs = pd.date_range(start='2000-01-31', end='2018-11-30', freq='36M')
```

现在我们可以测试每个参数组合，拟合一个模型，并使用交叉验证来衡量其性能。具有最低均方误差（MSE）的参数组合将被选中，以生成测试集上的预测。

```
for param in params:
    m = Prophet(**param)
    m.fit(train)

    df_cv = cross_validation(model=m, horizon='365 days', cutoffs=cutoffs)
    df_p = performance_metrics(df_cv, rolling_window=1)
    mses.append(df_p['mse'].values[0])

tuning_results = pd.DataFrame(params)
tuning_results['mse'] = mses

best_params = params[np.argmin(mses)]
print(best_params)
```

这表明`changepoint_prior_scale`和`seasonality_prior_scale`都应该设置为 1.0。因此，我们将使用`best_params`定义一个 Prophet 模型，并在训练集上拟合它。

```
m = Prophet(**best_params)
m.fit(train);
```

接下来，我们将使用`make_future_dataframe`来定义预测范围。在这种情况下，它是 36 个月。

```
future = m.make_future_dataframe(periods=36, freq='M')
```

现在我们可以生成预测。

```
forecast = m.predict(future)
```

让我们将它们添加到我们的测试集中，这样更容易评估性能并将预测值与观测值进行对比。

```
test[['yhat', 'yhat_lower', 'yhat_upper']] = forecast[['yhat', 
➥ 'yhat_lower', 'yhat_upper']]
```

当然，我们的模型必须与基准进行比较。在这个例子中，我们将简单地使用训练集的最后一个已知值作为对未来 36 个月的预测。我们也可以使用平均值方法，但我会考虑最近几年的平均值，因为数据中存在明显的趋势，这意味着平均值会随时间变化。在这里使用简单的季节性方法是不合适的，因为数据中不存在明显的季节性。

```
test['Baseline'] = train['y'].iloc[-1]
```

所有的评估准备工作都已就绪。我们将使用平均绝对误差（MAE）来选择最佳模型。这个指标被选中是因为它易于解释。

```
baseline_mae = mean_absolute_error(test['y'], test['Baseline'])
prophet_mae = mean_absolute_error(test['y'], test['yhat'])

print(prophet_mae)
print(baseline_mae)
```

因此，我们使用基线模型获得了 0.681 的平均绝对误差，而 Prophet 达到了 1.163。因此，Prophet 的表现不如基线模型，后者简单地使用最后一个已知值作为预测。

我们可以在图 20.2 中可视化预测结果。

```
fig, ax = plt.subplots()

ax.plot(train['y'])
ax.plot(test['y'], 'b-', label='Actual')
ax.plot(test['Baseline'], 'k:', label='Baseline')
ax.plot(test['yhat'], color='darkorange', ls='--', lw=3, 
➥ label='Predictions')

ax.set_xlabel('Date')
ax.set_ylabel('Average retail price of 1kg of round steak (CAD')

ax.axvspan(287, 322, color='#808080', alpha=0.1)

ax.legend(loc='best')

plt.xticks(np.arange(0, 322, 12), np.arange(1995, 2022, 1))
plt.fill_between(x=test.index, y1=test['yhat_lower'], 
➥ y2=test['yhat_upper'], color='lightblue')
plt.xlim(250, 322)

fig.autofmt_xdate()
plt.tight_layout()
```

![图片](img/20-02.png)

图 20.2 预测加拿大 1 公斤圆牛肉的月平均零售价格。我们可以看到，Prophet（以虚线表示）往往超过观测值。

我们还可以在图 20.3 中可视化模型的组成部分。

```
prophet_components_fig = m.plot_components(forecast)
```

![图片](img/20-03.png)

图 20.3 Prophet 模型的组成部分。顶部图显示了趋势成分，有许多转折点，因为我们把`changepoint_prior_scale`设置得较高，允许趋势更加灵活。底部图显示了年度季节性成分。同样，这个成分可能有助于提高模型的拟合度，但我怀疑没有明显的理由要在 9 月份附近降低商品价格。

图 20.3 显示了 Prophet 模型的组成部分。顶部图显示了趋势成分，具有许多转折点。这是因为我们通过将`changepoint_prior_scale`设置为 1.0，允许趋势非常灵活，从而在交叉验证期间得到了最佳拟合。

底部图显示了年度季节性成分。这个成分可能有助于 Prophet 实现更好的拟合，但我怀疑没有明显的理由会导致商品价格在 9 月份附近下降。这突出了 Prophet 的曲线拟合过程。它也是一个很好的例子，说明领域知识可能有助于我们更好地微调这个参数。

因此，我们发现了一个 Prophet 不是理想解决方案的情况。实际上，它的表现比我们的简单预测方法还要差。我们知道 Prophet 在强烈季节性数据上表现最佳，但我们直到实际测试之前无法确定。

项目的下一部分是可选的，但我强烈建议您完成它，因为它展示了一个时间序列预测问题的完整解决方案。我们已经测试了 Prophet，但没有获得令人满意的结果，但这并不意味着我们必须放弃。相反，我们必须寻找另一种解决方案并对其进行测试。由于我们没有大量数据集，深度学习不是解决这个问题的一个合适工具。因此，让我们尝试使用 SARIMA 模型。

## 20.4 可选：开发 SARIMA 模型

在上一节中，我们使用了 Prophet 来预测加拿大 1 公斤圆牛排的月平均零售价格，但 Prophet 的表现不如我们的基线模型。现在我们将开发一个 SARIMA 模型，看看它是否能比我们的基线模型有更好的性能。

第一步是导入所需的库。

```
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from tqdm import tqdm_notebook
from typing import Union
```

接下来，我们将测试平稳性。这将确定积分阶数 *d* 和季节积分阶数 *D* 的值。回想一下，我们正在使用 ADF 测试来测试平稳性。

```
ad_fuller_result = adfuller(df['y'])

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

这里我们得到一个 ADF 统计量为 0.31 和一个 p 值为 0.98。由于 p 值大于 0.05，我们得出结论，该序列不是平稳的。这是预期的，因为我们可以在数据中清楚地看到趋势。

我们将序列差分一次，然后再次测试平稳性。

```
y_diff = np.diff(df['y'], n=1)

ad_fuller_result = adfuller(y_diff)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

现在我们有一个 ADF 统计量为 –16.78，p 值远小于 0.05。因此，我们得出结论，我们有一个平稳的时间序列。因此，*d* = 1 和 *D* = 0。回想一下，SARIMA 还需要设置频率 *m*。由于我们有月度数据，频率是 *m* = 12。

接下来，我们将使用列表 20.1 中所示的 `optimize_SARIMAX` 函数来找到使赤池信息准则（AIC）最小化的参数 (*p*, *q*, *P*, *Q*)。

列表 20.1 选择使 AIC 最小的参数的函数

```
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

我们将定义 *p*, *q*, *P*, 和 *Q* 的可能值范围，生成所有唯一组合的列表，并运行 `optimize_SARIMAX` 函数。请注意，我们没有外生变量。

```
ps = range(1, 4, 1)
qs = range(1, 4, 1)
Ps = range(1, 4, 1)
Qs = range(1, 4, 1)

order_list = list(product(ps, qs, Ps, Qs))

d = 1
D = 0
s = 12

SARIMA_result_df = optimize_SARIMAX(train['y'], None, order_list, d, D, s)
SARIMA_result_df
```

一旦搜索完成，我们会发现 *p* = 2, *q* = 3, *P* = 1, 和 *Q* = 1 是导致最低 AIC 的组合。现在我们可以使用这个参数组合来拟合模型，并在图 20.4 中研究其残差，结果证明这些残差是完全随机的。

```
SARIMA_model = SARIMAX(train['y'], order=(2,1,3), 
➥ seasonal_order=(1,0,1,12), simple_differencing=False)
SARIMA_model_fit = SARIMA_model.fit(disp=False)

SARIMA_model_fit.plot_diagnostics(figsize=(10,8));
```

![图片](img/20-04.png)

图 20.4 SARIMA(2,1,3)(1,0,1)[12]模型的残差。左上角的图显示了随时间变化的残差，它们是完全随机的，没有趋势，方差相当恒定，就像白噪声。右上角的图显示了残差的分布，非常接近正态分布。这一点在左下角的 Q-Q 图中得到了进一步的支持。我们看到一条直线位于*y* = *x*上，因此我们可以得出结论，残差是正态分布的，就像白噪声。最后，右下角的 correlogram 在滞后 0 之后没有显示显著的系数，这与白噪声的行为相同。我们可以得出结论，残差是完全随机的。

我们可以使用 Ljung-Box 测试进一步支持我们的结论。回想一下，Ljung-Box 测试的零假设是数据是不相关的且独立的。

```
residuals = SARIMA_model_fit.resid

lbvalue, pvalue = acorr_ljungbox(residuals, np.arange(1, 11, 1))

print(pvalue)
```

返回的 p 值都大于 0.05，因此我们不能拒绝零假设，反而可以得出结论，残差确实是随机的且相互独立的。因此，我们的 SARIMA 模型可以用于预测。

我们将在测试集的范围内生成预测。

```
SARIMA_pred = SARIMA_model_fit.get_prediction(287, 322).predicted_mean

test['SARIMA_pred'] = SARIMA_pred
```

然后，我们将使用 MAE 来评估 SARIMA 模型。

```
SARIMA_mae = mean_absolute_error(test['y'], test['SARIMA_pred'])

print(SARIMA_mae)
```

我们得到了一个 MAE 为 0.678，这略好于我们的基线，基线实现了 MAE 为 0.681。我们可以在图 20.5 中可视化 SARIMA 模型的预测。

```
fig, ax = plt.subplots()

ax.plot(train['y'])
ax.plot(test['y'], 'b-', label='Actual')
ax.plot(test['Baseline'], 'k:', label='Baseline')
ax.plot(test['SARIMA_pred'], 'r-.', label='SARIMA')
ax.plot(test['yhat'], color='darkorange', ls='--', lw=3, label='Prophet')

ax.set_xlabel('Date')
ax.set_ylabel('Average retail price of 1kg of round steak (CAD)')
ax.axvspan(287, 322, color='#808080', alpha=0.1)

ax.legend(loc='best')

plt.xticks(np.arange(0, 322, 12), np.arange(1995, 2022, 1))
plt.fill_between(x=test.index, y1=test['yhat_lower'], 
➥ y2=test['yhat_upper'], color='lightblue')
plt.xlim(250, 322)

fig.autofmt_xdate()
plt.tight_layout()
```

![图片](img/20-05.png)

图 20.5 预测加拿大 1 公斤圆牛肉的月平均零售价格。SARIMA 模型（以虚线和点线表示）实现了最低的 MAE（0.678），但仅略好于我们的基线（0.681），基线以点线表示。

虽然 SARIMA 的表现优于 Prophet，但与基准之间的性能差异是可以忽略不计的。这是一个我们必须问自己是否值得使用更复杂的 SARIMA 模型来获得如此小的差异的情况。我们还可以进一步调查，以确定是否存在可能帮助我们预测目标的外部变量，因为似乎仅使用过去值不足以生成准确的预测。

## 20.5 下一步

恭喜你完成了这个顶点项目！这很特别，与我们之前看到的不同，因为结果证明我们解决了一个相当复杂的问题，我们无法提出一个非常有效的解决方案。当你解决不同的时间序列预测问题时，这种情况会发生，这就是领域知识、收集更多数据以及使用你的创造力来寻找可能影响你的目标的外部因素发挥作用的地方。

利用这个机会，让这个顶点项目成为你的。我们只研究了一个目标，但可以选择 52 种商品中的另一种。选择另一个目标，看看你是否能生成比基线模型表现更好的预测。你也可以自由地改变预测范围。

如果你想要做得更多，许多政府网站都有开放数据，这使得它们成为时间序列数据集的宝库。以下是纽约市开放数据和加拿大统计局的链接：

+   纽约市开放数据—[`opendata.cityofnewyork.us/data/`](https://opendata.cityofnewyork.us/data/)

+   加拿大统计局—[www150.statcan.gc.ca/n1/en/type/data](http://www150.statcan.gc.ca/n1/en/type/data)

探索这些网站，并找到一个你可以用来练习预测技能的时间序列数据集。你可能会遇到一个具有挑战性的问题，迫使你寻找解决方案，最终使你在时间序列预测方面变得更加出色。
