# 9 向我们的模型添加外部变量

本章涵盖

+   检查 SARIMAX 模型

+   探索外部变量在预测中的应用

+   使用 SARIMAX 模型进行预测

在第四章到第八章中，我们逐渐构建了一个通用模型，使我们能够考虑时间序列中的更复杂模式。我们的旅程从自回归和移动平均过程开始，然后将其结合成 ARMA 模型。然后我们为模型添加了一层复杂性，以模拟非平稳时间序列，这使我们到达了 ARIMA 模型。最后，在第八章中，我们在 ARIMA 模型的基础上又增加了一层，使我们能够考虑预测中的季节性模式，从而产生了 SARIMA 模型。

到目前为止，我们探索并用于生成预测的每个模型都只考虑了时间序列本身。换句话说，时间序列的过去值被用作未来值的预测因子。然而，外部变量也可能对我们的时间序列产生影响，因此可以作为未来值的良好预测因子。

这将我们引向 SARIMAX 模型。你会注意到增加了 X 项，它表示外生变量。在统计学中，术语“外生”用于描述预测因子或输入变量，而“内生”用于定义目标变量——我们试图预测的内容。使用 SARIMAX 模型，我们现在可以在预测时间序列时考虑外部变量，或外生变量。

作为指导性示例，我们将使用从 1959 年到 2009 年每季度收集的美国宏观经济数据集，来预测实际国内生产总值（GDP），如图 9.1 所示。

![图片](img/09-01.png)

图 9.1 1959 年至 2009 年美国实际国内生产总值（GDP）。数据按季度收集，并以千美元为单位表示。注意，多年来呈现明显的上升趋势，没有周期性模式，这表明该系列中不存在季节性。

国内生产总值（GDP）是一个国家内生产的所有最终商品和服务的总市场价值。实际 GDP 是一个经过通货膨胀调整的衡量标准，它消除了通货膨胀对商品市场价值的影响。通货膨胀或通货紧缩可以分别增加或减少商品和服务的货币价值，从而增加或减少 GDP。通过消除通货膨胀的影响，我们可以更好地确定一个经济体是否经历了生产的扩张。

不深入探讨衡量 GDP 的技术细节，我们将 GDP 定义为消费 C、政府支出 G、投资 I 和净出口 NX 的总和，如方程 9.1 所示。

GDP = C + G + I + NX

方程 9.1

方程 9.1 中的每个元素都可能受到某些外部变量的影响。例如，消费可能受到失业率的影响，因为如果就业人数减少，消费很可能会下降。利率也可能产生影响，因为如果它们上升，借款会变得更加困难，从而导致支出减少。我们还可以考虑货币汇率对净出口的影响。一般来说，本币贬值会刺激出口，并使进口变得更加昂贵。因此，我们可以看到许多外生变量可能影响美国的实际 GDP。

在本章中，我们将首先检查 SARIMAX 模型，并探讨在使用它进行预测时需要注意的一个重要注意事项。然后，我们将应用该模型来预测美国的实际 GDP。

## 9.1 检查 SARIMAX 模型

SARIMAX 模型通过添加外生变量的影响进一步扩展了 SARIMA(*p*,*d*,*q*) (*P*,*D*,*Q*)*[m]*模型。因此，我们可以简单地用 SARIMA(*p*,*d*,*q*) (*P*,*D*,*Q*)*[m]*模型来表示当前值*y[t]*，并向其中添加任何数量的外生变量*X[t]*，如方程 9.2 所示。

![方程式图片](img/09-01-Equation-9-2.png)

方程 9.2

SARIMA 模型是一个线性模型，因为它是由时间序列的过去值和误差项的线性组合。在这里，我们添加了另一个不同外生变量的线性组合，因此 SARIMAX 也是一个线性模型。请注意，在 SARIMAX 中，您可以包括分类变量作为外生变量，但请确保您像处理传统回归任务一样对它们进行编码（赋予它们数值或二进制标志）。

自第四章以来，我们一直在使用`statsmodels`中的`SARIMAX`函数来实现不同的模型。这是因为 SARIMAX 是用于预测时间序列最通用的函数。现在您已经了解了没有外生变量的 SARIMAX 模型是一个 SARIMA 模型。同样，没有季节性但有外生变量的模型可以表示为 ARIMAX 模型，而没有季节性和外生变量的模型则变为 ARIMA 模型。根据问题，将使用通用 SARIMAX 模型各部分的组合。

SARIMAX 模型

SARIMAX 模型简单地将外生变量的线性组合添加到 SARIMA 模型中。这使得我们能够模拟外部变量对时间序列未来值的影响。

我们可以大致定义 SARIMAX 模型如下：

![方程式图片](img/09-Equation-unnumb.png)

SARIMAX 模型是预测时间序列最通用的模型。您可以看到，如果没有季节性模式，它就变成了 ARIMAX 模型。如果没有外生变量，它就是一个 SARIMA 模型。如果没有季节性或外生变量，它就变成了 ARIMA 模型。

理论上，这总结了 SARIMAX 模型。第四章到第八章的顺序是故意这样安排的，以便我们逐步开发 SARIMAX 模型，使得添加外生变量易于理解。为了加强您的学习，让我们探索我们数据集的外生变量。

### 9.1.1 探索美国宏观经济数据集的外生变量

让我们加载美国宏观经济数据集，并探索可用于预测实际 GDP 的不同外生变量。此数据集由 `statsmodels` 库提供，这意味着您不需要下载和读取外部文件。您可以使用 `statsmodels` 的 `datasets` 模块加载数据集。

注意：本章的完整源代码可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH09`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH09)。

```
import statsmodels.api as sm

macro_econ_data = sm.datasets.macrodata.load_pandas().data    ❶
macro_econ_data                                               ❷
```

❶ 加载美国宏观经济数据集。

❷ 显示 DataFrame。

这显示了包含美国宏观经济数据集的整个 `DataFrame`。表 9.1 描述了每个变量的含义。我们有一个目标变量，或内生变量，即实际 GDP。然后我们有 11 个外生变量可以用于预测，例如个人和联邦消费支出、利率、通货膨胀率、人口等。

表 9.1 美国宏观经济数据集中所有变量的描述

| 变量 | 描述 |
| --- | --- |
| `realgdp` | 实际国内生产总值（目标变量或内生变量） |
| `realcons` | 实际个人消费支出 |
| `realinv` | 实际国内私人总投资 |
| `realgovt` | 实际联邦消费支出和投资 |
| `realdpi` | 实际私人可支配收入 |
| `cpi` | 季末消费者价格指数 |
| `m1` | M1 名义货币存量 |
| `tbilrate` | 月度 3 个月期国库券的季度月平均数 |
| `unemp` | 失业率 |
| `pop` | 季末总人口 |
| `infl` | 通货膨胀率 |
| `realint` | 实际利率 |

当然，这些变量中的每一个可能或可能不是实际 GDP 的良好预测指标。我们不必执行特征选择，因为线性模型将为在预测目标中不显著的变量分配接近 0 的系数。

为了简单和清晰，我们将在本章中只处理六个变量：我们的目标变量实际 GDP，以及表 9.1 中列出的下一个五个变量（从 `realcons` 到 `cpi`）作为我们的外生变量。

我们可以通过查看每个变量随时间的变化情况，看看我们是否可以识别出任何独特的模式。结果如图 9.2 所示。

```
fig, axes = plt.subplots(nrows=3, ncols=2, dpi=300, figsize=(11,6))

for i, ax in enumerate(axes.flatten()[:6]):                 ❶
    data = macro_econ_data[macro_econ_data.columns[i+2]]    ❷

    ax.plot(data, color='black', linewidth=1)
    ax.set_title(macro_econ_data.columns[i+2])              ❸
    ax.xaxis.set_ticks_position('none')
    ax.yaxis.set_ticks_position('none')
    ax.spines['top'].set_alpha(0)
    ax.tick_params(labelsize=6)

plt.setp(axes, xticks=np.arange(0, 208, 8), xticklabels=np.arange(1959, 
➥ 2010, 2))
fig.autofmt_xdate()
plt.tight_layout()
```

❶ 对六个变量进行迭代。

❷ 跳过年和季度列。这样我们就可以从 `realgdp` 开始。

❸ 在图表顶部显示变量的名称。

![](img/09-02.png)

图 9.2 1959 年至 2009 年真实 GDP 和五个外生变量的演变。你会注意到 `realgdp`、`realcons`、`realdpi` 和 `cpi` 都有相似的形状，这意味着 `realcons`、`realdpi` 和 `cpi` 可能是好的预测因子，尽管图形分析不足以证实这一点。另一方面，`realgovt` 有峰和谷，这在 `realgdp` 中没有出现，因此我们可以假设 `realgovt` 是一个较弱的预测因子。

对于时间序列预测，处理外生变量的方式有两种。首先，我们可以训练多个模型，使用各种外生变量的组合，并查看哪个模型生成的预测最好。或者，我们可以简单地包含所有外生变量，并坚持使用 AIC 进行模型选择，因为我们知道这样可以得到一个拟合良好且不过拟合的模型。

为什么在回归分析中不考虑 p 值？

`statsmodels` 中的 SARIMAX 实现，附带使用 `summary` 方法的回归分析。这一点将在本章后面展示。

在那个分析中，我们可以看到 SARIMAX 模型每个预测因子的每个系数的 p 值。通常，p 值被错误地用作特征选择的方法。许多人错误地将 p 值解释为确定预测因子是否与目标相关的手段。

实际上，p 值测试系数是否显著不同于 0。如果 p 值小于 0.05，则我们拒绝零假设，并得出结论，系数与 0 显著不同。它并不决定预测因子是否对预测有用。

因此，你不应该根据 p 值移除预测因子。通过最小化 AIC 选择模型可以处理这一步骤。

要了解更多信息，我建议阅读 Rob Hyndman 的“用于变量选择的统计测试”博客文章：[`robjhyndman.com/hyndsight/tests2/`](https://robjhyndman.com/hyndsight/tests2/)。

### 9.1.2 使用 SARIMAX 的注意事项

使用 SARIMAX 模型时，有一个重要的注意事项。包含外部变量可能是有益的，因为你可能会找到针对目标变量的强预测因子。然而，在预测多个未来的时间步时，你可能会遇到问题。

回想一下，SARIMAX 模型使用 SARIMA(*p*,*d*,*q*) (*P*,*D*,*Q*)*[m]* 模型和外生变量的线性组合来预测未来的一个时间步。但如果你希望预测两个时间步的未来呢？虽然使用 SARIMA 模型是可能的，但 SARIMAX 模型要求我们也要预测外生变量。

为了说明这个想法，让我们假设`realcons`是`realgdp`的预测因子（这一点将在本章后面得到验证）。假设我们有一个 SARIMAX 模型，其中`realcons`被用作输入特征来预测`realgdp`。现在假设我们处于 2009 年底，必须预测 2010 年和 2011 年的实际 GDP。SARIMAX 模型允许我们使用 2009 年的`realcons`来预测 2010 年的实际 GDP。然而，预测 2011 年的实际 GDP 将需要我们预测 2010 年的`realcons`，除非我们等待观察 2010 年底的值。

因为`realcons`变量本身就是一个时间序列，它可以使用 SARIMA 模型的一个版本进行预测。然而，我们知道我们的预测总是与一些误差相关联。因此，为了预测目标变量而必须预测外生变量可能会放大目标预测的误差，这意味着我们的预测随着预测更多时间步长而迅速降低准确性。

避免这种情况的唯一方法是在未来预测一个时间步长，并在预测下一个时间步长的目标变量之前等待观察外生变量。

另一方面，如果你的外生变量*易于预测*，这意味着它遵循一个已知函数，可以准确预测，那么预测外生变量并使用这些预测来预测目标变量是没有害处的。

最后，没有明确的建议只预测一个时间步长。这取决于具体情况和可用的外生变量。这就是作为数据科学家，你的专业知识以及严格的实验变得重要的地方。如果你确定你的外生变量可以被准确预测，你可以建议预测很多未来的时间步长。否则，你的建议必须是每次只预测一个时间步长，并通过解释随着更多预测的进行，错误会累积，这意味着预测将失去准确性来证明你的决定。

现在我们已经深入探讨了 SARIMAX 模型，让我们将其应用于预测实际 GDP。

## 9.2 使用 SARIMAX 模型预测实际 GDP

我们现在准备好使用 SARIMAX 模型来预测实际 GDP。在探讨了数据集的外生变量之后，我们将它们纳入我们的预测模型。

在深入探讨之前，我们必须重新介绍一般的建模过程。这个过程没有发生重大变化。唯一的修改是我们现在将拟合一个 SARIMAX 模型。所有其他步骤保持不变，如图 9.3 所示。

![图片](img/09-03.png)

图 9.3 SARIMAX 模型的一般建模过程。此过程可以应用于任何问题，因为 SARIMAX 模型是最通用的预测模型，可以容纳我们探索的所有不同时间序列过程和属性。请注意，这里唯一的改变是我们正在适配 SARIMAX 模型，而不是我们在第八章中使用的 SARIMA 模型。其余过程保持不变。

按照图 9.3 中的建模过程，我们首先将使用增强迪基-富勒（ADF）测试检查目标变量的平稳性。

```
target = macro_econ_data['realgdp']          ❶
exog = macro_econ_data[['realcons', 'realinv', 'realgovt', 'realdpi', 
➥ 'cpi']]                                   ❷

ad_fuller_result = adfuller(target)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

❶ 定义目标变量。在这种情况下，它是实际 GDP。

❷ 定义外生变量。这里我们为了简单起见限制为五个变量。

这将返回一个 ADF 统计量为 1.75 和 p 值为 1.00。由于 ADF 统计量不是一个大的负数，且 p 值大于 0.05，我们不能拒绝零假设，并得出结论，该序列不是平稳的。

因此，我们必须应用一个转换并再次测试序列的平稳性。在这里，我们将对序列进行一次差分：

```
target_diff = target.diff()     ❶

ad_fuller_result = adfuller(target_diff[1:])

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

❶ 差分序列。

现在返回一个 ADF 统计量为-6.31 和 p 值为 3.32 × 10^(–8)。由于 ADF 统计量是大的负数，且 p 值小于 0.05，我们可以拒绝零假设，并得出结论，该序列现在是平稳的。因此，我们知道*d* = 1。由于我们不需要对序列进行季节差分使其平稳，*D* = 0。

我们现在将定义`optimize_SARIMAX`函数，该函数将适配模型的全部唯一组合，并以 AIC 升序返回一个`DataFrame`。

列表 9.1 适配所有唯一 SARIMAX 模型的函数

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
                exog,                             ❶
                order=(order[0], d, order[1]),
                seasonal_order=(order[2], D, order[3], s),
                simple_differencing=False).fit(disp=False)
        except:
            continue

        aic = model.aic
        results.append([order, aic])

    result_df = pd.DataFrame(results)
    result_df.columns = ['(p,q,P,Q)', 'AIC']

    #Sort in ascending order, lower AIC is better
    result_df = result_df.sort_values(by='AIC', 
➥ ascending=True).reset_index(drop=True)

    return result_df
```

❶ 注意在适配模型时添加外生变量。

接下来，我们将定义可能的值范围*p*、*q*、*P*和*Q*的阶数。我们将尝试从 0 到 3 的值，但也可以尝试不同的值集。此外，由于数据是按季度收集的，因此*m* = 4。

```
p = range(0, 4, 1)
d = 1
q = range(0, 4, 1)
P = range(0, 4, 1)
D = 0
Q = range(0, 4, 1)
s = 4                   ❶

parameters = product(p, q, P, Q)
parameters_list = list(parameters) 
```

❶ 记住，在 statsmodels 中 SARIMAX 实现的 s 与 m 等价。

为了训练模型，我们将使用目标和外生变量的前 200 个实例。然后我们将运行`optimize_SARIMAX`函数，并选择具有最低 AIC 的模型。

```
target_train = target[:200]
exog_train = exog[:200]

result_df = optimize_SARIMAX(target_train, exog_train, parameters_list, d, 
➥ D, s)
result_df
```

一旦完成，函数将返回结论，SARIMAX(3,1,3)(0,0,0)[4]模型是具有最低 AIC 的模型。请注意，该模型的季节性成分只有 0 阶。这是有道理的，因为如图 9.4 所示，在真实 GDP 的图中没有明显的季节性模式。因此，季节性成分是空的，我们有一个 ARIMAX(3,1,3)模型。

![图片](img/09-04.png)

图 9.4 1959 年至 2009 年美国实际国内生产总值（GDP）。数据按季度收集，并以千美元为单位表示。注意，多年来存在明显的上升趋势，没有周期性模式，这表明序列中不存在季节性。

现在，我们可以拟合选定的模型并显示一个汇总表来查看与我们的外生变量相关的系数。结果如图 9.5 所示。

```
best_model = SARIMAX(target_train, exog_train, order=(3,1,3), 
➥ seasonal_order=(0,0,0,4), simple_differencing=False)
best_model_fit = best_model.fit(disp=False)

print(best_model_fit.summary())     ❶
```

❶ 显示模型的汇总表。

在图 9.5 中，您会注意到所有外生变量的 p 值都小于 0.05，除了 `realdpi`，它的 p 值为 0.712。这意味着 `realdpi` 的系数与 0 没有显著差异。您还会注意到其系数为 0.0091。然而，系数被保留在模型中，因为 p 值并不决定这个预测因子在预测我们的目标时的相关性。

![图片](img/09-05.png)

图 9.5 选定模型的汇总表。您可以看到我们的外生变量被分配了系数。您还可以在 P>|z| 列下看到它们的 p 值。

继续进行建模过程，我们现在将研究模型的残差，这些残差在图 9.6 中显示。所有迹象都表明残差是完全随机的，就像白噪声一样。我们的模型通过了视觉检查。

```
best_model_fit.plot_diagnostics(figsize=(10,8));
```

![图片](img/09-06.png)

图 9.6 选定模型的残差分析。您可以看到残差没有趋势，并且随着时间的推移具有相当恒定的方差，就像白噪声一样。在右上角的图中，残差的分布非常接近正态分布。这进一步得到了左下角 Q-Q 图的支持，该图显示了一条位于 *y* = *x* 上的相当直的线。最后，自相关图在滞后 0 之后没有显示显著的系数，就像白噪声一样。因此，从图形分析来看，该模型的残差类似于白噪声。

现在，我们将应用 Ljung-Box 测试以确保残差不相关。因此，我们希望看到大于 0.05 的 p 值，因为 Ljung-Box 测试的零假设是残差是独立且不相关的。

```
residuals = best_model_fit.resid

lbvalue, pvalue = acorr_ljungbox(residuals, np.arange(1, 11, 1))

print(pvalue)
```

所有 p 值都大于 0.05。因此，我们不拒绝零假设，并得出结论，残差是独立且不相关的。在通过两个残差检查后，我们的模型可用于预测。

如前所述，使用 SARIMAX 模型的缺点是，合理地预测只有下一个时间步是合理的，以避免预测外生变量，这会导致我们在最终预测中累积预测误差。

相反，为了测试我们的模型，我们将多次预测下一个时间步并平均每次预测的错误。这是通过 `rolling_forecast` 函数完成的，我们在第 4-6 章中定义并使用了该函数。作为一个基线模型，我们将使用最后已知值方法。

列表 9.2 预测下一个时间步多次的函数

```
def rolling_forecast(endog: Union[pd.Series, list], exog: 
➥ Union[pd.Series, list], train_len: int, horizon: int, window: int, 
➥ method: str) -> list:

    total_len = train_len + horizon

    if method == 'last':
        pred_last_value = []

        for i in range(train_len, total_len, window):
            last_value = endog[:i].iloc[-1]
            pred_last_value.extend(last_value for _ in range(window))

        return pred_last_value

    elif method == 'SARIMAX':
        pred_SARIMAX = []

        for i in range(train_len, total_len, window):
            model = SARIMAX(endog[:i], exog[:i], order=(3,1,3), 
➥ seasonal_order=(0,0,0,4), simple_differencing=False)
            res = model.fit(disp=False)
            predictions = res.get_prediction(exog=exog)
            oos_pred = predictions.predicted_mean.iloc[-window:]
            pred_SARIMAX.extend(oos_pred)

        return pred_SARIMAX
```

`recursive_forecast` 函数允许我们在一定时间内预测下一个时间步。具体来说，我们将使用它来预测从 2008 年开始到 2009 年第三季度的下一个时间步。

```
target_train = target[:196]       ❶
target_test = target[196:]        ❷

pred_df = pd.DataFrame({'actual': target_test})

TRAIN_LEN = len(target_train)
HORIZON = len(target_test)
WINDOW = 1                        ❸

pred_last_value = recursive_forecast(target, exog, TRAIN_LEN, HORIZON, 
➥ WINDOW, 'last')
pred_SARIMAX = recursive_forecast(target, exog, TRAIN_LEN, HORIZON, WINDOW, 
➥ 'SARIMAX')

pred_df['pred_last_value'] = pred_last_value
pred_df['pred_SARIMAX'] = pred_SARIMAX

pred_df
```

❶ 我们将模型拟合到 1959 年至 2007 年底的数据。

❷ 测试集包含从 2008 年开始到 2009 年第三季度的值。总共有七个值需要预测。

❸ 这指定了我们只预测下一个时间步长。

预测完成后，我们可以可视化哪个模型具有最低的平均绝对百分比误差（MAPE）。结果如图 9.7 所示。

```
def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

mape_last = mape(pred_df.actual, pred_df.pred_last_value)
mape_SARIMAX = mape(pred_df.actual, pred_df.pred_SARIMAX)

fig, ax = plt.subplots()

x = ['naive last value', 'SARIMAX']
y = [mape_last, mape_SARIMAX]

ax.bar(x, y, width=0.4)
ax.set_xlabel('Models')
ax.set_ylabel('MAPE (%)')
ax.set_ylim(0, 1)

for index, value in enumerate(y):
    plt.text(x=index, y=value + 0.05, s=str(round(value,2)), ha='center')

plt.tight_layout()
```

在图 9.7 中，你会发现 SARIMAX 模型仅以 0.04%的优势成为获胜模型。你会欣赏到基线在这里的重要性，因为两种方法都实现了极低的 MAPE，表明 SARIMAX 模型仅略优于简单地预测最后一个值。这就是业务背景发挥作用的地方。在我们的案例中，由于我们正在预测美国的实际 GDP，0.04%的差异代表着数千美元。这种差异可能在这个特定背景下是相关的，这证明了即使 SARIMAX 模型仅略优于基线，使用 SARIMAX 模型也是合理的。

![图片](img/09-07.png)

图 9.7 每种方法的预测的平均绝对百分比误差（MAPE）。你可以看到，SARIMAX 模型仅比基线模型略小。这突出了使用基线的重要性，因为 0.70%的 MAPE 已经非常好了，但简单的预测实现了 0.74%的 MAPE，这意味着 SARIMAX 模型仅具有微小的优势。

## 9.3 下一步

在本章中，我们介绍了 SARIMAX 模型，该模型允许我们在预测目标时间序列时包含外部变量。

添加外生变量有一些注意事项：如果我们需要预测很多时间步长到未来，我们必须也预测外生变量，这可能会放大目标上的预测误差。为了避免这种情况，我们只能预测下一个时间步长。

在考虑预测实际 GDP 的外生变量时，我们也可以假设实际 GDP 可以是其他变量的预测因子。例如，变量`cpi`是`realgdp`的预测因子，但我们也可能表明`realgdp`可以预测`cpi`。

在我们希望展示两个随时间变化的变量可以相互影响的情况下，我们必须使用*向量自回归*（VAR）模型。这个模型允许进行多元时间序列预测，与用于单变量时间序列预测的 SARIMAX 模型不同。在下一章中，我们将详细探讨 VAR 模型，并你会发现它也可以扩展成为*VARMA*模型和*VARMAX*模型。

## 9.4 练习

请花时间通过这个练习测试你的知识。完整的解决方案在 GitHub 上：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH09`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH09)。

### 9.4.1 在 SARIMAX 模型中使用所有外生变量来预测实际 GDP

在本章中，我们在预测实际 GDP 时限制了外生变量的数量。这次练习是一个机会，使用所有外生变量来拟合 SARIMAX 模型，并验证你是否能实现更好的性能。

1.  在 SARIMAX 模型中使用所有外生变量。

1.  进行残差分析。

1.  对数据集中最后七个时间步长进行预测。

1.  测量 MAPE。它是否比使用有限数量的外生变量时更好、更差，还是相同？

## 摘要

+   SARIMAX 模型允许你包含外部变量，也称为外生变量，以预测你的目标。

+   仅对目标变量应用变换，不对外生变量应用变换。

+   如果你希望预测未来的多个时间步长，外生变量也必须进行预测。这可能会放大最终预测中的误差。为了避免这种情况，你必须只预测下一个时间步长。
