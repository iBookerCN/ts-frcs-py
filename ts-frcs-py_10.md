# 8 考虑季节性

本章涵盖

+   检查季节性自回归积分移动平均模型，SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*

+   分析时间序列中的季节性模式

+   使用 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型进行预测

在上一章中，我们介绍了自回归积分移动平均模型，ARIMA(*p*,*d*,*q*)，它允许我们对非平稳时间序列进行建模。现在，我们将向 ARIMA 模型添加另一层复杂性，以包括时间序列中的季节性模式，从而引出 SARIMA 模型。

*季节性自回归积分移动平均*（SARIMA）模型，或 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*，增加了一组参数，使我们能够在预测时间序列时考虑周期性模式，这并不是 ARIMA(*p*,*d*,*q*)模型总能做到的。

在本章中，我们将检查 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型，并将我们的通用建模程序调整以考虑新参数。我们还将确定如何识别时间序列中的季节性模式，并将 SARIMA 模型应用于预测季节性时间序列。具体来说，我们将应用该模型来预测航空公司的月度总旅客数。数据是从 1949 年 1 月到 1960 年 12 月记录的。该系列显示在图 8.1 中。

![](img/08-01.png)

图 8.1 从 1949 年 1 月到 1960 年 12 月航空公司的月度总旅客数。您会注意到该系列中存在明显的季节性模式，高峰交通出现在每年的中间。

在图 8.1 中，我们可以看到该系列中明显的季节性模式。航空旅客数量在每年的开始和结束时较低，而在六月、七月和八月期间急剧上升。我们的目标是预测一年内每月的航空旅客数量。对于航空公司来说，预测航空旅客数量非常重要，这样他们可以更好地定价机票并安排航班以满足特定月份的需求。

## 8.1 检查 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型

SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型在上一章的 ARIMA(*p*,*d*,*q*)模型的基础上进行了扩展，增加了季节性参数。您会注意到模型中有四个新的参数：*P*，*D*，*Q*和*m*。前三个参数与 ARIMA(*p*,*d*,*q*)模型中的含义相同，但它们是它们的季节性对应参数。为了理解这些参数的含义以及它们如何影响最终模型，我们必须首先定义*m*。

参数 *m* 代表频率。在时间序列的上下文中，频率定义为每个周期内的观测次数。周期的长度将取决于数据集。对于每年、每季度、每月或每周记录的数据，周期的长度被认为是 1 年。如果数据是按年记录的，*m* = 1，因为每年只有一个观测值。如果数据是按季度记录的，*m* = 4，因为一年中有四个季度，因此每年有四个观测值。当然，如果数据是按月记录的，*m* = 12。最后，对于每周数据，*m* = 52。表 8.1 指出了根据数据收集频率选择适当的 *m* 值。

表 8.1 根据数据选择适当的频率 *m*

| 数据收集 | 频率 *m* |
| --- | --- |
| 年度 | 1 |
| 每季度 | 4 |
| 每月 | 12 |
| 周期 | 52 |

当数据按每日或亚日收集时，有多种解释频率的方法。例如，每日数据可以具有每周的季节性。在这种情况下，频率是 *m* = 7，因为在一个完整的 1 周周期中会有七个观测值。它也可能具有年度季节性，这意味着 *m* = 365。因此，你可以看到每日和亚日数据可以有不同的周期长度，因此有不同的频率 *m*。表 8.2 提供了根据每日和亚日数据的季节周期选择适当的 *m* 值。

表 8.2 每日和亚日数据的适当频率 *m*

| 数据收集 | 频率 *m* |
| --- | --- |
| 分钟 | 小时 | 天 | 周 | 年 |
| 每日 |  |  |  | 7 | 365 |
| 每小时 |  |  | 24 | 168 | 8766 |
| 每分钟 |  | 60 | 1440 | 10080 | 525960 |
| 每秒 | 60 | 3600 | 86400 | 604800 | 31557600 |

现在你已经理解了参数 *m*，那么 *P*、*D* 和 *Q* 的含义也就变得直观了。正如之前提到的，它们是来自 ARIMA(*p*,*d*,*q*) 模型的 *p*、*d* 和 *q* 参数的季节性对应项。

季节性自回归积分移动平均（SARIMA）模型

SARIMA（季节性自回归积分移动平均）模型向 ARIMA(*p*,*d*,*q*) 模型添加了季节性参数。

它表示为 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*，其中 *P* 是季节性自回归过程（AR(*P*)）的阶数，*D* 是季节性积分阶数，*Q* 是季节性移动平均过程（MA(*Q*)）的阶数，而 *m* 是频率，或每个季节周期内的观测次数。

注意，SARIMA(*p*,*d*,*q*)(0,0,0)*[m]* 模型等同于 ARIMA(*p*,*d*,*q*) 模型。

让我们考虑一个 *m* = 12 的例子。如果 *P* = 2，这意味着我们包括两个过去值，这些值在 *m* 的倍数滞后中。因此，我们将包括 *y*[*t*–12] 和 *y*[*t*–24] 的值。

同样，如果 *D* = 1，这意味着季节差分使序列平稳。在这种情况下，季节差分将表示为方程 8.1。

*y'[t]* = *y[t]*– *y*[*t*–12]

方程 8.1

在*Q* = 2 的情况下，我们将包括过去误差项在*m*的倍数滞后中。因此，我们将包括误差项ϵ[*t*–12]和ϵ[*t*–24]。

让我们使用航空公司的总月度航空乘客数据集来分析这个问题。我们知道这是月度数据，这意味着*m* = 12。此外，我们可以看到七月和八月通常是每年航空乘客数量最高的月份，如图 8.2 中的圆形标记所示。因此，如果我们预测 1961 年的七月，那么从前几年七月的信息可能会很有用，因为我们可以直观地预期 1961 年七月的航空乘客数量将达到最高点。参数*P*、*D*、*Q*和*m*使我们能够从先前的季节周期中捕捉到这些信息，以帮助我们预测时间序列。

![图片](img/08-02.png)

图 8.2 标记了每年的七月。你可以看到七月有最多的航空乘客。因此，下一年七月也看到该年最高的航空乘客数量是有意义的。这种信息被 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型中的季节性参数*P*、*D*、*Q*和*m*所捕捉。

现在我们已经研究了 SARIMA 模型，并且你了解了它是如何扩展 ARIMA 模型的，让我们继续识别时间序列中季节性模式的存在。

## 8.2 识别时间序列中的季节性模式

直观上，我们知道在具有季节性模式的数据上应用 SARIMA 模型是有意义的。因此，确定识别时间序列中季节性的方法非常重要。

通常，绘制时间序列数据就足以观察到周期性模式。例如，查看图 8.3 中的总月度航空乘客，我们很容易识别每年重复的模式，每年六月、七月和八月记录的乘客数量较多，而每年十一月、十二月和一月的乘客数量较少。

![图片](img/08-03.png)

图 8.3 强调了月度航空乘客数量中的季节性模式。虚线垂直线将十二个月份的周期分开。我们可以清楚地看到每年中间都有一个峰值，并且每年开始和结束都有非常相似的图案。这种观察通常足以确定数据集是季节性的。

识别时间序列中季节性模式的另一种方法是使用时间序列分解，这是我们首次在第一章中使用的。时间序列分解是一种统计任务，它将时间序列分解为其三个主要组成部分：趋势成分、季节成分和残差。

趋势成分代表时间序列中的长期变化。这个成分负责时间序列随时间的增加或减少。季节成分当然是时间序列中的季节性模式。它代表在固定时间段内发生的重复波动。最后，残差或噪声表示任何无法由趋势或季节成分解释的不规则性。

时间序列分解

*时间序列分解*是一种统计任务，它将时间序列分解为其三个主要成分：趋势成分、季节成分和残差。

趋势成分代表时间序列中的长期变化。这个成分负责时间序列随时间的增加或减少。季节成分是时间序列中的周期性模式。它代表在固定时间段内发生的重复波动。最后，残差或噪声表示任何无法由趋势或季节成分解释的不规则性。

注意：本章的源代码可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH08`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH08)。

通过时间序列分解，我们可以清楚地识别和可视化时间序列的季节成分。我们可以使用`statsmodels`库中的`STL`函数分解空乘数据集，以生成图 8.4。

```
from statsmodels.tsa.seasonal import STL

decomposition = STL(df['Passengers'], period=12).fit()      ❶

fig, (ax1, ax2, ax3, ax4) = plt.subplots(nrows=4, ncols=1, sharex=True, 
➥ figsize=(10,8))                                          ❷

ax1.plot(decomposition.observed)
ax1.set_ylabel('Observed')

ax2.plot(decomposition.trend)
ax2.set_ylabel('Trend')

ax3.plot(decomposition.seasonal)
ax3.set_ylabel('Seasonal')

ax4.plot(decomposition.resid)
ax4.set_ylabel('Residuals')

plt.xticks(np.arange(0, 145, 12), np.arange(1949, 1962, 1))

fig.autofmt_xdate()
plt.tight_layout()
```

❶ 使用 STL 函数分解序列。周期等于频率 m。由于我们拥有月度数据，周期为 12。

❷ 在图中绘制每个成分。

![图片](img/08-04.png)

图 8.4 空乘数据集的分解。第一幅图显示了观测数据。第二幅图显示了趋势成分，它告诉我们空乘数量随时间增加。第三幅图显示了季节成分，我们可以清楚地看到随时间重复出现的模式。最后，最后一幅图显示了残差，这些是数据中的变化，无法由趋势或季节成分解释。

在图 8.4 中，你可以看到我们时间序列的每个成分。你会注意到趋势、季节和残差成分的图表的*y*轴与观测数据略有不同。这是因为每个图表显示了归因于该特定成分的变化幅度。这样，趋势、季节和残差成分的总和就等于顶部图表中显示的观测数据。这解释了为什么季节成分有时为负值，有时为正值，因为它在观测数据中创造了峰值和谷值。

在没有季节性模式的时间序列情况下，分解过程将在季节性成分上显示 0 处的平坦水平线。为了证明这一点，我模拟了一个线性时间序列，并使用你刚才看到的方法将其分解为其三个组成部分。结果如图 8.5 所示。

![图片](img/08-05.png)

图 8.5 为模拟线性序列的时间序列分解。顶部图显示了观测数据，你会注意到我模拟了一个完美的线性序列。第二幅图显示了趋势成分，它应该与观测数据相同，因为序列随时间线性增加。由于没有季节性模式，季节性成分在 0 处是一条平坦的水平线。在这里，残差也是 0，因为我模拟了一个完美的线性序列。

你可以看到时间序列分解如何帮助我们确定我们的数据是否具有季节性。这是一个图形方法，而不是统计测试，但它足以确定一个序列是否具有季节性，这样我们就可以应用适当的模型进行预测。实际上，没有统计测试可以用来识别时间序列中的季节性。

现在你已经知道如何识别序列中的季节性模式，我们可以继续调整通用建模程序，以包括 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型的新参数，并预测每月航空乘客数量。

## 8.3 预测每月航空乘客数量

在上一章中，我们将我们的通用建模程序调整为考虑 ARIMA 模型中的新参数 *d*，这使得我们能够预测非平稳时间序列。步骤已在图 8.6 中概述。现在我们必须再次修改它，以考虑 SARIMA 模型的新的参数 *P*，*D*，*Q* 和 *m*。

![图片](img/08-06.png)

图 8.6 为 ARIMA 模型的通用建模程序。我们现在需要调整步骤，以考虑 SARIMA 模型的参数 *P*，*D*，*Q* 和 *m*。

收集数据的第一步保持不变。然后我们仍然检查平稳性并应用转换以设置参数 *d*。然而，我们也可以进行季节性差分，使序列平稳，*D* 将等于我们应用季节性差分的最小次数。

然后我们为 *p*，*q*，*P* 和 *Q* 设置了一系列可能的值，因为 SARIMA 模型还可以包含季节性自回归和季节性移动平均过程的阶数。请注意，这两个新参数的添加将增加我们可以拟合的 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型独特组合的数量，因此这一步将需要更长的时间来完成。其余的程序保持不变，因为我们仍然需要选择具有最低 AIC 的模型，并在使用模型进行预测之前进行残差分析。建模过程的结果如图 8.7 所示。

![图片](img/08-07.png)

图 8.7 SARIMA 模型的通用建模过程。注意，我们可以将*P*、*D*和*Q*设置为 0 以获得 ARIMA(*p*,*d*,*q*)模型。

在定义了新的建模过程之后，我们现在可以预测每月航空旅客的总数。对于这个场景，我们希望预测 1 年的月航空旅客数，因此我们将 1960 年的数据作为测试集，如图 8.8 所示。

![图片](img/08-08.png)

图 8.8 航空旅客数据集的训练集和测试集划分。阴影区域表示测试期，对应于 1960 年的全年，因为我们的目标是预测一年的月航空旅客数。

基线模型将是简单的季节性预测，我们将使用 ARIMA(*p*,*d*,*q*)和 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型来验证添加季节性成分是否会提高预测效果。

### 8.3.1 使用 ARIMA(*p*,*d*,*q*)模型进行预测

我们将首先使用 ARIMA(*p*,*d*,*q*)模型对数据集进行建模。这样，我们可以比较其性能与 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*模型。

按照我们之前概述的通用建模过程，我们首先将测试平稳性。再次，我们使用 ADF 测试。

```
ad_fuller_result = adfuller(df['Passengers'])

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

这打印出 ADF 统计量为 0.82 和 p 值为 0.99。因此，我们不能拒绝零假设，并且序列不是平稳的。我们将对序列进行差分并再次测试平稳性。

```
df_diff = np.diff(df['Passengers'], n=1)     ❶

ad_fuller_result = adfuller(df_diff)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

❶ 一阶差分

这返回了 ADF 统计量为-2.83 和 p 值为 0.054。再次，我们不能拒绝零假设，并且对序列进行一次差分并没有使其平稳。因此，我们将再次差分并测试平稳性。

```
df_diff2 = np.diff(df_diff, n=1)    ❶

ad_fuller_result = adfuller(df_diff2)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

❶ 序列现在被差分两次

这返回了 ADF 统计量为-16.38 和 p 值为 2.73 × 10^(–29)。现在我们可以拒绝零假设，并且我们的序列被认为是平稳的。由于序列被差分两次以变得平稳，*d* = 2。

现在我们可以定义参数*p*和*q*的可能值的范围，并拟合所有唯一的 ARIMA(*p*,*d*,*q*)模型。我们将特别选择从 0 到 12 的范围，以便 ARIMA 模型可以回溯 12 个时间步。由于数据是按月采样的，并且我们知道它是季节性的，我们可以假设给定年份一月份的航空旅客数很可能预示着下一年一月份的航空旅客数。由于这两个点相隔 12 个时间步，我们将允许*p*和*q*的值从 0 到 12 变化，以在 ARIMA(*p*,*d*,*q*)模型中捕捉这种季节性信息。最后，由于我们正在使用 ARIMA 模型，我们将*P*、*D*和*Q*设置为 0。注意以下代码中参数`s`的使用，它与*m*等价。`statsmodels`中 SARIMA 的实现简单地使用`s`而不是*m*——它们都表示频率。

```
ps = range(0, 13, 1)                               ❶
qs = range(0, 13, 1)    
Ps = [0]                                           ❷
Qs = [0]    

d = 2                                              ❸
D = 0                                              ❹
s = 12                                             ❺

ARIMA_order_list = list(product(ps, qs, Ps, Qs))   ❻
```

❶ 允许 p 和 q 从 0 到 12 变化，以捕捉季节性信息。

❷ 将 P 和 Q 设置为 0，因为我们正在使用 ARIMA(p,d,q)模型。

❸ 将参数 d 设置为序列被差分以成为平稳状态的次数。

❹ D 设置为 0，因为我们正在使用 ARIMA(p,d,q)模型。

❺ 参数`s`等同于 m。它们都表示频率。这就是 SARIMA 模型在 statsmodels 库中的实现方式。

❻ 生成所有可能的(p,d,q)(0,0,0)组合。

你会注意到我们设置了*p*、*D*、*Q*和*m*参数，尽管我们正在使用 ARIMA 模型。这是因为我们将定义一个`optimize_SARIMA`函数，然后将在下一节中重用它。我们将*p*、*D*和*q*设置为 0，因为 SARIMA(*p*,*d*,*q*)(0,0,0)*[m]*模型等同于 ARIMA(*p*,*d*,*q*)模型。

`optimize_SARIMA`函数基于我们在上一章中定义的`optimize_ARIMA`函数。这次，我们将整合*p*和*q*的可能值，以及添加季节积分阶数*d*和频率*m*。函数如下所示。

列表 8.1 定义一个函数以选择最佳 SARIMA 模型

```
from typing import Union
from tqdm import tqdm_notebook
from statsmodels.tsa.statespace.sarimax import SARIMAX

def optimize_SARIMA(endog: Union[pd.Series, list], order_list: list, d: 
➥ int, D: int, s: int) -> pd.DataFrame:      ❶

    results = []

    for order in tqdm_notebook(order_list):   ❷
        try: 
            model = SARIMAX(
                endog, 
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

    return result_df                          ❸
```

❶ order_list 参数现在包括 p、q、P 和 Q 阶数。我们还添加了季节差分阶数 D 和频率。记住，SARIMA 模型中的频率 m 在 statsmodels 库的实现中用 s 表示。

❷ 遍历所有唯一的 SARIMA(p,d,q)(P,D,Q)[m]模型，拟合它们并存储 AIC 值。

❸ 返回按最低 AIC 值排序的 DataFrame。

函数准备好后，我们可以使用训练集启动它，以获得具有最低 AIC 值的 ARIMA 模型。尽管我们正在使用`optimize_SARIMA`函数，但我们仍然拟合 ARIMA 模型，因为我们特别将*p*、*D*和*q*设置为 0。对于训练集，我们将取所有数据点，但最后十二个，因为它们将被用于测试集。

```
train = df['Passengers'][:-12]                                       ❶

ARIMA_result_df = optimize_SARIMA(train, ARIMA_order_list, d, D, s)  ❷
ARIMA_result_df                                                      ❸
```

❶ 训练集包括所有数据点，但最后 12 个，因为最后一年数据用于测试集。

❷ 运行 optimize_SARIMA 函数。

❸ 按 AIC 值递增顺序显示排序后的 DataFrame。

这将返回一个`DataFrame`，其中具有最低 AIC 值的模型是 SARIMA(11,2,3)(0,0,0)[12]模型，它等同于 ARIMA(11,2,3)模型。正如你所见，允许*p*的阶数从 0 到 12 变化对模型有益，因为具有最低 AIC 值的模型考虑了序列的过去 11 个值，因为*p* = 11。我们将看到这是否足以捕捉序列的季节性信息，我们将在下一节比较 ARIMA 模型和 SARIMA 模型的表现。

目前，我们将专注于执行残差分析。我们可以拟合之前获得的 ARIMA(11,2,3)模型并绘制残差诊断图。

```
ARIMA_model = SARIMAX(train, order=(11,2,3), simple_differencing=False)
ARIMA_model_fit = ARIMA_model.fit(disp=False)

ARIMA_model_fit.plot_diagnostics(figsize=(10,8));
```

结果如图 8.9 所示。基于定性分析，残差接近白噪声，这意味着误差是随机的。

![图片](img/08-09.png)

图 8.9 ARIMA(11,2,3) 模型的残差诊断。在左上角的图中，残差没有趋势，其方差似乎随时间保持相对恒定，这与白噪声的行为相似。右上角的图显示了残差的分布，尽管有异常峰值，但接近正态分布。这一点进一步由左下角的 Q-Q 图证实，该图显示一条相当直的线，位于 *y* = *x* 上。最后，右下角的 correlogram 图显示在滞后 0 之后没有显著的自相关系数，这与白噪声完全一样。从这个分析来看，残差类似于白噪声。

下一步是对残差进行 Ljung-Box 测试，以确保它们是独立且不相关的。

```
from statsmodels.stats.diagnostic import acorr_ljungbox

residuals = ARIMA_model_fit.resid

lbvalue, pvalue = acorr_ljungbox(residuals, np.arange(1, 11, 1))

print(pvalue)
```

返回的 p 值都大于 0.05，除了前两个值。这意味着根据 Ljung-Box 测试，我们有 5% 的错误概率拒绝零假设，因为我们把显著性边界设定为 0.05。然而，第三个值及以后的值都大于 0.05，所以我们拒绝零假设，得出结论，残差从滞后 3 开始是不相关的。

这是一个有趣的情况，因为残差的可视化分析使我们得出结论，它们类似于白噪声，但 Ljung-Box 测试指出在滞后 1 和 2 处存在一些相关性。这意味着我们的 ARIMA 模型没有捕捉到数据中的所有信息。

在这种情况下，我们将继续使用模型，因为我们知道我们正在使用非季节性模型来模拟季节性数据。因此，Ljung-Box 测试实际上在告诉我们我们的模型并不完美，但这没关系，因为这项练习的一部分就是要比较 ARIMA 和 SARIMA 的性能，并证明在处理季节性数据时 SARIMA 是最佳选择。

如前所述，我们希望预测一年的月度航空乘客量，使用最后 12 个月的数据作为我们的测试集。基线模型是简单的季节性预测，我们只是使用 1959 年每个月的航空乘客数作为 1960 年每个月的预测。

```
test = df.iloc[-12:]                                             ❶

test['naive_seasonal'] = df['Passengers'].iloc[120:132].values   ❷
```

❶ 创建测试集。它对应于最后 12 个数据点，即 1960 年的数据。

❷ 简单的季节性预测只是将 1959 年的数据作为 1960 年的预测。

我们可以将我们的 ARIMA(11,2,3) 模型的预测结果添加到 `test DataFrame` 中。

```
ARIMA_pred = ARIMA_model_fit.get_prediction(132, 143).predicted_mean    ❶

test['ARIMA_pred'] = ARIMA_pred                                         ❷
```

❶ 获取 1960 年每个月的预测。

❷ 将预测结果添加到测试集中。

将 ARIMA 模型的预测存储在 `test` 中后，我们现在将使用 SARIMA 模型，并稍后比较两种模型的性能，以查看 SARIMA 模型在应用于季节性时间序列时是否确实比 ARIMA 模型表现更好。

### 8.3.2 使用 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]* 模型进行预测

在上一节中，我们使用 ARIMA(11,2,3) 模型来预测月度航空乘客数量。现在我们将拟合 SARIMA 模型，看看它是否比 ARIMA 模型表现更好。希望 SARIMA 模型表现更好，因为它可以捕捉季节信息，我们知道我们的数据集表现出明显的季节性，如图 8.10 所示。

![图片](img/08-10.png)

图 8.10 从 1949 年 1 月到 1960 年 12 月的航空公司月度总乘客数。你可以看到序列中有一个明显的季节性模式，年中交通流量达到峰值。

按照我们的一般建模过程（图 8.11）的步骤，我们首先检查平稳性并应用所需的转换。

```
ad_fuller_result = adfuller(df['Passengers'])

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

![图片](img/08-11.png)

图 8.11 SARIMA 模型的一般建模过程

对数据集进行的 ADF 测试返回 ADF 统计量为 0.82 和 p 值为 0.99。因此，我们不能拒绝零假设，序列是非平稳的。我们可以应用一阶差分并测试平稳性。

```
df_diff = np.diff(df['Passengers'], n=1)

ad_fuller_result = adfuller(df_diff)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

这返回 ADF 统计量为 –2.83 和 p 值为 0.054。由于 p 值大于 0.05，我们不能拒绝零假设，序列仍然是非平稳的。因此，让我们应用季节差分并测试平稳性。

```
df_diff_seasonal_diff = np.diff(df_diff, n=12)     ❶

ad_fuller_result = adfuller(df_diff_seasonal_diff)

print(f'ADF Statistic: {ad_fuller_result[0]}')
print(f'p-value: {ad_fuller_result[1]}')
```

❶ 季节差分。由于我们拥有月度数据，m = 12，因此季节差分是两个相隔 12 个时间步长的值的差。

这返回 ADF 统计量为 –17.63 和 p 值为 3.82 × 10^(–30)。由于 ADF 统计量大且为负，且 p 值小于 0.05，我们可以拒绝零假设，并将转换后的序列视为平稳的。因此，我们进行了一轮差分，意味着 *d* = 1，以及一轮季节差分，意味着 *D* = 1。

在完成这一步后，我们现在可以定义 *p*、*q*、*P* 和 *Q* 的可能值范围，为每个独特的 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]* 模型进行拟合，并选择具有最低 AIC 的模型。

```
ps = range(0, 4, 1)                                                     ❶
qs = range(0, 4, 1)
Ps = range(0, 4, 1)
Qs = range(0, 4, 1)

SARIMA_order_list = list(product(ps, qs, Ps, Qs))                       ❷

train = df['Passengers'][:-12]                                          ❸

d = 1
D = 1
s = 12

SARIMA_result_df = optimize_SARIMA(train, SARIMA_order_list, d, D, s)   ❹
SARIMA_result_df                                                        ❺
```

❶ 我们尝试 p、q、P 和 Q 的值分别为 [0,1,2,3]。

❷ 生成唯一组合的阶数。

❸ 训练集包括所有数据，除了最后 12 个数据点，这些数据点用于测试集。

❹ 在训练集上拟合所有 SARIMA 模型。

❺ 显示结果。

一旦函数运行完成，我们发现 SARIMA(2,1,1)(1,1,2)[12] 模型具有最低的 AIC，其值为 892.24。我们可以在训练集上再次拟合此模型以进行残差分析。

我们首先将在图 8.12 中绘制残差的诊断图。

```
SARIMA_model = SARIMAX(train, order=(2,1,1), seasonal_order=(1,1,2,12), 
➥ simple_differencing=False)
SARIMA_model_fit = SARIMA_model.fit(disp=False)

SARIMA_model_fit.plot_diagnostics(figsize=(10,8));
```

![图片](img/08-12.png)

图 8.12 SARIMA(2,1,1)(1,1,2)[12]模型的残差诊断。左上角的图显示残差没有表现出趋势或方差的变化。右上角的图显示残差的分布非常接近正态分布。这一点进一步由左下角的 Q-Q 图支持，该图显示了一条相当直的线，位于 *y* = *x* 上。最后，右下角的 correlogram 在滞后 0 之后没有显示显著的系数。因此，所有这些都指向一个结论，即残差类似于白噪声。

结果显示，我们的残差完全随机，这正是我们在一个好的模型中寻找的。

确定我们是否可以使用此模型进行预测的最终测试是 Ljung-Box 测试。

```
from statsmodels.stats.diagnostic import acorr_ljungbox

residuals = SARIMA_model_fit.resid

lbvalue, pvalue = acorr_ljungbox(residuals, np.arange(1, 11, 1))

print(pvalue)
```

返回的 p 值都大于 0.05。因此，我们不拒绝零假设，我们得出结论，残差是独立且不相关的，就像白噪声一样。

我们模型已经通过了残差分析的所有的测试，我们准备用它来进行预测。再次，我们将预测 1960 年的月度航空旅客数量，并将预测值与测试集中的观测值进行比较。

```
SARIMA_pred = SARIMA_model_fit.get_prediction(132, 143).predicted_mean   ❶

test['SARIMA_pred'] = SARIMA_pred
```

❶ 预测 1960 年的月度航空旅客数量。

现在我们有了结果，我们可以比较每个模型的性能，并确定我们问题的最佳预测方法。

### 8.3.3 比较每种预测方法的性能

我们现在可以比较每种预测方法的性能：简单的季节性预测、ARIMA 模型和 SARIMA 模型。我们将使用平均绝对百分比误差（MAPE）来评估每个模型。

我们可以先可视化预测值与测试集中观测值的对比。

```
fig, ax = plt.subplots()

ax.plot(df['Month'], df['Passengers'])
ax.plot(test['Passengers'], 'b-', label='actual')
ax.plot(test['naive_seasonal'], 'r:', label='naive seasonal')
ax.plot(test['ARIMA_pred'], 'k--', label='ARIMA(11,2,3)')
ax.plot(test['SARIMA_pred'], 'g-.', label='SARIMA(2,1,1)(1,1,2,12)')

ax.set_xlabel('Date')
ax.set_ylabel('Number of air passengers')
ax.axvspan(132, 143, color='#808080', alpha=0.2)

ax.legend(loc=2)

plt.xticks(np.arange(0, 145, 12), np.arange(1949, 1962, 1))
ax.set_xlim(120, 143)      ❶

fig.autofmt_xdate()
plt.tight_layout()
```

❶ 放大测试集

图 8.13 显示了该图。ARIMA 和 SARIMA 模型的线条几乎与观测数据重合，这意味着预测值非常接近观测数据。

![](img/08-13.png)

图 8.13 月度航空旅客数量的预测。阴影区域表示测试集。您可以看到，来自 ARIMA 和 SARIMA 模型的曲线几乎掩盖了观测数据，这是良好预测的标志。

我们可以测量每个模型的 MAPE 并显示在条形图中，如图 8.14 所示。

```
def mape(y_true, y_pred):                                               ❶
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

mape_naive_seasonal = mape(test['Passengers'], test['naive_seasonal'])  ❷
mape_ARIMA = mape(test['Passengers'], test['ARIMA_pred'])
mape_SARIMA = mape(test['Passengers'], test['SARIMA_pred'])

fig, ax = plt.subplots()                                                ❸

x = ['naive seasonal', 'ARIMA(11,2,3)', 'SARIMA(2,1,1)(1,1,2,12)']
y = [mape_naive_seasonal, mape_ARIMA, mape_SARIMA]

ax.bar(x, y, width=0.4)
ax.set_xlabel('Models')
ax.set_ylabel('MAPE (%)')
ax.set_ylim(0, 15)

for index, value in enumerate(y):                                       ❹
    plt.text(x=index, y=value + 1, s=str(round(value,2)), ha='center')

plt.tight_layout()
```

❶ 定义一个计算 MAPE 的函数。

❷ 计算每种预测方法的 MAPE。

❸ 在条形图上绘制 MAPE。

❹ 在条形图中以文本形式显示 MAPE。

![](img/08-14.png)

图 8.14 所有预测方法的 MAPE。您可以看到，表现最好的模型是 SARIMA 模型，因为它的 MAPE 是所有方法中最低的。

在图 8.14 中，你可以看到我们的基线实现了 9.99% 的 MAPE。ARIMA 模型产生了 3.85% 的 MAPE 的预测，而 SARIMA 模型获得了 2.85% 的 MAPE。MAPE 越接近 0，表明预测越好，因此 SARIMA 模型是这种情况下的最佳性能方法。这是有道理的，因为我们的数据集具有明显的季节性，而 SARIMA 模型正是为了利用时间序列的季节性属性来进行预测。

## 8.4 下一步

在本章中，我们介绍了 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]* 模型，该模型允许我们模拟非平稳季节性时间序列。

参数 *P*、*D*、*Q* 和 *m* 的添加使我们能够将时间序列的季节性属性包含在模型中，并使用它们来生成预测。在这里，*P* 是季节性自回归过程的阶数，*D* 是季节性积分的阶数，*Q* 是季节性移动平均过程的阶数，而 *m* 是数据的频率。

我们探讨了如何首先使用时间序列分解来检测季节性模式，并且我们调整了我们的通用建模程序，以测试 *P* 和 *Q* 的值。

在第四章到第八章中，我们逐渐构建了一个更通用和复杂的模型，从 MA(*q*) 和 AR(*p*) 模型开始，将它们结合成 ARMA(*p*,*q*) 模型，这引导我们到 ARIMA(*p*,*d*,*q*) 模型，最终到 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]* 模型。这些模型只考虑时间序列本身的值。然而，外部变量也是我们时间序列的预测因素是有道理的。例如，如果我们希望模拟一个国家随时间推移的总支出，查看利率或债务水平可能是预测性的。我们如何在模型中包含这些外部变量？

这引导我们到 *SARIMAX* 模型。注意 *X* 的添加，它代表 *外生变量*。这个模型将结合我们迄今为止所学的一切，并通过添加外部变量的影响来进一步扩展它，以预测我们的目标。这将是下一章的主题。

## 8.5 练习

利用这个练习，花时间实验 SARIMA 模型。完整的解决方案在 GitHub 上：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH08`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH08)。

### 8.5.1 在 Johnson & Johnson 数据集上应用 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]* 模型

在第七章中，我们将 ARIMA(*p*,*d*,*q*) 模型应用于 Johnson & Johnson 数据集，以预测一年内的季度 EPS。现在使用 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]* 模型对同一数据集进行操作，并将其性能与 ARIMA 模型进行比较。

1.  使用时间序列分解来识别周期性模式的存在。

1.  使用 `optimize_SARIMA` 函数并选择具有最低 AIC 的模型。

1.  执行残差分析。

1.  预测过去一年的 EPS，并使用 MAPE 来衡量其性能。它更好吗？

## 摘要

+   季节性自回归积分滑动平均模型，表示为 SARIMA(*p*,*d*,*q*)(*P*,*D*,*Q*)*[m]*，为 ARIMA(*p*,*d*,*q*)模型添加季节性属性。

+   *P*是季节性自回归过程的阶数，*D*是季节性积分的阶数，*Q*是季节性移动平均过程的阶数，而*m*是数据的频率。

+   频率*m*对应于一个周期内的观测次数。如果数据每月收集一次，则*m* = 12。如果数据每季度收集一次，则*m* = 4。

+   时间序列分解可以用来识别时间序列中的季节性模式。
