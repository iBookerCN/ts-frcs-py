# 10 多个时间序列的预测

本章涵盖

+   检查 VAR 模型

+   探索格兰杰因果检验以验证 VAR 模型的使用

+   使用 VAR 模型进行多个时间序列的预测

在上一章中，你看到了如何使用 SARIMAX 模型来包括外生变量对时间序列的影响。在 SARIMAX 模型中，关系是单向的：我们假设外生变量只对目标变量有影响。

然而，可能存在两个时间序列之间存在双向关系的情况，这意味着时间序列 t1 是时间序列 t2 的预测因子，同时时间序列 t2 也是时间序列 t1 的预测因子。在这种情况下，拥有一个能够考虑这种双向关系并同时对两个时间序列进行预测的模型将非常有用。

这将我们引向向量自回归（VAR）模型。这个特定的模型允许我们捕捉多个时间序列随时间变化之间的关系。反过来，这使我们能够同时对多个时间序列进行预测，从而执行多元预测。

在本章中，我们将使用与第九章相同的美国宏观经济数据集。这次我们将探索实际可支配收入与实际消费之间的关系，如图 10.1 所示。

![图片](img/10-01.png)

图 10.1 1959 年至 2009 年美国实际可支配收入（`realdpi`）和实际消费（`realcons`）。数据按季度收集，并以千美元为单位表示。这两个序列在时间上的形状和趋势相似。

实际消费表示人们花费的金额，而实际可支配收入则代表可用于支出的金额。因此，一个更高的可支配收入可能预示着更高的消费。反之亦然，更高的消费意味着有更多的收入可用于支出。这种双向关系可以通过向量自回归（VAR）模型来捕捉。

在本章中，我们将首先详细探讨向量自回归（VAR）模型。然后，我们将介绍格兰杰因果检验，这有助于我们验证两个时间序列相互影响的假设。最后，我们将应用 VAR 模型对实际消费和实际可支配收入进行预测。

## 10.1 检查 VAR 模型

向量自回归（VAR）模型捕捉了多个时间序列随时间变化之间的关系。在这个模型中，每个时间序列都会对其他时间序列产生影响，这与 SARIMAX 模型不同，在 SARIMAX 模型中，外生变量对目标变量有影响，但反之则不然。回想第九章，我们使用了变量 `realcons`、`realinv`、`realgovt`、`realdpi`、`cpi`、`m1` 和 `tbilrate` 作为 `realgdp` 的预测因子，但我们没有考虑 `realgdp` 如何影响这些变量。这就是为什么我们在那种情况下使用了 SARIMAX 模型。

你可能已经注意到了 *自回归* 的回归，这让我们回到了第五章的 AR(*p*) 模型。这是一个很好的直觉，因为 VAR 模型可以看作是 AR(*p*) 模型的一种推广，允许预测多个时间序列。因此，我们也可以将 VAR 模型表示为 VAR(*p*)，其中 *p* 是阶数，其含义与 AR(*p*) 模型相同。

回想一下，AR(*p*) 将时间序列的值表示为常数 C、当前误差项 *ϵ[*t*]*（它也是白噪声）以及时间序列的过去值 *y*[*t*–*p*] 的线性组合。过去值对当前值的影响程度用 ϕ[p] 表示，它代表 AR(*p*) 模型的系数，如方程式 10.1 所示。

*y[t]* = C + ϕ[1]*y*[*t*–1] + ϕ[2]*y*[*t*–2] +⋅⋅⋅+ ϕ*[p]y*[*t*–*p*] + *ϵ[*t*]*

方程式 10.1

我们可以将方程式 10.1 扩展以允许模拟多个时间序列，其中每个时间序列都会影响其他时间序列。

为了简化，让我们考虑一个由两个时间序列组成的时间序列系统，分别表示为 *y*[1 ,*t*] 和 *y*[2 ,*t*]，并且阶数为 1，这意味着 *p* = 1。然后，使用矩阵表示法，VAR(1) 模型可以表示为方程式 10.2。

![方程式 10-2](img/10-01-Equation-10-2.png)

方程式 10.2

进行矩阵乘法后，*y*[1 ,*t*] 的数学表达式显示在方程式 10.3 中，而 *y*[2 ,*t*] 的表达式显示在方程式 10.4 中。

*y*[1 ,*t*] = C[1] + ϕ[1,1]*y*[1,][*t*–1] + ϕ[1,2]*y*[2,][*t*–1] + ϵ[1 ,*t*]

方程式 10.3

*y*[2 ,*t*] = C[2] + ϕ[2,1]*y*[1,][*t*–1] + ϕ[2,2]*y*[2,][*t*–1] + ϵ[2 ,*t*]

方程式 10.4

在方程式 10.3 中，你会注意到 *y*[1 ,*t*] 的表达式包括了 *y*[2 ,*t*] 的过去值。同样，在方程式 10.4 中，*y*[2 ,*t*] 的表达式包括了 *y*[1 ,*t*] 的过去值。因此，你可以看到 VAR 模型如何捕捉每个序列对其他序列的影响。

我们可以将方程式 10.3 扩展以表达一个考虑 *p* 个滞后值的通用向量自回归（VAR）模型，从而得到方程式 10.5。请注意，上标不代表指数，而是用于索引。为了简化，我们再次只考虑两个时间序列。

![方程式 10-5](img/10-01-Equation-10-5.png)

方程式 10.5

与 AR(*p*) 模型一样，VAR(*p*) 模型要求每个时间序列都是平稳的。

向量自回归模型

向量自回归模型 VAR(*p*) 模拟两个或更多时间序列之间的关系。在这个模型中，每个时间序列都会影响其他时间序列。这意味着一个时间序列的过去值会影响另一个时间序列，反之亦然。

VAR(*p*) 模型可以看作是 AR(*p*) 模型的一种推广，允许模拟多个时间序列。就像在 AR(*p*) 模型中一样，VAR(*p*) 模型的阶数 *p* 决定了多少个滞后值会影响一个时间序列的当前值。然而，在这个模型中，我们还包含了其他时间序列的滞后值。

对于两个时间序列，VAR(*p*)模型的一般方程是常数向量、两个时间序列的过去值和误差项向量的线性组合：

![](img/10-01-Equation-10-5.png)

注意，时间序列必须是平稳的才能应用 VAR 模型。

您已经看到了 VAR(p)模型是如何用数学表达式表示的，每个表达式中都包含了滞后值，如方程 10.3 和 10.4 所示。这应该让您对每个序列如何影响其他序列有一个概念。VAR(*p*)模型只有在两个序列都对预测对方有用时才是有效的。仅仅观察序列随时间的变化形状是不够支持该假设的。相反，我们必须应用*格兰杰因果*检验，这是一种统计假设检验，用于确定一个时间序列是否可以预测另一个。只有在这个检验成功之后，我们才能将 VAR 模型应用于预测。这是使用 VAR 模型时建模过程中的一个重要步骤。

## 10.2 设计 VAR(p)模型的建模过程

VAR(*p*)模型需要我们对之前使用的建模过程进行略微修改。最显著的修改是增加了格兰杰因果检验，因为 VAR 模型假设两个时间序列的过去值对另一个时间序列具有显著的预测性。

VAR(*p*)模型的完整建模过程如图 10.2 所示。如您所见，VAR(*p*)模型的建模过程与我们自 ARMA(*p*,*q*)模型引入以来一直使用的建模过程非常相似。

![](img/10-02.png)

图 10.2 VAR(*p*)模型的建模过程。它与我们自 ARMA(*p*, *q*)模型引入以来一直使用的建模过程非常相似，但这次我们正在拟合不同的 VAR(*p*)模型，并选择具有最低 AIC 的模型。然后我们运行格兰杰因果检验。如果检验失败，VAR(*p*)模型无效，我们将不会继续该过程。另一方面，如果检验通过，我们进行残差分析。如果残差类似于白噪声，则 VAR(*p*)模型可用于预测。

这里的主要区别在于我们只为阶数*p*列出值，因为我们正在对数据拟合不同的 VAR(*p*)模型。然后，一旦选择了具有最低 AIC 的模型，我们就进行格兰杰因果检验。这个检验确定一个时间序列的过去值在预测另一个时间序列时是否具有统计显著性。测试这种关系很重要，因为 VAR(*p*)模型使用一个时间序列的过去值来预测另一个。

如果格兰杰因果检验失败，我们不能说一个时间序列的过去值可以预测另一个时间序列。在这种情况下，VAR(*p*)模型变得无效，我们必须转而使用 SARIMAX 模型的变体来预测时间序列。另一方面，如果格兰杰因果检验通过，我们可以继续进行残差分析。正如之前所述，如果残差接近白噪声，我们可以使用选定的 VAR(*p*)模型进行预测。

在我们继续应用这种建模程序之前，花些时间更详细地探讨格兰杰因果检验是值得的。

### 10.2.1 探索格兰杰因果检验

如前节所示，VAR(*p*)模型假设每个时间序列都会影响另一个。因此，测试这种关系是否存在非常重要。否则，我们就会假设一个不存在的关系，这会在模型中引入错误，并使我们的预测无效且不可靠。

因此，我们使用格兰杰因果检验。这是一种统计检验，帮助我们确定时间序列*y*[2,*t*]的过去值是否可以帮助预测时间序列*y*[1,*t*]。如果是这样，那么我们说*y*[2,*t*] *格兰杰-引起* *y*[1,*t*]。

注意，格兰杰因果检验仅限于预测因果性，因为我们只确定一个时间序列的过去值在预测另一个时间序列时是否具有统计显著性。此外，该测试要求两个时间序列都是平稳的，以便结果有效。另外，格兰杰因果检验只测试单向因果关系；我们必须重复测试以验证*y*[1,*t*]也格兰杰-引起*y*[2,*t*]，以便 VAR 模型有效。否则，我们必须求助于 SARIMAX 模型并分别预测每个时间序列。

该检验的零假设是*y*[2,*t*]不格兰杰-引起*y*[1,*t*]。同样，我们将使用 p 值和临界值 0.05 来确定是否拒绝零假设。在格兰杰因果检验返回的 p 值小于 0.05 的情况下，我们可以拒绝零假设，并说*y*[2,*t*]格兰杰-引起*y*[1,*t*]。

你看到，在选择了 VAR(*p*)模型之后，才进行格兰杰因果检验。这是因为测试需要我们指定要包含在测试中的滞后数，这相当于模型的阶数。例如，如果选定的 VAR(*p*)模型是 3 阶的，格兰杰因果检验将确定一个时间序列的过去三个值在预测另一个时间序列时是否具有统计显著性。

`statsmodels`库方便地包含了格兰杰因果检验，我们将在下一节中应用它，当我们预测实际消费和实际可支配收入时。

## 10.3 预测实际可支配收入和实际消费

在检查了 VAR(*p*)模型并为其设计了建模程序后，我们现在准备将其应用于预测美国实际可支配收入和实际消费。我们将使用与上一章相同的数据库，其中包含 1959 年至 2009 年的宏观经济数据。

注意：本章的源代码可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH10`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH10)。

```
macro_econ_data = sm.datasets.macrodata.load_pandas().data
macro_econ_data
```

现在，我们可以绘制我们感兴趣的两个变量，即实际可支配收入，在数据集中表示为`realdpi`，和实际消费，表示为`realcons`。结果如图 10.3 所示。

```
fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(10,8))

ax1.plot(macro_econ_data['realdpi'])
ax1.set_xlabel('Date')
ax1.set_ylabel('Real disposable income (k$)')
ax1.set_title('realdpi')
ax1.spines['top'].set_alpha(0)

ax2.plot(macro_econ_data['realcons'])
ax2.set_xlabel('Date')
ax2.set_ylabel('Real consumption (k$)')
ax2.set_title('realcons')
ax2.spines['top'].set_alpha(0)

plt.xticks(np.arange(0, 208, 16), np.arange(1959, 2010, 4))

fig.autofmt_xdate()
plt.tight_layout()
```

在图 10.3 中，你可以看到两条曲线在时间上具有非常相似的形状，这直观地使它们成为 VAR(*p*)模型的良好候选者。认为随着可支配收入的增加，消费很可能会增加，就像高消费可能是高可支配收入的一个标志一样，这是合理的。当然，这个假设将在建模过程的后期通过 Granger 因果检验来测试。

我们已经收集了数据，所以现在我们必须确定时间序列是否平稳。在图 10.3 中，它们都表现出随时间推移的正向趋势，这意味着它们是非平稳的。尽管如此，我们将应用增强迪基-富勒(ADF)检验以确保。

```
ad_fuller_result_1 = adfuller(macro_econ_data['realdpi'])
print('realdpi')                                           ❶
print(f'ADF Statistic: {ad_fuller_result_1[0]}')
print(f'p-value: {ad_fuller_result_1[1]}')

print('\n---------------------\n')

ad_fuller_result_2 = adfuller(macro_econ_data['realcons'])

print('realcons')                                          ❷
print(f'ADF Statistic: {ad_fuller_result_2[0]}')
print(f'p-value: {ad_fuller_result_2[1]}')
```

❶ 对`realdpi`进行 ADF 检验

❷ 对`realcons`进行 ADF 检验。请注意，在它们被用于 VAR(p)模型之前，这两个时间序列都必须是平稳的。

![图片](img/10-03.png)

图 10.3 展示了 1959 年至 2009 年美国实际可支配收入和实际消费。数据按季度收集，并以千美元为单位表示。你可以看到，两条曲线在时间上具有相似的形状。

对于这两个变量，ADF 检验输出一个 p 值为 1.0。因此，我们不能拒绝零假设，我们得出结论，正如预期的那样，两个时间序列都不是平稳的。

我们将应用转换使它们平稳。具体来说，我们将对两个序列进行差分，并再次进行平稳性检验。

```
ad_fuller_result_1 = adfuller(macro_econ_data['realdpi'].diff()[1:])   ❶

print('realdpi')
print(f'ADF Statistic: {ad_fuller_result_1[0]}')
print(f'p-value: {ad_fuller_result_1[1]}')

print('\n---------------------\n')

ad_fuller_result_2 = adfuller(macro_econ_data['realcons'].diff()[1:])  ❷

print('realcons')
print(f'ADF Statistic: {ad_fuller_result_2[0]}')
print(f'p-value: {ad_fuller_result_2[1]}')
```

❶ 对`realdpi`进行一阶差分

❷ 对`realcons`进行一阶差分

对`realdpi`进行的 ADF 检验返回一个 p 值为 1.45 × 10^(–14)，而对`realcons`进行的 ADF 检验返回一个 p 值为 0.0006。在这两种情况下，p 值都小于 0.05。因此，我们拒绝零假设，并得出结论，两个时间序列都是平稳的。如前所述，VAR(*p*)模型要求时间序列是平稳的。因此，我们可以使用转换后的序列进行建模，并且我们需要对预测进行积分，以将它们恢复到原始尺度。

我们现在处于拟合多个 VAR(*p*) 模型以选择具有最小赤池信息准则 (AIC) 的模型的步骤。我们将编写一个名为 `optimize_VAR` 的函数，用于在阶数 *p* 变化的同时拟合多个 VAR(*p*) 模型。此函数将返回一个按 AIC 升序排列的有序 `DataFrame`。此函数如下所示。

列表 10.1 函数用于拟合多个 VAR(*p*) 模型并选择具有最低 AIC 的模型

```
from typing import Union
from tqdm import tqdm_notebook
from statsmodels.tsa.statespace.varmax import VARMAX

def optimize_VAR(endog: Union[pd.Series, list]) -> pd.DataFrame:

    results = []

    for i in tqdm_notebook(range(15)):     ❶
        try:
            model = VARMAX(endog, order=(i, 0)).fit(dips=False)
        except:
            continue

        aic = model.aic
        results.append([i, aic])

    result_df = pd.DataFrame(results)
    result_df.columns = ['p', 'AIC']

    result_df = result_df.sort_values(by='AIC', 
➥ ascending=True).reset_index(drop=True)

    return result_df
```

❶ 将阶数 p 从 0 变化到 14。

我们现在可以使用此函数来选择使 AIC 最小的阶数 *p*。

首先，我们必须定义训练集和测试集。在这种情况下，我们将使用 80% 的数据进行训练，20% 的数据进行测试。这意味着最后 40 个数据点将用于测试，其余的用于训练。记住，VAR(*p*) 模型要求两个序列都必须是平稳的。因此，我们将基于差分数据集进行分割，并将差分训练集输入到 `optimize_VAR` 函数中。

```
endog = macro_econ_data[['realdpi', 'realcons']]                    ❶

endog_diff = macro_econ_data[['realdpi', 'realcons']].diff()[1:]    ❷

train = endog_diff[:162]                                            ❸
test = endog_diff[162:]                                             ❹

result_df = optimize_VAR(train)                                     ❺
result_df
```

❶ 仅选择 realdpi 和 realcons，因为它们是此情况下唯一两个感兴趣的变量。

❷ 由于 ADF 测试表明一阶差分使它们平稳，因此对两个序列进行差分。

❸ 前面的 162 个数据点用于训练。这大约是数据集的 80%。

❹ 最后 40 个数据点用于测试集。这大约是数据集的 20%。

❺ 使用存储在 train 中的差分数据运行 `optimize_VAR` 函数。这是 VAR(p) 模型所必需的。

运行该函数返回一个 `DataFrame`，我们可以看到 *p* = 3 具有所有中最小的 AIC 值。因此，所选模型是 VAR(3) 模型，这意味着每个时间序列的过去三个值用于预测其他时间序列。

在建模过程之后，我们现在必须使用格兰杰因果检验。记住，VAR 模型假设 `realcons` 的过去值对预测 `realdpi` 有用，而 `realdpi` 的过去值对预测 `realcons` 也有用。这种关系必须经过检验。如果格兰杰因果检验返回的 p 值大于 0.05，我们不能拒绝零假设，这意味着变量之间没有格兰杰因果关系，模型无效。另一方面，如果 p 值小于 0.05，我们将能够拒绝零假设，从而验证 VAR(3) 模型，这意味着我们可以继续建模过程。

我们将使用 `statsmodels` 库中的 `grangercausalitytests` 函数对两个变量都进行格兰杰因果检验。记住，对于格兰杰因果检验，序列必须是平稳的，这就是为什么它们在传递给函数时进行了差分。此外，我们指定了测试的滞后数，在此情况下为 3，因为模型选择步骤返回 *p* = 3。

```
print('realcons Granger-causes realdpi?\n')
print('------------------')
granger_1 = grangercausalitytests(macro_econ_data[['realdpi', 
➥ 'realcons']].diff()[1:], [3])                              ❶

print('\nrealdpi Granger-causes realcons?\n')
print('------------------')
granger_2 = grangercausalitytests(macro_econ_data[['realcons', 
➥ 'realdpi']].diff()[1:], [3])                               ❷
```

❶ 函数测试第二个变量是否是第一个变量的格兰杰原因。因此，我们测试`realcons`是否是`realdpi`的格兰杰原因。然后我们传递一个包含滞后数的列表，在我们的例子中是 3。请注意，这些序列被差分以使它们平稳。

❷ 这里我们测试`realdpi`是否是`realcons`的格兰杰原因。

对两个变量进行格兰杰因果检验，两种情况下都返回了小于 0.05 的 p 值。因此，我们可以拒绝零假设，并得出结论，`realdpi`是`realcons`的格兰杰原因，`realcons`也是`realdpi`的格兰杰原因。因此，我们的 VAR(3)模型是有效的。如果其中一个变量不是另一个变量的格兰杰原因，VAR(*p*)模型就变得无效，不能使用。在这种情况下，我们必须使用 SARIMAX 模型并分别预测每个时间序列。

我们现在可以继续进行残差分析。为此，我们首先在我们的训练集上拟合 VAR(3)模型。

```
best_model = VARMAX(train, order=(3,0))
best_model_fit = best_model.fit(disp=False)
```

然后，我们可以使用`plot_diagnostics`函数来绘制残差的直方图、Q-Q 图和自相关图。然而，在这里我们必须研究两个变量的残差，因为我们正在对`realdpi`和`realcons`进行建模。

首先让我们关注`realdpi`的残差。

```
best_model_fit.plot_diagnostics(figsize=(10,8), variable=0);     ❶
```

❶ 通过传递变量=0 指定我们想要`realdpi`残差的图，因为它是被传递给 VAR 模型的第一变量。

图 10.4 的输出显示，残差接近白噪声。

现在我们可以继续分析`realcons`的残差。

```
best_model_fit.plot_diagnostics(figsize=(10,8), variable=1);     ❶
```

❶ 通过传递变量=1 指定我们想要`realcons`残差的图，因为它是在模型中传递的第二变量。

![](img/10-04.png)

图 10.4 `realdpi`的残差分析。标准化残差似乎没有趋势且方差恒定，这与白噪声相符。直方图也紧密地类似于正态分布的形状。这一点进一步得到了 Q-Q 图的支持，该图显示了一条相当直的线，位于*y* = *x*上，尽管在两端我们可以看到一些弯曲。最后，自相关图显示除了滞后 5 之外没有显著的系数。然而，这很可能是由于偶然，因为没有先前的显著系数。因此，我们可以得出结论，残差接近白噪声。

图 10.5 的输出显示，`realcons`的残差非常接近白噪声。

![](img/10-05.png)

图 10.5 `realcons`的残差分析。左上角的图显示了随时间变化的残差，你可以看到没有趋势且方差恒定，这与白噪声的行为相符。右上角的分布非常接近正态分布。这一点进一步得到了左下角的 Q-Q 图的支持，该图显示了一条相当直的线，位于*y* = *x*上。最后，右下角的自相关图显示在滞后 0 之后没有显著的自相关系数。因此，残差接近白噪声。

一旦完成定性分析，我们就可以继续使用 Ljung-Box 测试进行定量分析。回想一下，Ljung-Box 测试的零假设是残差是独立且不相关的。因此，为了使残差表现得像白噪声，测试必须返回大于 0.05 的 p 值，在这种情况下，我们不拒绝零假设。

测试必须应用于`realdpi`和`realcons`：

```
realgdp_residuals = best_model_fit.resid['realdpi']

lbvalue, pvalue = acorr_ljungbox(realgdp_residuals, np.arange(1, 11, 1))

print(pvalue)
```

对`realdpi`的残差进行 Ljung-Box 测试返回的 p 值都大于 0.05。因此，我们不拒绝零假设，这意味着残差是不相关且独立的，就像白噪声一样。

```
realcons_residuals = best_model_fit.resid['realcons']

lbvalue, pvalue = acorr_ljungbox(realcons_residuals, np.arange(1, 11, 1))

print(pvalue)
```

接下来，我们将对`realcons`的残差进行测试。这个测试返回的 p 值都大于 0.05。同样，我们不拒绝零假设，这意味着残差是不相关且独立的，就像白噪声一样。

由于模型通过了残差分析的定性和定量两个方面，我们可以继续使用 VAR(3)模型预测`realcons`和`realdpi`。我们将比较 VAR(3)模型与一个简单地预测最后一个观测值的基线。我们将预测四个步骤到未来，这相当于预测一个完整的年份，因为数据是按季度采样的。因此，我们将在整个测试集的长度上执行四个步骤的滚动预测。

为了做到这一点，我们将使用我们在过去几章中多次定义的`rolling_forecast`函数。这次，我们将对 VAR(3)模型进行一些轻微的修改。它需要输出`realdpi`和`realcons`的预测结果，因此我们必须返回包含预测的两个列表。下面的列表显示了`rolling_forecast`函数的代码。

列表 10.2  测试集上的滚动预测函数

```
def rolling_forecast(df: pd.DataFrame, train_len: int, horizon: int, 
➥ window: int, method: str) -> list:

    total_len = train_len + horizon
    end_idx = train_len

    if method == 'VAR':

        realdpi_pred_VAR = []                                    ❶
        realcons_pred_VAR = []

        for i in range(train_len, total_len, window):
            model = VARMAX(df[:i], order=(3,0))
            res = model.fit(disp=False)
            predictions = res.get_prediction(0, i + window - 1)

            oos_pred_realdpi = predictions.predicted_mean.iloc[-
➥ window:]['realdpi']                                           ❷
            oos_pred_realcons = predictions.predicted_mean.iloc[-
➥ window:]['realcons']                                          ❸

            realdpi_pred_VAR.extend(oos_pred_realdpi)            ❹
            realcons_pred_VAR.extend(oos_pred_realcons)

        return realdpi_pred_VAR, realcons_pred_VAR               ❺

    elif method == 'last':                                       ❻
        realdpi_pred_last = []
        realcons_pred_last = []

        for i in range(train_len, total_len, window):

            realdpi_last = df[:i].iloc[-1]['realdpi']
            realcons_last = df[:i].iloc[-1]['realcons']

            realdpi_pred_last.extend(realdpi_last for _ in range(window))
            realcons_pred_last.extend(realcons_last for _ in range(window))

        return realdpi_pred_last, realcons_pred_last
```

❶ 初始化两个空列表来保存`realdpi`和`realcons`的预测结果。

❷ 提取`realdpi`的预测结果。

❸ 提取`realcons`的预测结果。

❹ 将新预测结果扩展到每个变量的列表中。

❺ 返回包含`realdpi`和`realcons`预测的两个列表。

❻ 对于基线，我们也将使用两个列表来保存每个变量的预测结果，并在最后返回它们。

我们现在可以使用这个函数来使用 VAR(3)模型生成`realdpi`和`realcons`的预测结果。

```
TRAIN_LEN = len(train)
HORIZON = len(test)
WINDOW = 4                ❶

realdpi_pred_VAR, realcons_pred_VAR = rolling_forecast(endog_diff, 
➥ TRAIN_LEN, HORIZON, WINDOW, 'VAR')
```

❶ 窗口大小为 4，因为我们想一次预测四个时间步，这相当于 1 年。

回想一下，VAR(3)模型要求序列是平稳的，这意味着我们已经对预测进行了转换。然后我们必须使用累积和来整合它们，以便将它们恢复到数据的原始尺度。

```
test = endog[163:]

test['realdpi_pred_VAR'] = pd.Series()
test['realdpi_pred_VAR'] = endog.iloc[162]['realdpi'] + 
➥ np.cumsum(realdpi_pred_VAR)                           ❶

test['realcons_pred_VAR'] = pd.Series()
test['realcons_pred_VAR'] = endog.iloc[162]['realcons'] + 
➥ np.cumsum(realcons_pred_VAR)

test                                                     ❷
```

❶ 使用累积和整合预测结果。

❷ 显示测试 DataFrame。

到目前为止，`test`包含了测试集的实际值和 VAR(3)模型的预测值。我们现在可以添加基线方法的预测，该方法简单地预测下一个四个时间步长的最后一个已知值。

```
realdpi_pred_last, realcons_pred_last = rolling_forecast(endog, 
➥ TRAIN_LEN, HORIZON, WINDOW, 'last')           ❶

test['realdpi_pred_last'] = realdpi_pred_last
test['realcons_pred_last'] = realcons_pred_last

test                                             ❷
```

❶ 使用 rolling_forecast 获取使用最后一个已知值方法得到的基线预测。

❷ 显示测试 DataFrame。

现在`test`包含了测试集的实际值、VAR(3)模型的预测值和基线方法的预测值。一切都已经为我们设置好，以便可视化预测并使用平均绝对百分比误差（MAPE）评估预测方法。预测结果如图 10.6 所示。

![](img/10-06.png)

图 10.6 `realdpi`和`realcons`的预测。你可以看到，VAR(3)模型的预测值（以虚线表示）紧密跟随测试集的实际值。你还会注意到基线方法的点线曲线显示了小的步骤，这在预测四个时间步长内的常数值时是有意义的。

在图 10.6 中，虚线表示 VAR(3)模型的预测值，而点线显示了从最后一个已知值方法的预测。你可以看到这两条线都非常接近测试集的实际值，这使得我们很难从视觉上判断哪种方法更好。

我们现在将计算 MAPE。结果如图 10.7 所示。

```
def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

mape_realdpi_VAR = mape(test['realdpi'], test['realdpi_pred_VAR'])
mape_realdpi_last = mape(test['realdpi'], test['realdpi_pred_last'])

mape_realcons_VAR = mape(test['realcons'], test['realcons_pred_VAR'])
mape_realcons_last = mape(test['realcons'], test['realcons_pred_last'])
```

![](img/10-07.png)

图 10.7 预测`realdpi`和`realcons`的 MAPE。你可以看到，在`realdpi`的情况下，VAR(3)模型的表现不如基线，但对于`realcons`来说，VAR(3)模型的表现优于基线。

在图 10.7 中，你可以看到，在`realdpi`的情况下，VAR(3)模型的表现不如基线，但对于`realcons`来说，VAR(3)模型的表现优于基线。这是一个模糊的情况。由于模型在两种情况下都没有优于基线，因此没有明确的结果。

我们可以假设，在`realdpi`的情况下，尽管格兰杰因果检验通过了，但`realcons`的预测能力不足以比基线做出更准确的预测。因此，我们应该求助于使用 SARIMAX 模型的变化来预测`realdpi`。因此，我会得出结论，VAR(3)模型不足以准确预测`realdpi`和`realcons`。我建议使用两个独立的模型，这些模型可能包括`realdpi`和`realcons`作为外生变量，同时可能还包括移动平均项。

## 10.4 下一步

在本章中，我们介绍了 VAR(*p*)模型，该模型允许我们同时预测多个时间序列。

VAR(*p*) 模型代表向量自回归，它假设某些时间序列的过去值可以预测其他时间序列的未来值。这种双向关系通过格兰杰因果检验来测试。如果测试失败，即返回的 p 值大于 0.05，则 VAR(*p*) 模型无效，不能使用。

恭喜你走到这一步——我们已经涵盖了广泛的时间序列预测统计方法！这些统计方法非常适合小数据集和低维数据。然而，当数据集开始变得很大，从 10,000 个数据点或更多，并且具有许多特征时，深度学习可以成为一个获取准确预测和利用所有可用数据的强大工具。

在下一章中，我们将通过一个综合项目来巩固我们对统计方法的知识。然后我们将开始一个新的部分，并在大型数据集上应用深度学习预测模型。

## 10.5 练习

通过这些练习超越 VAR(*p*) 模型。完整的解决方案可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH10`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH10)。

### 10.5.1 使用 VARMA 模型预测 realdpi 和 realcons

在本章中，我们使用了 VAR(*p*) 模型。然而，我们使用了 `statsmodels` 中的 `VARMAX` 函数来实现这一点，这意味着我们可以轻松地将 VAR(*p*) 模型扩展到 VARMA(*p*,*q*) 模型。在这个练习中，使用 VARMA(*p*,*q*) 模型来预测 `realdpi` 和 `realcons`。

1.  使用本章中相同的训练集和测试集。

1.  生成一个独特的 (*p*,*q*) 组合列表。

1.  将 `optimize_VAR` 函数重命名为 `optimize_VARMA`，并修改它以遍历所有独特的 (*p*,*q*) 组合。

1.  选择 AIC 最低的模型，并执行格兰杰因果检验。传入 (*p*,*q*) 中的最大阶数。VARMA(*p*,*q*) 模型有效吗？

1.  执行残差分析。

1.  在测试集上对四步窗口进行预测。使用最后已知值方法作为基线。

1.  计算平均绝对百分比误差（MAPE）。它是低于还是高于我们的 VAR(3) 模型？

### 10.5.2 使用 VARMAX 模型预测 realdpi 和 realcons

由于我们使用了 `statsmodels` 中的 `VARMAX` 函数，我们知道我们也可以向模型添加外生变量，就像在 SARIMAX 中一样。在这个练习中，使用 VARMAX 模型来预测 `realdpi` 和 `realcons`。

1.  使用本章中相同的训练集和测试集。

1.  生成一个独特的 (*p*,*q*) 组合列表。

1.  将 `optimize_VAR` 函数重命名为 `optimize_VARMAX`，并修改它以遍历所有独特的 (*p*,*q*) 组合和外生变量。

1.  选择 AIC 最低的模型，并执行格兰杰因果检验。传入 (*p*,*q*) 中的最大阶数。VARMAX(*p*,*q*) 模型有效吗？

1.  执行残差分析。

1.  在测试集上对单步窗口进行预测。使用最后已知值方法作为基线。

1.  计算 MAPE。模型的表现是否优于基线？

## 摘要

+   向量自回归模型（VAR(*p*)）捕捉了多个序列随时间变化之间的关系。在这个模型中，每个序列都会对其他序列产生影响。

+   一个 VAR(*p*)模型只有在每个时间序列格兰杰-引起其他序列时才是有效的。这通过格兰杰因果检验来确定。

+   格兰杰因果检验的零假设是，一个时间序列不会格兰杰-引起另一个时间序列。如果 p 值小于 0.05，我们拒绝零假设，并得出结论，第一个时间序列格兰杰-引起了另一个时间序列。
