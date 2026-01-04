# 14 深度学习的初步尝试

本章涵盖

+   实现线性模型

+   实施深度神经网络

在上一章中，我们实现了`DataWindow`类，它允许我们快速创建用于构建单步模型、多步模型和多输出模型的数据窗口。有了这个关键组件，我们随后开发了将作为我们更复杂模型基准的基线模型，我们将在本章开始构建这些模型。

具体来说，我们将实现线性模型和深度神经网络。**线性模型**是神经网络的一种特殊情况，其中没有隐藏层。该模型简单地计算每个输入变量的权重，以便输出对目标的预测。相比之下，**深度神经网络**至少有一个隐藏层，这使得我们可以开始对特征和目标之间的非线性关系进行建模，通常导致更好的预测。

在本章中，我们将继续第十三章开始的工作。我建议你继续使用与上一章相同的笔记本或 Python 脚本进行编码，这样你就可以比较这些线性模型和深度神经网络与第十三章中的基线模型的性能。我们还将继续使用之前相同的同一数据集，我们的目标变量将保持为单步和多步模型中的交通流量。对于多输出模型，我们将保持温度和交通流量作为我们的目标。

## 14.1 实现线性模型

**线性模型**是我们可以在深度学习中实现的 simplest 架构。实际上，我们可能会争论这根本不是深度学习，因为模型没有隐藏层。每个输入特征只是被赋予一个权重，然后它们被组合起来输出对目标的预测，就像在传统的线性回归中一样。

让我们以单步模型为例。回想一下，在我们的数据集中有以下特征：温度、云量、交通流量以及`day_sin`和`day_cos`，它们将一天中的时间编码为数值。线性模型简单地接受所有特征，为每个特征计算一个权重，并将它们相加以输出对下一个时间步的预测。这个过程在图 14.1 中得到了说明。

![](img/14-01.png)

图 14.1 线性模型作为单步模型的示例。在时间*t*的每个特征都被分配一个权重(*w*[1]到*w*[5])。然后它们被相加以计算下一个时间步交通流量*t*+1 的输出。这类似于线性回归。

图 14.1 中的模型可以用方程 14.1 表示，其中*x*[1]是云量，*x*[2]是温度，*x*[3]是交通流量，*x*[4]是`day_sin`，*x*[5]是`day_cos`。

交通流量[*t*+1] = *w*[1]*x*[1,*t*] + *w*[2]*x*[2,*t*] + *w*[3]*x*[3,*t*]+ *w*[4]*x*[4,*t*] + *w*[5]*x*[5,*t*]

方程 14.1

我们可以很容易地识别出方程 14.1 是一个简单的多元线性回归。在训练过程中，模型尝试多个值来最小化预测值和下一个时间步交通量实际值之间的均方误差（MSE）。

现在你已经理解了深度学习中线性模型的概念，让我们将其实现为一个单步模型、多步模型和多输出模型。

### 14.1.1 实现单步线性模型

单步线性模型是实施起来最简单的模型之一，因为它正好如第 14.1 图和第 14.1 方程所描述的那样。我们只需取所有输入，为每个输入分配一个权重，求和，然后生成一个预测。记住，我们正在使用交通量作为目标。

假设你正在使用与上一章相同的笔记本或 Python 脚本，你应该可以访问用于训练的`single_step_window`和用于绘图的`wide_window`。还要记住，基线性能存储在`val_performance`和`performance`中。

与基线模型不同，线性模型实际上需要训练。因此，我们将定义一个`compile_and_fit`函数，该函数配置模型以进行训练，然后根据以下列表将模型拟合到数据上。

注意：你可以查阅 GitHub 上本章的源代码：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH13%26CH14`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH13%26CH14)。

列表 14.1 配置深度学习模型并在数据上拟合它的函数

```
def compile_and_fit(model, window, patience=3, max_epochs=50):   ❶
    early_stopping = EarlyStopping(monitor='val_loss',           ❷
                                   patience=patience,            ❸
                                   mode='min')

    model.compile(loss=MeanSquaredError(),                       ❹
                  optimizer=Adam(),
                  metrics=[MeanAbsoluteError()])                 ❺

    history = model.fit(window.train,                            ❻
                       epochs=max_epochs,                        ❼
                       validation_data=window.val,               ❽
                       callbacks=[early_stopping])               ❾

    return history
```

❶ 该函数接受一个模型和数据窗口类的一个数据窗口。耐心参数表示在验证损失没有改善后模型应该停止训练的 epoch 数；max_epochs 设置训练模型的最大 epoch 数。

❷ 跟踪验证损失以确定是否应该应用早期停止。

❸ 如果连续 3 个 epoch 没有降低验证损失，则发生早期停止，这是由耐心参数设置的。

❹ 使用均方误差（MSE）作为损失函数。

❺ 使用 MAE 作为误差度量。这是我们比较模型性能的方式。MAE 越低，模型越好。

❻ 模型在训练集上拟合。

❼ 模型最多可以训练 50 个 epoch，这是由 max_epochs 参数设置的。

❽ 我们使用验证集来计算验证损失。

❾ early_stopping 作为回调传递。如果在连续 3 个 epoch 后验证损失没有降低，则模型停止训练。这避免了过拟合。

这段代码将在深度学习章节中反复使用，因此理解其工作原理非常重要。`compile_and_fit` 函数接收一个深度学习模型、来自 `DataWindow` 类的数据窗口、`patience` 参数和 `max_epochs` 参数。`patience` 参数用于 `early_stopping` 函数，它允许我们在验证损失没有根据 `monitor` 参数指定的条件改善时停止模型的训练。这样，我们避免了无用的训练时间并防止过拟合。

然后编译模型。在 Keras 中，这仅仅是配置模型以指定要使用的损失函数、优化器和评估指标。在我们的案例中，我们将使用均方误差（MSE）作为损失函数，因为误差是平方的，这意味着模型对预测值和实际值之间的大差异进行了重罚。我们将使用 Adam 优化器，因为它是一种快速高效的优化器。最后，我们将使用平均绝对误差（MAE）作为评估指标来比较我们模型的性能，因为我们已经在上一章中使用它来评估我们的基线模型，并且它很容易解释。

模型将在训练数据上拟合，最多 50 个周期，这是由 `max_epochs` 参数设置的。验证在验证集上执行，我们传递 `early_stopping` 作为回调。这样，如果 Keras 在连续 3 个周期后看到验证损失没有下降，它将应用早停。

在 `compile_and_fit` 准备就绪后，我们可以继续构建我们的线性模型。我们将使用 Keras 的 `Sequential` 模型，因为它允许我们堆叠不同的层。由于我们在这里构建的是线性模型，所以我们只有一个层——一个 `Dense` 层，这是深度学习中最基本的层。我们将指定单元数为 1，因为模型必须输出仅一个值：下一个时间步的交通量预测。

```
linear = Sequential([
    Dense(units=1)
])
```

显然，Keras 使得构建模型变得非常容易。完成这一步后，我们可以使用 `compile_and_fit` 训练模型，并将性能存储起来以供稍后与基线比较。

```
history = compile_and_fit(linear, single_step_window)

val_performance['Linear'] = linear.evaluate(single_step_window.val)
performance['Linear'] = linear.evaluate(single_step_window.test, verbose=0)
```

可选地，我们可以使用 `wide_window` 的 `plot` 方法可视化我们线性模型的预测。结果如图 14.2 所示。

```
wide_window.plot(linear)
```

![图片](img/14-02.png)

图 14.2 使用线性模型作为单步模型预测交通量的结果。预测值（以交叉表示）相当准确，一些预测值与实际值（以正方形表示）重叠。

我们的模型做出了相当好的预测，因为我们可以在预测值和实际值之间观察到一些重叠。我们将等到本章的末尾来比较我们模型的性能与基线。现在，让我们继续实现多步线性模型和多输出线性模型。

### 14.1.2 实现多步线性模型

我们的单步线性模型已经构建，现在我们可以将其扩展为多步线性模型。回想一下，在多步情况下，我们希望使用 24 小时的数据窗口来预测接下来的 24 小时的数据。我们的目标仍然是交通量。

这个模型将非常类似于单步线性模型，但这次我们将使用 24 小时的输入并输出 24 小时的预测。多步线性模型如图 14.3 所示。如图所示，模型接受每个特征的 24 小时数据，将它们在一个单独的层中组合，并输出一个包含下一个 24 小时预测的张量。

![](img/14-03.png)

图 14.3 多步线性模型。我们将取每个特征的 24 小时数据，将它们在一个单独的层中组合，并立即输出预测下一个 24 小时的预测。

实现模型很简单，因为我们的模型只包含一个`Dense`层。我们可以选择性地将权重初始化为 0，这会使训练过程稍微快一些。然后我们编译并拟合模型，在`ms_val_performance`和`ms_performance`中存储其评估指标。

```
ms_linear = Sequential([
    Dense(1, kernel_initializer=tf.initializers.zeros)    ❶
])

history = compile_and_fit(ms_linear, multi_window)

ms_val_performance['Linear'] = ms_linear.evaluate(multi_window.val)
ms_performance['Linear'] = ms_linear.evaluate(multi_window.test, verbose=0)
```

❶ 将权重初始化为 0 会使训练稍微快一些。

我们刚刚构建了一个多步线性模型。你可能会觉得有些失望，因为代码几乎与单步线性模型相同。这是由于我们构建了`DataWindow`类并正确地窗口化我们的数据。完成这一步后，构建模型变得极其容易。

接下来，我们将实现一个多输出线性模型。

### 14.1.3 实现多输出线性模型

多输出线性模型将返回交通量和温度的预测。输入是当前时间步，预测是下一个时间步。

模型的架构如图 14.4 所示。在那里，你可以看到我们的多输出线性模型将接受所有在*t* = 0 的特征，将它们在一个单独的层中组合，并在下一个时间步输出温度和交通量。

![](img/14-04.png)

图 14.4 多输出线性模型。在这种情况下，模型接受所有特征的当前时间步，并预测下一个时间步的温度和交通量。

到目前为止，我们只预测了交通量，这意味着我们只有一个目标，所以我们使用了`Dense(units=1)`层。在这种情况下，由于我们必须为两个目标输出预测，我们的层将是`Dense(units=2)`。像以前一样，我们将训练模型并将性能存储起来，以便稍后与基线和深度神经网络进行比较。

```
mo_linear = Sequential([
    Dense(units=2)         ❶
])

history = compile_and_fit(mo_linear, mo_single_step_window)

mo_val_performance['Linear'] = 
➥ mo_linear.evaluate(mo_single_step_window.val)
mo_performance['Linear'] = mo_linear.evaluate(mo_single_step_window.test, 
➥ verbose=0)
```

❶ 我们将输出层的预测目标数量设置为单元数。

再次，你可以看到在 Keras 中构建深度学习模型是多么容易，尤其是在我们有适当的数据窗口作为输入时。

在我们的单步、多步和多输出线性模型完成后，我们现在可以继续实现一个更复杂的架构：深度神经网络。

## 14.2 实现深度神经网络

在实现了三种类型的线性模型之后，现在是时候转向深度神经网络了。经验表明，在神经网络中添加隐藏层有助于实现更好的结果。此外，我们将引入非线性激活函数来捕捉数据中的非线性关系。

线性模型没有隐藏层；模型有一个输入层和一个输出层。在深度神经网络（DNN）中，我们将在输入层和输出层之间添加更多层，称为*隐藏层*。这种架构上的差异在图 14.5 中得到了强调。

![图片](img/14-05.png)

图 14.5 比较线性模型和深度神经网络。在线性模型中，输入层直接连接到输出层，输出层返回一个预测。因此，只推导出线性关系。深度神经网络包含隐藏层。这些层允许它建模输入和预测之间的非线性关系，通常导致更好的模型。

在网络中添加层的想法是它给模型提供了更多的学习机会，这通常会导致模型在未见过的数据上更好地泛化，从而提高其性能。当然，随着层的增加，模型必然需要更长时间来训练，因此应该学习得更好。

隐藏层中的每个圆圈代表一个神经元，每个神经元都有一个激活函数。神经元的数量等于在 Keras 的`Dense`层中作为参数传递的`units`的数量。通常，我们将单元数或神经元数设置为 2 的幂，因为这样更高效——CPU 和 GPU 的计算是在 2 的幂大小的批次中发生的。

在实现深度神经网络之前，我们需要解决隐藏层中每个神经元的*激活函数*问题。激活函数根据输入定义每个神经元的输出。因此，如果我们希望建模非线性关系，我们需要使用非线性激活函数。

激活函数

激活函数位于神经网络中的每个神经元，并负责从输入数据生成输出。

如果使用线性激活函数，模型将只建模线性关系。因此，为了在数据中建模非线性关系，我们必须使用非线性激活函数。非线性激活函数的例子有 ReLU、softmax 或 tanh。

在我们的例子中，我们将使用修正线性单元（ReLU）激活函数。这个非线性激活函数基本上返回其输入的正部分或 0，如方程 14.2 所定义。

f(*x*) = *x*^+ = max (0, *x*)

方程 14.2

这种激活函数具有许多优点，例如更好的梯度传播、更高效的计算和尺度不变性。由于所有这些原因，它现在是深度学习中应用最广泛的激活函数，并且我们将在有 `Dense` 层作为隐藏层时使用它。

我们现在准备好在 Keras 中实现深度神经网络。

### 14.2.1 将深度神经网络实现为单步模型

我们现在回到单步模型，但这次我们将实现一个深度神经网络。DNN 接收当前时间步的特征，以输出下一个时间步的交通量预测。

模型仍然使用 `Sequential` 模型，我们将按顺序堆叠 `Dense` 层来构建深度神经网络。在这种情况下，我们将使用两个每个有 64 个神经元的隐藏层。如前所述，我们将指定激活函数为 ReLU。最后一层是输出层，在这种情况下，它只返回一个值，表示交通量的预测。

```
dense = Sequential([
    Dense(units=64, activation='relu'),    ❶
    Dense(units=64, activation='relu'),
    Dense(units=1)                         ❷
])
```

❶ 第一个隐藏层有 64 个神经元。指定激活函数为 ReLU。

❷ 输出层只有一个神经元，因为我们只输出一个值。

模型定义完成后，我们现在可以编译它、训练它，并记录其性能，以便与基线模型和线性模型进行比较。

```
history = compile_and_fit(dense, single_step_window)

val_performance['Dense'] = dense.evaluate(single_step_window.val)
performance['Dense'] = dense.evaluate(single_step_window.test, verbose=0)
```

当然，我们可以通过 `plot` 方法查看模型的预测，如图 14.6 所示。我们的深度神经网络似乎正在做出相当准确的预测。

![图 14.6](img/14-06.png)

图 14.6 使用深度神经网络作为单步模型预测交通量。这里更多的预测（以交叉表示）与实际值（以正方形表示）重叠，表明模型正在做出非常准确的预测。

让我们比较 DNN 与我们在第十三章中构建的线性模型和基线的 MAE。结果如图 14.7 所示。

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
    plt.text(x=index - 0.15, y=value+0.0025, s=str(round(value, 3)), 
➥ ha='center')

for index, value in enumerate(mae_test):
    plt.text(x=index + 0.15, y=value+0.0025, s=str(round(value, 3)), 
➥ ha='center')

plt.ylim(0, 0.1)
plt.xticks(ticks=x, labels=performance.keys())
plt.legend(loc='best')
plt.tight_layout()
```

![图 14.7](img/14-07.png)

图 14.7 所有单步模型的平均绝对误差（MAE）。线性模型的表现优于基线模型，后者仅预测最后一个已知值。密集模型的表现优于这两个模型，因为它具有最低的 MAE。

在图 14.7 中，基线的 MAE 最高。随着线性模型和深度神经网络的使用，MAE 逐渐降低。因此，这两个模型都优于基线，深度神经网络的表现最好。

### 14.2.2 将深度神经网络实现为多步模型

现在让我们将深度神经网络实现为多步模型。在这种情况下，我们希望根据最后 24 小时的记录数据预测接下来的 24 小时的交通量。

我们将再次使用两个隐藏层，每个隐藏层有 64 个神经元，并且我们将使用 ReLU 激活函数。由于我们有 24 小时输入的数据窗口，模型也将输出 24 小时的预测；输出层只有一个神经元，因为我们只预测交通量。

```
ms_dense = Sequential([
    Dense(64, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1, kernel_initializer=tf.initializers.zeros),
])
```

然后，我们将编译、训练模型，并保存其性能，以便与线性模型和基线模型进行比较。

```
history = compile_and_fit(ms_dense, multi_window)

ms_val_performance['Dense'] = ms_dense.evaluate(multi_window.val)
ms_performance['Dense'] = ms_dense.evaluate(multi_window.test, verbose=0)
```

就像那样，我们已经构建了一个多步深度神经网络模型。让我们看看哪个模型在多步任务中表现最佳。结果如图 14.8 所示。

```
ms_mae_val = [v[1] for v in ms_val_performance.values()]
ms_mae_test = [v[1] for v in ms_performance.values()]

x = np.arange(len(ms_performance))

fig, ax = plt.subplots()
ax.bar(x - 0.15, ms_mae_val, width=0.25, color='black', edgecolor='black', 
➥ label='Validation')
ax.bar(x + 0.15, ms_mae_test, width=0.25, color='white', edgecolor='black', 
➥ hatch='/', label='Test')
ax.set_ylabel('Mean absolute error')
ax.set_xlabel('Models')

for index, value in enumerate(ms_mae_val):
    plt.text(x=index - 0.15, y=value+0.0025, s=str(round(value, 3)), 
➥ ha='center')

for index, value in enumerate(ms_mae_test):
    plt.text(x=index + 0.15, y=value+0.0025, s=str(round(value, 3)), 
➥ ha='center')

plt.ylim(0, 0.4)
plt.xticks(ticks=x, labels=ms_performance.keys())
plt.legend(loc='best')
plt.tight_layout()
```

![图片](img/14-08.png)

图 14.8 至今为止所有多步模型的 MAE。线性模型的表现优于两个基线模型。密集模型优于所有模型。

在图 14.8 中，你会看到线性模型和深度神经网络都优于我们在第十三章为多步任务构建的两个基线模型。同样，深度神经网络具有最低的 MAE，意味着它是目前表现最好的模型。

### 14.2.3 将深度神经网络实现为多输出模型

最后，我们将实现一个深度神经网络作为多输出模型。在这种情况下，我们将使用当前时间步的特征来预测下一个时间步的交通量和温度。

对于我们之前实现的 DNNs，我们将使用每个隐藏层 64 个神经元的结构。这次，因为我们预测两个目标，所以我们的输出层有两个神经元或`units`。

```
mo_dense = Sequential([
    Dense(units=64, activation='relu'),
    Dense(units=64, activation='relu'),
    Dense(units=2)                       ❶
])
```

❶ 输出层有两个神经元，因为我们正在预测两个目标。

接下来，我们将编译和拟合模型，并存储其性能以供比较。

```
history = compile_and_fit(mo_dense, mo_single_step_window)

mo_val_performance['Dense'] = mo_dense.evaluate(mo_single_step_window.val)
mo_performance['Dense'] = mo_dense.evaluate(mo_single_step_window.test, 
➥ verbose=0)
```

让我们看看哪个模型在多输出任务中表现最佳。请注意，报告的 MAE 是针对两个目标平均的。

```
mo_mae_val = [v[1] for v in mo_val_performance.values()]
mo_mae_test = [v[1] for v in mo_performance.values()]

x = np.arange(len(mo_performance))

fig, ax = plt.subplots()
ax.bar(x - 0.15, mo_mae_val, width=0.25, color='black', edgecolor='black', 
➥ label='Validation')
ax.bar(x + 0.15, mo_mae_test, width=0.25, color='white', edgecolor='black', 
➥ hatch='/', label='Test')
ax.set_ylabel('Mean absolute error')
ax.set_xlabel('Models')

for index, value in enumerate(mo_mae_val):
    plt.text(x=index - 0.15, y=value+0.0025, s=str(round(value, 3)), 
➥ ha='center')

for index, value in enumerate(mo_mae_test):
    plt.text(x=index + 0.15, y=value+0.0025, s=str(round(value, 3)), 
➥ ha='center')

plt.ylim(0, 0.06)
plt.xticks(ticks=x, labels=mo_performance.keys())
plt.legend(loc='best')
plt.tight_layout()
```

正如你在图 14.9 中可以看到的，我们的模型优于基线模型，其中深度学习模型表现最为出色。

![图片](img/14-09.png)

图 14.9 至今为止所有多输出模型的 MAE。同样，基线模型具有最高的 MAE，而深度神经网络实现了最低的错误指标。

## 14.3 下一步

在本章中，我们实现了线性模型和深度神经网络，以进行单步、多步和多输出预测。在所有情况下，深度神经网络都优于其他模型。这通常是情况，因为 DNNs 可以映射特征和目标之间的非线性关系，这通常会导致更准确的预测。

本章仅对深度学习在时间序列预测中可以实现的表面进行了探讨。在下一章中，我们将探索一个更复杂的架构：*长短期记忆*（LSTM）。这种架构广泛用于处理数据序列。由于时间序列是时间上等间距的点序列，因此对时间序列预测应用 LSTM 是有意义的。然后我们将测试 LSTM 是否优于 DNN。

## 14.4 练习

在上一章中，作为练习，你构建了基线模型来预测 NO[2]的浓度和温度。现在你将构建线性模型和深度神经网络。这些练习的完整解决方案可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH13%26CH14`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH13%26CH14)。

1.  对于单步模型：

    1.  构建一个线性模型。

    1.  绘制其预测结果。

    1.  使用平均绝对误差（MAE）来衡量其性能并存储它。

    1.  构建一个深度神经网络（DNN）。

    1.  绘制其预测结果。

    1.  使用 MAE 来衡量其性能并存储它。

    1.  哪个模型表现最好？

1.  对于多步模型：

    1.  构建一个线性模型。

    1.  绘制其预测结果。

    1.  使用 MAE（均方误差）来衡量其性能并存储它。

    1.  构建一个深度神经网络（DNN）。

    1.  绘制其预测结果。

    1.  使用 MAE 来衡量其性能并存储它。

    1.  哪个模型表现最好？

1.  对于多输出模型：

    1.  构建一个线性模型。

    1.  绘制其预测结果。

    1.  使用 MAE 来衡量其性能并存储它。

    1.  构建一个深度神经网络（DNN）。

    1.  绘制其预测结果。

    1.  使用 MAE 来衡量其性能并存储它。

    1.  哪个模型表现最好？

在任何时刻，都可以自由运行自己的深度神经网络实验。添加层，更改神经元数量，并观察这些变化如何影响模型性能。

## 摘要

+   线性模型是深度学习中 simplest 的架构。它有一个输入层和一个输出层，没有激活函数。

+   线性模型只能推导出特征和目标之间的线性关系。

+   深度神经网络（DNN）有隐藏层，这些层位于输入层和输出层之间。增加更多层通常可以提高模型性能，因为它允许模型有更多时间进行训练和学习数据。

+   要从数据中建模非线性关系，必须在网络中使用非线性激活函数。非线性激活函数的例子有 ReLU、softmax、tanh、sigmoid 等。

+   隐藏层中的神经元数量通常是 2 的幂，以提高计算效率。

+   矩形线性单元（ReLU）是一种流行的非线性激活函数，它不随规模变化，并允许高效地训练模型。
