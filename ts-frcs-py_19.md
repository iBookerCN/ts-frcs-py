# 16 使用 CNN 过滤时间序列

本章涵盖

+   检查卷积神经网络（CNN）架构

+   使用 Keras 实现 CNN

+   结合 CNN 和 LSTM

在上一章中，我们检查并实现了一个长短期记忆（LSTM）网络，这是一种处理数据序列特别好的循环神经网络（RNN）。它的实现是单步模型、多步模型和多输出模型中表现最好的架构。

现在我们将探索 *卷积神经网络* (CNN)。CNN 主要应用于计算机视觉领域，这种架构是许多图像分类和图像分割算法背后的基础。

当然，这种架构也可以用于时间序列分析。结果证明，CNN 具有抗噪声能力，可以通过 *卷积* 操作有效地过滤时间序列中的噪声。这使得网络能够生成一组稳健的特征，不包含异常值。此外，CNN 通常比 LSTM 训练得更快，因为它们的操作可以并行化。

在本章中，我们将首先探索 CNN 架构，了解网络如何过滤时间序列并创建一组独特的特征。然后我们将使用 Keras 实现一个 CNN 来生成预测。我们还将结合 CNN 架构和 LSTM 架构，看看我们是否可以进一步提高我们深度学习模型的表现。

## 16.1 检查卷积神经网络（CNN）

卷积神经网络是一种利用卷积操作的深度学习架构。卷积操作允许网络创建一组减少的特征。因此，这是一种正则化网络、防止过拟合和有效过滤输入的方法。当然，为了使这有意义，你必须首先了解卷积操作及其对输入的影响。

从数学的角度来看，卷积是两个函数之间的操作，它生成一个第三函数，该函数表达了其中一个函数的形状如何被另一个函数改变。在 CNN 中，这种操作发生在输入和一个 *核*（也称为 *滤波器*）之间。核只是一个放置在特征矩阵上的矩阵。在图 16.1 中，核沿着时间轴滑动，计算核与特征之间的点积。这导致特征集的减少，实现了正则化和异常值的过滤。

![图片](img/16-01.png)

图 16.1 展示核和特征图。核是应用在特征图上的浅灰色矩阵。每一行对应于数据集的一个特征，而长度是时间轴。

为了更好地理解卷积操作，让我们考虑一个只有一个特征和一个核的简单示例，如图 16.2 所示。为了简化问题，我们只考虑一个特征行。记住，水平轴仍然是时间维度。核是一个较小的向量，用于执行卷积操作。不用担心核和特征向量内部使用的值。它们是任意值。核的值是经过优化的，并且随着网络的训练而改变。

![图片](img/16-02.png)

图 16.2 一个特征行和一个核的简单示例。

我们可以在图 16.3 中可视化卷积操作及其结果。起初，核与特征向量的开始对齐，并与与之对齐的特征向量值进行点积。一旦完成，核向右移动一个时间步长——这也可以称为一个时间步长的*步长*。然后再次在核和特征向量之间进行点积，这次只与核对齐的值。核再次向右移动一个时间步长，这个过程重复进行，直到核到达特征向量的末尾。当核无法再进一步移动，且所有值都与其对齐的特征值对齐时，这种情况发生。

![图片](img/16-03.png)

图 16.3 完整的卷积操作。操作从第 1 步中核与特征向量开始对齐开始。第 1 步的计算如中间方程所示，得到输出向量的第一个值。在第 2 步中，核向右移动一个时间步长，再次进行点积，得到输出向量的第二个值。这个过程重复两次，直到核到达特征向量的末尾。

在图 16.3 中，你可以看到使用长度为 6 的特征向量和长度为 3 的核，我们得到一个长度为 4 的输出向量。因此，一般来说，卷积的输出向量长度由方程 16.1 给出。

输出长度 = 输入长度 - 核长度 + 1

方程 16.1

注意，由于核只在一个方向上移动（向右），这是一个*1D 卷积*。幸运的是，Keras 自带`Conv1D`层，允许我们轻松地在 Python 中实现它。这主要用于时间序列预测，因为核只能在时间维度上移动。对于图像处理，你经常会看到 2D 或 3D 卷积，但这超出了本书的范围。

卷积层减少了特征集的长度，进行多次卷积将不断减少特征空间。这可能会成为问题，因为它限制了网络中的层数，我们可能在过程中丢失太多信息。防止这种情况的常见技术是*填充*。填充简单地说就是在特征向量前后添加值，以保持输出长度与输入长度相同。填充值通常是零。你可以在图 16.4 中看到这一点，其中卷积的输出长度与输入相同。

![图片](img/16-04.png)

图 16.4 带填充的卷积。在这里，我们用黑色方块将原始输入向量填充为零。因此，卷积的输出长度为 6，与原始特征向量相同。

因此，你可以看到填充是如何保持输出维度恒定的，这使我们能够堆叠更多的卷积层，并允许网络处理更长时间的特征。我们使用零进行填充，因为乘以零会被忽略。因此，通常使用零作为填充值是一个很好的初始选项。

卷积神经网络（CNN）

卷积神经网络（CNN）是一种深度学习架构，它使用卷积操作。这使得网络能够减少特征空间，有效地过滤输入并防止过拟合。

卷积是通过内核进行的，内核在模型拟合期间也会被训练。内核的步长决定了它在卷积的每一步中移动的步数。在时间序列预测中，仅使用 1D 卷积。

为了避免过快地减少特征空间，我们可以使用填充，即在输入向量前后添加零。这保持了输出维度与原始特征向量相同，使我们能够堆叠更多的卷积层，这反过来又允许网络处理更长时间的特征。

现在你已经了解了卷积神经网络（CNN）的内部工作原理，我们可以使用 Keras 来实现它，看看 CNN 能否比我们迄今为止构建的模型产生更准确的预测。

## 16.2 实现 CNN

与前几章一样，我们将实现 CNN 架构作为单步模型、多步模型和多输出模型。单步模型将仅预测下一个时间步的流量，多步模型将预测未来 24 小时的流量，而多输出模型将预测下一个时间步的温度和流量。

确保你的笔记本或 Python 脚本中有`DataWindow`类和`compile_and_fit`函数（来自第十三章到第十五章），因为我们将使用这两段代码来创建数据窗口并训练 CNN 模型。

注意：本章的源代码可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH16`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH16)。

在本章中，我们还将 CNN 架构与 LSTM 架构相结合。看看使用卷积层过滤我们的时间序列，然后用 LSTM 处理过滤后的序列是否会提高我们预测的准确性，这可能会很有趣。因此，我们将实现一个仅 CNN 的模型，以及一个 CNN 与 LSTM 的组合。

当然，另一个先决条件是阅读训练集、验证集和测试集，所以让我们现在就做这件事。

```
train_df = pd.read_csv('../data/train.csv', index_col=0)
val_df = pd.read_csv('../data/val.csv', index_col=0)
test_df = pd.read_csv('../data/test.csv', index_col=0)
```

最后，我们在 CNN 实现中将核长度设置为三个时间步。这是一个任意值，你将在本章的练习中有机会尝试各种核长度，并看到它们如何影响模型的表现。然而，你的核长度应该大于 1；否则，你只是在特征空间上乘以一个标量，不会实现任何过滤。

### 16.2.1 实现单步 CNN 模型

我们将首先实现一个单步 CNN 模型。回想一下，单步模型使用最后一个已知特征来预测下一个时间步的交通量。

然而，在这种情况下，只向 CNN 模型提供一个时间步作为输入是不合理的，因为我们想运行卷积。我们将使用三个输入值来生成对下一个时间步的预测。这样我们就会有一个可以运行卷积操作的数据序列。此外，我们的输入序列长度至少应该等于核的长度，在我们的例子中是 3。回想一下，我们在方程 16.1 中表达了输入长度、核长度和输出长度之间的关系：

输出长度 = 输入长度 - 核长度 + 1

在这个方程中，没有任何长度可以等于 0，因为这意味着没有数据处理或输出。只有当输入长度大于或等于核长度时，长度不能为 0 的条件才成立。因此，我们的输入序列必须至少有三个时间步。

因此，我们可以定义用于训练模型的数据窗口。

```
KERNEL_WIDTH = 3

conv_window = DataWindow(input_width=KERNEL_WIDTH, label_width=1, shift=1, 
➥ label_columns=['traffic_volume']) 
```

为了绘图目的，我们希望看到模型在 24 小时内的预测。这样，我们可以逐个时间步评估模型的滚动预测，共 24 个时间步。因此，我们需要定义另一个具有`label_width`为 24 的数据窗口。`shift`保持为 1，因为模型只预测下一个时间步。输入长度是通过将方程 16.1 重新排列为方程 16.2 来获得的。

输出长度 = 输入长度 - 核长度 + 1

输入长度 = 输出长度 + 核长度 - 1

方程 16.2

我们现在可以简单地计算生成 24 个时间步序列预测所需的输入长度。在这种情况下，输入长度是 24 + 3 - 1 = 26。这样，我们就可以避免使用填充。稍后，在练习中，你将能够尝试使用填充而不是更长的输入序列来适应输出长度。

我们现在可以定义我们的数据窗口，以便绘制模型的预测。

```
LABEL_WIDTH = 24
INPUT_WIDTH = LABEL_WIDTH + KERNEL_WIDTH– 1      ❶

wide_conv_window = DataWindow(input_width=INPUT_WIDTH, 
➥ label_width=LABEL_WIDTH, shift=1, label_columns=['traffic_volume'])
```

❶ 来自方程 16.2

在所有数据窗口准备就绪后，我们可以定义我们的 CNN 模型。同样，我们将使用 Keras 的`Sequential`模型来堆叠不同的层。然后我们将使用`Conv1D`层，因为我们正在处理时间序列，核只移动在时间维度上。`filters`参数等同于`Dense`层的`units`参数，它简单地表示卷积层中的神经元数量。我们将`kernel_size`设置为核的宽度，即 3。我们不需要指定其他维度，因为 Keras 会自动取正确的形状以适应输入。然后我们将 CNN 的输出传递到一个`Dense`层。这样，模型将在之前由卷积步骤过滤的减少特征集上学习。我们最终将使用只有一个单位的`Dense`层输出预测，因为我们只预测下一个时间步的交通量。

```
cnn_model = Sequential([
    Conv1D(filters=32,                    ❶
          kernel_size=(KERNEL_WIDTH,),    ❷
          activation='relu'),
    Dense(units=32, activation='relu'),
    Dense(units=1)
])
```

❶ 过滤器参数等同于密集层的`units`参数；它定义了卷积层的神经元数量。

❷ 核宽被指定，但其他维度被省略，因为 Keras 会自动适应输入的形状。

接下来，我们将编译和拟合模型，并将存储其性能指标以供后续比较。

```
history = compile_and_fit(cnn_model, conv_window)

val_performance = {}
performance = {}

val_performance['CNN'] = cnn_model.evaluate(conv_window.val)
performance['CNN'] = cnn_model.evaluate(conv_window.test, verbose=0)
```

我们可以使用数据窗口的`plot`方法可视化预测与标签。结果如图 16.5 所示。

```
wide_conv_window.plot(cnn_model)
```

![](img/16-05.png)

图 16.5 使用 CNN 作为单步模型预测交通量。该模型以三个值作为输入，这就是为什么我们只在第四个时间步看到预测。同样，许多预测（以十字表示）与标签（以正方形表示）重叠，这意味着模型相当准确。

如您在图 16.5 中看到的，许多预测与标签重叠，这意味着我们的预测相当准确。当然，我们必须将这个模型的性能指标与其他模型的性能指标进行比较，以正确评估其性能。

在做那之前，让我们将 CNN 和 LSTM 架构组合成一个单一模型。您在前一章中看到 LSTM 架构产生了迄今为止性能最好的模型。因此，一个合理的假设是在将输入序列馈送到 LSTM 之前过滤它可能会提高性能。

因此，我们将使用两个 LSTM 层来跟随`Conv1D`层。这是一个任意的选择，所以请确保您稍后进行实验。构建模型很少只有一种好的方法，因此展示可能的方法是很重要的。

```
cnn_lstm_model = Sequential([
    Conv1D(filters=32,
          kernel_size=(KERNEL_WIDTH,),
          activation='relu'),
    LSTM(32, return_sequences=True),
    LSTM(32, return_sequences=True),
    Dense(1)
]) 
```

然后，我们将拟合模型并存储其评估指标。

```
history = compile_and_fit(cnn_lstm_model, conv_window)

val_performance['CNN + LSTM'] = cnn_lstm_model.evaluate(conv_window.val)
performance['CNN + LSTM'] = cnn_lstm_model.evaluate(conv_window.test, 
➥ verbose=0)
```

在构建并评估了两个模型之后，我们可以查看图 16.6 中我们新构建模型的 MAE。如图所示，CNN 模型并没有比 LSTM 模型表现得更好，而且 CNN 和 LSTM 的组合比单独的 CNN 产生了略高的 MAE。

![图 16.6](img/16-06.png)

图 16.6 到目前为止构建的所有单步模型的平均绝对误差（MAE）。你可以看到，CNN 并没有在 LSTM 的性能上有所提升。将 CNN 与 LSTM 结合使用也没有帮助，而且这种组合的性能甚至略低于 CNN。

这些结果可能可以由输入序列的长度来解释。模型只得到了三个值的输入序列，这可能不足以让 CNN 提取对预测有价值的特征。虽然 CNN 比基线模型和线性模型更好，但 LSTM 仍然是目前表现最好的单步模型。

### 16.2.2 将卷积神经网络（CNN）实现为多步模型

现在，我们将继续进行多步模型的讨论。在这里，我们将使用最后已知的 24 小时来预测接下来的 24 小时的交通量。

再次提醒，卷积操作会减少特征长度，但我们仍然期望模型能够一次性生成 24 个预测。因此，我们将重用方程 16.2，并给模型提供一个长度为 26 的输入序列，以确保我们得到长度为 24 的输出。这当然意味着我们将保持核长度为 3。因此，我们可以为多步模型定义我们的数据窗口。

```
KERNEL_WIDTH = 3
LABEL_WIDTH = 24
INPUT_WIDTH = LABEL_WIDTH + KERNEL_WIDTH - 1

multi_window = DataWindow(input_width=INPUT_WIDTH, label_width=LABEL_WIDTH, 
➥ shift=24, label_columns=['traffic_volume'])
```

接下来，我们将定义 CNN 模型。同样，我们将使用`Sequential`模型，其中我们将堆叠`Conv1D`层，然后是一个具有 32 个神经元的`Dense`层，接着是一个只有一个单位的`Dense`层，因为我们只预测交通量。

```
ms_cnn_model = Sequential([
    Conv1D(32, activation='relu', kernel_size=(KERNEL_WIDTH)),
    Dense(units=32, activation='relu'),
    Dense(1, kernel_initializer=tf.initializers.zeros),
])
```

然后，我们可以训练模型并存储其性能指标以供后续比较。

```
history = compile_and_fit(ms_cnn_model, multi_window)

ms_val_performance = {}
ms_performance = {}

ms_val_performance['CNN'] = ms_cnn_model.evaluate(multi_window.val)
ms_performance['CNN'] = ms_cnn_model.evaluate(multi_window.test, verbose=0)
```

可选地，我们可以使用`multi_window .plot(ms_cnn_model)`可视化模型的预测结果。目前，让我们跳过这一步，并将 CNN 架构与 LSTM 架构结合，如之前所述。在这里，我们将简单地用`LSTM`层替换中间的`Dense`层。一旦模型定义完成，我们就可以对其进行拟合并存储其性能指标。

```
ms_cnn_lstm_model = Sequential([
    Conv1D(32, activation='relu', kernel_size=(KERNEL_WIDTH)),
    LSTM(32, return_sequences=True),
    Dense(1, kernel_initializer=tf.initializers.zeros),
])

history = compile_and_fit(ms_cnn_lstm_model, multi_window)
ms_val_performance['CNN + LSTM'] = 
➥ ms_cnn_lstm_model.evaluate(multi_window.val)
ms_performance['CNN + LSTM'] = 
➥ ms_cnn_lstm_model.evaluate(multi_window.test, verbose=0)
```

在训练并评估了两个新模型之后，我们可以评估它们与迄今为止构建的所有多步模型的性能。如图 16.7 所示，CNN 模型并没有在 LSTM 模型上有所改进。然而，将两个模型结合起来，结果产生了所有多步模型中最低的 MAE，这意味着它产生了最准确的预测。因此，LSTM 模型被取代，我们有一个新的获胜模型。

![图 16.7](img/16-07.png)

图 16.7 到目前为止构建的所有多步模型的平均绝对误差（MAE）。由于 CNN 模型的 MAE 更高，因此其性能不如 LSTM 模型。然而，将 CNN 与 LSTM 结合使用，结果产生了所有模型中最低的 MAE。

### 16.2.3 将卷积神经网络（CNN）实现为多输出模型

最后，我们将实现 CNN 架构作为多输出模型。在这种情况下，我们希望仅预测下一个时间步的温度和交通量。

我们已经看到，长度为 3 的输入序列对于 CNN 模型提取有意义特征是不够的，因此我们将使用与多步模型相同的输入长度。然而，这次我们将在 24 个时间步中逐个时间步预测。

我们将定义我们的数据窗口如下：

```
KERNEL_WIDTH = 3
LABEL_WIDTH = 24
INPUT_WIDTH = LABEL_WIDTH + KERNEL_WIDTH - 1

wide_mo_conv_window = DataWindow(input_width=INPUT_WIDTH, label_width=24, 
➥ shift=1, label_columns=['temp', 'traffic_volume'])
```

到现在为止，你应该已经熟悉了使用 Keras 构建模型，因此定义 CNN 架构作为多输出模型应该是直接的。再次强调，我们将使用`Sequential`模型，其中我们将堆叠一个`Conv1D`层，然后是一个`Dense`层，允许网络在一系列过滤特征上学习。输出层将有两个神经元，因为我们正在预测温度和交通量。接下来我们将拟合模型并存储其性能指标。

```
mo_cnn_model = Sequential([
    Conv1D(filters=32, kernel_size=(KERNEL_WIDTH,), activation='relu'),
    Dense(units=32, activation='relu'),
    Dense(units=2)
])

history = compile_and_fit(mo_cnn_model, wide_mo_conv_window)

mo_val_performance = {}
mo_performance = {}

mo_val_performance['CNN'] = mo_cnn_model.evaluate(wide_mo_conv_window.val)
mo_performance['CNN'] = mo_cnn_model.evaluate(wide_mo_conv_window.test, 
➥ verbose=0)
```

我们还可以像之前那样将 CNN 架构与 LSTM 架构相结合。我们将简单地用`LSTM`层替换中间的`Dense`层，拟合模型并存储其指标。

```
mo_cnn_lstm_model = Sequential([
    Conv1D(filters=32, kernel_size=(KERNEL_WIDTH,), activation='relu'),
    LSTM(32, return_sequences=True),
    Dense(units=2)
])

history = compile_and_fit(mo_cnn_lstm_model, wide_mo_conv_window)

mo_val_performance['CNN + LSTM'] = 
➥ mo_cnn_model.evaluate(wide_mo_conv_window.val)
mo_performance['CNN + LSTM'] = 
➥ mo_cnn_model.evaluate(wide_mo_conv_window.test, verbose=0)
```

如往常一样，我们将在图 16.8 中比较新模型与之前的多输出模型的性能。你会注意到，CNN 以及 CNN 和 LSTM 的组合并没有在 LSTM 模型上带来改进。事实上，所有三个模型都实现了相同的平均绝对误差（MAE）。

![图片](img/16-08.png)

图 16.8 迄今为止构建的所有多输出模型的平均绝对误差（MAE）。如图所示，CNN 以及 CNN 和 LSTM 的组合并没有在 LSTM 模型上带来改进。

解释这种行为是困难的，因为深度学习模型是黑盒，这意味着它们难以解释。虽然它们可以非常高效，但权衡在于它们的可解释性。存在解释神经网络模型的方法，但它们超出了本书的范围。如果你想了解更多，可以看看 Christof Molnar 的书籍，《可解释机器学习》（*Interpretable Machine Learning*，*Second Edition*），[`christophm.github.io/interpretable-ml-book/`](https://christophm.github.io/interpretable-ml-book/)。

## 16.3 下一步

在本章中，我们探讨了卷积神经网络（CNN）的架构。我们观察了卷积操作在网络中的应用以及如何使用核函数有效地过滤输入序列。然后我们实现了 CNN 架构，并将其与 LSTM 架构相结合，产生了两个新的单步模型、多步模型和多输出模型。

在单步模型的情况下，使用 CNN 并没有提高结果。事实上，它的表现比单独使用 LSTM 还要差。对于多步模型，我们观察到轻微的性能提升，并获得了最佳表现的多步模型，该模型结合了 CNN 和 LSTM。在多输出模型的情况下，使用 CNN 导致了恒定的性能，因此 CNN、LSTM 以及 CNN 和 LSTM 的组合之间有平局。因此，我们可以看到 CNN 并不一定导致最佳表现模型。在某些情况下它做到了，在另一些情况下没有，在某些情况下没有差异。

当涉及到使用深度学习进行建模时，将 CNN 架构视为你的工具集中的一个工具是很重要的。模型的表现将根据数据集和预测目标的不同而有所不同。关键在于正确地窗口化你的数据，就像`DataWindow`类所做的那样，并且遵循测试方法，就像我们通过保持训练集、验证集和测试集不变，并使用 MAE 对基线模型进行评估所做的那样。

我们将要特别探索的最后一个深度学习架构是关于多步模型。到目前为止，所有多步模型都是一次性预测未来 24 小时的输出。然而，可以逐步预测未来 24 小时，并将过去的预测反馈到模型中以输出下一个预测。这特别适用于 LSTM 架构，结果是一个*自回归 LSTM*（ARLSTM）。这将是下一章的主题。

## 16.4 练习

在上一章的练习中，你构建了 LSTM 模型。现在你将尝试 CNN 和 CNN 与 LSTM 的组合，看看你是否能提高性能。这些练习的解决方案可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH16`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH16)。

1.  对于单步模型：

    1.  构建一个 CNN 模型。设置核宽度为 3。

    1.  绘制其预测图。

    1.  使用平均绝对误差（MAE）评估模型并存储 MAE。

    1.  构建一个 CNN + LSTM 模型。

    1.  绘制其预测图。

    1.  使用 MAE 评估模型并存储 MAE。

    1.  哪个模型表现最好？

1.  对于多步模型：

    1.  构建一个 CNN 模型。设置核宽度为 3。

    1.  绘制其预测图。

    1.  使用 MAE 评估模型并存储 MAE。

    1.  构建一个 CNN+LSTM 模型。

    1.  绘制其预测图。

    1.  使用 MAE 评估模型并存储 MAE。

    1.  哪个模型表现最好？

1.  多输出模型：

    1.  构建一个 CNN 模型。设置核宽度为 3。

    1.  绘制其预测图。

    1.  使用 MAE 评估模型并存储 MAE。

    1.  构建一个 CNN + LSTM 模型。

    1.  绘制其预测图。

    1.  使用 MAE 评估模型并存储 MAE。

    1.  哪个模型表现最好？

像往常一样，这是一个实验的机会。你可以探索以下内容：

+   添加更多层。

+   改变单元数量。

+   用填充序列代替增加输入长度。这通过在`Conv1D`层中使用参数`padding="same"`来实现。在这种情况下，你的输入序列必须长度为 24。

+   使用不同的层初始化器。

## 摘要

+   卷积神经网络（CNN）是一种利用卷积操作的深度学习架构。

+   卷积操作是在内核和特征空间之间进行的。它仅仅是内核和特征向量之间的点积。

+   执行卷积操作会导致输出序列比输入序列短。因此，多次执行卷积可以快速减少输出长度。可以使用填充来防止这种情况。

+   在时间序列预测中，卷积仅在单维进行：时间维度。

+   CNN 只是你的工具箱中的另一个模型，并不总是性能最好的模型。确保你使用`DataWindow`正确地窗口化你的数据，并通过保持每套数据恒定、构建基线模型以及使用相同的误差指标评估所有模型来确保你的测试方法有效。
