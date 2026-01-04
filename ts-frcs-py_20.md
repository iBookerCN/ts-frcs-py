# 17 使用预测来做出更多预测

本章涵盖

+   检查自回归 LSTM（ARLSTM）架构

+   发现 ARLSTM 的局限性

+   实现 ARLSTM

在上一章中，我们检查并构建了一个卷积神经网络（CNN）。我们甚至将其与 LSTM 架构结合，以测试我们是否能够超越 LSTM 模型。结果混合，因为 CNN 模型作为单步模型表现较差，作为多步模型表现最佳，作为多输出模型表现相等。

现在，我们将完全专注于多步模型，因为它们都一次性输出整个预测序列。我们将修改这种行为，并逐步输出预测序列，使用过去的预测来做出新的预测。这样，模型将创建滚动预测，但使用自己的预测来指导输出。

这种架构通常与 LSTM 一起使用，称为*自回归 LSTM*（ARLSTM）。在本章中，我们将首先探讨 ARLSTM 模型的一般架构，然后我们将使用 Keras 构建它，以查看我们是否可以构建一个新的顶级多步模型。

## 17.1 检查 ARLSTM 架构

我们已经构建了许多多步模型，所有这些模型都输出未来 24 小时的交通量预测。每个模型都在一次操作中生成整个预测序列，这意味着我们可以立即从模型中获得 24 个值。

为了说明目的，让我们考虑一个只有 LSTM 层的简单模型。图 17.1 展示了我们迄今为止构建的多步模型的一般架构。每个模型都有输入进来，通过一个层，无论是`LSTM`、`Dense`还是`Conv1D`，最终产生一个 24 个值的序列。这种架构强制输出 24 个值。

![图片](img/17-01.png)

图 17.1 展示了具有 LSTM 层的单次多步模型。我们构建的所有多步模型都具有这种通用架构。LSTM 层可以很容易地被 CNN 层或密集层替换。

但如果我们想要更长的序列或更短的序列呢？如果我们只想预测接下来的 8 小时，或者预测接下来的 48 小时呢？在这种情况下，我们必须重新调整数据窗口并重新训练模型，这可能会是一项相当多的工作。

相反，我们可以选择一个自回归深度学习模型。如图 17.2 所示，每个预测都会被送回模型，允许它生成下一个预测。这个过程会重复进行，直到我们获得所需长度的序列。

![图片](img/17-02.png)

图 17.2 自回归 LSTM 模型。此模型在*t*[24]处返回第一个预测，并将其送回模型以生成*t*[25]处的预测。这个过程会重复进行，直到获得所需的输出长度。再次强调，这里展示了一个 LSTM 层，但它可以是 CNN 层或密集层。

你可以看到，使用自回归深度学习架构生成任何序列长度是多么容易。这种方法还有一个额外的优势，即允许我们预测不同时间尺度的时序，如小时、天或月，同时避免需要重新训练新模型。这是 Google DeepMind 构建 WaveNet ([`deepmind.com/blog/article/wavenet-generative-model-raw-audio`](https://deepmind.com/blog/article/wavenet-generative-model-raw-audio)) 所采用的架构，该模型生成原始音频序列。在时序的背景下，DeepAR ([`mng.bz/GEoV`](http://mng.bz/GEoV)) 是一种使用自回归循环神经网络实现最先进结果的方法。

然而，自回归深度学习模型存在一个主要的缺点，即误差的累积。我们已经预测了许多时间序列，并且我们知道我们的预测值和实际值之间总是存在一些差异。这种误差随着它被反馈回模型而累积，这意味着后续的预测将比早期的预测有更大的误差。因此，尽管自回归深度学习架构看起来很强大，但它可能不是特定问题的最佳解决方案。因此，使用严格的测试协议非常重要，这正是我们从第十三章开始就一直在开发的。

尽管如此，将这个模型添加到你的时间序列预测方法工具箱中是很好的。在下一节中，我们将编写一个自回归 LSTM 模型来预测接下来的 24 小时。我们将将其性能与之前的多步模型进行比较。

## 17.2 构建自回归 LSTM 模型

现在，我们已经准备好在 Keras 中编写我们自己的自回归深度学习模型。具体来说，我们将编写一个 ARLSTM 模型，因为我们的实验表明 LSTM 模型在多步模型中实现了最佳性能。因此，我们将尝试通过使其自回归来进一步改进这个模型。

和往常一样，请确保你在笔记本或 Python 脚本中可以访问 `DataWindow` 类和 `compile_and_fit` 函数。它们与第十三章中开发的版本相同。

注意：在任何时候，都可以自由查阅 GitHub 上本章的源代码：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH17`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH17)。

第一步是阅读训练集、验证集和测试集。

```
train_df = pd.read_csv('../data/train.csv', index_col=0)
val_df = pd.read_csv('../data/val.csv', index_col=0)
test_df = pd.read_csv('../data/test.csv', index_col=0)
```

接下来，我们将定义我们的数据窗口。在这种情况下，我们将重用之前用于 LSTM 模型的数据窗口。输入和标签序列将各有 24 个时间步长。我们将指定一个 `shift` 为 24，以便模型输出 24 个预测。我们的目标仍然是交通量。

```
multi_window = DataWindow(input_width=24, label_width=24, shift=24, 
➥ label_columns=['traffic_volume'])
```

现在我们将用名为 `AutoRegressive` 的类包装我们的模型，该类继承自 Keras 中的 `Model` 类。这使得我们可以访问输入和输出。这样，我们将能够指定输出应在每个预测步骤成为输入。

我们将首先在我们的 `AutoRegressive` 类中定义 `__init__` 函数。此函数接受三个参数：

+   `self` — 指向 `AutoRegressive` 类的实例。

+   `units` — 表示层中的神经元数量。

+   `out_steps` — 表示预测序列的长度。在这种情况下，它是 24。

然后，我们将使用三个不同的 Keras 层：`Dense` 层、`RNN` 层和 `LSTMCell` 层。`LSTMCell` 层是比 `LSTM` 层更底层的层。它允许我们访问更细粒度的信息，例如状态和预测，然后我们可以操作这些信息，将输出作为输入反馈到模型中。至于 `RNN` 层，它用于在输入数据上训练 `LSTMCell` 层。其输出随后通过 Dense 层生成预测。这是完整的 `__init__` 函数：

```
class AutoRegressive(Model):
    def __init__(self, units, out_steps):                        ❶
        super().__init__()
        self.out_steps = out_steps
        self.units = units
        self.lstm_cell = LSTMCell(units)                         ❷
        self.lstm_rnn = RNN(self.lstm_cell, return_state=True)   ❸
        self.dense = Dense(train_df.shape[1])                    ❹
```

❶ 层中的神经元数量由 units 定义，预测序列的长度由 out_steps 定义。

❷ LSTMCell 层是一个低级类，它允许我们访问更细粒度的信息，例如状态和输出。

❸ RNN 层包裹了 LSTMCell 层，这使得在数据上训练 LSTM 更加容易。

❹ 预测来自这个 Dense 层。

初始化完成后，下一步是定义一个输出第一个预测的函数。由于这是一个自回归模型，该预测随后被反馈到模型中作为输入以生成下一个预测。因此，我们必须有一种方法在进入自回归循环之前捕获那个非常第一个预测。

因此，我们将定义 `warmup` 函数，该函数复制单步 LSTM 模型。我们将简单地将输入传递到 `lstm_rnn` 层，从 Dense 层获取预测，并返回预测和状态。

```
def warmup(self, inputs):
    x, *state = self.lstm_rnn(inputs)    ❶
    prediction = self.dense(x)           ❷

    return prediction, state
```

❶ 将输入通过 LSTM 层。输出被发送到 Dense 层。

❷ 从 Dense 层获取预测。

现在我们有了一种捕获第一次预测的方法，我们可以定义 `call` 函数，该函数将运行一个循环以生成长度为 `out_steps` 的预测序列。请注意，函数必须命名为 `call`，因为它是被 Keras 隐式调用的；如果命名不同，将导致错误。

由于我们使用的是低级类 `LSTMCell`，我们必须手动传入前一个状态。一旦循环完成，我们将我们的预测堆叠起来，并确保它们具有正确的输出形状，使用 `transpose` 方法。

```
def call(self, inputs, training=None):
    predictions = []                                      ❶
    prediction, state = self.warmup(inputs)               ❷

    predictions.append(prediction)                        ❸

    for n in range(1, self.out_steps):
        x = prediction                                    ❹
        x, state = self.lstm_cell(x, states=state, training=training)

        prediction = self.dense(x)                        ❺
        predictions.append(prediction)

    predictions = tf.stack(predictions)                   ❻
    predictions = tf.transpose(predictions, [1, 0, 2])    ❼

    return predictions
```

❶ 初始化一个空列表以收集所有预测。

❷ 首次预测是通过 warmup 函数获得的。

❸ 将第一个预测放入预测列表中。

❹ 预测成为下一个的输入。

❺ 使用前一个预测作为输入生成一个新的预测。

❻ 将所有预测值堆叠起来。到目前为止，我们有一个形状（time, batch, features）。它必须改为（batch, time, features）。

❼ 使用转置来获取所需的形状（batch, time, features）。

完整的类定义如下所示。

列表 17.1 定义一个类来实现 ARLSTM 模型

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

我们现在已经定义了我们的`AutoRegressive`类，它实现了一个自回归 LSTM 模型。我们可以使用它并在我们的数据上训练一个模型。我们将使用 32 个单元和一个输出序列长度为 24 个时间步长来初始化它，因为多步模型的目的是预测接下来的 24 小时。

```
AR_LSTM = AutoRegressive(units=32, out_steps=24)
```

接下来，我们将编译模型，训练它，并存储其性能指标。

```
history = compile_and_fit(AR_LSTM, multi_window)

ms_val_performance = {}
ms_performance = {}

ms_val_performance['AR - LSTM'] = AR_LSTM.evaluate(multi_window.val)
ms_performance['AR - LSTM'] = AR_LSTM.evaluate(multi_window.test, 
➥ verbose=0)
```

我们可以通过使用`DataWindow`类的`plot`方法来可视化模型的预测值与实际值。

```
multi_window.plot(AR_LSTM)
```

在图 17.3 中，许多预测值非常接近实际值，有时甚至与之重叠。这表明我们有一个相当准确的模型。

![](img/17-03.png)

图 17.3 使用 ARLSTM 模型预测未来 24 小时的交通量。许多预测值（以交叉表示）与实际值（以正方形表示）重叠，这意味着我们有一个相当准确的模型。

这种视觉检查不足以确定我们是否有一个新的顶级模型，因此我们将显示其与所有先前多步模型的 MAE。结果如图 17.4 所示，显示我们的自回归 LSTM 模型在验证集上实现了 0.063 的 MAE，在测试集上实现了 0.049 的 MAE。这个分数比 CNN、CNN + LSTM 模型以及简单的 LSTM 模型都要好。因此，ARLSTM 模型成为了顶级的多步模型。

![](img/17-04.png)

图 17.4 所有我们的多步模型在验证集和测试集上的 MAE。ARLSTM 模型的 MAE 低于 CNN、CNN + LSTM 模型以及简单的 LSTM 模型。

总是记住，每个模型的性能都取决于所涉及的问题。这里的要点不是 ARLSTM 总是最好的模型，而是它是这种情况下的最佳性能模型。对于另一个问题，你可能会找到另一个冠军模型。如果你从第十三章开始就一直在完成练习，你现在已经看到了这种情况的发生。记住，自第十三章以来我们构建的每个模型都是为了成为你工具箱中的另一个工具，帮助你最大化解决时间序列预测问题的机会。

## 17.3 下一步

这章相当简短，因为它建立在我们已经覆盖的概念之上，例如 LSTM 架构和数据窗口。

在我们的例子中，自回归 LSTM 模型优于简单的 LSTM 多步模型，并且比 CNN 模型表现更好。再次强调，这并不意味着 ARLSTM 模型总是会优于 CNN 模型或简单的 LSTM 模型。每个问题都是独特的，不同的架构可能对不同的问题产生最佳性能。重要的是，你现在有一系列可以测试和适应每个问题的模型，以找到可能的最佳解决方案。

这几乎完成了本书的深度学习部分。在下一章中，我们将应用我们对时间序列预测深度学习方法的了解，在一个综合项目中。和以前一样，将提供一个问题和数据集，我们必须生成一个预测模型来解决问题。

## 17.4 练习

从第十三章开始的练习中，我们已经构建了许多模型来预测北京的空气质量，使用了三种类型的模型（单步、多步和多输出）。现在我们将使用一个 ARLSTM 模型构建最后一个多步模型。解决方案可以在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH17`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH17)。

1.  对于多步模型：

    1.  构建一个 ARLSTM 模型。

    1.  绘制其预测图。

    1.  使用平均绝对误差（MAE）评估模型，并存储 MAE 以进行比较。

    1.  ARLSTM 模型是冠军模型吗？

当然，你可以自由地进一步实验。例如，你可以改变单元的数量，看看它如何影响模型的表现。

## 摘要

+   深度学习中的自回归架构催生了最先进的模型，如 WaveNet 和 DeepAR。

+   一个自回归深度学习模型生成一系列预测，但每个预测都会作为输入反馈到模型中。

+   关于自回归深度学习模型的一个注意事项是，随着序列长度的增加，错误会累积。因此，一个早期的错误预测可能会对晚期的预测产生重大影响。
