# 13 数据窗口化和为深度学习创建基线

本章涵盖

+   创建数据窗口

+   实现深度学习的基线模型

在上一章中，我通过介绍深度学习在预测中的理想情况，并概述了三种主要的深度学习模型：单步、多步和多输出，来介绍深度学习用于预测。然后我们进行了数据探索和特征工程，以去除无用的特征并创建有助于我们预测交通量的新特征。完成这个设置后，我们现在准备实现深度学习来预测我们的目标变量，即交通量。

在本章中，我们将构建一个可重用的类，该类将创建数据窗口。这一步可能是本书这一部分最复杂也最有用的主题。应用深度学习进行预测依赖于创建适当的时间窗口并指定输入和标签。一旦完成这些，你就会发现实现不同的模型变得极其简单，这个框架可以用于不同的情况和数据集。

一旦你知道如何创建数据窗口，我们将继续实现基线模型、线性模型和深度神经网络。这将使我们能够衡量这些模型的性能，然后我们可以继续在接下来的章节中转向更复杂的架构。

## 13.1 创建数据窗口

我们将首先创建`DataWindow`类，这将使我们能够适当地格式化数据，以便将其提供给我们的深度学习模型。我们还将为此类添加一个绘图方法，这样我们就可以可视化预测值和实际值。

然而，在深入代码和构建`DataWindow`类之前，理解为什么我们必须为深度学习执行数据窗口化是很重要的。深度学习模型在拟合数据上有一种特别的方式，我们将在下一节中探讨。然后我们将继续前进，并实现`DataWindow`类。

### 13.1.1 探索深度学习模型如何进行时间序列预测的训练

在本书的前半部分，我们在训练集上拟合统计模型，如 SARIMAX，并进行预测。实际上，我们是在拟合一组预定义的函数，这些函数具有特定的阶数（*p*，*d*，*q*）（*P*，*D*，*Q*）[m]，并找出哪个阶数导致了最佳拟合。

对于深度学习模型，我们没有一组函数去尝试。相反，我们让神经网络推导出它自己的函数，这样当它接收输入时，就能生成最佳预测。为了实现这一点，我们执行所谓的*数据窗口化*。这是一个过程，我们在时间序列上定义一系列数据点，并定义哪些是输入，哪些是标签。这样，深度学习模型就可以在输入上拟合，生成预测，将它们与标签进行比较，并重复这个过程，直到它无法提高其预测的准确性。

让我们通过一个数据窗口的例子来了解一下。我们的数据窗口将使用 24 小时的数据来预测接下来的 24 小时。您可能想知道为什么我们只使用 24 小时的数据来生成预测。毕竟，深度学习是数据密集型的，并且用于大型数据集。关键在于数据窗口。单个窗口有 24 个时间步作为输入来生成 24 个时间步的输出。然而，整个训练集被分割成多个窗口，这意味着我们有许多带有输入和标签的窗口，如图 13.1 所示。

![图片](img/13-01.png)

图 13.1 展示了训练集上的数据窗口。输入以方块标记显示，标签以交叉显示。每个数据窗口由 24 个带有方块标记的时间步组成，随后是 24 个带有交叉的标签。

在图 13.1 中，您可以看到我们的训练集交通量的前 400 个时间步。每个数据窗口由 24 个输入时间步和 24 个标签时间步组成（如图 13.2 所示），总长度为 48 个时间步。我们可以使用训练集生成许多数据窗口，因此我们实际上正在利用这些大量的数据。

如您在图 13.2 中看到的，数据窗口的总长度是每个序列长度的总和。在这种情况下，由于我们有 24 个时间步作为输入和 24 个标签，数据窗口的总长度是 48 个时间步。

![图片](img/13-02.png)

图 13.2 展示了数据窗口的一个例子。我们的数据窗口有 24 个时间步作为输入和 24 个时间步作为输出。模型将使用 24 小时的输入来生成 24 小时的预测。数据窗口的总长度是输入和标签长度的总和。在这种情况下，我们总共有 48 个时间步。

您可能会认为我们在浪费大量的训练数据，因为如图 13.2 所示，时间步 24 到 47 是标签。这些标签永远不会作为输入使用吗？当然，它们会。我们将在下一节中实现的`DataWindow`类会生成以*t* = 0 开始的数据窗口。然后它将创建另一组数据窗口，但这次以*t* = 1 开始。然后它将以*t* = 2 开始。这个过程一直持续到训练集中不能有 24 个连续的标签序列，如图 13.3 所示。

![图片](img/13-03.png)

图 13.3 展示了由`DataWindow`类生成的不同数据窗口。您可以看到，通过每次将起点向后移动一个时间步，我们尽可能多地使用训练数据来拟合我们的深度学习模型。

为了提高计算效率，深度学习模型使用**批次**进行训练。批次仅仅是输入到模型进行训练的数据窗口集合，如图 13.4 所示。

![图片](img/13-04.png)

图 13.4 显示了一个批次仅仅是用于训练深度学习模型的数据窗口集合。

图 13.4 展示了 32 个数据窗口大小的批次示例。这意味着 32 个数据窗口被分组在一起用于训练模型。当然，这只是一个批次——`DataWindow`类会根据给定的训练集尽可能多地生成批次。在我们的例子中，我们有一个包含 12,285 行的训练集。如果每个批次有 32 个数据窗口，那么我们将有 12285/32 = 384 个批次。

一次在所有 384 个批次上训练模型称为一个*epoch*。一个 epoch 通常不会导致模型准确度提高，因此模型将根据需要训练尽可能多的 epoch，直到无法提高其预测的准确度。

深度学习中数据窗口的最后一个重要概念是*洗牌*。我在本书的第一章中提到，时间序列数据不能进行洗牌。时间序列数据有顺序，这个顺序必须保持，那么为什么我们在这里要洗牌呢？

在这个上下文中，洗牌发生在批次级别，而不是数据窗口内部——时间序列本身的顺序在每个数据窗口内保持不变。每个数据窗口与其他所有数据窗口独立。因此，在批次中，我们可以洗牌数据窗口，同时仍然保持时间序列的顺序，如图 13.5 所示。洗牌数据不是必需的，但它是推荐的，因为它往往会产生更鲁棒的模型。

![图片](img/13-05.png)

图 13.5 展示了批次中数据窗口的洗牌。每个数据窗口与其他所有数据窗口独立，因此在批次内洗牌数据窗口是安全的。注意，时间序列的顺序在每个数据窗口内保持不变。

现在你已经理解了数据窗口的内部工作原理以及它是如何用于训练深度学习模型的，让我们来实现`DataWindow`类。

### 13.1.2 实现 DataWindow 类

现在我们已经准备好实现`DataWindow`类。这个类具有灵活性的优势，意味着你可以在各种场景中使用它来应用深度学习。完整的代码可以在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH13%26CH14`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH13%26CH14)。

这个类基于输入宽度、标签宽度和位移。输入宽度简单地说就是输入到模型中以进行预测的时间步数。例如，如果我们数据集中的数据是按小时收集的，如果我们向模型提供 24 小时的数据进行预测，那么输入宽度是 24。如果我们只提供 12 小时的数据，那么输入宽度是 12。

标签宽度等同于预测中的时间步数。如果我们只预测一个时间步，标签宽度是 1。如果我们预测一个完整的数据日（按小时数据），标签宽度是 24。

最后，偏移量是输入和预测之间分离的时间步长数。如果我们预测下一个时间步长，偏移量是 1。如果我们预测接下来的 24 小时（使用每小时数据），偏移量是 24。

让我们可视化一些数据窗口，以更好地理解这些参数。图 13.6 显示了一个数据窗口，其中模型根据单个数据点预测下一个数据点。

![](img/13-06.png)

图 13.6 显示了一个数据窗口，其中模型根据单个数据点预测未来的一个时间步长。输入宽度为 1，因为模型只接受 1 个数据点作为输入。标签宽度也为 1，因为模型只输出 1 个时间步长的预测。由于模型预测下一个时间步长，偏移量也是 1。最后，总窗口大小是偏移量和输入宽度的总和，等于 2。

现在，让我们考虑这种情况，即我们向模型提供 24 小时的数据以预测接下来的 24 小时。这种情况下的数据窗口如图 13.7 所示。

![](img/13-07.png)

图 13.7 显示了数据窗口，其中模型使用最后 24 小时的数据预测接下来的 24 小时。输入宽度为 24，标签宽度也为 24。由于输入和预测之间有 24 个时间步长，因此偏移量也是 24。这给出了总窗口大小为 48 个时间步长。

现在，你理解了输入宽度、标签宽度和偏移量的概念后，我们可以创建 `DataWindow` 类并在列表 13.1 中定义其初始化函数。该函数还将接受训练、验证和测试集，因为数据窗口将来自我们的数据集。最后，我们将允许指定目标列。

列表 13.1 定义 `DataWindow` 的初始化函数

```
class DataWindow():
    def __init__(self, input_width, label_width, shift, 
                 train_df=train_df, val_df=val_df, test_df=test_df, 
                 label_columns=None):

        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df

        self.label_columns = label_columns                              ❶
        if label_columns is not None:
            self.label_columns_indices = {name: i for i, name in 
➥ enumerate(label_columns)}                                            ❷
        self.column_indices = {name: i for i, name in 
➥ enumerate(train_df.columns)}                                         ❸

        self.input_width = input_width
        self.label_width = label_width
        self.shift = shift

        self.total_window_size = input_width + shift

        self.input_slice = slice(0, input_width)                        ❹
        self.input_indices = 
➥ np.arange(self.total_window_size)[self.input_slice]                  ❺

        self.label_start = self.total_window_size - self.label_width    ❻
        self.labels_slice = slice(self.label_start, None)               ❼
        self.label_indices = 
➥ np.arange(self.total_window_size)[self.labels_slice]
```

❶ 我们希望预测的列名称

❷ 创建一个包含标签列名称和索引的字典。这将用于绘图。

❸ 创建一个包含每列名称和索引的字典。这将用于将特征与目标变量分开。

❹ 切片函数返回一个切片对象，指定如何切片一个序列。在这种情况下，它表示输入切片从 0 开始，到我们达到 input_width 时结束。

❺ 为输入分配索引。这些对于绘图很有用。

❻ 获取标签开始的索引。在这种情况下，它是总窗口大小减去标签宽度。

❼ 对输入应用相同的步骤也应用于标签。

在列表 13.1 中，你可以看到初始化函数基本上分配变量并管理输入和标签的索引。我们的下一步是将窗口在输入和标签之间分割，以便我们的模型可以根据输入进行预测并测量与标签的错误度量。以下 `split_to_inputs_labels` 函数是在 `DataWindow` 类中定义的。

```
def split_to_inputs_labels(self, features):
    inputs = features[:, self.input_slice, :]           ❶
    labels = features[:, self.labels_slice, :]          ❷
    if self.label_columns is not None:                  ❸
        labels = tf.stack(
            [labels[:,:,self.column_indices[name]] for name in 
➥ self.label_columns],
            axis=-1
        )
    inputs.set_shape([None, self.input_width, None])    ❹
    labels.set_shape([None, self.label_width, None])

    return inputs, labels
```

❶ 使用在 __init__ 中定义的 input_slice 切片窗口以获取输入。

❷ 使用在 __init__ 中定义的 labels_slice 对窗口进行切片以获取标签。

❸ 如果我们有多个目标，我们将堆叠标签。

❹ 形状为[批次，时间，特征]。在此阶段，我们只指定时间维度，允许批次和特征维度稍后定义。

`split_to_inputs_labels`函数将大数据窗口分为两个窗口：一个用于输入，另一个用于标签，如图 13.8 所示。

![图片](img/13-08.png)

图 13.8 `split_to_inputs_labels`函数简单地将大数据窗口分为两个窗口，其中一个包含输入，另一个包含标签。

接下来，我们将定义一个函数来绘制输入数据、预测值和实际值（列表 13.2）。由于我们将处理许多时间窗口，我们只显示三个时间窗口的图表，但这个参数可以很容易地更改。此外，默认标签将是交通量，但我们可以通过指定任何列来更改它。再次强调，这个函数应该包含在`DataWindow`类中。

列表 13.2 绘制数据窗口样本的方法

```
def plot(self, model=None, plot_col='traffic_volume', max_subplots=3):
    inputs, labels = self.sample_batch

    plt.figure(figsize=(12, 8))
    plot_col_index = self.column_indices[plot_col]
    max_n = min(max_subplots, len(inputs))

    for n in range(max_n):
        plt.subplot(3, 1, n+1)
        plt.ylabel(f'{plot_col} [scaled]')
        plt.plot(self.input_indices, inputs[n, :, plot_col_index],
                 label='Inputs', marker='.', zorder=-10)          ❶

        if self.label_columns:
          label_col_index = self.label_columns_indices.get(plot_col, 
➥ None)
        else:
          label_col_index = plot_col_index

        if label_col_index is None:
          continue

        plt.scatter(self.label_indices, labels[n, :, label_col_index],
                    edgecolors='k', marker='s', label='Labels', 
➥ c='green', s=64)                                               ❷
        if model is not None:
          predictions = model(inputs)
          plt.scatter(self.label_indices, predictions[n, :, 
➥ label_col_index],
                      marker='X', edgecolors='k', label='Predictions',
                      c='red', s=64)                              ❸

        if n == 0:
          plt.legend()

    plt.xlabel('Time (h)')
```

❶ 绘制输入值。它们将以连续的蓝色线条和点表示。

❷ 绘制标签或实际值。它们将以绿色方块的形式出现。

❸ 绘制预测值。它们将以红色十字形出现。

我们几乎完成了`DataWindow`类的构建。最后一项主要逻辑是将我们的数据集格式化为张量，以便它们可以被喂给我们的深度学习模型。TensorFlow 附带一个非常有用的函数`timeseries_dataset_from_array`，它根据一个数组创建一个滑动窗口数据集。

```
def make_dataset(self, data):
    data = np.array(data, dtype=np.float32)
    ds = tf.keras.preprocessing.timeseries_dataset_from_array(
        data=data,                                 ❶
        targets=None,                              ❷
        sequence_length=self.total_window_size,    ❸
        sequence_stride=1,                         ❹
        shuffle=True,                              ❺
        batch_size=32                              ❻
    )

    ds = ds.map(self.split_to_inputs_labels)
    return ds
```

❶ 输入数据。这对应于我们的训练集、验证集或测试集。

❷ 目标设置为 None，因为它们由 split_to_input_labels 函数处理。

❸ 定义数组的总长度，它等于总窗口长度。

❹ 定义每个序列之间的时间步数。在我们的案例中，我们希望序列是连续的，因此 sequence_stride=1。

❺ 打乱序列。请注意，数据仍然是按时间顺序排列的。我们只是在序列的顺序上进行打乱，这使得模型更加鲁棒。

❻ 定义单个批次中的序列数量。

记住，我们在批次中打乱序列。这意味着在每个序列内部，数据是按时间顺序排列的。然而，在 32 个序列的批次中，我们可以也应该打乱它们，以使我们的模型更加鲁棒，并减少过拟合的风险。

我们将通过定义一些属性来结束`DataWindow`类的定义，这些属性将应用于训练、验证和测试集上的`make_dataset`函数。我们还将创建一个样本批次，并将其在类内部缓存，用于绘图目的。

```
@property
def train(self):
    return self.make_dataset(self.train_df)

@property
def val(self):
    return self.make_dataset(self.val_df)

@property
def test(self):
    return self.make_dataset(self.test_df)

@property
def sample_batch(self):                           ❶
    result = getattr(self, '_sample_batch', None)
    if result is None:
        result = next(iter(self.train))
        self._sample_batch = result
    return result
```

❶ 获取用于绘图目的的样本批次数据。如果样本批次不存在，我们将检索一个样本批次并将其缓存。

我们现在已经完成了`DataWindow`类。完整的类，包括所有方法和属性，如列表 13.3 所示。

列表 13.3 完整的`DataWindow`类

```
class DataWindow():
    def __init__(self, input_width, label_width, shift, 
                 train_df=train_df, val_df=val_df, test_df=test_df, 
                 label_columns=None):

        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df

        self.label_columns = label_columns
        if label_columns is not None:
            self.label_columns_indices = {name: i for i, name in 
➥ enumerate(label_columns)}
        self.column_indices = {name: i for i, name in 
➥ enumerate(train_df.columns)}

        self.input_width = input_width
        self.label_width = label_width
        self.shift = shift

        self.total_window_size = input_width + shift

        self.input_slice = slice(0, input_width)
        self.input_indices = 
➥ np.arange(self.total_window_size)[self.input_slice]

        self.label_start = self.total_window_size - self.label_width
        self.labels_slice = slice(self.label_start, None)
        self.label_indices = 
➥ np.arange(self.total_window_size)[self.labels_slice]

    def split_to_inputs_labels(self, features):
        inputs = features[:, self.input_slice, :]
        labels = features[:, self.labels_slice, :]
        if self.label_columns is not None:
            labels = tf.stack(
                [labels[:,:,self.column_indices[name]] for name in 
➥ self.label_columns],
                axis=-1
            )
        inputs.set_shape([None, self.input_width, None])
        labels.set_shape([None, self.label_width, None])

        return inputs, labels

    def plot(self, model=None, plot_col='traffic_volume', max_subplots=3):
        inputs, labels = self.sample_batch
        plt.figure(figsize=(12, 8))
        plot_col_index = self.column_indices[plot_col]
        max_n = min(max_subplots, len(inputs))

        for n in range(max_n):
            plt.subplot(3, 1, n+1)
            plt.ylabel(f'{plot_col} [scaled]')
            plt.plot(self.input_indices, inputs[n, :, plot_col_index],
                     label='Inputs', marker='.', zorder=-10)

            if self.label_columns:
              label_col_index = self.label_columns_indices.get(plot_col, 
➥ None)
            else:
              label_col_index = plot_col_index

            if label_col_index is None:
              continue

            plt.scatter(self.label_indices, labels[n, :, label_col_index],
                        edgecolors='k', marker='s', label='Labels', 
➥ c='green', s=64)
            if model is not None:
              predictions = model(inputs)
              plt.scatter(self.label_indices, predictions[n, :, 
➥ label_col_index],
                          marker='X', edgecolors='k', label='Predictions',
                          c='red', s=64)

            if n == 0:
              plt.legend()

        plt.xlabel('Time (h)')

    def make_dataset(self, data):
        data = np.array(data, dtype=np.float32)
        ds = tf.keras.preprocessing.timeseries_dataset_from_array(
            data=data,
            targets=None,
            sequence_length=self.total_window_size,
            sequence_stride=1,
            shuffle=True,
            batch_size=32
        )

        ds = ds.map(self.split_to_inputs_labels)
        return ds

    @property
    def train(self):
        return self.make_dataset(self.train_df)

    @property
    def val(self):
        return self.make_dataset(self.val_df)
    @property
    def test(self):
        return self.make_dataset(self.test_df)

    @property
    def sample_batch(self):
        result = getattr(self, '_sample_batch', None)
        if result is None:
            result = next(iter(self.train))
            self._sample_batch = result
        return result
```

目前，`DataWindow`类可能看起来有点抽象，但我们将很快使用它来应用基线模型。我们将在这本书的深度学习部分的每一章中使用这个类，所以您将逐渐驯服这段代码，并欣赏测试不同深度学习架构的简便性。

## 13.2 应用基线模型

随着`DataWindow`类的完成，我们准备好使用它了。我们将应用基线模型作为单步、多步和多输出模型。您将看到，当我们拥有正确的数据窗口时，它们的实现是相似的，并且极其简单。

回想一下，基线被用作基准来评估更复杂的模型。如果一个模型的表现优于另一个模型，那么它就是性能良好的，因此构建基线是建模的重要步骤。

### 13.2.1 单步基线模型

我们首先将实现一个单步模型作为基线。在单步模型中，输入是一个时间步长，输出是下一个时间步长的预测。

第一步是生成一个数据窗口。由于我们正在定义一个单步模型，输入宽度为 1，标签宽度为 1，偏移量也为 1，因为模型预测下一个时间步长。我们的目标变量是交通量。

```
single_step_window = DataWindow(input_width=1, label_width=1, shift=1, 
➥ label_columns=['traffic_volume'])
```

为了绘图目的，我们还将定义一个更宽的窗口，这样我们就可以可视化我们模型的多项预测。否则，我们只能可视化一个输入数据点和一项输出预测，这并不很有趣。

```
wide_window = DataWindow(input_width=24, label_width=24, shift=1, 
➥ label_columns=['traffic_volume'])
```

在这种情况下，我们可以做出的最简单的预测是最后一个观察到的值。基本上，预测仅仅是输入数据点。这是通过`Baseline`类实现的。正如您在下面的列表中可以看到的，`Baseline`类也可以用于多输出模型。现在，我们将仅关注单步模型。

列表 13.4 返回输入数据作为预测的类

```
class Baseline(Model):
    def __init__(self, label_index=None):
        super().__init__()
        self.label_index = label_index

    def call(self, inputs):
        if self.label_index is None:                ❶
            return inputs

        elif isinstance(self.label_index, list):    ❷
            tensors = []
            for index in self.label_index:
                result = inputs[:, :, index]
                result = result[:, :, tf.newaxis]
                tensors.append(result)
            return tf.concat(tensors, axis=-1)

        result = inputs[:, :, self.label_index]     ❸
        return result[:,:,tf.newaxis]
```

❶ 如果没有指定目标，我们将返回所有列。这对于所有列都需要预测的多输出模型很有用。

❷ 如果我们指定了一个目标列表，它将只返回指定的列。同样，这也用于多输出模型。

❸ 返回给定目标变量的输入。

定义了类之后，我们现在可以初始化模型并编译它以生成预测。为此，我们将找到我们的目标列`traffic_volume`的索引，并将其传递给`Baseline`。请注意，TensorFlow 要求我们提供一个损失函数和评估指标。在这种情况下，以及在整个深度学习章节中，我们将使用均方误差（MSE）作为损失函数——它惩罚大误差，并且通常会产生拟合良好的模型。对于评估指标，我们将使用平均绝对误差（MAE），因为它易于解释。

```
column_indices = {name: i for i, name in enumerate(train_df.columns)}    ❶

baseline_last = Baseline(label_index=column_indices['traffic_volume'])   ❷

baseline_last.compile(loss=MeanSquaredError(), 
➥ metrics=[MeanAbsoluteError()])                                        ❸
```

❶ 生成一个包含训练集中每个列名称和索引的字典。

❷ 在基线类中传递目标列的索引。

❸ 编译模型以生成预测。

现在，我们将评估我们的基线在验证集和测试集上的性能。使用 TensorFlow 构建的模型方便地带有`evaluate`方法，这允许我们将预测与实际值进行比较，并计算误差指标。

```
val_performance = {}                                             ❶
performance = {}                                                 ❷

val_performance['Baseline - Last'] = 
➥ baseline_last.evaluate(single_step_window.val)                ❸
performance['Baseline - Last'] = 
➥ baseline_last.evaluate(single_step_window.test, verbose=0)    ❹
```

❶ 创建一个字典来存储模型在验证集上的 MAE。

❷ 创建一个字典来存储模型在测试集上的 MAE。

❸ 在验证集上存储基线的 MAE。

❹ 在测试集上存储基线的 MAE。

太好了，我们已经成功构建了一个预测最后一个已知值的基线，并对其进行了评估。我们可以使用`DataWindow`类的`plot`方法可视化预测结果。请记住使用`wide_window`来查看不仅仅是两个数据点。

```
wide_window.plot(baseline_last)
```

在图 13.9 中，标签是正方形，预测是交叉。每个时间步的交叉只是最后一个已知值，这意味着我们有一个按预期工作的基线。你的图表可能与图 13.9 不同，因为每次初始化数据窗口时缓存的样本批次都会改变。

![图 13.9](img/13-09.png)

图 13.9 我们基线单步模型在样本批次中的三个序列上的预测。每个时间步的预测是最后一个已知值，这意味着我们的基线按预期工作。

我们可以选择打印基线在测试集上的 MAE。

```
print(performance['Baseline - Last'][1])
```

这返回了一个 MAE 为 0.081。更复杂的模型应该比基线表现更好，从而产生更小的 MAE。

### 13.2.2 多步基线模型

在上一节中，我们构建了一个单步基线模型，它简单地预测了最后一个已知值。对于多步模型，我们将预测未来超过一个时间步。在这种情况下，我们将根据 24 小时的输入预测接下来 24 小时的数据流量。

再次强调，第一步是生成适当的数据窗口。因为我们希望使用 24 小时的输入预测未来 24 个时间步，所以输入宽度是 24，标签宽度是 24，偏移量也是 24。

```
multi_window = DataWindow(input_width=24, label_width=24, shift=24, 
➥ label_columns=['traffic_volume'])
```

在生成数据窗口后，我们现在可以专注于实现基线模型。在这种情况下，有两种合理的基线：

+   预测接下来 24 个时间步的最后一个已知值。

+   预测接下来的 24 个时间步的最后一个 24 个时间步。

考虑到这一点，让我们实现第一个基线，我们将简单地重复下一个 24 个时间步内的最后一个已知值。

预测最后一个已知值

为了预测最后一个已知值，我们将定义一个`MultiStepLastBaseline`类，它简单地接受输入并在 24 个时间步内重复输入序列的最后一个值。这作为模型的预测。

```
class MultiStepLastBaseline(Model):
    def __init__(self, label_index=None):
        super().__init__()
        self.label_index = label_index

    def call(self, inputs):
        if self.label_index is None:
            return tf.tile(inputs[:, -1:, :], [1, 24, 1])               ❶
        return tf.tile(inputs[:, -1:, self.label_index:], [1, 24, 1])   ❷
```

❶ 如果未指定目标，则返回接下来 24 个时间步内所有列的最后一个已知值。

❷ 返回目标列接下来 24 个时间步的最后一个已知值。

接下来，我们将初始化类并指定目标列。然后我们将重复上一节中的相同步骤，编译模型并在验证集和测试集上评估它。

```
ms_baseline_last = 
➥ MultiStepLastBaseline(label_index=column_indices['traffic_volume'])

ms_baseline_last.compile(loss=MeanSquaredError(), 
➥ metrics=[MeanAbsoluteError()])

ms_val_performance = {}
ms_performance = {}
ms_val_performance['Baseline - Last'] = 
➥ ms_baseline_last.evaluate(multi_window.val)
ms_performance['Baseline - Last'] = 
➥ ms_baseline_last.evaluate(multi_window.test, verbose=0)
```

我们现在可以使用 `DataWindow` 的 `plot` 方法可视化预测。结果如图 13.10 所示。

```
multi_window.plot(ms_baseline_last)
```

![](img/13-10.png)

图 13.10 预测下一个 24 个时间步长的最后一个已知值。我们可以看到，预测值（以十字形表示）对应于输入序列的最后一个值，因此我们的基线表现符合预期。

再次，我们可以选择性地打印基线的 MAE。从图 13.10 中，我们可以预期它相当高，因为标签和预测之间存在很大的差异。

```
print(ms_performance['Baseline - Last'][1])
```

这给出了 0.347 的 MAE。现在让我们看看是否可以通过简单地重复输入序列来构建一个更好的基线。

重复输入序列

让我们实现第二个基线，用于多步模型，它简单地返回输入序列。这意味着下一个 24 小时的预测将仅仅是最后一个已知的 24 小时数据。这是通过 `RepeatBaseline` 类实现的。

```
class RepeatBaseline(Model):
    def __init__(self, label_index=None):
        super().__init__()
        self.label_index = label_index

    def call(self, inputs):
        return inputs[:, :, self.label_index:]    ❶
```

❶ 返回给定目标列的输入序列。

现在我们可以初始化基线模型并生成预测。请注意，损失函数和评估指标保持不变。

```
ms_baseline_repeat = 
➥ RepeatBaseline(label_index=column_indices['traffic_volume'])

ms_baseline_repeat.compile(loss=MeanSquaredError(), 
➥ metrics=[MeanAbsoluteError()])

ms_val_performance['Baseline - Repeat'] = 
➥ ms_baseline_repeat.evaluate(multi_window.val)
ms_performance['Baseline - Repeat'] = 
➥ ms_baseline_repeat.evaluate(multi_window.test, verbose=0)
```

接下来，我们可以可视化预测结果。结果如图 13.11 所示。

![](img/13-11.png)

图 13.11 将输入序列作为预测。您将看到预测（以十字形表示）与输入序列完全匹配。您还会注意到许多预测与标签重叠，这表明这个基线表现相当好。

这个基线表现良好。这是可以预料的，因为我们已经在上一章中识别出了日季节性。这个基线相当于预测最后一个已知的季节。

再次，我们可以打印测试集上的 MAE 以验证我们确实有一个比简单地预测最后一个已知值更好的基线。

```
print(ms_performance['Baseline - Repeat'][1])
```

这给出了 0.341 的 MAE，低于预测最后一个已知值获得的 MAE。因此，我们已经成功构建了一个更好的基线。

### 13.2.3 多输出基线模型

我们将要介绍的最后一类模型是多输出模型。在这种情况下，我们希望使用单个输入数据点预测下一个时间步长的交通量和温度。本质上，我们是在交通量和温度上应用单步模型，使其成为多输出模型。

再次，我们将从定义数据窗口开始，但在这里我们将定义两个窗口：一个用于训练，另一个用于可视化。由于模型接收一个数据点并输出一个预测，我们希望初始化一个宽的数据窗口来可视化多个时间步长的多个预测。

```
mo_single_step_window = DataWindow(input_width=1, label_width=1, shift=1, 
➥ label_columns=['temp','traffic_volume'])                               ❶
mo_wide_window = DataWindow(input_width=24, label_width=24, shift=1, 
➥ label_columns=['temp','traffic_volume'])
```

❶ 注意，我们传递了 temp 和 traffic_volume，因为那是我们的多输出模型的两个目标。

然后，我们将使用为单步模型定义的 `Baseline` 类。回想一下，这个类可以输出一系列目标中的最后已知值。

列表 13.5 返回输入数据作为预测的类

```
class Baseline(Model):
    def __init__(self, label_index=None):
        super().__init__()
        self.label_index = label_index

    def call(self, inputs):
        if self.label_index is None:                ❶
            return inputs

        elif isinstance(self.label_index, list):    ❷
            tensors = []
            for index in self.label_index:
                result = inputs[:, :, index]
                result = result[:, :, tf.newaxis]
                tensors.append(result)
            return tf.concat(tensors, axis=-1)
        result = inputs[:, :, self.label_index]     ❸
        return result[:,:,tf.newaxis]
```

❶ 如果没有指定目标，我们返回所有列。这对于所有列都需要预测的多输出模型很有用。

❷ 如果我们指定了一个目标列表，它将只返回这些指定的列。同样，这用于多输出模型。

❸ 返回给定目标变量的输入。

在多输出模型的情况下，我们必须简单地传递 temp 和 traffic_volume 列的索引，以输出相应变量的最后已知值作为预测。

```
print(column_indices['traffic_volume'])    ❶
print(column_indices['temp'])              ❷

mo_baseline_last = Baseline(label_index=[0, 2])
```

❶ 输出 2

❷ 输出 0

使用初始化了我们的两个目标变量的基线，我们现在可以编译模型并评估它。

```
mo_val_performance = {}
mo_performance = {}

mo_val_performance['Baseline - Last'] = 
➥ mo_baseline_last.evaluate(mo_wide_window.val)
mo_performance['Baseline - Last'] = 
➥ mo_baseline_last.evaluate(mo_wide_window.test, verbose=0)
```

最后，我们可以将预测值与实际值进行可视化。默认情况下，我们的 `plot` 方法将在 *y*-轴上显示交通量，使我们能够快速显示我们的一个目标，如图 13.12 所示。

```
mo_wide_window.plot(mo_baseline_last)
```

![图片](img/13-12.png)

图 13.12 预测交通量的最后已知值

图 13.12 没有显示任何令人惊讶的内容，因为我们已经在构建单步基线模型时看到了这些结果。多输出模型的特点是，我们还有温度的预测值。当然，我们也可以通过在 `plot` 方法中指定目标来可视化温度的预测值。结果如图 13.13 所示。

```
mo_wide_window.plot(model=mo_baseline_last, plot_col='temp')
```

![图片](img/13-13.png)

图 13.13 预测温度的最后已知值。预测值（交叉点）等于前一个数据点，因此我们的基线模型表现如预期。

我们还可以打印基线模型的 MAE。

```
print(mo_performance['Baseline - Last'])
```

我们在测试集上获得了一个 MAE 为 0.047。在下一章中，我们将开始构建更复杂的模型，它们的 MAE 应该会更低，因为它们将被训练以拟合数据。

## 13.3 下一步

在本章中，我们涵盖了创建数据窗口的关键步骤，这将使我们能够快速构建任何类型的模型。然后我们继续为每种类型的模型构建基线模型，这样我们就有基准可以比较，当我们稍后在章节中构建更复杂的模型时。

当然，构建基线模型还不是深度学习应用。在下一章中，我们将实现线性模型和深度神经网络，看看这些模型是否已经比简单的基线模型更有效。

## 13.4 练习

在上一章中，作为练习，我们为深度学习建模准备了空气污染数据集。现在我们将使用训练集、验证集和测试集来构建基线模型并评估它们。

对于每种类型的模型，遵循概述的步骤。请记住，单步和多步模型的目标是 NO[2]的浓度，而多输出模型的目标是 NO[2]的浓度和温度。完整的解决方案可在 GitHub 上找到：[`github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH13%26CH14`](https://github.com/marcopeix/TimeSeriesForecastingInPython/tree/master/CH13%26CH14)。

1.  对于单步模型

    1.  建立一个基线模型，预测最后已知值。

    1.  绘制其图形。

    1.  使用平均绝对误差（MAE）评估其性能，并将其存储在字典中以供比较。

1.  对于多步模型

    1.  建立一个基线模型，在 24 小时的时间范围内预测最后已知值。

    1.  建立一个基线模型，重复最后 24 小时的数据。

    1.  绘制两个模型的预测结果。

    1.  使用 MAE 评估两个模型，并存储它们的性能。

1.  对于多输出模型

    1.  建立一个基线模型，预测最后已知值。

    1.  绘制其图形。

    1.  使用 MAE 评估其性能，并将其存储在字典中以供比较。

## 摘要

+   数据窗口化在深度学习中至关重要，可以将数据格式化为模型的输入和标签。

+   `DataWindow`类可以轻松地用于任何情况，并且可以根据您的喜好进行扩展。在您自己的项目中使用它。

+   深度学习模型需要一个损失函数和评估指标。在我们的案例中，我们选择了均方误差（MSE）作为损失函数，因为它对大误差进行惩罚，并倾向于产生更好的拟合模型。评估指标是平均绝对误差（MAE），因为它易于解释。
