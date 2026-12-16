# experiment6
# 基于 Inception-v3 的 Fashion-MNIST 图像分类实验
## 姓名：彭艺琼 学号：202410315019
## 指导老师：胡政伟
## 一、实验目的

1. 熟悉 PyTorch 深度学习框架，掌握图像分类任务的基本实现流程。
2. 理解卷积神经网络（CNN）的基本原理，了解 Inception-v3 网络结构。
3. 学习迁移学习的基本方法，利用预训练模型完成 Fashion-MNIST 数据集的十分类任务。
4. 掌握图像预处理、数据加载、模型训练、模型测试及结果可视化的方法。
5. 通过损失曲线、准确率曲线、混淆矩阵和卷积层特征图分析模型的分类效果。

## 二、实验环境

- 编程语言：Python
- 深度学习框架：PyTorch
- 图像数据集：Fashion-MNIST
- 模型：Inception-v3
- 主要依赖库：
  - torch
  - torchvision
  - numpy
  - torchsummary
  - matplotlib（用于实验结果可视化）

## 三、实验原理

### 3.1 Fashion-MNIST 数据集

本实验使用 Fashion-MNIST 数据集进行图像分类。该数据集包含10个类别，分别为：

| 标签 | 类别名称 |
|---|---|
| 0 | T-shirt/top（T恤） |
| 1 | Trouser（裤子） |
| 2 | Pullover（套头衫） |
| 3 | Dress（连衣裙） |
| 4 | Coat（外套） |
| 5 | Sandal（凉鞋） |
| 6 | Shirt（衬衫） |
| 7 | Sneaker（运动鞋） |
| 8 | Bag（包） |
| 9 | Ankle boot（短靴） |

Fashion-MNIST 原始图像为灰度图像。本实验通过图像预处理，将图像调整为299×299像素，并转换为3通道灰度图像，以满足 Inception-v3 网络的输入要求。

### 3.2 Inception-v3 网络

本实验采用 torchvision 提供的预训练 Inception-v3 模型。

Inception-v3 是一种经典的卷积神经网络，通过 Inception 模块并行使用不同大小的卷积核提取图像特征，从而提高网络对不同尺度特征的提取能力。

本实验使用官方预训练权重，并将原模型最后的全连接层替换为10分类输出层，使网络能够完成 Fashion-MNIST 数据集的分类任务。

模型输出10个类别对应的预测分数，通过交叉熵损失函数计算分类误差，并利用 Adam 优化器更新网络参数。

## 四、实验步骤

### 4.1 数据预处理

首先导入 Fashion-MNIST 数据集，并对图像进行预处理。

主要操作包括：

1. 使用 Resize 将图像调整为299×299。
2. 使用 Grayscale 将灰度图像转换为3通道。
3. 使用 ToTensor 将图像转换为张量。
4. 设置随机种子为42，保证数据抽样过程具有可复现性。
5. 根据参考代码中的抽样方式，从训练集和测试集中分别随机选取部分数据。

实验设置 n=100，训练集原始数量为60000，测试集原始数量为10000，因此实际抽取：

- 训练集：600张图像。
- 测试集：100张图像。

数据加载时设置 batch_size=16，训练集采用随机打乱方式，测试集不进行随机打乱。

### 4.2 模型构建

使用 torchvision.models.inception_v3 加载预训练 Inception-v3 模型。

将原始全连接层替换为10个输出节点：

```python
model = models.inception_v3(
    weights=models.Inception_V3_Weights.DEFAULT
)

model.fc = nn.Linear(
    model.fc.in_features, 10
)

model = model.to(device)
```

通过修改最后的全连接层，使模型能够输出 Fashion-MNIST 的10个类别。

### 4.3 模型训练

实验采用 Adam 优化器和交叉熵损失函数。

主要参数设置如下：

| 参数 | 设置 |
|---|---|
| 网络模型 | Inception-v3 |
| 预训练权重 | DEFAULT |
| 输入尺寸 | 3×299×299 |
| 分类类别数 | 10 |
| Batch Size | 16 |
| Epochs | 10 |
| 学习率 | 0.0001 |
| 优化器 | Adam |
| 损失函数 | CrossEntropyLoss |
| 随机种子 | 42 |
| 训练样本数 | 600 |
| 测试样本数 | 100 |

训练过程中，首先将模型设置为训练模式，然后依次读取训练数据，完成前向传播、损失计算、反向传播和参数更新。

每轮训练结束后，将模型切换为评估模式，在测试集上计算平均损失和分类准确率。

### 4.4 训练过程代码

核心训练过程如下：

```python
epochs = 10
accs, losses = [], []

for epoch in range(epochs):
    model.train()

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)

        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)

            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)

    accs.append(acc)
    losses.append(avg_loss)

    print(
        f'epoch {epoch}: '
        f'loss={avg_loss:.4f}, acc={acc:.4f}'
    )
```

## 五、实验结果与分析

### 5.1 模型训练日志

经过10轮训练，得到以下实验结果：

| Epoch | Loss | Accuracy |
|---|---:|---:|
| 0 | 1.1610 | 72% |
| 1 | 0.6229 | 79% |
| 2 | 0.6486 | 78% |
| 3 | 0.7082 | 71% |
| 4 | 0.5635 | 79% |
| 5 | 0.7276 | 75% |
| 6 | 0.4866 | 84% |
| 7 | 0.6502 | 83% |
| 8 | 0.8685 | 75% |
| 9 | 0.6851 | 80% |

训练日志截图：

<img width="240" height="128" alt="7722b069a85096efc6ab7506b052589b" src="https://github.com/user-attachments/assets/8af94205-f556-4ad4-a15e-11b48385769e" />

从训练结果可以看出，模型在10轮训练过程中取得了较好的分类效果。

第一轮的损失值为1.1610，准确率为72%；随着训练进行，损失值总体有所下降，分类准确率也有所提升。

第6轮取得了本次训练中最好的结果，准确率达到84%，损失值最低，为0.4866。

第10轮训练结束时，测试损失为0.6851，测试准确率达到80%。

### 5.2 损失函数与准确率曲线

<img width="551" height="235" alt="0aed187c85463a4a967a655224e4af16" src="https://github.com/user-attachments/assets/8adc4784-bde0-466a-8b9b-396a8205e461" />

从损失函数和准确率变化曲线可以看出：

1. 在训练初期，测试损失由1.1610明显下降，说明模型逐渐学习到了有效的图像特征。
2. 测试准确率在不同 Epoch 之间存在一定波动，但整体保持在71%至84%之间。
3. 第6轮准确率达到最高值84%，说明这一轮模型在当前测试样本上取得了较好的分类效果。
4. 后续训练中损失值出现一定程度的上升，说明模型的测试表现并不是随着训练轮数增加而持续改善。

由于本实验使用的训练集和测试集规模相对较小，测试结果容易受到样本分布影响，因此准确率和损失值存在一定波动。

### 5.3 混淆矩阵分析

<img width="416" height="368" alt="f2323c513aba5eb470551ee7d1a5e693" src="https://github.com/user-attachments/assets/ffd7fb26-d78a-4ed8-8377-32f424616e1c" />

混淆矩阵用于观察模型对不同类别图像的分类情况。

从实验截图可以看出，大部分结果位于混淆矩阵的主对角线上，说明模型对图中多数类别的识别是正确的。

其中，类别索引5的样本被预测为类别索引4，即凉鞋被误分类为外套。这说明模型对于部分外观特征存在相似性的图像仍然可能出现混淆。

整体来看，模型已经能够学习 Fashion-MNIST 数据集中的部分类别特征，但不同类别之间仍然存在一定的识别误差。

**说明：** 当前混淆矩阵截图中显示的非零计数合计为10，而训练日志对应的测试集为100张图像。因此，该矩阵不能直接作为整个100张测试集的完整统计结果，最终测试准确率仍以训练日志中的80%为准。

### 5.4 卷积层特征图可视化

<img width="662" height="533" alt="e283ef07ae80b81a4b2235ff15e2414c" src="https://github.com/user-attachments/assets/971a4341-abdb-449b-aee8-e3f770c28869" />

为了观察卷积神经网络对输入图像的特征提取情况，本实验对卷积层输出的部分特征图进行了可视化。

从图中可以看出，不同卷积通道提取到了不同的信息：

1. 部分特征图能够较清晰地保留鞋子的轮廓和边缘信息。
2. 部分特征图主要响应图像中的局部纹理和亮度变化。
3. 还有一些特征图显示为黑色，说明对应通道在当前输入下的激活较弱。
4. 不同通道的响应存在明显差异，体现了卷积神经网络对图像不同特征的提取能力。

通过特征图可以直观地观察到，网络并不是简单地记忆输入图像，而是通过不同卷积通道提取图像中的局部特征，为后续分类提供依据。

### 5.5 Fashion-MNIST 图像样本展示

<img width="572" height="163" alt="34abf79c1d7a7dd39ca2a90d4f14fdfd" src="https://github.com/user-attachments/assets/db75611f-1a7f-4dc7-8ff8-792310aa496a" />
<img width="575" height="164" alt="83a6e828ae65fe6e096e8bac83cf39ec" src="https://github.com/user-attachments/assets/d7e15b03-d6cc-4ffc-b97b-67c5b5441856" />

上述图片展示了 Fashion-MNIST 数据集中的部分图像样本。

不同类别的图像在外形、轮廓和纹理方面具有一定差异。通过这些样本可以观察到数据集中包含的服装、鞋类和包等不同类型的图像。

这些图像经过统一的尺寸调整和通道转换后，作为 Inception-v3 模型的输入数据。

## 六、实验总结

本次实验使用 PyTorch 框架，基于预训练 Inception-v3 网络完成了 Fashion-MNIST 数据集的十分类任务。
实验过程中，首先完成了数据集加载和图像预处理，然后利用预训练模型进行迁移学习，通过替换最后的全连接层，使模型适应10分类任务。随后使用 Adam 优化器和交叉熵损失函数进行10轮训练，并在测试集上计算损失值和分类准确率。
从实验结果来看，模型最终测试准确率达到80%，训练过程中最高测试准确率达到84%。通过损失曲线、准确率曲线、混淆矩阵和卷积层特征图，可以从不同角度观察模型的训练情况和特征提取能力。
通过本次实验，我进一步理解了迁移学习的基本思想，掌握了使用预训练卷积神经网络进行图像分类的基本流程，也熟悉了模型训练、测试和结果可视化的方法。
本实验仍存在一些不足，例如训练样本数量较少、训练轮数有限，以及不同类别之间仍存在一定的分类混淆。后续可以通过增加训练数据、调整超参数、延长训练轮数以及进一步优化数据预处理方式等方法，提升模型的分类性能。
