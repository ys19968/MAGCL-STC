import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import numpy as np

"""
这段代码包含了两个重要的类：Classifier 和 UCL，它们分别实现了分类器和无监督对比学习（Unsupervised Contrastive Learning, UCL）的功能
"""

#在这个 Classifier 类中，模型的核心任务是将输入的特征进行处理，然后返回一个经过归一化的输出向量
#这个类似乎主要用于将特征映射到一个低维空间，并且使用了归一化操作，以便后续对比学习或其他任务中使用。
#它没有直接输出类别概率，而是将特征通过一个投影过程映射到一个新的空间，并返回归一化后的结果
class Classifier(nn.Module):
    def __init__(self, in_fea, hid_fea, out_fea, drop_out=0.5):
        super(Classifier, self).__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_fea, hid_fea),
            nn.BatchNorm1d(hid_fea),
            nn.ReLU(inplace=True),
            nn.Linear(hid_fea, out_fea))

    def forward(self, doc_fea):
        z = F.normalize(self.projector(doc_fea),dim=1)
        return z

#对比学习类：两组特征的对比
#这段代码是选择了两个视角进行对比学习，这是为了简化任务并专注于比较两个特定的表示。这并不意味着模型不能进行更多的视角对比，而是代码当前实现的方式是通过随机选择两个视角来进行对比（也可以选择多视角对比）
class UCL(nn.Module):
    def __init__(self, in_fea, out_fea, temperature=0.5):
        super(UCL, self).__init__()
        #self.projector 用于将输入的特征映射到目标空间
        self.projector = nn.Sequential(
            nn.Linear(in_fea, out_fea),
            nn.BatchNorm1d(out_fea),
            nn.ReLU(inplace=True),
            nn.Linear(out_fea, out_fea))
        #self.projector_2 额外处理了输入特征和其他 300 维的拼接特征。这是对输入的额外处理，用于不同类型的输入特征。
        self.projector_2 = nn.Sequential(
            nn.Linear(in_fea+300, out_fea),
            nn.BatchNorm1d(out_fea),
            nn.ReLU(inplace=True),
            nn.Linear(out_fea, out_fea))

        self.tem = temperature
        self.hidden_fea = in_fea

    # 使用 sim 方法计算这两组特征的相似度
    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def forward(self, doc_fea):
        total_loss = 0
        #实现了多视图对比学习的主要部分:对于每一对视图，计算它们的相似度并进行对比学习。
        for i in range(2):
            for j in range(i+1, 3):
                out_1 = self.projector(doc_fea[i]) if doc_fea[i].shape[1] == self.hidden_fea else self.projector_2(doc_fea[i])
                out_2 = self.projector(doc_fea[j]) if doc_fea[j].shape[1] == self.hidden_fea else self.projector_2(doc_fea[j])
                #对投影后的嵌入进行归一化
                out_1, out_2 = F.normalize(out_1, dim=1), F.normalize(out_2, dim=1)
                
                out = torch.cat([out_1, out_2], dim=0)
                dim = out.shape[0]

                batch_size = 5120 #* 2 #2560
                l1 = self.batch_loss(out_1, out_2, batch_size)
                l2 = self.batch_loss(out_2, out_1, batch_size)

                loss = (l1+l2) * 0.5
                total_loss += loss.mean()
                return total_loss

    # batch_loss 函数实现了对比学习中的损失计算，主要通过计算两个嵌入之间的相似度，
    # 使用 softmax 函数对相似度进行归一化，然后计算最终的对比损失。对于每个批次，计算 正样本（同一视图中的嵌入）和 负样本（不同视图之间的嵌入）之间的损失。
    def batch_loss(self, out_1, out_2, batch_size):
        device = out_1.device
        num_nodes = out_1.size(0)
        num_batches = (num_nodes - 1) // batch_size + 1
        f = lambda x: torch.exp(x / self.tem)
        indices = torch.arange(0, num_nodes).to(device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size:(i + 1) * batch_size]
            refl_sim = f(self.sim(out_1[mask], out_1))  # [B, N]
            between_sim = f(self.sim(out_1[mask], out_2))  # [B, N]

            losses.append(-torch.log(
                between_sim[:, i * batch_size:(i + 1) * batch_size].diag()
                / (refl_sim.sum(1) + between_sim.sum(1)
                   - refl_sim[:, i * batch_size:(i + 1) * batch_size].diag())))

        return torch.cat(losses)
