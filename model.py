import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import aggregate
from GCN import GCN
"""

"""
# SHINE类：多视图的聚合，通过GCN处理不同类型的节点（每个类型的节点可以看作一个视图，在图构建时，每个类型的节点对应不同的图卷积操作，能够在图构建的过程中自然形成多视图）
# 三个类型的视图节点、每个节点使用两层卷积操作，然后再进行聚合
class SHINE(nn.Module):
    #模型初始化
    def __init__(self, adj_dict, features_dict, in_features_dim, out_features_dim, params):
        super(SHINE, self).__init__()
        #邻接矩阵字典（adj_dict） 和 特征字典（features_dict） 存放的是原始的图结构数据和节点特征（图卷积操作后提取的特征会通过图卷积层（GCNs[i] 和 GCNs_2[i] 等）生成，并会存储在不同的变量中）
        self.adj = adj_dict
        self.feature = features_dict
        self.in_features_dim = in_features_dim
        self.out_features_dim = out_features_dim
        # type_num: 表示了图中节点的类型数量（每个类型的节点在图中有不同的关系和作用）
        self.type_num = len(params.type_num_node)
        self.drop_out = params.drop_out
        self.concat_word_emb = params.concat_word_emb

        self.device = params.device
        # 对应的图卷积层 self.GCNs 和 self.GCNs_2 是针对每种类型的节点进行处理的，这样每种类型的节点在进行图卷积时，都能从不同的视角进行信息聚合。
        # 创新点：可以采用三个图卷积层来处理
        self.GCNs = nn.ModuleList()
        self.GCNs_2 = nn.ModuleList()

        # 这段代码的核心是为每种类型的节点（例如查询节点、标签节点等）分别创建两个图卷积层，分别用于第一次卷积操作和第二次卷积操作
        # self.GCNs[i] 负责从原始节点特征进行卷积，self.GCNs_2[i] 则进一步处理第一次卷积后的特征。
        for i in range(1, self.type_num):
            self.GCNs.append(GCN(self.in_features_dim[i], self.out_features_dim[i]).to(self.device))
            self.GCNs_2.append(GCN(self.out_features_dim[i], self.out_features_dim[i]).to(self.device))

    #这个方法用于生成节点的嵌入表示（embedding）
    #首先对于每种类型的节点，都通过相应的GCN计算节点嵌入，并通过 self.GCNs[i] 和 self.GCNs_2[i] 来提取该节点类型的特征。
    #图卷积的过程中
    #每个节点类型的特征聚合的方式不同（包括是否与其他特征进行拼接，如词嵌入）。这里的每个GCN的输出可以看作是从不同视角得到的节点表示。
    def embed_component(self, norm=True):
        output = []
        for i in range(self.type_num - 1):
            # Is this better use to concat the identity and word embeddings before aggregating?
            # 打印更新前的节点特征形状
            #print(f"Before GCNs[{i}] 节点更新之前的特征形状: {self.feature[str(i + 1)].shape}")
            #词图：的实现可能体现在这里。
            if i == 1 and self.concat_word_emb:
                temp_emb = torch.cat([
                    F.dropout(self.GCNs_2[i](self.adj[str(i + 1) + str(i + 1)],
                                self.GCNs[i](self.adj[str(i + 1) + str(i + 1)], self.feature[str(i + 1)], identity=True)),
                                p=self.drop_out, training=self.training), self.feature['word_emb']], dim=-1)

                #print(f"After GCNs[{i}] 节点更新之后的特征形状, shape: {temp_emb.shape}")
                output.append(temp_emb)
            #词性图：的实现可以推测为与 i == 0 相关的部分。在这部分，代码对类型为0的节点类型进行了GCN操作
            elif i == 0:
                temp_emb = F.dropout(self.GCNs_2[i](self.adj[str(i + 1) + str(i + 1)],
                            self.GCNs[i](self.adj[str(i + 1) + str(i + 1)],self.feature[str(i + 1)], identity=True)),
                            p=self.drop_out, training=self.training)
                #print(f"After GCNs[{i}] 节点更新之后的特征形状, shape: {temp_emb.shape}")
                output.append(temp_emb)
            #实体图：是基于文本中的实体（如人名、地名等）构建的图，通常用于表示实体之间的关系（如实体共现、实体语义相似性等
            else:
                temp_emb = F.dropout(self.GCNs_2[i](self.adj[str(i + 1) + str(i + 1)],
                                self.GCNs[i](self.adj[str(i + 1) + str(i + 1)],self.feature[str(i + 1)])),
                                p=self.drop_out, training=self.training)
                #print(f"After GCNs[{i}] 节点更新之后的特征形状, shape: {temp_emb.shape}")
                output.append(temp_emb)
        #特征聚合：经过GCN处理后的节点嵌入被通过 aggregate 函数进行聚合，这也是多视图融合的一个重要步骤。aggregate 函数将来自不同GCN层的输出结合起来，进一步整合多个视角的信息
        refined_text_input = aggregate(self.adj, output, self.type_num - 1)
        #规范化：聚合后的特征规范化
        if norm:
            refined_text_input_normed = []
            for i in range(self.type_num - 1):
                refined_text_input_normed.append(refined_text_input[i] / (refined_text_input[i].norm(p=2, dim=-1,keepdim=True) + 1e-9))
        else:
            refined_text_input_normed = refined_text_input
        return refined_text_input_normed

    #前向传播方法
    def forward(self, epoch):
        refined_text_input_normed = self.embed_component()

        return refined_text_input_normed #Doc_features
