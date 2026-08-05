"""
KD-Tree 在低维度（通常 < 20 维）时效率高。
维度越高，性能退化越严重，甚至不如暴力法，这被称为    维度灾难  。
高维数据通常用近似最近邻算法，比如 Annoy、Faiss、HNSW 等。

暴力法：在整个城市里挨家挨户敲门找人
KD-Tree: 把城市切成格子，只找附近格子
ANN: 先看一眼大致方向，直奔那附近去找（允许偶尔找错）
百万级 → Annoy (简单好用)
千万级 → HNSW (精度高)
亿级 → Faiss (工业级，支持 GPU)
"""
import numpy as np
import matplotlib.pyplot as plt
import operator
#itemgetter(n)返回一个函数,作用是取可迭代对象的第n(start from 0)个element
#lambda x: x[n]
#print(operator.itemgetter(0)( ('a', 'b') )) #a
def create_dataset():
    group = np.array([[1.0, 1.1],[1.0, 1.0],[0, 0], [0, 0.1], [0.99, 1.2], [0.01, 0.2]])
    labels = ['a', 'a', 'b', 'b', 'a', 'b']
    return group, labels

def plot_data():
    group, labels = create_dataset()
    #按标签分离数据
    label_a = group[np.array([l == 'a' for l in labels])]
    label_b = group[np.array([l == 'b' for l in labels])]

    #绘制散点图
    plt.figure(figsize=(6, 4))
    #类别a
    plt.scatter(label_a[:, 0], label_a[:, 1], c='red', marker='o', s=50, label='Class a')
    #类别b
    plt.scatter(label_b[:, 0], label_b[:, 1], c='blue', marker='s', s=50, label='Class b')

    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('kNN Dataset Visualization')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3, ls=":")
    plt.xlim(-0.5, 1.5)
    plt.ylim(-0.5, 1.5)
    plt.show()

#plot_data() #optional

def brute_force_knn_classify(inX, dataset, labels, k=3):
    """
    计算(dot)inX与数据集中每个(dot)点的距离,排序,投票
    params:
        inX: 待分类的样本点，形状为 (n_features,)
        dataset: 训练数据集，形状为 (n_samples, n_features)
        labels: 训练数据的标签列表
        k: 最近邻的个数
    """
    diff_Mat = dataset - inX #广播机制

    #1.计算距离或者说是相似性 
    dist = np.linalg.norm(diff_Mat, axis=1)

    #2.按距离排序,取前k个
    sorted_idx = np.argsort(dist)  #返回从小到大排序的索引
    k_nearest_labels = [labels[i] for i in sorted_idx[:k]]
    #投票
    #from collections import Counter
    #vote = Counter(k_nearest_labels).most_common(1)[0][0]
    class_count = {}
    for label in k_nearest_labels:
        class_count[label] = class_count.get(label, 0) + 1
    vote = sorted(class_count.items(), key=operator.itemgetter(1), reverse=True)[0][0]
    #lambda x: x[1]<==>operator.itemgetter(1)
    prob = class_count[vote] / k
    print(class_count) #debugger
    return vote, prob

def brute_force_knn_classify_batch(inX, dataset, labels, k=3):
    """
    支持批量预测
    inX: 形状 (n_queries, n_features)
    返回: 预测标签列表，概率列表
    """
    # 计算距离矩阵：(n_queries, n_samples)
    # 利用广播：(n_queries, 1, n_features) - (1, n_samples, n_features)
    diff = inX[:, np.newaxis, :] - dataset[np.newaxis, :, :]
    dist = np.linalg.norm(diff, axis=2)  # (n_queries, n_samples)
    
    # 对每个查询点，取距离最近的k个
    sorted_idx = np.argsort(dist, axis=1)[:, :k]  # (n_queries, k)
    
    votes = []
    probs = []
    for i, idx in enumerate(sorted_idx):
        k_labels = [labels[j] for j in idx]
        class_count = {}
        for label in k_labels:
            class_count[label] = class_count.get(label, 0) + 1
        vote = sorted(class_count.items(), key=operator.itemgetter(1), reverse=True)[0][0]
        prob = class_count[vote] / k
        votes.append(vote)
        probs.append(prob)
    return votes, probs

inX = np.array([[0.7, 0.4],])
dataset, labels = create_dataset()
vote, prob = brute_force_knn_classify(inX, dataset, labels)
print(fr"inX belongs to Class {vote}.Besides,probability is {prob:.2f}")

inX = np.array([[0.7, 0.4], [0.5, 0.5]])
votes, probs = brute_force_knn_classify_batch(inX, dataset, labels)
for i, (v, p) in enumerate(zip(votes, probs)):
    print(f"点 {inX[i]} 属于 Class {v}，概率 {p:.2f}")

# from sklearn.neighbors import KDTree
# import numpy as np
# # 训练数据
# X = np.array([[1.0, 1.1], [1.0, 1.0], [0, 0], [0, 0.1], [0.99, 1.2]])
# # 构建 KD-Tree
# tree = KDTree(X, leaf_size=2) #default leaf_size=40
# # 查询距离 [0.5, 0.5] 最近的 3 个点
# test_point = np.array([[0.5, 0.4]])
# dist, ind = tree.query(test_point, k=3)

# print("最近邻索引:", ind)   
# print("对应距离:", dist)    