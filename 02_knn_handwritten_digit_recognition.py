from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import numpy as np
import operator
from collections import Counter

#加载 MNIST 数据集  7万张手写数字图片
mnist = fetch_openml('mnist_784', version=1, parser='auto')
X, y = mnist['data'].values, mnist['target'].values  # X: (70000, 784), y: (70000,)

#只取前 5000 张训练，前 1000 张测试   全量数据 kNN 太慢
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=5000, test_size=1000, random_state=42
)
print("".center(72, '='))
print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
print("".center(72, '='))

from sklearn.neighbors import KNeighborsClassifier

# sklearn 几行代码，内部优化过
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
print(f"sklearn 准确率: {knn.score(X_test, y_test) * 100:.2f}%")

def knn_classify(inX, dataset, labels, k=3):
    """单点预测"""
    dist = np.linalg.norm(dataset - inX, axis=1)
    sorted_idx = np.argsort(dist)
    k_labels = labels[sorted_idx[:k]]
    vote = Counter(k_labels).most_common(1)[0][0]
    return vote

def knn_predict(X_test, X_train, y_train, k=3):
    """批量预测（逐个点调用 knn_classify）"""
    # 亦可矢量化
    predictions = []
    for x in X_test:
        pred = knn_classify(x, X_train, y_train, k)
        predictions.append(pred)
    return np.array(predictions)

#预测
predictions = knn_predict(X_test, X_train, y_train, k=3)

#计算准确率
accuracy = np.mean(predictions == y_test)
print("".center(72, '='))
print(f"k=3 准确率: {accuracy * 100:.2f}%")
print("".center(72, '='))
#可视化
import matplotlib.pyplot as plt

def plot_predictions(X, y_true, y_pred, n=10):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X[i].reshape(28, 28), cmap='gray')
        color = 'green' if y_true[i] == y_pred[i] else 'red'
        ax.set_title(f'exact:{y_true[i]} predict:{y_pred[i]}', color=color, fontsize=10)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

plot_predictions(X_test, y_test, predictions)