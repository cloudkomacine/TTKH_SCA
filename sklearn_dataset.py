import random
from sklearn import datasets
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

iris = datasets.load_iris()
## thử với các bộ dữ liệu load_wine, load_iris, load_digits, load_breast_cancer

dataset = iris.data
type = iris.target
targetNames = iris.target_names

scaler = StandardScaler()
dataset = scaler.fit_transform(dataset)


pca = PCA(n_components=2)
pcaResult = pca.fit(dataset).transform(dataset)

plt.figure(figsize=(12, 8))
colors = ["DeepSkyBlue", "ForestGreen", "red", "darkorange", "blue"]
lw = 2

for color, i, targetName in zip(colors, [0, 1, 2], targetNames):
    plt.scatter(pcaResult[type == i, 0], pcaResult[type == i, 1], 
    color = color, alpha = .8, lw = lw, label = targetName)
plt.legend(loc="best", shadow=False, scatterpoints=1)
plt.title('PCA of iris dataset')
plt.xlabel('PC1 ({:.2f}%)'.format(pca.explained_variance_ratio_[0] * 100))
plt.ylabel('PC2 ({:.2f}%)'.format(pca.explained_variance_ratio_[1] * 100))

plt.show()
