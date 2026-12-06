import random
import numpy
from sklearn import datasets
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

####
####
n = random.randint(367, 369)
dataset = [[random.randint(0, 240) / 10 for i in range(4)] for i in range(n)]
####
type = numpy.array([i % 4 for i in range(n)])
classNames = ["ITE6-01", "ITE6-02", "ITE6-03", "ITE6-04"]
####
####
pca = PCA(n_components=2)
pcaResult = pca.fit(dataset).transform(dataset)
####
####
plt.figure(figsize=(12, 8))
colors = ["DeepSkyBlue", "ForestGreen", "red", "darkorange"]
lw = 2
####
####
for color, i, className in zip(colors, [0, 1, 2, 3], classNames):
    plt.scatter(pcaResult[type == i, 0], pcaResult[type == i, 1],
    color = color, alpha = .8, lw = lw, label = className)
####
####
plt.legend(loc='best', shadow=False, scatterpoints=1)
plt.title('PCA of IRIS dataset')
plt.xlabel('PC1 ({:.2f}%)'.format(pca.explained_variance_ratio_[0] * 100))
plt.ylabel('PC2 ({:.2f}%)'.format(pca.explained_variance_ratio_[1] * 100))


plt.show()
