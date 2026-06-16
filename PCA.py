import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

digits = load_digits()
X = digits.data
y = digits.target
digits.images.shape
model = PCA(n_components=2)
model.fit(X)
X_pca = model.transform(X)

plt.figure(figsize=(8,6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1],
    c=y, cmap='nipy_spectral',
    edgecolor='none', alpha=0.6)

plt.colorbar(label='digit')
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.show()

Xtrain, Xtest, ytrain, ytest = train_test_split(X_pca, y, random_state=0)
model = GaussianNB()
model.fit(Xtrain, ytrain)
y_model = model.predict(Xtest)
print(accuracy_score(ytest, y_model))

mat = confusion_matrix(ytest, y_model)
sns.heatmap(mat, square=True, annot=True, cbar=False, cmap='RdPu')
plt.xlabel('predicted value')
plt.ylabel('true value')
plt.show()