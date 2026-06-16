import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.manifold import Isomap
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
digits = load_digits()
digits.images.shape
import matplotlib.pyplot as plt
fig, axes = plt.subplots(10, 10, figsize=(8,8), subplot_kw={'xticks':[], 'yticks':[]}, gridspec_kw=dict(hspace=0.1, wspace=0.1))
for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap='binary', interpolation='nearest')
    ax.text(0.05, 0.05, str(digits.target[i]), transform=ax.transAxes, color='green')
plt.show()
X=digits.data
X.shape
print(X.shape)
y=digits.target
y.shape
print(y.shape)
iso=Isomap(n_components=2)
iso.fit(digits.data)
data_projected=iso.transform(digits.data)
data_projected.shape
print(data_projected.shape)
plt.scatter(data_projected[:,0],data_projected[:,1], c=digits.target, edgecolor='none', alpha=0.5, cmap=plt.cm.get_cmap('nipy_spectral', 10))
plt.colorbar(label='digit label', ticks=range(10))
plt.clim(-0.5, 9.5)
plt.show()
Xtrain, Xtest, ytrain, ytest=train_test_split(X,y,random_state=0)
model=GaussianNB()
model.fit(Xtrain, ytrain)
y_model=model.predict(Xtest)
accuracy_score(ytest,y_model)
print(accuracy_score(ytest,y_model))
mat=confusion_matrix(ytest,y_model)
sns.heatmap(mat, square=True, annot=True, cbar=False, cmap='RdPu')
plt.xlabel('predicted value')
plt.ylabel('true value')
plt.show()
fig, axes =  plt.subplots(10,10,figsize=(8,8), subplot_kw={'xticks':[], 'yticks':[]}, gridspec_kw=dict(hspace=0.1, wspace=0.1))
test_images=Xtest.reshape(-1,8,8)
for i, ax in enumerate(axes.flat):
    ax.imshow(test_images[i], cmap='binary', interpolation='nearest')
    ax.text(0.05, 0.05, str(ytest[i]), transform=ax.transAxes, color='green' if ytest[i] == y_model[i] else 'red')
plt.show()