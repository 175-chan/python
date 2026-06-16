import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
iris = sns.load_dataset("iris")
#print(iris.head())
sns.set_theme()
#sns.pairplot(iris, hue="species")
#plt.show()
X_iris= iris.drop("species", axis=1)
X_iris.shape
#print(X_iris.shape)
y_iris= iris["species"]
y_iris.shape
#print(y_iris.shape)
X_train, X_test, y_train, y_test= train_test_split(X_iris, y_iris, random_state=1)
model= Gaus
sianMixture(n_components=3, covariance_type='full')
model.fit(X_iris)
y_gmm= model.predict(X_iris)
iris["cluster"]= y_gmm
#model= GaussianNB()
#model.fit(X_train, y_train)
#y_model= model.predict(X_test)
#accuracy_score(y_test, y_model)
#print(accuracy_score(y_test, y_model))
model=PCA(n_components=2)
model.fit(X_iris)
X_2D= model.transform(X_iris)
iris['PCA1']=X_2D[:,0]
iris['PCA2']=X_2D[:,1]
sns.lmplot(x="PCA1", y="PCA2", hue='species', col='cluster', fit_reg=False, data=iris)
#sns.lmplot(x="PCA1",y="PCA2", hue='species', data=iris, fit_reg=False)
plt.show()