from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import LeaveOneOut

model = KNeighborsClassifier(n_neighbors=1)
iris=load_iris()
X=iris.data
y=iris.target

#split the data with 50% in each set
X1, X2, y1, y2 = train_test_split(X, y, random_state=0, test_size=0.5)
#fit the model on one set of data
model.fit(X1, y1)
#evaluate the model on the second set of data
y2_model = model.predict(X2)
print(accuracy_score(y2, y2_model))

y2_model = model.fit(X1, y1).predict(X2)
y1_model = model.fit(X2, y2).predict(X1)
print(accuracy_score(y1, y1_model)), print(accuracy_score(y2, y2_model))

print(cross_val_score(model, X, y, cv=5))

scores = cross_val_score(model, X, y, cv=LeaveOneOut())
print(scores)
print(scores.mean())
