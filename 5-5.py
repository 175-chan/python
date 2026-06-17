from sklearn.datasets import make_blobs
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns; sns.set()


# X, y = make_blobs(100, 2, centers=2, random_state=2, cluster_std=1.5) #centersでクラス数増やしたり、cluster_stdでばらけさせたりすると境界が変わるかも
# plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap='RdBu')
# plt.show()

# #ナイーブベイズ
# model = GaussianNB()
# model.fit(X, y)

# #空間にランダムな点を2000個ばらまく
# rng = np.random.RandomState(0)
# Xnew = [-6, -14] + [14, 18] * rng.rand(2000, 2)
# #学習
# ynew = model.predict(Xnew)

# plt.scatter(X[:, 0],X[:, 1], c=y, s=50, cmap='RdBu') #元の点
# lim = plt.axis()
# plt.scatter(Xnew[:, 0],Xnew[:, 1], c=ynew, s=20, cmap='RdBu', alpha=0.1) #新しい点（モデルが分類した結果）
# plt.axis(lim) #範囲を固定
# plt.show()

# #確率的な分類（どれくらいの確率でそう思っているか）
# yprob = model.predict_proba(Xnew)
# print(yprob[-8:].round(2)) #最後の8個について、小数点第二位まで

data=fetch_20newsgroups()
print(data.target_names)

#対象のカテゴリを絞り、学習セットとテストセットをダウンロード
categories = ['talk.religion.misc', 'soc.religion.christian', 'sci.space', 'comp.graphics']
train = fetch_20newsgroups(subset='train', categories=categories)
test = fetch_20newsgroups(subset='train', categories=categories)
print(train.data[5])

#文章を数値ベクトルに変換→ナイーブベイズ分類
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(train.data, train.target)
labels = model.predict(test.data)

mat = confusion_matrix(test.target, labels)
sns.heatmap(mat.T, square=True, annot=True, fmt='d', cbar=False,xticklabels=train.target_names, yticklabels=train.target_names, cmap='RdPu')
plt.xlabel('true label')
plt.ylabel('predicted label')
plt.show()

#分類予測を返す
def predict_category(s, train=train, model=model):
    pred = model.predict([s])
    return train.target_names[pred[0]]

print(predict_category('sending a payload to the ISS'))