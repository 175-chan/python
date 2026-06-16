from sklearn.feature_extraction import DictVectorizer # 辞書データを機械学習で使える形に変換するツール
from sklearn.feature_extraction.text import CountVectorizer #各単語の出現回数を記録
from sklearn.feature_extraction.text import TfidfVectorizer #単語の出現数を重みづけ
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures #入力された特徴量から、多項式の特徴量や、特徴量同士の積である交互作用項を生成する
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import pandas as pd #数値データを見やすい表に変換
import numpy as np #行列や多次元配列の操作
from numpy import nan
import matplotlib.pyplot as plt 

#不動産データ（構造化データ）
data = [
    {'price': 850000, 'rooms':4 ,'neighborhood': 'Queen Anne'},
    {'price': 700000, 'rooms':3 ,'neighborhood': 'Fremont'},
    {'price': 650000, 'rooms':3 ,'neighborhood': 'Wallingford'},
    {'price': 600000, 'rooms':2 ,'neighborhood': 'Fremont'},
    ]

#辞書→数字ベクトルに変換
vec = DictVectorizer(sparse=False, dtype=int) #
print(vec.fit_transform(data))#データを学習して同時に変換
print(vec.get_feature_names_out())

vec=DictVectorizer(sparse=True, dtype=int) #中身が0の時に0を省略して表示
print(vec.fit_transform(data))

#単語数のカウント
sample = ['problem of evil', 
          'evil queen', 
          'horizon problem']
vec = CountVectorizer()
X=vec.fit_transform(sample)
print(X)

#中身確認
df = pd.DataFrame(X.toarray(), columns=vec.get_feature_names_out()) 
print(df)

#索引語頻度逆文書頻度（ある単語がどれだけの文書に出現するかの頻度）
vec = TfidfVectorizer()
X = vec.fit_transform(sample)
df = pd.DataFrame(X.toarray(), columns=vec.get_feature_names_out())
print(df)

x = np.array([1, 2, 3, 4, 5])
y = np.array([4, 2, 1, 3, 7])
plt.scatter(x,y)
plt.show()

#↑を線形回帰してグラフ表示
X = x[:, np.newaxis]
model = LinearRegression().fit(X, y)
yfit = model.predict(X)
plt.scatter(x, y)
plt.plot(x, yfit)
plt.show()

#多項式の特長量をデータに追加
poly = PolynomialFeatures(degree=3, include_bias=False) #定数項は入れない
X2 = poly.fit_transform(X)
print(X2)

model = LinearRegression().fit(X2, y)
yfit = model.predict(X2)
plt.scatter(x,y)
plt.plot(x, yfit)
plt.show()

#平均値でデータ補完
X = np.array([[nan, 0,3],[3, 7, 9],[3, 5, 2],[4, nan, 6],[8, 8, 1]])
y = np.array([14,16,-1,8,-5])
imp = SimpleImputer(strategy = 'mean')
X2 = imp.fit_transform(X)
print(X2)

model = LinearRegression().fit(X2, y)
model.predict(X2)

model = make_pipeline(SimpleImputer(strategy='mean'),PolynomialFeatures(degree=2),LinearRegression())
model.fit(X,y) #Xには前述のとおり欠損地を含む
print(y)
print(model.predict(X))
