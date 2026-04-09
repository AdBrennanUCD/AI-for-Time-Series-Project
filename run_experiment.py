import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from code.minirocket import fit, transform

train = np.loadtxt("datasets/ArrowHead/ArrowHead_TRAIN.tsv")
test = np.loadtxt("datasets/ArrowHead/ArrowHead_TEST.tsv")

X_train = train[:,1:]
y_train = train[:,0]

X_test = test[:,1:]
y_test = test[:,0]

parameters = fit(X_train)

X_train_features = transform(X_train, parameters)
X_test_features = transform(X_test, parameters)

clf = RidgeClassifierCV(alphas=np.logspace(-3,3,10))
clf.fit(X_train_features, y_train)

accuracy = clf.score(X_test_features, y_test)

print("Accuracy:", accuracy)