import numpy as np
from sklearn.linear_model import RidgeClassifierCV
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "code"))

from minirocket import fit, transform

def run_minirocket(X_train, y_train, X_test, y_test):
    params = fit(X_train)
    
    X_train_feat = transform(X_train, params)
    X_test_feat = transform(X_test, params)
    
    clf = RidgeClassifierCV(alphas=np.logspace(-3,3,10))
    clf.fit(X_train_feat, y_train)
    
    return clf.score(X_test_feat, y_test)