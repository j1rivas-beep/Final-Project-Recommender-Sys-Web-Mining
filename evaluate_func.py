""" score preds for model comparison in a nice table format
      - y_true: true labels (1 = helpful, 0 = not helpful)
      - y_pred: predicted labels (1 / 0)
      - y_score: in case we need the predicted probability of "helpful" for AUC
"""
import numpy as np
from sklearn.metrics import roc_auc_score

def evaluate(y_true, y_pred, y_score=None):
  
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)

    TP = np.sum(y_pred & y_true) # helpful | predicted helpful
    TN = np.sum(~y_pred & ~y_true) # not helpful | predicted not helpful
    FP = np.sum(y_pred & ~y_true) # not helpful | predicted helpful
    FN = np.sum(~y_pred & y_true) # helpful | we missed it

    FPR = FP / (FP + TN)
    FNR = FN / (FN + TP)
    
    precision = TP / (TP + FP) if TP + FP > 0 else 0.0 # if the model never predicts "helpful" then the precision is undefined
    recall = TP / (TP + FN)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    results = {
      "accuracy": (TP + TN) / len(y_true),
      "BER": 0.5 * (FPR + FNR),
      "precision": precision,
      "recall": recall,
      "F1": f1
    }
  
    if y_score is not None:
      results["AUC"] = roc_auc_score(y_true, y_score)
    return results

def MAE(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean(np.abs(y_true - y_pred))

def RMSAE(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.sqrt(np.mean(np.abs(y_true - y_pred)**2))

def R2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)

    return 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
