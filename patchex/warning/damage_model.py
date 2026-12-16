"""Deployed damage-confidence model (model.json): standardised logistic regression + isotonic calibration; role and tier rules."""
import json, os, numpy as np
from ..paths import WEIGHTS
class DamageModel:
    def __init__(s, path=None):
        m = json.load(open(path or f"{WEIGHTS}/warning/pool_warning_model.json")); s.m = m; s.features = m["features"]
        s.mean = np.array(m["mean"]); s.scale = np.array(m["scale"]); s.coef = np.array(m["coef"]); s.b = m["intercept"]
        s.ix = np.array(m["iso_x"]); s.iy = np.array(m["iso_y"]); s.tc = m["role_thr"]["catalytic"]; s.tb = m["role_thr"]["binding"]
        s.thr_strong = m["thr_strong"]; s.thr_weak = m["thr_weak"]
    def raw(s, feats):
        X = np.stack([np.nan_to_num(np.asarray(feats[k], float)) for k in s.features], 1); z = ((X - s.mean) / s.scale) @ s.coef + s.b; return 1 / (1 + np.exp(-z))
    def confidence(s, feats): return np.interp(s.raw(feats), s.ix, s.iy)
    def role(s, c_cat, c_bind):
        c_cat = np.asarray(c_cat); c_bind = np.asarray(c_bind)
        return np.where(c_cat >= s.tc, "catalytic", np.where(c_bind >= s.tb, "binding", "other"))
    def tier(s, role, conf):
        return np.where((role == "catalytic") & (conf >= s.thr_strong), "strong", np.where((role == "binding") & (conf >= s.thr_weak), "weak", ""))
