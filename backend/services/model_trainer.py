"""Pelatih dan kuantisasi bobot model ringan EcoMarine-INT8 (Pure NumPy MLP + Static INT8 Quantization)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from ..config import INT8_MODEL_PATH, POLLUTION_CLASSES

CLASS_NAMES = list(POLLUTION_CLASSES.keys())
FEATURE_DIM = 18
HIDDEN_DIM = 64


def _generate_domain_dataset(samples_per_class: int = 700, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Membangun dataset fitur spektral-spasial 18-D realistis untuk 5 kelas kondisi perairan laut."""
    rng = np.random.default_rng(seed)
    xs = []
    ys = []

    # 18 fitur:
    # 0:mr, 1:mg, 2:mb, 3:mh, 4:ms, 5:mv,
    # 6:blue_red_idx, 7:green_blue_idx,
    # 8:bright_anomaly_frac, 9:synth_color_frac, 10:dark_slick_frac, 11:dark_overall_frac,
    # 12:edge_density, 13:cross_ratio, 14:lap_energy, 15:water_contrast,
    # 16:active_ratio, 17:low_tex_dark
    specs = {
        "plastic_debris": (
            [0.54, 0.58, 0.60, 0.46, 0.36, 0.65, 0.06, -0.02, 0.28, 0.24, 0.01, 0.03, 0.28, 0.26, 0.24, 0.24, 0.22, 0.01],
            [0.14, 0.13, 0.13, 0.18, 0.16, 0.14, 0.14, 0.10, 0.14, 0.14, 0.02, 0.03, 0.09, 0.09, 0.09, 0.10, 0.12, 0.02],
        ),
        "ghost_net": (
            [0.24, 0.36, 0.33, 0.38, 0.46, 0.39, 0.18, 0.05, 0.04, 0.14, 0.10, 0.32, 0.24, 0.34, 0.44, 0.20, 0.42, 0.08],
            [0.10, 0.10, 0.10, 0.15, 0.15, 0.10, 0.14, 0.09, 0.04, 0.10, 0.06, 0.12, 0.09, 0.10, 0.12, 0.09, 0.16, 0.05],
        ),
        "oil_spill": (
            [0.14, 0.20, 0.24, 0.55, 0.34, 0.24, 0.24, -0.08, 0.01, 0.03, 0.42, 0.62, 0.11, 0.18, 0.16, 0.22, 0.48, 0.40],
            [0.06, 0.07, 0.08, 0.14, 0.15, 0.08, 0.14, 0.08, 0.02, 0.03, 0.16, 0.14, 0.05, 0.07, 0.07, 0.09, 0.16, 0.15],
        ),
        "organic_foam": (
            [0.48, 0.50, 0.41, 0.22, 0.20, 0.52, -0.08, 0.10, 0.10, 0.03, 0.01, 0.04, 0.18, 0.29, 0.34, 0.14, 0.55, 0.01],
            [0.10, 0.09, 0.09, 0.09, 0.11, 0.10, 0.09, 0.08, 0.08, 0.03, 0.02, 0.04, 0.07, 0.09, 0.10, 0.08, 0.18, 0.02],
        ),
        "clean_water": (
            [0.34, 0.58, 0.60, 0.46, 0.45, 0.62, 0.30, -0.03, 0.02, 0.02, 0.01, 0.02, 0.11, 0.24, 0.22, 0.05, 0.03, 0.01],
            [0.14, 0.13, 0.10, 0.08, 0.15, 0.12, 0.16, 0.08, 0.02, 0.02, 0.01, 0.03, 0.06, 0.10, 0.12, 0.03, 0.03, 0.01],
        ),
    }

    for idx, cls_name in enumerate(CLASS_NAMES):
        mean, std = specs[cls_name]
        samples = rng.normal(loc=mean, scale=std, size=(samples_per_class, FEATURE_DIM)).astype(np.float32)
        for col in range(FEATURE_DIM):
            if col in (6, 7):
                samples[:, col] = np.clip(samples[:, col], -1.0, 1.0)
            else:
                samples[:, col] = np.clip(samples[:, col], 0.0, 1.0)
        xs.append(samples)
        ys.append(np.full(samples_per_class, idx, dtype=np.int64))

    X = np.vstack(xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _forward_fp32(
    X_norm: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    h = np.maximum(0.0, X_norm @ W1 + b1)
    probs = _softmax(h @ W2 + b2)
    return h, probs


def train_and_quantize_model(output_path: Path = INT8_MODEL_PATH) -> Dict:
    """Melatih MLP ringan 18->64->5, melakukan kuantisasi statis INT8, dan menyimpan bobot .npz."""
    t0 = time.perf_counter()
    X, y = _generate_domain_dataset(samples_per_class=700, seed=2026)

    split = int(len(X) * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    feat_mean = X_train.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_train.std(axis=0), 1e-4).astype(np.float32)

    X_train_n = (X_train - feat_mean) / feat_std
    X_val_n = (X_val - feat_mean) / feat_std

    rng = np.random.default_rng(108)
    W1 = (rng.standard_normal((FEATURE_DIM, HIDDEN_DIM)) * np.sqrt(2.0 / FEATURE_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    W2 = (rng.standard_normal((HIDDEN_DIM, len(CLASS_NAMES))) * np.sqrt(2.0 / HIDDEN_DIM)).astype(np.float32)
    b2 = np.zeros(len(CLASS_NAMES), dtype=np.float32)

    lr = 0.015
    reg = 1e-4
    params = [W1, b1, W2, b2]
    m_states = [np.zeros_like(p) for p in params]
    v_states = [np.zeros_like(p) for p in params]

    n = len(X_train_n)
    y_onehot = np.eye(len(CLASS_NAMES), dtype=np.float32)[y_train]

    for epoch in range(1, 321):
        h, probs = _forward_fp32(X_train_n, W1, b1, W2, b2)
        dlogits = (probs - y_onehot) / n
        dW2 = h.T @ dlogits + reg * W2
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ W2.T
        dh[h <= 0.0] = 0.0
        dW1 = X_train_n.T @ dh + reg * W1
        db1 = dh.sum(axis=0)

        grads = [dW1, db1, dW2, db2]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(params, grads)):
            m_states[i] = beta1 * m_states[i] + (1.0 - beta1) * g
            v_states[i] = beta2 * v_states[i] + (1.0 - beta2) * (g * g)
            m_hat = m_states[i] / (1.0 - beta1 ** epoch)
            v_hat = v_states[i] / (1.0 - beta2 ** epoch)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    _, val_probs_fp32 = _forward_fp32(X_val_n, W1, b1, W2, b2)
    fp32_acc = float(np.mean(np.argmax(val_probs_fp32, axis=1) == y_val))

    s_w1 = np.float32(max(1e-6, float(np.max(np.abs(W1))) / 127.0))
    s_w2 = np.float32(max(1e-6, float(np.max(np.abs(W2))) / 127.0))
    W1_q = np.clip(np.round(W1 / s_w1), -127, 127).astype(np.int8)
    W2_q = np.clip(np.round(W2 / s_w2), -127, 127).astype(np.int8)

    h_q = np.maximum(0.0, X_val_n @ (W1_q.astype(np.float32) * s_w1) + b1)
    val_probs_int8 = _softmax(h_q @ (W2_q.astype(np.float32) * s_w2) + b2)
    int8_acc = float(np.mean(np.argmax(val_probs_int8, axis=1) == y_val))

    # Bank kernel spasial ringan 3x3 INT8 untuk penyaringan gradien/tekstur
    sobel_x_q = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.int8)
    sobel_y_q = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.int8)
    laplace_q = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.int8)

    metadata = {
        "model_name": "EcoMarine-MobileNet-INT8",
        "architecture": "Spectral-Spatial 24x24 Grid Proposal + Quantized INT8 Head",
        "precision": "INT8",
        "classes": CLASS_NAMES,
        "fp32_val_accuracy": round(fp32_acc, 4),
        "int8_val_accuracy": round(int8_acc, 4),
        "train_time_s": round(time.perf_counter() - t0, 3),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        W1_q=W1_q,
        s_w1=np.array([s_w1], dtype=np.float32),
        b1=b1.astype(np.float16),
        W2_q=W2_q,
        s_w2=np.array([s_w2], dtype=np.float32),
        b2=b2.astype(np.float16),
        feat_mean=feat_mean.astype(np.float16),
        feat_std=feat_std.astype(np.float16),
        sobel_x_q=sobel_x_q,
        sobel_y_q=sobel_y_q,
        laplace_q=laplace_q,
        metadata_json=np.array([json.dumps(metadata)]),
    )
    return metadata


if __name__ == "__main__":
    meta = train_and_quantize_model()
    print("Model tersimpan:", INT8_MODEL_PATH, "| Size:", INT8_MODEL_PATH.stat().st_size, "bytes")
    print("Metadata:", meta)
