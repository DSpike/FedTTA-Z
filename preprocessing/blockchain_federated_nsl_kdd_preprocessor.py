#!/usr/bin/env python3
"""
Blockchain Federated Learning - NSL-KDD Preprocessor (Tgnn adapter)
Uses the NSL-KDD preprocessor from the ppomaml project and exposes the same
interface as UNSW/CICIDS (preprocess_unsw_dataset, create_sequences, sample_stratified_subset)
so main.py can use it when config.dataset == "nsl_kdd".
"""
import os
import sys
import logging
import numpy as np
import torch

logger = logging.getLogger(__name__)

# Resolve path to ppomaml (sibling of Tgnn under exp1)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))   # Tgnn/preprocessing
_TGNN_ROOT = os.path.dirname(_THIS_DIR)                   # Tgnn
_EXP1_ROOT = os.path.dirname(_TGNN_ROOT)                  # exp1
_PPOMAML_ROOT = os.path.join(_EXP1_ROOT, "ppomaml")
if os.path.isdir(_PPOMAML_ROOT) and _PPOMAML_ROOT not in sys.path:
    sys.path.insert(0, _PPOMAML_ROOT)

try:
    from preprocessing.nsl_kdd_preprocessor import NSLKDDPreprocessor as _NSLKDDPreprocessor
    _HAS_PPOMAML = True
except Exception as e:
    _HAS_PPOMAML = False
    _NSLKDDPreprocessor = None
    logger.warning("NSL-KDD preprocessor from ppomaml not available: %s. Set dataset='unsw_nb15' or 'cicids2017'.", e)


class NSLKDDPreprocessor:
    """
    NSL-KDD preprocessor adapter for Tgnn.
    Delegates to ppomaml's NSLKDDPreprocessor and adds preprocess_unsw_dataset,
    create_sequences, and sample_stratified_subset so main.py can use it like UNSW/CICIDS.
    """

    def __init__(self, data_path: str = "KDDTrain+.csv", test_path: str = "KDDTest+.csv"):
        if not _HAS_PPOMAML:
            raise RuntimeError(
                "NSL-KDD preprocessor requires ppomaml. "
                "Ensure ppomaml is at: %s (sibling of Tgnn)" % _PPOMAML_ROOT
            )
        self.data_path = data_path
        self.test_path = test_path
        # ppomaml uses train_path / test_path
        self._impl = _NSLKDDPreprocessor(train_path=data_path, test_path=test_path)
        # Expose attack_types for config compatibility
        self.attack_types = self._impl.attack_types
        self.scaler = self._impl.scaler
        self.selected_features = getattr(self._impl, "selected_features", None)

    def preprocess_unsw_dataset(self, zero_day_attack: str = "u2r"):
        """
        Same interface as UNSW/CICIDS. Calls ppomaml's preprocess_nslkdd_dataset
        and adds test_flow_ids so main.py gets the expected keys.
        """
        out = self._impl.preprocess_nslkdd_dataset(zero_day_attack=zero_day_attack)
        # main.py may expect test_flow_ids (UNSW provides it)
        n_test = out["X_test"].shape[0] if hasattr(out["X_test"], "shape") else len(out["X_test"])
        out["test_flow_ids"] = list(range(n_test))
        return out

    def create_sequences(self, X, y, sequence_length=30, stride=15, zero_pad=True):
        """Same as UNSW preprocessor: sliding-window sequences for TCN (if used)."""
        if hasattr(X, "cpu"):
            X = X.cpu().numpy()
        elif not isinstance(X, np.ndarray):
            X = np.array(X)
        if hasattr(y, "cpu"):
            y = y.cpu().numpy()
        elif not isinstance(y, np.ndarray):
            y = np.array(y)
        n_samples, n_features = X.shape
        sequences, labels = [], []
        for i in range(0, n_samples - sequence_length + 1, stride):
            sequences.append(X[i : i + sequence_length])
            labels.append(y[i + sequence_length - 1])
        X_seq = np.array(sequences)
        y_seq = np.array(labels)
        if zero_pad and len(sequences) > 0 and X_seq.shape[1] < sequence_length:
            pad = np.zeros((X_seq.shape[0], sequence_length - X_seq.shape[1], n_features))
            X_seq = np.concatenate([X_seq, pad], axis=1)
        logger.info("Created %d sequences of shape %s", len(X_seq), X_seq.shape)
        return X_seq, y_seq

    def sample_stratified_subset(self, X, y, n_samples, random_state=42):
        """Same as UNSW: stratified subset for evaluation."""
        from sklearn.model_selection import train_test_split
        X_np = X.cpu().numpy() if hasattr(X, "cpu") else np.asarray(X)
        y_np = y.cpu().numpy() if hasattr(y, "cpu") else np.asarray(y)
        n_samples = min(n_samples, len(X_np))
        if n_samples >= len(X_np):
            return torch.FloatTensor(X_np), torch.LongTensor(y_np)
        X_sub, _, y_sub, _ = train_test_split(
            X_np, y_np, train_size=n_samples, stratify=y_np, random_state=random_state
        )
        return torch.FloatTensor(X_sub), torch.LongTensor(y_sub)
