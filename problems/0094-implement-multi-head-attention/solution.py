import numpy as np
from typing import Tuple

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Query, Key, and Value matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Compute Q, K, and V
    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v
    return (Q, K, V)

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)
    
    Returns:
        Attention output of shape (seq_len, d_k)
    """
    # Compute logit inputs
    logit = (Q @ K.T) / np.sqrt(K.shape[-1])

    # Softmax
    exp_logit = np.exp(logit - np.max(logit, axis=-1, keepdims=True))
    attention_weights = exp_logit / np.sum(exp_logit, axis=-1, keepdims=True)
    return attention_weights @ V

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Split to n_heads
    Q_split = np.array_split(Q, n_heads, axis=-1)
    K_split = np.array_split(K, n_heads, axis=-1)
    V_split = np.array_split(V, n_heads, axis=-1)

    # Apply self-attention
    attention = [self_attention(q, k, v) for q, k, v in zip(Q_split, K_split, V_split)]

    # Concatenate
    return np.concatenate(attention, axis=-1)