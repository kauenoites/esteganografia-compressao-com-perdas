"""
Métricas de avaliação usadas nos experimentos: BER e PSNR,
conforme a seção 3.6 da metodologia.
"""

import numpy as np


def calculate_ber(original_bits: list[int], extracted_bits: list[int]) -> float:
    """Bit Error Rate: proporção de bits recuperados incorretamente.

    0.0 = recuperação perfeita; 0.5 = equivalente a resultado aleatório
    (perda total da informação).
    """
    n = min(len(original_bits), len(extracted_bits))
    if n == 0:
        return 1.0
    errors = sum(o != e for o, e in zip(original_bits[:n], extracted_bits[:n]))
    return errors / n


def calculate_psnr(original: np.ndarray, modified: np.ndarray, max_value: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio entre a mídia original e a resultante.

    max_value é o maior valor possível do sinal: 255 para imagem e vídeo de
    8 bits (padrão); 32767 para áudio PCM de 16 bits.
    """
    original = original.astype(np.float64)
    modified = modified.astype(np.float64)
    mse = np.mean((original - modified) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((max_value ** 2) / mse)
