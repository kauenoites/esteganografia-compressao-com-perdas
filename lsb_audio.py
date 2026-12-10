"""
Técnica LSB para áudio - domínio espacial (amostras PCM).

Insere cada bit da mensagem no bit menos significativo de cada amostra
de áudio PCM de 16 bits, conforme a seção 3.3.1 da metodologia.
"""

import numpy as np


def embed_lsb_audio(samples: np.ndarray, bits: list[int]) -> np.ndarray:
    """Insere `bits` nos LSBs de um array de amostras PCM int16."""
    if samples.dtype != np.int16:
        raise ValueError("Espera-se áudio PCM 16 bits (dtype int16).")
    if len(bits) > samples.size:
        raise ValueError(
            f"Payload de {len(bits)} bits excede a capacidade do áudio "
            f"({samples.size} amostras)."
        )

    stego = samples.copy()
    for i, bit in enumerate(bits):
        stego[i] = (stego[i] & ~np.int16(1)) | np.int16(bit)
    return stego


def extract_lsb_audio(samples: np.ndarray, num_bits: int) -> list[int]:
    """Extrai os `num_bits` primeiros bits inseridos via LSB."""
    if num_bits > samples.size:
        raise ValueError("num_bits excede o número de amostras.")
    return [int(samples[i] & 1) for i in range(num_bits)]
