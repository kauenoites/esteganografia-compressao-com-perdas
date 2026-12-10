"""
Técnica LSB (Least Significant Bit) para imagens - domínio espacial.

Insere cada bit da mensagem no bit menos significativo dos valores de
pixel (canais R, G, B), em ordem sequencial (varredura linha a linha),
conforme a configuração de referência definida na seção 3.3.1 da
metodologia.
"""

import numpy as np


def embed_lsb(img_array: np.ndarray, bits: list[int]) -> np.ndarray:
    """Insere `bits` nos LSBs de `img_array` (uint8, shape H x W x 3).

    Retorna uma nova imagem estego; não modifica o array original.
    Levanta ValueError se a imagem não tiver capacidade suficiente.
    """
    capacity = img_array.size
    if len(bits) > capacity:
        raise ValueError(
            f"Payload de {len(bits)} bits excede a capacidade da imagem "
            f"({capacity} bits)."
        )

    flat = img_array.flatten().copy()
    for i, bit in enumerate(bits):
        flat[i] = (flat[i] & 0xFE) | bit
    return flat.reshape(img_array.shape)


def extract_lsb(img_array: np.ndarray, num_bits: int) -> list[int]:
    """Extrai os `num_bits` primeiros bits inseridos via LSB."""
    flat = img_array.flatten()
    if num_bits > flat.size:
        raise ValueError("num_bits excede o tamanho da imagem.")
    return [int(flat[i] & 1) for i in range(num_bits)]
