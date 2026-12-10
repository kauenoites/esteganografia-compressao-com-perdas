"""
Técnica DCT (Discrete Cosine Transform) para áudio - domínio de
frequência, análoga à implementação para imagem (dct_image.py), mas
operando sobre blocos de amostras em vez de blocos de pixels.

O áudio é dividido em blocos de tamanho fixo (1024 amostras). Em cada
bloco, aplica-se a DCT 1D e a mensagem é embutida em dois coeficientes de
frequência média, por meio do mesmo esquema de quantização com paridade
usado para imagem: o coeficiente é ajustado para que sua versão
quantizada tenha a paridade do bit desejado.
"""

import numpy as np
from scipy.fftpack import dct, idct

BLOCK = 1024
# Posições de frequência média dentro do bloco (evita a região de baixa
# frequência, perceptualmente mais sensível, e a de alta frequência,
# mais suscetível à quantização agressiva do modelo psicoacústico do MP3)
POSITIONS = [100, 150]
# Q calibrado empiricamente contra o MP3 real (ver compression.py): com
# Q=1600, a técnica manteve BER=0 em 320/192/128 kbps, falhando apenas
# em 64 kbps (bitrate mais agressivo testado) — mesmo padrão observado
# para imagem (seção 3.4.2) e vídeo (seção 4.3): robustez alta exceto no
# nível de compressão mais extremo avaliado.
Q = 1600  # passo de quantização usado para embutir a paridade


def _embed_block(block: np.ndarray, bits: list[int]) -> np.ndarray:
    coeffs = dct(block, norm="ortho")
    for bit, pos in zip(bits, POSITIONS):
        q = round(coeffs[pos] / Q)
        if (q % 2) != bit:
            q += 1
        coeffs[pos] = q * Q
    return idct(coeffs, norm="ortho")


def _extract_block(block: np.ndarray, num_bits: int) -> list[int]:
    coeffs = dct(block, norm="ortho")
    bits = []
    for pos in POSITIONS[:num_bits]:
        q = round(coeffs[pos] / Q)
        bits.append(int(q % 2))
    return bits


def embed_dct_audio(samples: np.ndarray, bits: list[int]) -> np.ndarray:
    """Insere `bits` em um array de amostras de áudio (int16 ou float)."""
    signal = samples.astype(np.float64).copy()
    n_blocks = len(signal) // BLOCK
    capacity = n_blocks * len(POSITIONS)
    if len(bits) > capacity:
        raise ValueError(
            f"Payload de {len(bits)} bits excede a capacidade do áudio "
            f"({capacity} bits, com blocos de {BLOCK} amostras)."
        )

    bit_idx = 0
    for b in range(n_blocks):
        if bit_idx >= len(bits):
            break
        start = b * BLOCK
        block_bits = bits[bit_idx: bit_idx + len(POSITIONS)]
        signal[start:start + BLOCK] = _embed_block(signal[start:start + BLOCK], block_bits)
        bit_idx += len(block_bits)

    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        signal = np.clip(signal, info.min, info.max)
        return signal.astype(samples.dtype)
    return signal.astype(samples.dtype)


def extract_dct_audio(samples: np.ndarray, num_bits: int) -> list[int]:
    """Extrai os `num_bits` primeiros bits inseridos via DCT."""
    signal = samples.astype(np.float64)
    n_blocks = len(signal) // BLOCK
    bits = []
    for b in range(n_blocks):
        if len(bits) >= num_bits:
            break
        start = b * BLOCK
        remaining = num_bits - len(bits)
        block_bits = _extract_block(signal[start:start + BLOCK], min(len(POSITIONS), remaining))
        bits.extend(block_bits)
    return bits
