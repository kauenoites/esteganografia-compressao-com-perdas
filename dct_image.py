"""
Técnica DCT (Discrete Cosine Transform) para imagens - domínio de
frequência, conforme a seção 3.3.2 da metodologia.

A imagem é convertida para YCbCr (mesmo espaço de cor usado pelo JPEG)
e a inserção ocorre no canal de luminância (Y), dividido em blocos de
8x8. Em cada bloco, a mensagem é embutida em coeficientes de frequência
média por meio de quantização com paridade: o coeficiente é ajustado
para que round(coeficiente / Q) tenha a paridade do bit desejado. Essa
faixa de frequência tende a sobreviver à requantização do JPEG com
maior estabilidade do que as altas frequências, sem alterar
perceptivelmente o bloco como ocorreria nas baixas frequências.
"""

import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct

BLOCK = 8
# Coeficientes de frequência média (posição u,v dentro do bloco 8x8)
POSITIONS = [(4, 1), (3, 2)]
# Q calibrado empiricamente contra o encoder JPEG do FFmpeg (mjpeg), que é
# o usado no pipeline real (compression.py) — a curva de quantização do
# mjpeg difere da do libjpeg/Pillow usado no demo.py da fase 2, e a
# calibração feita lá (Q=32) não se sustentou aqui. Com Q=64 o BER ficou
# baixo (<=0,07) em toda a faixa 90-30, mas ainda com alguma variação não
# monotônica entre níveis — sinal de que a robustez de um único
# coeficiente por parcela é sensível ao ponto exato de quantização do
# encoder. Códigos corretores de erro (ex. DUAN et al., 2023) atacam
# exatamente esse problema; ficam como extensão possível na fase 4.
Q = 64  # passo de quantização usado para embutir a paridade


def _dct2(block: np.ndarray) -> np.ndarray:
    return dct(dct(block.T, norm="ortho").T, norm="ortho")


def _idct2(block: np.ndarray) -> np.ndarray:
    return idct(idct(block.T, norm="ortho").T, norm="ortho")


def _embed_channel(channel: np.ndarray, bits: list[int]) -> np.ndarray:
    channel = channel.astype(np.float64).copy()
    h, w = channel.shape
    bit_idx = 0

    for by in range(0, h - h % BLOCK, BLOCK):
        for bx in range(0, w - w % BLOCK, BLOCK):
            if bit_idx >= len(bits):
                return channel
            block = channel[by:by + BLOCK, bx:bx + BLOCK]
            coeffs = _dct2(block)
            for (u, v) in POSITIONS:
                if bit_idx >= len(bits):
                    break
                bit = bits[bit_idx]
                q = round(coeffs[u, v] / Q)
                if (q % 2) != bit:
                    q += 1
                coeffs[u, v] = q * Q
                bit_idx += 1
            channel[by:by + BLOCK, bx:bx + BLOCK] = _idct2(coeffs)

    if bit_idx < len(bits):
        raise ValueError(
            f"Capacidade insuficiente: só foi possível inserir {bit_idx} "
            f"de {len(bits)} bits."
        )
    return channel


def _extract_channel(channel: np.ndarray, num_bits: int) -> list[int]:
    channel = channel.astype(np.float64)
    h, w = channel.shape
    bits = []

    for by in range(0, h - h % BLOCK, BLOCK):
        for bx in range(0, w - w % BLOCK, BLOCK):
            if len(bits) >= num_bits:
                return bits
            block = channel[by:by + BLOCK, bx:bx + BLOCK]
            coeffs = _dct2(block)
            for (u, v) in POSITIONS:
                if len(bits) >= num_bits:
                    break
                q = round(coeffs[u, v] / Q)
                bits.append(int(q % 2))
    return bits


def embed_dct_image(img_array: np.ndarray, bits: list[int]) -> np.ndarray:
    """Insere `bits` no canal Y (YCbCr) de uma imagem RGB via DCT."""
    ycbcr = np.array(Image.fromarray(img_array, "RGB").convert("YCbCr"))
    y_stego = _embed_channel(ycbcr[:, :, 0], bits)

    ycbcr = ycbcr.astype(np.float64)
    ycbcr[:, :, 0] = np.clip(y_stego, 0, 255)
    stego_img = Image.fromarray(ycbcr.astype(np.uint8), "YCbCr").convert("RGB")
    return np.array(stego_img)


def extract_dct_image(img_array: np.ndarray, num_bits: int) -> list[int]:
    """Extrai `num_bits` do canal Y (YCbCr) de uma imagem RGB via DCT."""
    ycbcr = np.array(Image.fromarray(img_array, "RGB").convert("YCbCr"))
    return _extract_channel(ycbcr[:, :, 0], num_bits)
