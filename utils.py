"""
Funções auxiliares usadas nos experimentos: geração do payload de teste
(mensagem secreta de tamanho fixo), geração de uma imagem sintética para
testes locais (enquanto o dataset real - USC-SIPI - não é baixado na
máquina de desenvolvimento) e compressão JPEG em memória via Pillow.
"""

import io
import numpy as np
from PIL import Image


def generate_payload_bits(num_bits: int, seed: int = 42) -> list[int]:
    """Gera a mensagem de teste (payload) de tamanho fixo em bits.

    O mesmo seed é usado em todos os experimentos para que o payload
    seja idêntico entre técnicas e níveis de compressão, garantindo
    comparabilidade dos resultados de BER.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=num_bits).tolist()


def make_synthetic_test_image(size: int = 512) -> Image.Image:
    """Gera uma imagem sintética (gradiente + formas) para testes locais.

    Substitua esta função pelo carregamento das imagens reais do dataset
    (ex.: Image.open('lena.bmp')) assim que os arquivos do USC-SIPI
    estiverem disponíveis na máquina onde os experimentos rodarão.
    """
    x = np.linspace(0, 255, size)
    y = np.linspace(0, 255, size)
    xx, yy = np.meshgrid(x, y)

    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :, 0] = xx.astype(np.uint8)
    arr[:, :, 1] = yy.astype(np.uint8)
    arr[:, :, 2] = ((xx + yy) / 2).astype(np.uint8)

    # adiciona alguns blocos de textura para não ser um gradiente puro
    block = size // 8
    for i in range(0, size, block * 2):
        for j in range(0, size, block * 2):
            arr[i:i + block, j:j + block] = 255 - arr[i:i + block, j:j + block]

    return Image.fromarray(arr, "RGB")


def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    """Comprime uma imagem em JPEG (em memória) e a retorna decodificada.

    Usa o codificador JPEG do Pillow, equivalente para fins de teste
    rápido ao pipeline via FFmpeg descrito na metodologia. Para os
    experimentos finais (todas as mídias, todos os níveis), prefira o
    FFmpeg diretamente, por consistência entre imagem/áudio/vídeo.
    """
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make_synthetic_test_audio(duration_s: float = 2.0, sample_rate: int = 44100) -> tuple[int, "np.ndarray"]:
    """Gera um áudio sintético (tom + leve ruído) para testes locais.

    Substitua por `scipy.io.wavfile.read('trecho.wav')` assim que os
    áudios reais do dataset (seção 3.2) estiverem disponíveis.
    """
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    tone = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 880 * t)
    rng = np.random.default_rng(7)
    noise = 0.02 * rng.standard_normal(t.shape)
    signal = tone + noise
    samples = (signal * 32767).astype(np.int16)
    return sample_rate, samples
