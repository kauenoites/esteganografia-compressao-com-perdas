"""
Demonstração da fase 2 do cronograma: valida que a extração é perfeita
sem compressão (checagem de sanidade da implementação) e roda um teste
comparativo preliminar entre LSB e DCT sob compressão JPEG.

Este script usa uma imagem sintética gerada localmente. Antes de rodar
o experimento completo (fase 4), troque `make_synthetic_test_image()`
pelo carregamento das imagens reais do dataset (seção 3.2 da
metodologia).
"""

import numpy as np
from PIL import Image

from utils import generate_payload_bits, make_synthetic_test_image, jpeg_compress
from lsb_image import embed_lsb, extract_lsb
from dct_image import embed_dct_image, extract_dct_image
from metrics import calculate_ber, calculate_psnr

NUM_BITS = 512  # payload de teste (64 bytes)
JPEG_QUALITIES = [90, 70, 50, 30]


def sanity_check(cover_arr: np.ndarray, bits: list[int]) -> None:
    """Confirma recuperação perfeita sem compressão, antes de prosseguir."""
    lsb_stego = embed_lsb(cover_arr, bits)
    lsb_bits = extract_lsb(lsb_stego, NUM_BITS)
    assert calculate_ber(bits, lsb_bits) == 0.0, "Falha na sanity check do LSB"

    dct_stego = embed_dct_image(cover_arr, bits)
    dct_bits = extract_dct_image(dct_stego, NUM_BITS)
    ber_dct = calculate_ber(bits, dct_bits)
    assert ber_dct == 0.0, f"Falha na sanity check do DCT (BER={ber_dct})"

    print("Sanity check ok: BER = 0 para LSB e DCT sem compressão.\n")


def run_comparison(cover_arr: np.ndarray, bits: list[int]) -> None:
    lsb_stego_img = Image.fromarray(embed_lsb(cover_arr, bits), "RGB")
    dct_stego_img = Image.fromarray(embed_dct_image(cover_arr, bits), "RGB")

    print(f"{'Técnica':<8}{'Qualidade JPEG':<16}{'BER':<10}{'PSNR (dB)':<10}")
    print("-" * 44)

    experiments = [
        ("LSB", lsb_stego_img, lambda arr: extract_lsb(arr, NUM_BITS)),
        ("DCT", dct_stego_img, lambda arr: extract_dct_image(arr, NUM_BITS)),
    ]

    for technique, stego_img, extract_fn in experiments:
        for quality in JPEG_QUALITIES:
            compressed_img = jpeg_compress(stego_img, quality)
            compressed_arr = np.array(compressed_img)

            extracted_bits = extract_fn(compressed_arr)
            ber = calculate_ber(bits, extracted_bits)
            psnr = calculate_psnr(np.array(stego_img), compressed_arr)

            print(f"{technique:<8}{quality:<16}{ber:<10.4f}{psnr:<10.2f}")


if __name__ == "__main__":
    cover = make_synthetic_test_image(512)
    cover_arr = np.array(cover)
    bits = generate_payload_bits(NUM_BITS)

    sanity_check(cover_arr, bits)
    run_comparison(cover_arr, bits)
