"""
Experimento de capacidade x robustez x qualidade sobre o dataset real
de imagens (seção 4.4), em vez de uma única imagem sintética.

Para cada imagem em --dataset/images, varia o payload entre 128 e 2048
bits e mede o PSNR da estego-imagem (sem compressão) e a BER após
compressão JPEG nas qualidades 90 (leve) e 30 (agressiva), para LSB e
DCT. Exporta tudo para CSV.

Uso:
    python experimento_capacidade_dataset.py --dataset ./dataset --output capacidade.csv
"""

import argparse
import csv
import glob
import os
import traceback

import numpy as np
from PIL import Image

from utils import generate_payload_bits
from lsb_image import embed_lsb, extract_lsb
from dct_image import embed_dct_image, extract_dct_image
from compression import compress_jpeg_ffmpeg
from metrics import calculate_ber, calculate_psnr

PAYLOAD_SIZES = [128, 256, 512, 1024, 2048]
JPEG_QUALITIES = [90, 30]
IMAGE_EXTS = (".bmp", ".png", ".tif", ".tiff")


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(files))


def dct_capacity(width, height):
    return (width // 8) * (height // 8) * 2  # 2 coeficientes por bloco de 8x8


def process_image(path, rows):
    name = os.path.basename(path)
    cover = Image.open(path).convert("RGB")
    cover_arr = np.array(cover)
    h, w = cover_arr.shape[:2]
    max_dct_bits = dct_capacity(w, h)

    for n_bits in PAYLOAD_SIZES:
        bits = generate_payload_bits(n_bits)

        try:
            lsb_arr = embed_lsb(cover_arr, bits)
            psnr_lsb_clean = calculate_psnr(cover_arr, lsb_arr)
            lsb_img = Image.fromarray(lsb_arr, "RGB")
        except ValueError as exc:
            print(f"  [{name}] LSB indisponível em {n_bits} bits: {exc}")
            lsb_img = None

        if n_bits <= max_dct_bits:
            dct_arr = embed_dct_image(cover_arr, bits)
            psnr_dct_clean = calculate_psnr(cover_arr, dct_arr)
            dct_img = Image.fromarray(dct_arr, "RGB")
        else:
            print(f"  [{name}] DCT indisponível em {n_bits} bits "
                  f"(capacidade máxima: {max_dct_bits} bits)")
            dct_img = None

        for quality in JPEG_QUALITIES:
            if lsb_img is not None:
                compressed = compress_jpeg_ffmpeg(lsb_img, quality)
                ber = calculate_ber(bits, extract_lsb(np.array(compressed), n_bits))
                rows.append(["imagem", name, "LSB", n_bits, quality, psnr_lsb_clean, ber])

            if dct_img is not None:
                compressed = compress_jpeg_ffmpeg(dct_img, quality)
                ber = calculate_ber(bits, extract_dct_image(np.array(compressed), n_bits))
                rows.append(["imagem", name, "DCT", n_bits, quality, psnr_dct_clean, ber])


def main():
    parser = argparse.ArgumentParser(description="Experimento de capacidade sobre o dataset real")
    parser.add_argument("--dataset", default="./dataset", help="Pasta raiz do dataset (com images/)")
    parser.add_argument("--output", default="capacidade.csv", help="Arquivo CSV de saída")
    args = parser.parse_args()

    files = list_images(os.path.join(args.dataset, "images"))
    if not files:
        print(f"Nenhuma imagem encontrada em {args.dataset}/images")
        return

    rows = []
    for path in files:
        print(f"[imagem] {os.path.basename(path)}")
        try:
            process_image(path, rows)
        except Exception as exc:
            print(f"  falhou: {exc}")
            traceback.print_exc()

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["midia", "arquivo", "tecnica", "payload_bits", "jpeg_qualidade",
                          "psnr_limpo", "ber"])
        writer.writerows(rows)

    print(f"\n{len(rows)} resultados salvos em {args.output}")


if __name__ == "__main__":
    main()
