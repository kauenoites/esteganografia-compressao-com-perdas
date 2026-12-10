"""
Script de coleta em lote — fase 4 do cronograma.

Roda LSB e DCT sobre todos os arquivos do dataset real (imagens, áudios
e vídeos), aplica os níveis de compressão definidos na metodologia
(seção 3.4) e exporta BER/PSNR de cada combinação para um CSV.

Estrutura de pastas esperada:

    dataset/
        images/   *.bmp, *.png, *.tif  (sem compressão)
        audio/    *.wav                (PCM 16 bits)
        video/    *.avi                (ou outro formato lido pelo ffmpeg,
                                         sem compressão)

Uso:
    python batch_experiment.py --dataset ./dataset --output resultados.csv
"""

import argparse
import csv
import glob
import os
import traceback

import numpy as np
from PIL import Image
from scipy.io import wavfile

from utils import generate_payload_bits
from lsb_image import embed_lsb, extract_lsb
from lsb_audio import embed_lsb_audio, extract_lsb_audio
from dct_image import embed_dct_image, extract_dct_image
from dct_audio import embed_dct_audio, extract_dct_audio
from compression import (
    compress_jpeg_ffmpeg,
    compress_mp3_ffmpeg,
    embed_and_compress_video,
)
from metrics import calculate_ber, calculate_psnr

NUM_BITS_DEFAULT = 512
JPEG_QUALITIES = [90, 70, 50, 30]
MP3_BITRATES = [320, 192, 128, 64]
MP4_CRFS = [18, 23, 28, 35]

IMAGE_EXTS = (".bmp", ".png", ".tif", ".tiff")
AUDIO_EXTS = (".wav",)
VIDEO_EXTS = (".avi", ".mov", ".mp4", ".y4m", ".mkv")


def list_files(folder, exts):
    if not os.path.isdir(folder):
        return []
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(files))


def process_images(folder, bits, rows):
    files = list_files(folder, IMAGE_EXTS)
    if not files:
        print(f"Nenhuma imagem encontrada em {folder}")
        return

    for path in files:
        name = os.path.basename(path)
        print(f"[imagem] {name}")
        try:
            cover_arr = np.array(Image.open(path).convert("RGB"))
            lsb_img = Image.fromarray(embed_lsb(cover_arr, bits), "RGB")
            dct_img = Image.fromarray(embed_dct_image(cover_arr, bits), "RGB")

            for technique, stego_img, extract_fn in [
                ("LSB", lsb_img, lambda a: extract_lsb(a, len(bits))),
                ("DCT", dct_img, lambda a: extract_dct_image(a, len(bits))),
            ]:
                for q in JPEG_QUALITIES:
                    compressed_arr = np.array(compress_jpeg_ffmpeg(stego_img, q))
                    ber = calculate_ber(bits, extract_fn(compressed_arr))
                    psnr = calculate_psnr(np.array(stego_img), compressed_arr)
                    rows.append(["imagem", name, technique, f"JPEG_q{q}", ber, psnr])
        except Exception as exc:
            print(f"  falhou: {exc}")
            traceback.print_exc()


def process_audio(folder, bits, rows):
    files = list_files(folder, AUDIO_EXTS)
    if not files:
        print(f"Nenhum áudio encontrado em {folder}")
        return

    for path in files:
        name = os.path.basename(path)
        print(f"[áudio] {name}")
        try:
            sample_rate, samples = wavfile.read(path)
            if samples.dtype != np.int16:
                print(f"  aviso: {name} não é PCM 16 bits (dtype={samples.dtype}); pulando")
                continue
            if samples.ndim > 1:
                samples = np.ascontiguousarray(samples[:, 0])  # usa só o 1º canal

            stego_lsb = embed_lsb_audio(samples, bits)
            try:
                stego_dct = embed_dct_audio(samples, bits)
                dct_ok = True
            except ValueError as exc:
                print(f"  DCT indisponível para {name}: {exc}")
                dct_ok = False

            for bitrate in MP3_BITRATES:
                decoded_lsb = compress_mp3_ffmpeg(stego_lsb, sample_rate, bitrate)
                ber_lsb = calculate_ber(bits, extract_lsb_audio(decoded_lsb, len(bits)))
                psnr_lsb = calculate_psnr(stego_lsb.astype(np.float64), decoded_lsb.astype(np.float64), max_value=32767.0)
                rows.append(["audio", name, "LSB", f"MP3_{bitrate}k", ber_lsb, psnr_lsb])

                if dct_ok:
                    decoded_dct = compress_mp3_ffmpeg(stego_dct, sample_rate, bitrate)
                    ber_dct = calculate_ber(bits, extract_dct_audio(decoded_dct, len(bits)))
                    psnr_dct = calculate_psnr(stego_dct.astype(np.float64), decoded_dct.astype(np.float64), max_value=32767.0)
                    rows.append(["audio", name, "DCT", f"MP3_{bitrate}k", ber_dct, psnr_dct])
        except Exception as exc:
            print(f"  falhou: {exc}")
            traceback.print_exc()


def process_video(folder, bits, rows):
    files = list_files(folder, VIDEO_EXTS)
    if not files:
        print(f"Nenhum vídeo encontrado em {folder}")
        return

    for path in files:
        name = os.path.basename(path)
        print(f"[vídeo] {name}")
        for technique, embed_fn, extract_fn in [
            ("LSB", lambda a: embed_lsb(a, bits), extract_lsb),
            ("DCT", lambda a: embed_dct_image(a, bits), extract_dct_image),
        ]:
            for crf in MP4_CRFS:
                try:
                    stego_frame, extracted_frame = embed_and_compress_video(path, embed_fn, crf)
                    ber = calculate_ber(bits, extract_fn(np.array(extracted_frame), len(bits)))
                    psnr = calculate_psnr(np.array(stego_frame), np.array(extracted_frame))
                    rows.append(["video", name, technique, f"CRF{crf}", ber, psnr])
                except Exception as exc:
                    print(f"  falhou ({technique}, CRF{crf}): {exc}")
                    traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Coleta em lote — fase 4 do TCC")
    parser.add_argument("--dataset", default="./dataset",
                         help="Pasta raiz do dataset (com images/, audio/, video/)")
    parser.add_argument("--output", default="resultados.csv", help="Arquivo CSV de saída")
    parser.add_argument("--num-bits", type=int, default=NUM_BITS_DEFAULT,
                         help="Tamanho do payload de teste em bits")
    args = parser.parse_args()

    bits = generate_payload_bits(args.num_bits)
    rows = []

    process_images(os.path.join(args.dataset, "images"), bits, rows)
    process_audio(os.path.join(args.dataset, "audio"), bits, rows)
    process_video(os.path.join(args.dataset, "video"), bits, rows)

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["midia", "arquivo", "tecnica", "nivel", "ber", "psnr"])
        writer.writerows(rows)

    print(f"\n{len(rows)} resultados salvos em {args.output}")


if __name__ == "__main__":
    main()
