"""
Demonstração da fase 3 do cronograma: pipeline completo via FFmpeg
(JPEG, MP3, MP4) para as três mídias, validando que embutir -> comprimir
-> extrair funciona ponta a ponta antes de rodar sobre o dataset real
(fase 4).

Assim como no demo.py da fase 2, usa mídias sintéticas geradas
localmente. Troque pelos arquivos reais do dataset (seção 3.2) ao migrar
para os experimentos finais.
"""

import numpy as np
from PIL import Image

from utils import (
    generate_payload_bits,
    make_synthetic_test_image,
    make_synthetic_test_audio,
)
from lsb_image import embed_lsb, extract_lsb
from lsb_audio import embed_lsb_audio, extract_lsb_audio
from dct_image import embed_dct_image, extract_dct_image
from compression import compress_jpeg_ffmpeg, compress_mp3_ffmpeg, compress_mp4_ffmpeg
from metrics import calculate_ber, calculate_psnr

NUM_BITS = 512
JPEG_QUALITIES = [90, 70, 50, 30]
MP3_BITRATES = [320, 192, 128, 64]
MP4_CRFS = [18, 23, 28, 35]


def print_row(media, technique, level, ber, psnr):
    print(f"{media:<8}{technique:<8}{str(level):<10}{ber:<10.4f}{psnr:<10.2f}")


def run_image_pipeline(bits):
    cover_arr = np.array(make_synthetic_test_image(512))
    lsb_img = Image.fromarray(embed_lsb(cover_arr, bits), "RGB")
    dct_img = Image.fromarray(embed_dct_image(cover_arr, bits), "RGB")

    for technique, stego_img, extract_fn in [
        ("LSB", lsb_img, lambda a: extract_lsb(a, NUM_BITS)),
        ("DCT", dct_img, lambda a: extract_dct_image(a, NUM_BITS)),
    ]:
        for q in JPEG_QUALITIES:
            compressed = compress_jpeg_ffmpeg(stego_img, q)
            compressed_arr = np.array(compressed)
            ber = calculate_ber(bits, extract_fn(compressed_arr))
            psnr = calculate_psnr(np.array(stego_img), compressed_arr)
            print_row("Imagem", technique, f"JPEG q{q}", ber, psnr)


def run_audio_pipeline(bits):
    sample_rate, cover_samples = make_synthetic_test_audio()
    stego_samples = embed_lsb_audio(cover_samples, bits)

    for bitrate in MP3_BITRATES:
        decoded = compress_mp3_ffmpeg(stego_samples, sample_rate, bitrate)
        ber = calculate_ber(bits, extract_lsb_audio(decoded, NUM_BITS))
        psnr = calculate_psnr(stego_samples.astype(np.float64), decoded.astype(np.float64),max_value=32767.0)
        print_row("Áudio", "LSB", f"MP3 {bitrate}k", ber, psnr)


def run_video_pipeline(bits):
    cover_arr = np.array(make_synthetic_test_image(512))
    lsb_frame = Image.fromarray(embed_lsb(cover_arr, bits), "RGB")
    dct_frame = Image.fromarray(embed_dct_image(cover_arr, bits), "RGB")

    for technique, stego_frame, extract_fn in [
        ("LSB", lsb_frame, lambda a: extract_lsb(a, NUM_BITS)),
        ("DCT", dct_frame, lambda a: extract_dct_image(a, NUM_BITS)),
    ]:
        for crf in MP4_CRFS:
            extracted_frame = compress_mp4_ffmpeg(stego_frame, crf)
            extracted_arr = np.array(extracted_frame)
            ber = calculate_ber(bits, extract_fn(extracted_arr))
            psnr = calculate_psnr(np.array(stego_frame), extracted_arr)
            print_row("Vídeo", technique, f"CRF {crf}", ber, psnr)


if __name__ == "__main__":
    bits = generate_payload_bits(NUM_BITS)

    print(f"{'Mídia':<8}{'Técnica':<8}{'Nível':<10}{'BER':<10}{'PSNR (dB)':<10}")
    print("-" * 46)
    run_image_pipeline(bits)
    run_audio_pipeline(bits)
    run_video_pipeline(bits)
