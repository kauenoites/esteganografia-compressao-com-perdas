"""
Demonstração do código corretor de erros por repetição (error_correction.py)
sobre os três cenários de compressão mais agressiva já identificados no
trabalho: imagem em JPEG q30, vídeo em CRF 35 e áudio em MP3 64 kbps.

Usa mídias sintéticas (como os demais experimentos exploratórios do
projeto). Mostra a BER com e sem repetição (n=3 e n=5), para quantificar
o ganho de robustez e também as suas limitações.

Uso: python demo_correcao_erro.py
"""

import numpy as np
from PIL import Image

from utils import generate_payload_bits, make_synthetic_test_image, make_synthetic_test_audio
from dct_image import embed_dct_image, extract_dct_image
from dct_audio import embed_dct_audio, extract_dct_audio
from compression import compress_jpeg_ffmpeg, compress_mp3_ffmpeg, embed_and_compress_video
from metrics import calculate_ber
from error_correction import encode_repetition, decode_repetition

REPETITIONS = [1, 3, 5]


def run_image(rows):
    bits = generate_payload_bits(256)
    cover_arr = np.array(make_synthetic_test_image(300))
    for n in REPETITIONS:
        encoded = encode_repetition(bits, n) if n > 1 else bits
        stego_img = Image.fromarray(embed_dct_image(cover_arr, encoded), "RGB")
        compressed = compress_jpeg_ffmpeg(stego_img, 30)
        extracted_encoded = extract_dct_image(np.array(compressed), len(encoded))
        extracted = decode_repetition(extracted_encoded, len(bits), n) if n > 1 else extracted_encoded
        ber = calculate_ber(bits, extracted)
        rows.append(("Imagem (JPEG q30)", n, ber))


def run_video(rows):
    bits = generate_payload_bits(200)
    video_path = "/tmp/test_video_ec.avi"
    for n in REPETITIONS:
        encoded = encode_repetition(bits, n) if n > 1 else bits
        embed_fn = lambda arr, e=encoded: embed_dct_image(arr, e)
        _, extracted_frame = embed_and_compress_video(video_path, embed_fn, crf=35)
        extracted_encoded = extract_dct_image(np.array(extracted_frame), len(encoded))
        extracted = decode_repetition(extracted_encoded, len(bits), n) if n > 1 else extracted_encoded
        ber = calculate_ber(bits, extracted)
        rows.append(("Vídeo (CRF 35)", n, ber))


def run_audio(rows):
    bits = generate_payload_bits(150)
    sr, samples = make_synthetic_test_audio(duration_s=7.0)
    for n in REPETITIONS:
        encoded = encode_repetition(bits, n) if n > 1 else bits
        try:
            stego = embed_dct_audio(samples, encoded)
        except ValueError:
            rows.append(("Áudio (MP3 64kbps)", n, None))
            continue
        decoded_mp3 = compress_mp3_ffmpeg(stego, sr, 64)
        extracted_encoded = extract_dct_audio(decoded_mp3, len(encoded))
        extracted = decode_repetition(extracted_encoded, len(bits), n) if n > 1 else extracted_encoded
        ber = calculate_ber(bits, extracted)
        rows.append(("Áudio (MP3 64kbps)", n, ber))


if __name__ == "__main__":
    rows = []
    run_image(rows)
    run_video(rows)
    run_audio(rows)

    print(f"{'Cenário':<22}{'n (repetições)':<16}{'BER':<10}")
    print("-" * 48)
    for cenario, n, ber in rows:
        ber_str = f"{ber:.4f}" if ber is not None else "capacidade insuficiente"
        print(f"{cenario:<22}{n:<16}{ber_str:<10}")
