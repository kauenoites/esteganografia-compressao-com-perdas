"""
Pipeline de compressão via FFmpeg — fase 3 do cronograma / seção 3.4 da
metodologia. Substitui a compressão JPEG via Pillow (usada no demo.py da
fase 2 apenas para teste rápido) por um único pipeline consistente entre
imagem, áudio e vídeo, todos passando pelo mesmo codificador usado na
prática (FFmpeg).
"""

import json
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy.io import wavfile


def _run_ffmpeg(args: list[str]) -> None:
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error"] + args,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg falhou: {result.stderr}")


# --- JPEG ---------------------------------------------------------------

def _quality_to_qscale(quality: int) -> int:
    """Converte a 'qualidade' (0-100, maior = melhor, convenção usada no
    restante do trabalho) para o parâmetro -q:v do codificador MJPEG do
    FFmpeg (escala 2-31, menor = melhor). É uma aproximação linear — as
    escalas de libjpeg (Pillow) e do MJPEG do FFmpeg não são idênticas,
    mas a conversão preserva a ordem (qualidade maior => menos perdas) e
    mantém os quatro níveis (90/70/50/30) definidos na metodologia.
    """
    quality = max(1, min(100, quality))
    qscale = round(2 + (100 - quality) * 29 / 99)
    return max(2, min(31, qscale))


def compress_jpeg_ffmpeg(img: Image.Image, quality: int) -> Image.Image:
    qscale = _quality_to_qscale(quality)
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "in.png")
        out_path = os.path.join(tmp, "out.jpg")
        img.save(in_path)
        _run_ffmpeg(["-i", in_path, "-q:v", str(qscale), out_path])
        return Image.open(out_path).convert("RGB")


# --- MP3 -----------------------------------------------------------------

def compress_mp3_ffmpeg(samples: np.ndarray, sample_rate: int, bitrate_kbps: int) -> np.ndarray:
    """Codifica em MP3 e decodifica de volta para PCM 16 bits.

    Encoders MP3 (LAME, usado pelo FFmpeg) inserem um delay/padding no
    início do sinal decodificado, deslocando as amostras em relação ao
    original. Sem corrigir esse deslocamento, a comparação bit a bit da
    BER fica sem sentido (compara amostras de instantes diferentes). Por
    isso, alinhamos o sinal decodificado ao original por correlação
    cruzada antes de retorná-lo.
    """
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "in.wav")
        mp3_path = os.path.join(tmp, "out.mp3")
        out_path = os.path.join(tmp, "out.wav")

        wavfile.write(in_path, sample_rate, samples)
        _run_ffmpeg(["-i", in_path, "-b:a", f"{bitrate_kbps}k", mp3_path])
        _run_ffmpeg(["-i", mp3_path, "-ar", str(sample_rate), "-sample_fmt", "s16", out_path])

        _, decoded = wavfile.read(out_path)

    return _align_audio(samples, decoded)


def _align_audio(original: np.ndarray, decoded: np.ndarray, max_shift: int = 4410) -> np.ndarray:
    """Alinha `decoded` a `original` por correlação cruzada e recorta para
    o mesmo tamanho. `max_shift` cobre até ~0,1s a 44.1 kHz, suficiente
    para o delay típico de encoders MP3 (bem menor que isso).
    """
    search_len = min(8820, len(original))
    orig_seg = original[:search_len].astype(np.float64)

    window = decoded[: search_len + max_shift].astype(np.float64)
    if len(window) < search_len:
        window = np.pad(window, (0, search_len - len(window)))

    corr = np.correlate(window, orig_seg, mode="valid")
    best_lag = int(np.argmax(corr)) if len(corr) else 0

    aligned = decoded[best_lag: best_lag + len(original)]
    if len(aligned) < len(original):
        aligned = np.pad(aligned, (0, len(original) - len(aligned)))
    return aligned


# --- MP4 (H.264) -----------------------------------------------------------

def compress_mp4_ffmpeg(frame_img: Image.Image, crf: int, num_frames: int = 25, fps: int = 25) -> Image.Image:
    """Gera um vídeo curto a partir de um frame estego, comprime via
    H.264/CRF e devolve o primeiro frame decodificado.

    Simplificação: o vídeo é gerado repetindo um único frame de origem, o
    que faz com que o primeiro frame seja codificado como I-frame (quadro
    autossuficiente). Isso avalia a sobrevivência da inserção de imagem
    no cenário mais favorável descrito por Dalal e Juneja (2021); testar
    a inserção especificamente em P-frames/B-frames — mais voláteis
    segundo os mesmos autores — fica como extensão para a fase 4.
    """
    with tempfile.TemporaryDirectory() as tmp:
        frame_path = os.path.join(tmp, "frame.png")
        video_path = os.path.join(tmp, "out.mp4")
        extracted_path = os.path.join(tmp, "extracted.png")

        frame_img.save(frame_path)
        _run_ffmpeg([
            "-loop", "1", "-i", frame_path,
            "-t", str(num_frames / fps), "-r", str(fps),
            "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
            video_path,
        ])
        _run_ffmpeg(["-i", video_path, "-vframes", "1", extracted_path])

        return Image.open(extracted_path).convert("RGB")


def _get_fps(video_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate", "-of", "json", video_path,
        ],
        capture_output=True, text=True,
    )
    info = json.loads(result.stdout)
    num, den = info["streams"][0]["r_frame_rate"].split("/")
    return float(num) / float(den)


def embed_and_compress_video(video_path: str, embed_fn, crf: int, frame_index: int = 0):
    """Insere dados em um frame de um vídeo real via `embed_fn` (recebe um
    array HxWx3 e devolve o array estego), recomprime o vídeo inteiro em
    H.264 no CRF informado, e devolve (frame_estego, frame_extraido) para
    cálculo de BER/PSNR.

    Diferente de `compress_mp4_ffmpeg` (que usa um único frame repetido,
    útil só para teste rápido), esta função opera sobre um arquivo AVI
    real com múltiplos frames distintos, extraindo-os, substituindo
    apenas o frame alvo e recompondo o vídeo — refletindo o cenário real
    descrito na seção 3.2 da metodologia.
    """
    fps = _get_fps(video_path)
    with tempfile.TemporaryDirectory() as tmp:
        frames_dir = os.path.join(tmp, "frames")
        os.makedirs(frames_dir)
        _run_ffmpeg(["-i", video_path, os.path.join(frames_dir, "%05d.png")])

        frame_files = sorted(os.listdir(frames_dir))
        if not frame_files:
            raise RuntimeError(f"Nenhum frame extraído de {video_path}")
        target_path = os.path.join(frames_dir, frame_files[frame_index])

        cover_frame_arr = np.array(Image.open(target_path).convert("RGB"))
        stego_arr = embed_fn(cover_frame_arr)
        stego_frame = Image.fromarray(stego_arr, "RGB")
        stego_frame.save(target_path)

        video_out = os.path.join(tmp, "out.mp4")
        _run_ffmpeg([
            "-framerate", str(fps), "-i", os.path.join(frames_dir, "%05d.png"),
            "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
            video_out,
        ])

        extracted_path = os.path.join(tmp, "extracted.png")
        _run_ffmpeg([
            "-i", video_out, "-vf", f"select=eq(n\\,{frame_index})",
            "-vframes", "1", extracted_path,
        ])
        extracted_frame = Image.open(extracted_path).convert("RGB")

    return stego_frame, extracted_frame
