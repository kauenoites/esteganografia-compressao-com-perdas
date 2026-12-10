# Robustez de técnicas de esteganografia à compressão com perdas

Código-fonte e experimentos do Trabalho de Conclusão de Curso **"Análise comparativa da robustez de técnicas de esteganografia em diferentes domínios frente à compressão com perdas em mídias digitais"**, do curso de Bacharelado em Sistemas de Informação do Instituto Federal de São Paulo (IFSP), Câmpus São Paulo.

O trabalho compara a técnica do domínio espacial (LSB, bit menos significativo) com a do domínio de frequência (DCT, Transformada Discreta do Cosseno) em imagens (JPEG), áudios (MP3) e vídeos (H.264/MP4), medindo a taxa de erro de bits (BER) e a relação sinal-ruído de pico (PSNR).

## Requisitos

- Python 3.12 (desenvolvido com 3.12.3)
- Dependências Python fixadas em `requirements.txt` (NumPy, SciPy, Pillow, pandas e Matplotlib)
- [FFmpeg](https://ffmpeg.org/) instalado separadamente e disponível no `PATH` (desenvolvido com 6.1.1)

## Instalação

```bash
python -m venv venv
# Windows: venv\Scripts\activate    |    Linux: source venv/bin/activate
pip install -r requirements.txt
ffmpeg -version
```

## Conjunto de dados

Os arquivos de mídia **não estão incluídos** neste repositório. Para reproduzir os experimentos, obtenha as mídias e organize-as assim:

```
dataset/
├── images/   (TIFF, BMP ou PNG)  -> USC-SIPI Image Database: https://sipi.usc.edu/database/
├── audio/    (WAV, PCM 16 bits)
└── video/    (AVI sem compressão)  -> Xiph.org (coleção Derf): https://media.xiph.org/video/derf/
```

Os scripts de coleta processam automaticamente todos os arquivos encontrados nessas pastas.

## Reprodução dos experimentos

```bash
# Experimentos sobre o conjunto de dados
python batch_experiment.py --dataset ./dataset --output resultados.csv
python experimento_capacidade_dataset.py --dataset ./dataset --output capacidade.csv
python analise_resultados.py --resultados resultados.csv --capacidade capacidade.csv

# Experimentos autocontidos, com mídias sintéticas
python demo_correcao_erro.py          # código de repetição
python experimento_isolamento_canal.py # LSB (RGB) x LSB (Y) x DCT (Y) em vídeo
python medicao_clipping.py            # truncamento de pixels fora de [0, 255]
python medicao_custo.py               # custo computacional
python demo_mensagem_real.py          # demonstração com mensagem legível
```

A mensagem de teste é uma sequência de 512 bits pseudoaleatórios gerada com NumPy (`numpy.random.default_rng`, semente fixa **42**), o que permite reproduzir os valores de BER exatamente. Os tempos de execução dependem do hardware, por isso `medicao_custo.py` reporta a mediana de várias rodadas.

## Estrutura do código

| Arquivo | Função |
|---|---|
| `utils.py` | Carga útil pseudoaleatória (semente 42) e mídias sintéticas de imagem e áudio |
| `video_sintetico.py` | Gerador determinístico de vídeo sintético, definido por uma semente |
| `lsb_image.py` | LSB em imagens RGB, por varredura sequencial |
| `lsb_audio.py` | LSB em amostras PCM de 16 bits |
| `lsb_y.py` | Variante do LSB restrita ao canal de luminância (controle) |
| `dct_image.py` | DCT por blocos 8×8 no canal Y, posições (4,1) e (3,2), Q = 64 |
| `dct_audio.py` | DCT unidimensional por blocos de 1.024 amostras, posições 100 e 150, Q = 1.600 |
| `error_correction.py` | Código de repetição com votação por maioria |
| `compression.py` | Chamadas ao FFmpeg (JPEG, MP3 com alinhamento por correlação cruzada, H.264) |
| `metrics.py` | Cálculo de BER e PSNR |
| `batch_experiment.py` | Coleta em lote sobre o conjunto de dados; gera o CSV de resultados |
| `experimento_capacidade_dataset.py` | Varredura da carga útil (128 a 2.048 bits) sobre as imagens |
| `experimento_capacidade.py` | Versão original da varredura, sobre uma imagem sintética |
| `analise_resultados.py` | Médias, desvios, testes estatísticos pareados e gráficos |
| `demo_correcao_erro.py` | Avaliação do código de repetição em mídias sintéticas |
| `experimento_isolamento_canal.py` | Controle LSB (RGB) × LSB (Y) × DCT (Y) em vídeos sintéticos |
| `medicao_clipping.py` | Medição do truncamento de pixels e do desvio no coeficiente |
| `medicao_custo.py` | Tempo de inserção e extração e linhas de código de cada técnica |
| `demo_mensagem_real.py` | Demonstração com mensagem legível |
| `demo.py`, `demo_pipeline.py` | Demonstrações de validação das etapas iniciais |

## Autor

Kauê Dias da Silva — orientador: Prof. Dr. Daniel Marques Gomes de Morais.

## Licença

O código deste repositório é distribuído sob a licença MIT (veja o arquivo [`LICENSE`](LICENSE)). As mídias de teste (USC-SIPI e Xiph.org) não fazem parte do repositório e seguem os termos de suas respectivas fontes.
