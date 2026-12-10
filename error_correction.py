"""
Código corretor de erros por repetição — mecanismo simples para melhorar
a robustez das técnicas clássicas (LSB, DCT) sem alterar sua lógica de
inserção, endereçando a limitação registrada na seção 4.6 sobre a
ausência de códigos corretores de erro no trabalho original.

Princípio: cada bit da mensagem é repetido N vezes (N ímpar) antes da
inserção. Na extração, decide-se o valor de cada bit por votação da
maioria entre as N cópias, o que corrige o erro sempre que menos da
metade das repetições for corrompida.

Este mecanismo é agnóstico à técnica de inserção: funciona por cima de
embed_lsb/extract_lsb, embed_dct_image/extract_dct_image,
embed_dct_audio/extract_dct_audio e embed_lsb_audio/extract_lsb_audio,
sem modificar nenhuma dessas funções.
"""

from collections import Counter


def encode_repetition(bits: list[int], n: int = 3) -> list[int]:
    """Repete cada bit `n` vezes (n deve ser ímpar, para desempate)."""
    if n % 2 == 0:
        raise ValueError("n deve ser ímpar, para permitir votação por maioria.")
    encoded = []
    for bit in bits:
        encoded.extend([bit] * n)
    return encoded


def decode_repetition(encoded_bits: list[int], num_bits: int, n: int = 3) -> list[int]:
    """Decodifica `num_bits` bits originais a partir dos bits repetidos,
    por votação da maioria entre cada grupo de `n` cópias."""
    decoded = []
    for i in range(num_bits):
        start = i * n
        group = encoded_bits[start:start + n]
        if not group:
            break
        vote = Counter(group).most_common(1)[0][0]
        decoded.append(vote)
    return decoded


def capacity_with_repetition(raw_capacity_bits: int, n: int = 3) -> int:
    """Capacidade efetiva de payload após reservar espaço para a repetição."""
    return raw_capacity_bits // n
