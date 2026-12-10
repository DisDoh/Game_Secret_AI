"""Try simple reversible bit layouts in an AIZ2048 file without loading a model.

This is a bounded attack on structured layouts, not a general inverse for a
trained autoencoder or its random 2048-bit permutation.
"""

import argparse
import hashlib
import lzma
from pathlib import Path

import numpy as np

from codec_config import (AIZ_MAGIC, AIZ_LENGTH_BYTES, ENCODED_BITS,
                          ENCODED_BYTES, SALT_MAGIC, SALT_HEADER_BYTES,
                          MASK_COUNTER_BYTES)


MARKER_BITS = np.unpackbits(np.frombuffer(SALT_MAGIC, dtype=np.uint8))


def read_aiz(path):
    compressed = Path(path).read_bytes()
    try:
        data = lzma.decompress(compressed)
    except lzma.LZMAError as exc:
        raise ValueError(f"Ce fichier n'est pas un AIZ{ENCODED_BITS} compressé valide.") from exc

    header_size = len(AIZ_MAGIC) + AIZ_LENGTH_BYTES
    if len(data) < header_size or not data.startswith(AIZ_MAGIC):
        raise ValueError(f"En-tête AIZ{ENCODED_BITS} invalide.")
    masked_length = int.from_bytes(data[len(AIZ_MAGIC):header_size], "big")
    payload = data[header_size:]
    expected_blocks = (masked_length + ENCODED_BYTES - 1) // ENCODED_BYTES
    if masked_length < SALT_HEADER_BYTES or len(payload) != expected_blocks * ENCODED_BYTES:
        raise ValueError(f"Longueur AIZ{ENCODED_BITS} invalide.")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8)).reshape(-1, ENCODED_BITS)
    return masked_length, bits


def base_layouts(block):
    """Generate identities, reversals and bit order swaps within bytes."""
    for flip_byte_bits in (False, True):
        value = block.reshape(-1, 8)[:, ::-1].reshape(-1) if flip_byte_bits else block
        for reverse_block in (False, True):
            yield flip_byte_bits, reverse_block, value[::-1] if reverse_block else value


def transform_blocks(blocks, flip_byte_bits, reverse_block, rotation):
    result = blocks
    if flip_byte_bits:
        result = result.reshape(-1, ENCODED_BYTES, 8)[:, :, ::-1].reshape(-1, ENCODED_BITS)
    if reverse_block:
        result = result[:, ::-1]
    return np.roll(result, rotation, axis=1)


def unmask(masked, password):
    salt = masked[len(SALT_MAGIC):SALT_HEADER_BYTES]
    payload = masked[SALT_HEADER_BYTES:]
    seed = hashlib.sha256(password.encode("utf-8") + salt).digest() if password else salt
    stream = bytearray()
    for counter in range((len(payload) + 31) // 32):
        stream.extend(hashlib.sha256(seed + counter.to_bytes(MASK_COUNTER_BYTES, "big")).digest())
    return bytes(a ^ b for a, b in zip(payload, stream))


def recognizable(data, output_path):
    suffix = output_path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9")
    if suffix == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n") and data.endswith(b"IEND\xaeB`\x82")
    if suffix == ".pdf":
        return data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]
    if suffix == ".zip":
        return data.startswith(b"PK\x03\x04")
    return bool(data)


def try_decode(input_path, output_path, password=""):
    masked_length, blocks = read_aiz(input_path)
    padding_bits = blocks.size - masked_length * 8
    first = blocks[0]
    checked = 0
    marker_hits = 0

    for flip_byte_bits, reverse_block, base in base_layouts(first):
        for rotation in range(ENCODED_BITS):
            checked += 1
            candidate = np.roll(base, rotation)
            if not np.array_equal(candidate[:len(MARKER_BITS)], MARKER_BITS):
                continue
            marker_hits += 1

            decoded_bits = transform_blocks(blocks, flip_byte_bits, reverse_block, rotation)
            if padding_bits and np.any(decoded_bits[-1, -padding_bits:]):
                continue
            masked = np.packbits(decoded_bits).tobytes()[:masked_length]
            if not masked.startswith(SALT_MAGIC):
                continue
            result = unmask(masked, password)
            try:
                result = lzma.decompress(result)
            except lzma.LZMAError:
                pass
            if not recognizable(result, output_path):
                continue

            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(result)
            print(f"Décodage candidat réussi : {output_path}")
            print(f"Ordre des bits par octet inversé : {flip_byte_bits}; "
                  f"bloc inversé : {reverse_block}; rotation : {rotation}")
            return True

    print(f"Échec : {checked} transformations testées, {marker_hits} marqueur(s) CH trouvé(s).")
    print("Le modèle peut utiliser une permutation arbitraire ou une transformation apprise.")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aiz", type=Path, help="Fichier .aiz à examiner")
    parser.add_argument("--password", default="", help="Mot de passe du masque, si connu")
    parser.add_argument("--output", type=Path, help="Destination du fichier récupéré")
    args = parser.parse_args()
    default_name = args.aiz.name[:-4] if args.aiz.name.endswith(".aiz") else args.aiz.name + ".decoded"
    output = args.output or Path("decoded_without_model") / default_name
    try:
        success = try_decode(args.aiz, output, args.password)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Erreur : {exc}\n")
    if not success:
        parser.exit(1)


if __name__ == "__main__":
    main()
