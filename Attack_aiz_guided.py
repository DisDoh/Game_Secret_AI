"""Constraint-guided, model-free JPEG recovery experiment for AIZ2048 files.

Samples bit permutations that already satisfy the known CH marker, zero padding,
and JPEG start/end markers. This avoids wasting trials on those easy checks, but
the remaining search space is still enormous and success is not expected.
"""

import argparse
from io import BytesIO
import hashlib
from pathlib import Path
import time

import numpy as np

from Decode_without_model import read_aiz, unmask
from codec_config import (ENCODED_BITS, SALT_MAGIC, SALT_SIZE,
                          SALT_HEADER_BYTES, MASK_COUNTER_BYTES)


JPEG_START = b"\xff\xd8\xff"
JPEG_END = b"\xff\xd9"
CH_BITS = np.unpackbits(np.frombuffer(SALT_MAGIC, dtype=np.uint8))


def stream_slice(salt, password, offset, length):
    seed = hashlib.sha256(password.encode("utf-8") + salt).digest() if password else salt
    digest_size = hashlib.sha256().digest_size
    first_counter = offset // digest_size
    last_counter = (offset + length - 1) // digest_size
    data = b"".join(
        hashlib.sha256(seed + counter.to_bytes(MASK_COUNTER_BYTES, "big")).digest()
        for counter in range(first_counter, last_counter + 1)
    )
    return data[offset % digest_size:offset % digest_size + length]


def place_matching(mapping, used, output_positions, wanted_bits, observed_bits, rng):
    for output_position, bit in zip(output_positions, wanted_bits):
        choices = np.flatnonzero((observed_bits == bit) & ~used)
        if len(choices) == 0:
            return False
        source_position = choices[rng.integers(len(choices))]
        mapping[output_position] = source_position
        used[source_position] = True
    return True


def candidate_mapping(first, last, masked_length, password, rng):
    mapping = np.full(ENCODED_BITS, -1, dtype=np.int32)
    used = np.zeros(ENCODED_BITS, dtype=bool)
    padding_start = (masked_length * 8) % ENCODED_BITS
    if padding_start == 0:
        padding_start = ENCODED_BITS

    marker_bits = len(CH_BITS)
    salt_bits = SALT_SIZE * 8
    payload_start = SALT_HEADER_BYTES * 8
    if not place_matching(mapping, used, range(marker_bits), CH_BITS, first, rng):
        return None

    # The salt values are unknown, so sample their positions.
    salt_positions = rng.choice(np.flatnonzero(~used), size=salt_bits, replace=False)
    mapping[marker_bits:payload_start] = salt_positions
    used[salt_positions] = True
    salt = np.packbits(first[salt_positions]).tobytes()

    first_mask = stream_slice(salt, password, 0, len(JPEG_START))
    wanted_first = bytes(a ^ b for a, b in zip(JPEG_START, first_mask))
    first_bits = np.unpackbits(np.frombuffer(wanted_first, dtype=np.uint8))
    if not place_matching(mapping, used, range(payload_start, payload_start + len(first_bits)), first_bits, first, rng):
        return None

    payload_length = masked_length - SALT_HEADER_BYTES
    last_mask = stream_slice(salt, password, payload_length - 2, 2)
    wanted_last = bytes(a ^ b for a, b in zip(JPEG_END, last_mask))
    last_bits = np.unpackbits(np.frombuffer(wanted_last, dtype=np.uint8))
    last_start = padding_start - len(last_bits)
    if not place_matching(mapping, used, range(last_start, padding_start), last_bits, last, rng):
        return None

    # All bits after the original length were zero before encoding.
    padding_positions = np.flatnonzero((last == 0) & ~used)
    padding_count = ENCODED_BITS - padding_start
    if len(padding_positions) < padding_count:
        return None
    chosen_padding = rng.choice(padding_positions, size=padding_count, replace=False)
    mapping[padding_start:] = chosen_padding
    used[chosen_padding] = True

    remaining_outputs = np.flatnonzero(mapping < 0)
    remaining_sources = np.flatnonzero(~used)
    mapping[remaining_outputs] = rng.permutation(remaining_sources)
    return mapping


def valid_jpeg(data):
    if not (data.startswith(JPEG_START) and data.endswith(JPEG_END)):
        return False
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("La validation JPEG nécessite Pillow : pip install Pillow") from exc
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            image.load()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def attack(input_path, output_path, password, seconds, seed):
    masked_length, blocks = read_aiz(input_path)
    if not input_path.name.lower().endswith((".jpg.aiz", ".jpeg.aiz")):
        raise ValueError("Cette méthode cible un JPEG dans un fichier .aiz.")
    if masked_length < SALT_HEADER_BYTES + len(JPEG_END):
        raise ValueError("Fichier trop court pour un JPEG masqué.")

    rng = np.random.default_rng(seed)
    start = time.monotonic()
    trials = 0
    constructed = 0
    while time.monotonic() - start < seconds:
        trials += 1
        mapping = candidate_mapping(blocks[0], blocks[-1], masked_length, password, rng)
        if mapping is None:
            continue
        constructed += 1
        masked = np.packbits(blocks[:, mapping]).tobytes()[:masked_length]
        result = unmask(masked, password)
        if valid_jpeg(result):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(result)
            print(f"JPEG récupéré : {output_path}")
            return True

    print(f"{trials} essais, {constructed} permutations compatibles, "
          f"{time.monotonic() - start:.1f} s; aucun JPEG valide.")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aiz", type=Path)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--password", default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds doit être positif")
    output = args.output or Path("decoded_without_model") / args.aiz.name[:-4]
    try:
        success = attack(args.aiz, output, args.password, args.seconds, args.seed)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Erreur : {exc}\n")
    if not success:
        parser.exit(1)


if __name__ == "__main__":
    main()
