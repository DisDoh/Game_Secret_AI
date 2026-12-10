"""Run the shared 2048-bit training, encoding, and decoding pipeline."""

import getpass
from pathlib import Path

import Decode_only
import Encode_only
import Training_only
from codec_config import MODEL_FILENAME


DEFAULT_FILE = Path(__file__).resolve().with_name('Flyer_BlueTooth_Poker_8.pdf')


def main(selected_model_name=None, selected_file=None, output_dir=None,
         mask_password=None, train=True, decoded_output_dir=None):
    model_name = str(selected_model_name or Path(__file__).resolve().with_name(MODEL_FILENAME))
    source_file = str(selected_file or DEFAULT_FILE)

    if train:
        Training_only.model_name = model_name
        Training_only.main()

    if mask_password is None:
        mask_password = getpass.getpass('Password for encoding and decoding: ')

    encoded_file = Encode_only.main(
        model_name, source_file, output_dir=output_dir, mask_password=mask_password
    )
    if not encoded_file:
        return False

    Decode_only.main(
        model_name, encoded_file, output_dir=decoded_output_dir,
        mask_password=mask_password
    )
    return True


if __name__ == '__main__':
    main()
