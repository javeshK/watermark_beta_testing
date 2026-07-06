import numpy as np

import app
import config


def test_default_preprocess_resizes_to_config_size():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    processed = app._apply_preprocess(image)
    assert processed.shape[:2] == (config.IMG_SIZE, config.IMG_SIZE)
