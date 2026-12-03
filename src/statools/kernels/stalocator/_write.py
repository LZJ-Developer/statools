"""Host-side buffer writes for the localization phase."""
import numpy as np


def _write(dev, buf, arr):
    dev.queue.write_buffer(buf, 0,
                           np.ascontiguousarray(arr, np.float32).tobytes())
