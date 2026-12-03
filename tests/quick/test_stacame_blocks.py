"""The joint block's layout: one specific-gene window per species.

``STACAME_trainer.py:428-441`` builds ``n_homo + max_spec * n_species`` columns
and writes species ``sp_idx`` at ``n_homo + sp_idx * max_spec``. The port once
dropped the offset, so every species' specific genes landed in the same window
and the tail of the block stayed zero; with two species the width was equal by
accident, so nothing failed. This test is the layout, not a fit: it runs in
milliseconds and does not need a device.
"""
import numpy as np

from statools.stacame import _merge_block


def test_each_species_owns_its_window():
    homo = np.ones((2, 3), np.float32)
    a = np.full((2, 2), 7.0, np.float32)
    b = np.full((2, 2), 9.0, np.float32)
    width = 3 + 2 * 2
    m0 = _merge_block(homo, a, 2, 0, width)
    m1 = _merge_block(homo, b, 2, 1, width)
    assert (m0[:, :3] == 1).all()
    assert (m0[:, 3:5] == 7).all() and not m0[:, 5:].any()
    # The second species owns the *next* window; the first one's stays zero.
    assert (m1[:, 5:7] == 9).all() and not m1[:, 3:5].any()


def test_a_third_species_gets_a_third_window():
    homo = np.ones((1, 2), np.float32)
    spec = np.full((1, 2), 5.0, np.float32)
    width = 2 + 2 * 3
    block = _merge_block(homo, spec, 2, 2, width)
    assert width == 8
    assert (block[:, 6:8] == 5).all()
    assert not block[:, 2:6].any()
