import numpy as np

from tactile_atlas.procedural_texture import evaluate, fit_waves


def test_wave_pairs_preserve_phase_color_and_period():
    y, x = np.indices((32, 48))
    uv = np.stack((x / 48, y / 32), axis=-1)
    rgb = np.stack((.5 + .2 * np.cos(2 * np.pi * x / 48),
                    .5 + .1 * np.sin(4 * np.pi * y / 32),
                    np.full(x.shape, .4)), axis=-1)
    model = fit_waves(rgb * 255, 4)
    np.testing.assert_allclose(evaluate(model, uv), rgb, atol=1e-10)
    np.testing.assert_allclose(evaluate(model, uv + 1), rgb, atol=1e-10)
    np.testing.assert_allclose(evaluate(model, uv, 0),
                               np.broadcast_to(model['dc'], rgb.shape))
