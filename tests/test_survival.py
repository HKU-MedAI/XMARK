import numpy as np
import pytest

from xmark.survival import fit_coxnet, harrell_c, held_out_c


def _naive_c(time, event, risk):
    concordant = comparable = 0.0
    for i in range(len(time)):
        for j in range(len(time)):
            if event[i] and time[i] < time[j]:
                comparable += 1
                concordant += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    return concordant / comparable


def test_harrell_c_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    time = rng.integers(1, 20, 80).astype(float)  # ties in time
    event = rng.random(80) < 0.6
    risk = rng.integers(0, 5, 80).astype(float)  # ties in risk
    assert harrell_c(time, event, risk) == pytest.approx(_naive_c(time, event, risk), abs=1e-12)


def test_coxnet_recovers_a_prognostic_column():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(150, 6))
    time = rng.exponential(1.0 / np.exp(1.2 * x[:, 0]))
    event = (rng.random(150) < 0.8).astype(int)
    fit = fit_coxnet(x[:100], time[:100], event[:100], np.arange(100) % 5)
    assert fit is not None and fit.inner_c > 0.6
    assert np.argmax(np.abs(fit.beta)) == 0
    assert held_out_c(fit, x[100:], time[100:], event[100:]) > 0.65
