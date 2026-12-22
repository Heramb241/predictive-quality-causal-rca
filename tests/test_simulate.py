import numpy as np
import pytest

from src.simulate import defect_probability, simulate, true_pressure_effect, true_temp_effect


def test_same_seed_gives_same_parts():
    assert simulate(100, 1).equals(simulate(100, 1))
    assert not simulate(100, 1).equals(simulate(100, 2))


def test_forcing_the_temperature_gives_the_true_effect():
    diff = simulate(200_000, melt_temp=235)["defect"].mean() - simulate(200_000, melt_temp=225)["defect"].mean()
    assert diff == pytest.approx(true_temp_effect(), abs=0.002) == pytest.approx(-0.04, abs=0.002)


@pytest.mark.parametrize("machine", ["A", "B"])
def test_forcing_the_pressure_gives_the_true_effect(machine):
    p = [defect_probability(simulate(50_000, pressure=x).query("machine == @machine")).mean() for x in (595, 605)]
    assert p[1] - p[0] == pytest.approx(true_pressure_effect(machine, 600), abs=1e-4)


def test_humidity_drives_temperature_moisture_and_shift_but_not_the_other_settings():
    d = simulate().assign(night=lambda d: d["shift"] == "night", b=lambda d: d["machine"] == "B")
    r = d.drop(columns=["machine", "shift"]).astype(float).corr()["humidity"]
    assert r["melt_temp"] > 0.6 and r["moisture"] > 0.9 and r["night"] > 0.3
    assert r[["pressure", "cooling_time", "b"]].abs().max() < 0.03


def test_values_are_physical_and_probabilities_are_almost_never_cut_off():
    d = simulate()
    assert (d[["moisture", "pressure", "cooling_time"]] > 0).all().all()
    assert np.isin(defect_probability(d), [0, 1]).mean() < 0.001
