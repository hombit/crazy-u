import numpy as np


def test_qlf_counts_match_pd16_table6():
    """Surface densities at g < 23 against Palanque-Delabrouille et al. (2016) Table 6 (PLE+LEDE),
    summed per redshift bin: 52, 123 and 79 per deg2 for 0-1, 1-2 and 2-3."""
    from crazy_u.agn import population_table

    t = population_table()
    deg2 = 41253.0
    for lo, hi, expected in ((0.1, 1.0, 52), (1.0, 2.0, 123), (2.0, 3.0, 79)):
        sel = (t.mag_g < 23.0) & (t.z >= lo) & (t.z < hi)
        assert abs(t.loc[sel, "weight"].sum() / deg2 / expected - 1) < 0.1


def test_quasar_colors_and_variability():
    from crazy_u.agn import band_offsets, variability

    off = band_offsets(np.array([1.0, 3.0, 3.5]))
    u_g = off[:, 0] - off[:, 1]
    assert abs(u_g[0]) < 0.4  # UV-excess quasar colors below z ~ 2
    assert u_g[1] > 0.8 and u_g[2] > 3.0  # the Lyman-alpha forest and limit move through u
    tau, sf = variability(np.array([-25.0]), np.array([1.0]))
    assert 200 < tau[0] < 2000  # observer-frame days
    assert np.all(np.diff(sf[0]) < 0)  # bluer bands vary more
