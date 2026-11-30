# Chronos-BSD

**An open-source tool for return period calibration of rockfall block size distributions**

Chronos-BSD fits continuous distributions (genexpon, weibull_min, lognorm) to rockfall block size
samples, calibrates them to return periods with a marked Poisson point process, and exports
volume-bounded synthetic block lists for trajectory simulators (RAMMS::Rockfall, Rockyfor3D, THROW).

* Web app: https://chronos-bsd.streamlit.app/
* Paper: Illeditsch, M. (submitted soon). Chronos-BSD: an open-source tool for return period calibration of
  rockfall block size distributions. *Environmental Modelling & Software*.
* Archive: Zenodo, DOI 10.5281/zenodo.24693822

## Run locally

```bash
pip install -r requirements.txt
streamlit run chronos-bsd.py
```

Tested with Python 3.13 and Streamlit 1.67.

## Repository contents

| File | Content |
|---|---|
| `chronos-bsd.py` | Streamlit user interface |
| `core.py` | Calculations without Streamlit (fitting, AIC/BIC, Garwood limits, calibration, sampling) |
| `tests/test_core.py` | Unit tests (`python -m pytest tests/`) |
| `paper/make_paper_outputs.py` | Reproduces all case-study tables and Figures 2–5 of the paper: `python paper/make_paper_outputs.py . paper/out` |
| `blocklist_*.txt` | Block volumes in m³, one value per line |

## Datasets

| File | Site / lithology | n | Use in paper | Source |
|---|---|---|---|---|
| `blocklist_patergassen_metasandstone_RBSD_32_m3.txt` | Patergassen, meta-sandstone (talus) | 32 | Case study 1 | WLV (J. T. Sausgruber) |
| `blocklist_obersee_dolomite_barriers_1988-2017_491_m3.txt` | Obersee, dolomitized Dachstein limestone (barriers, 279 m, 1988–2017) | 491 | Case study 2 | ÖBB-Infrastruktur AG (H.-J. Laimer) |
| further `blocklist_*.txt` | auxiliary samples | | fitting demo only | [source to be added] |

## Licence

Code: MIT (see `LICENSE`). Datasets: CC BY 4.0 (see `LICENSE-DATA.md`).
