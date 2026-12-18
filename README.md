# Amman Seismic–Communication Digital Twin

Code, data and results for the paper

> M. Nasralla and N. K. Shatarat, **"A Coupled Seismic–Communication Digital Twin for Rapid Post-Earthquake Building Safety Tagging: Edge Monitoring, Network Overload and Value-of-Information Scheduling in Amman, Jordan"** (submitted).

In each Monte Carlo realisation, one spatially correlated ground-motion field drives building damage, base-station and power failures, the delivery of structural-health-monitoring (SHM) reports over the surviving NB-IoT network, and a regional Bayesian update of green/yellow/red safety tags for 72,768 buildings in Amman. All results come from simulation; every model and dataset used is open and cited below.

![Framework](figures/fig_framework.png)

## Repository layout

| Path | Contents |
|---|---|
| `dtwin/hazard.py` | Dead Sea Transform scenario ruptures (Wells & Coppersmith 1994), BSSA14 medians via `pygmm`, spatially and cross-period correlated residual fields (Jayaram & Baker 2009; Baker & Jayaram 2008) |
| `dtwin/gm.py` | Stochastic point-source ground-motion simulation (Boore 2003) and response spectra |
| `dtwin/archetypes.py` | OpenSeesPy 2-D fibre RC frames with Mainstone infill struts (4 archetypes); Hazus 6.1 drift thresholds (C3 infilled frames used for results, C1 kept for comparison) |
| `dtwin/fragility.py` | Modified cloud analysis: demand model on non-collapse runs plus a maximum-likelihood collapse fragility |
| `dtwin/city.py` | OpenStreetMap building inventory, archetype assignment, occupants, 600 m grid |
| `dtwin/netsim.py` | NB-IoT uplink (3GPP TR 38.901 path loss, MCL 164 dB), rooftop sites, Hazus substation fragility, batteries, backhaul loss, access-grant budget; SimPy discrete-event delivery |
| `dtwin/inference.py` | Exact Gaussian regional damage inference, Bayes-optimal tags under an asymmetric cost, value-of-information (VoI) score |
| `dtwin/experiment.py` | One paired realisation: all policies see the same earthquake and network |
| `scripts/` | Fragility campaign, inventory extraction, experiments, analysis and figures |
| `data/` | Nonlinear analysis results, record suite, archetype periods, Amman inventory |
| `results/` | Monte Carlo outputs (`*.jsonl`), tidy tables, paired tests, side checks |
| `figures/` | Paper figures; `figures/drawio/` holds the editable network-architecture diagram |

## Report-handling policies

- **RAW-FIFO**: raw floor-acceleration waveforms (about 1 Mbit per building), first in, first out.
- **FEAT-FIFO**: edge-computed drift and frequency-shift features (2 kbit), random order.
- **FEAT-SPATIAL**: features, spatially balanced (each cell serves the report from the grid cell with the fewest reports so far).
- **FEAT-PRIOR**: features, ordered by the prior probability of a red tag.
- **FEAT-VoI** (proposed): features, ordered by value of information, recomputed every 60 s.
- Bounds: **prior** (no monitoring data) and **oracle** (all surviving reports at t = 0).

## Main assumptions (varied in the sensitivity suite where marked)

- Uniform V_S30 = 560 m/s (360 and 760 m/s).
- Storeys from OpenStreetMap tags where present (3.6% of buildings), otherwise sampled within building-type and footprint-area strata; 45% of 4–6-storey buildings code-designed (25% and 65%).
- Instrumentation of 15% of buildings with four or more storeys and 2% of low-rise buildings (50% and 10%); drift-report error s_m = 0.15 (0.30).
- 30% of sensors in red-tagged buildings are lost.
- Normal network: Hazus low-voltage substation fragility (unanchored components), 50% of sites with 1–4 h batteries, 1 access grant per cell per minute. Regional blackout: all mains lost, 20% of sites with batteries, 0.5 grants per minute (0.2, 2 and 5); 30% backhaul loss as a further case.
- Decision cost of tagging a red building green: 10 (5 and 20).

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_fragility_campaign.py                         # 600 nonlinear analyses
python scripts/extract_amman_buildings.py data/osm/jordan-latest.osm.pbf   # optional: rebuild inventory
python scripts/run_experiments.py --city osm --suite main_normal --reps 12
python scripts/run_experiments.py --city osm --suite main_stress --reps 25
python scripts/run_experiments.py --city osm --suite sens --reps 12
python scripts/report_numbers.py
python scripts/fig_fragility.py && python scripts/fig_results.py && python scripts/fig_city.py
python scripts/side_spectral_shape.py
```

The OpenStreetMap extract itself (`jordan-latest.osm.pbf`, Geofabrik) is not stored here; `data/amman_buildings_raw.csv` and `data/amman_buildings.csv` hold the extracted footprints used in the paper.

## Licence

Code: MIT (see `LICENSE`). Building footprints © OpenStreetMap contributors, available under the Open Database License (ODbL 1.0) via Geofabrik GmbH; the derived inventory files in `data/` are distributed under the same licence.

## Citation

If you use this code or data, please cite the paper above.
