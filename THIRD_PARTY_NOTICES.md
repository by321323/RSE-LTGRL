# Source acknowledgements

The package and complete forecasting model are named **RSE-LTGRL**. The public entry points run this complete model only.

Some shared temporal-interaction, graph-convolution, gated-projection and spatial-encoding operators in `rse_ltgrl/backbone.py` were adapted from the TIADGCN implementation already supplied in the author's local experiment projects. The associated reference is Shen et al., *Temporal interaction aggregated dynamic graph convolutional network for traffic flow prediction* (2026). Renaming the composite model does not change the attribution of those shared operators.

The Ranger optimizer in `rse_ltgrl/optimizer.py` is retained from the supplied experiment code. Its existing source comments are preserved. The present package does not claim authorship of the Ranger algorithm or change any upstream licensing terms.

The raw PeMS archives are copied from the supplied four-dataset package. The two raw speed archives are copied from the supplied METR-LA/PEMS-BAY package; they preserve the original measurements, timestamps and sensor order. Raw-file checksums are recorded in `data/raw_manifest.json`.

The release reorganizes and renames code, exposes the full RSE-LTGRL model, unifies six-dataset orchestration, and retains the existing model computations, dataset-specific defaults and missing-target fix. Source checksums and numerical compatibility verification are recorded with the release.
