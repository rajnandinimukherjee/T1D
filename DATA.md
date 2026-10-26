# Data provenance and attribution

All glucose, insulin and carbohydrate data analysed in this repository come from
the **AZT1D** dataset. The dataset was collected and published by its original
authors; it is **not** redistributed here. The analysis code in this repository
is the only original contribution.

## The dataset

> **AZT1D: A Real-World Dataset for Type 1 Diabetes**
> Saman Khamesian, Asiful Arefeen, Bithika M. Thompson, Maria Adela Grando,
> Hassan Ghasemzadeh
> Arizona State University and Mayo Clinic Arizona, 2025.

| | |
|---|---|
| Data repository | Mendeley Data, <https://doi.org/10.17632/gk9m674wcx.1> |
| Accompanying paper | arXiv:2506.14789, <https://arxiv.org/abs/2506.14789> |
| Published | 27 May 2025 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Contents | 25 adults with Type 1 Diabetes on automated insulin delivery (AID) systems; CGM/BGM readings, basal and bolus insulin, carbohydrate intake and device mode (normal / sleep / exercise), 6-8 weeks per subject |

The dataset is released under CC BY 4.0, so it may be reused and redistributed
provided the original authors are credited. It is kept out of version control
here for size and cleanliness, not for licensing reasons.

## Please cite

If you use this data — including by running the code in this repository —
cite the original work:

```bibtex
@article{khamesian2025azt1d,
  title   = {{AZT1D}: A Real-World Dataset for Type 1 Diabetes},
  author  = {Khamesian, Saman and Arefeen, Asiful and Thompson, Bithika M.
             and Grando, Maria Adela and Ghasemzadeh, Hassan},
  journal = {arXiv preprint arXiv:2506.14789},
  year    = {2025},
  doi     = {10.48550/arXiv.2506.14789},
  url     = {https://arxiv.org/abs/2506.14789}
}

@misc{khamesian2025azt1ddata,
  title     = {{AZT1D}: A Real-World Dataset for Type 1 Diabetes},
  author    = {Khamesian, Saman and Arefeen, Asiful and Thompson, Bithika M.
               and Grando, Adela and Ghasemzadeh, Hassan},
  year      = {2025},
  publisher = {Mendeley Data},
  version   = {V1},
  doi       = {10.17632/gk9m674wcx.1},
  url       = {https://doi.org/10.17632/gk9m674wcx.1}
}
```

## Obtaining the data

The scripts expect the dataset unpacked into the repository root, reproducing
the layout the authors ship:

```
AZTID/
├── CGM Records/
│   ├── Subject 1/Subject 1.csv
│   ├── ...
│   └── Subject 25/Subject 25.csv
└── Visual Statistics/          # optional, author-supplied PNGs (~861 MB)
    └── Subject 1/ ...
```

1. Download version 1 from <https://doi.org/10.17632/gk9m674wcx.1>.
2. Unpack it so that `CGM Records/` sits next to `patient_data.py`.
3. Only `CGM Records/` is needed to run the analysis; `Visual Statistics/` is
   the authors' own rendering and is not read by any script here.

`.gitignore` already excludes these paths, so an unpacked copy will not be
committed by accident.

## Scope and disclaimer

The subject IDs in the dataset are anonymised by the original authors and all
timestamps are Arizona local time. Nothing in this repository is a medical
device or clinical decision support: the CBG response overlays and the TCN
forecasts are retrospective research artefacts and must not be used for insulin
dosing.
