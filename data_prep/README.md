# data_prep

Builds the compact data files used by the dashboard on the portfolio site.

Inputs (not stored in this repository):

- `HW-NAS-Bench-v1_0.pickle` from https://github.com/RICE-EIC/HW-NAS-Bench (MIT). Hardware cost of the 15,625 NAS-Bench-201 cells on six devices.
- `nb201_all.pickle` from https://github.com/automl/NASLib, `naslib/data/` (Apache-2.0; NAS-Bench-201 data MIT). CIFAR-10 test accuracy per cell.
- UROP1100 sweep summary `log1x_all_seed1_with_baseline_merged.parsed.json` (author's own runs).

Both pickles are opened with `safe_load.py`, which only allows the numpy globals they need. Run with an isolated interpreter:

```
python -I data_prep/build_site_data.py <dir with both pickles> <urop parsed json> <out dir>
```

Measured vs estimated: Edge GPU, Raspberry Pi 4, Edge TPU and Pixel 3 values are measured; Eyeriss (ASIC) and ZC706 (FPGA) values are estimates (HW-NAS-Bench paper, Table 1). Accuracy values are those in the NASLib file and appear to be single runs, not the multi-seed means in the NAS-Bench-201 paper. UROP slice and pin reductions come from the training script's packing model, not FPGA synthesis.

References: Li et al., HW-NAS-Bench, ICLR 2021. Dong and Yang, NAS-Bench-201, ICLR 2020.
