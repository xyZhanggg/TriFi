# TriFi

Code for the paper **"TriFi: Exploiting Image-Pair View Diversity for Cross-Scenario WiFi Human Activity Recognition"**.

TriFi is trained on one source room, without target-domain data or scenario labels. It converts three CSI ratios per receiver into Doppler frequency shift (DFS) images, builds up to 36 image-pair views per sample, and trains a shared view encoder with a hierarchical cross-view consistency objective.

This repository contains:

- the TriFi pipeline for Widar 3.0 and XRF55 (preprocessing, model, training, evaluation);
- one script per results table of the paper, listing the command of every TriFi row.

Trained weights, datasets, result files and the baseline implementations are not included.

## Repository layout

```
trifi/          library shared by both datasets
  dfs.py        CSI -> CSI ratios -> band-pass filter -> first principal component -> STFT -> DFS images
  views.py      view construction over the DFS images; the fixed view lists used in the paper
  model.py      the TriFi network (shared view encoder, view scoring, fusion Transformer)
  losses.py     cross-entropy and the cross-view consistency terms L_is and L_ca
  training.py   hyperparameters and the training loop shared by both datasets
  widar.py      Widar 3.0: recordings, evaluation protocol, DFS cache
  xrf55.py      XRF55: CSI reader, evaluation protocol, DFS features
tools/          command-line tools (convert, extract, train, evaluate, summarize, measure cost)
experiments/    one script per table of the paper
```

## Installation

Python 3.9 or later, PyTorch 2.3 or later, and a CUDA GPU.

```
pip install -r requirements.txt
```

The experiments of the paper ran with Python 3.13, PyTorch 2.7.1 and CUDA 12.8 on NVIDIA A100 GPUs. Run every command below from the repository root.

## Data

### Widar 3.0

1. Download the CSI data of [Widar 3.0](https://tns.thss.tsinghua.edu.cn/widar3.0/). The dates 20181130 (Room 1), 20181204 and 20181209 (Room 2) and 20181211 (Room 3) are needed. Unpack them so that the date folders lie directly below one folder, the raw root:

   ```
   <raw-root>/<date>/<user>/user<u>-<gesture>-<location>-<orientation>-<repetition>-r<receiver>.dat
   e.g. <raw-root>/20181130/user10/user10-1-1-1-1-r1.dat ... user10-1-1-1-1-r6.dat
   ```

2. Convert the logs into one file per recording with all six receivers:

   ```
   python tools/convert_widar_raw.py --raw-root <raw-root> --out-root data/widar3/packet --workers 8
   ```

   The output keeps the folder tree (`data/widar3/packet/20181130/user10/user10-1-1-1-1.mat`). It takes about 200 GB, and the conversion takes about 40 minutes with 8 workers.

The DFS images are computed by the first training or evaluation that needs a room and cached under `cache/widar3` (about 9 GB; building the Room 1 cache needs about 6 GB of memory).

### XRF55

1. Download the raw WiFi CSI of [XRF55](https://aiotgroup.github.io/XRF55/) and arrange it as

   ```
   data/xrf55/WiFi/Scene_<N>/<receiver>/<subject>/<subject>_<action>_<repetition>.dat
   ```

   with scenes 1-4, receivers `lb`, `lf` and `rb` (receivers 1, 2 and 3 on the command line), and two-digit subject, action and repetition numbers. A few Scene 1 recordings are stored as `.mat` files; they are read as well.

2. Extract the DFS images (about 18 GB):

   ```
   python tools/extract_xrf55_dfs.py --raw-root data/xrf55/WiFi --cache-dir cache/xrf55 --workers 32
   ```

## Training and evaluation

Widar 3.0, final model (receivers {2,3,6}, 36 image-pair views), Cross-Location fold 1:

```
python tools/train_widar.py --setting cl --fold 1 --seed 3407 --receivers 2,3,6 --out-dir runs/widar3/demo
python tools/eval_widar.py --run-dir runs/widar3/demo
```

XRF55, final model (training also evaluates on all test scenes):

```
python tools/train_xrf55.py --seed 0 --cache-dir cache/xrf55 --out-dir runs/xrf55/demo
```

The most useful options of the two trainers:

| Option | Meaning |
|---|---|
| `--receivers 2,3,6` | available receivers, numbered as in the paper (1-6 on Widar 3.0, 1-3 on XRF55) |
| `--views image-pairs` | view type: `image-pairs` (default), `single-image`, `per-receiver`, `duplicated-single-image`, `fused` |
| `--view-list pairs18` | a fixed view list of the paper (`pairs9`, `pairs18`, `pairs27`, `pairs36-six-receivers`) or an explicit list |
| `--csi-ratios 1,2` | CSI ratios whose DFS images form the image pairs |
| `--lambda-is 0`, `--lambda-ca 0` | weights of the two consistency terms |
| `--setting`, `--fold` | Widar 3.0 setting (`in-domain`, `cl`, `co`, `cr`, `loso`) and fold |

Each tool documents all its options with `--help`.

On Widar 3.0, the Cross-Location-Room and Cross-Orientation-Room results are evaluations of the Cross-Location and Cross-Orientation models on Rooms 2 and 3, and the Cross-Room model is evaluated on Room 2 and on Room 3. `tools/eval_widar.py` evaluates a run on all of its target sets, so one seed of a cross-scenario row needs 11 trainings (CL and CO folds 1-5, CR).

### Outputs

A run directory holds:

- `config.json`: the settings of the run;
- `history.json`: losses and accuracies per epoch;
- three checkpoints, each with a `<checkpoint>_meta.json` (epoch and validation metrics): `minvalloss_model.pth` (lowest source-validation cross-entropy, the checkpoint reported in the paper), `bestval_model.pth` (highest source-validation accuracy) and `last_model.pth` (last epoch);
- `eval_<checkpoint>.json`: accuracy, confusion matrix and predictions on every target set. `tools/eval_widar.py` writes it for the checkpoint given by `--checkpoint` (default `minvalloss`); `tools/train_xrf55.py` writes it for all three.

Only the source room (Widar 3.0) or Scene 1 (XRF55) is used for training and checkpoint selection; the target data are used only for the final evaluation.

## Reproducing the tables

| Table | Content | Script | Trainings |
|---|---|---|---|
| I | evaluation protocol | `trifi/widar.py`, `trifi/xrf55.py` | |
| II | Widar 3.0, six receivers | `experiments/widar_table2_six_receivers.sh` | 36 |
| III | three receivers, Widar 3.0 and XRF55 | `experiments/widar_table3_three_receivers.sh`, `experiments/xrf55_table3_three_receivers.sh` | 99 + 9 |
| IV | ablation study | `experiments/widar_table4_ablation.sh`, `experiments/xrf55_table4_ablation.sh` | 330 + 30 |
| V | receiver availability | `experiments/widar_table5_receiver_availability.sh`, `experiments/xrf55_table5_receiver_availability.sh` | 132 + 3 |
| VI | leave-one-subject-out on Widar 3.0 | `experiments/widar_table6_loso.sh` | 9 |
| VII | forward-pass cost of the TriFi view types | `experiments/table7_cost.sh` | none |

The scripts cover the TriFi rows of each table. Each script trains and evaluates the runs of its rows, skips runs that have finished before, and prints the table cells. The last column counts the trainings a script adds when the scripts run in the order of the table (Widar 3.0 + XRF55); rows shared between tables, such as the final model in Tables III, IV and V, are trained once and reused. One training takes about 30 minutes on Widar 3.0 with three receivers and about 2.5 hours on XRF55 on one A100 GPU.

Each printed cell is the mean over the evaluation units of Table I, with the sample standard deviation (ddof = 1) over the units after ±; the accuracy of a unit is the mean over the seeds. For In-Domain and for XRF55, the spread is over the seeds. Avg is the mean of the cells it covers. Table VI uses seed 3407 only and also prints every held-out user and the mean without U17. `tools/summarize_widar.py` and `tools/summarize_xrf55.py` can also write the cells to a JSON file (`--out`).

The Widar 3.0 scripts read the environment variables `DATA`, `CACHE`, `RUNS` and `SEEDS`, and the XRF55 scripts read `CACHE`, `RUNS` and `SEEDS`; the defaults match the paths above. `experiments/table7_cost.sh` needs no data.

**Several GPUs.** The scripts run their trainings one after another, and a run that is still training is not detected by another script. Do not start two scripts that train the same run at the same time. Two safe ways to parallelize:

- run the same script several times in parallel with different `SEEDS` (for example `SEEDS=3407`, `SEEDS=3408` and `SEEDS=3409`), each with its own `CUDA_VISIBLE_DEVICES`;
- run the scripts of Tables II and III first, and then the scripts of Tables IV, V and VI in parallel.

On Widar 3.0, let one training or evaluation build the DFS cache before starting parallel runs.

## Notes on reproducibility

- Evaluating a trained checkpoint is deterministic. Training on a GPU is not bit-identical across hardware and library versions, so retrained numbers differ slightly from the paper, within the spread across seeds.
- Seeds: 3407, 3408 and 3409 on Widar 3.0; 0, 1 and 2 on XRF55.
- XRF55 training applies view dropout: each view of a sample is dropped with probability 0.15, and at least half of the views are kept. Widar 3.0 training uses no view dropout.
- Three Widar 3.0 target-room recordings (`user6-3-1-1-5` in Room 2, `user7-2-2-3-1` and `user7-2-2-3-5` in Room 3) cannot be rebuilt exactly from the raw logs: the files of these recordings used for the paper do not match their raw logs (for example, one receiver repeats another), so the converted files differ from them. They are 3 of the 4,500 target-room recordings.

## Acknowledgements

The experiments use the [Widar 3.0](https://tns.thss.tsinghua.edu.cn/widar3.0/) and [XRF55](https://aiotgroup.github.io/XRF55/) datasets; please cite them as well if you use this code. The CSI reading follows the file format of the Linux 802.11n CSI Tool.

## Citation

The citation will be added when the paper is published.

## License

This code is released under the [MIT License](LICENSE).
