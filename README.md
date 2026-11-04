# Decision-Directed Multistage Channel Estimation Beyond the Design Doppler of OTFS Embedded Pilots

Code for the paper of the same title (under review). The preprint link will be added here.

The guard region of an embedded pilot is sized for a design Doppler (500 km/h here), and a single-stage receiver fails above it. The paper proposes a decision-directed cascade: each stage detects and cancels the data with the previous estimate, reads a pilot window of twice the Doppler half-width, and re-estimates with its own linear anchor and network. Stage-matched ablations separate the wide window from the cancellation, and the cascade is compared fairly with a larger guard region designed for 800 km/h.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Simulator and models (`otfs5/` is the shared library, the other scripts are the experiments of this paper) |
| `paths/` | DeepMIMO v3 ray-tracing paths, nine cities, New York held out as the unseen city (see `paths/README.md` for terms) |
| `configs/runs/` | Training configuration of every network of the paper (the `config.json` saved at training time) |
| `pipeline/` | The one-command steps: `train_run.py` trains, `steps.sh` evaluates, `check_results.py` compares |
| `reference_results/` | The raw results behind the numbers in the paper, to compare your run against |
| `results/v21/`, `runs_v21/`, `lmmse_v21/` | Created by a run: results, networks, LMMSE anchors |

## Environment

Linux with an NVIDIA GPU. The results of the paper were obtained on an RTX PRO 6000 with 96 GB.

```
conda create -n otfs python=3.10 -y && conda activate otfs
# install torch 2.9.1 for your CUDA version from https://pytorch.org, then:
pip install -r requirements.txt
```

## Reproduce

```
bash run_all.sh smoke                     # environment check: minutes on a GPU, about half an hour with OTFS_DEV=cpu
bash run_all.sh weights                   # download the trained networks of the paper (366 MB release asset)
bash run_all.sh eval && bash run_all.sh check   # rerun every evaluation and compare with the paper
bash run_all.sh                           # or the full reproduction: train every network, evaluate, compare
```

The stages can also be run one at a time: `train`, `eval`, `check`. `CUDA_VISIBLE_DEVICES` picks the GPU and `PY` the python, for example

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

Rerunning the same command after an interruption continues where it stopped: finished networks (a `DONE` file in their folder) and existing results are skipped, and a network that was half trained resumes from `last.pt`. Run long jobs inside `tmux` or `screen`.

## Compute

Training all 11 networks of the paper takes about 49 GPU hours on one GPU (about 0.5 s per step), plus a few hours for anchors and evaluation. With `run_all.sh weights` the training is skipped and only the evaluation remains: building the anchors and rerunning every evaluation still takes a few GPU hours and tens of GB of disk. The LMMSE anchors are cached per SNR in `lmmse_v21/` and can take tens of GB of disk; building the joint anchor needs at least 48 GB of GPU memory.

## Results and the paper

Table numbers refer to the submitted version.

| In the paper | Result file (`results/v21/`, reference in `reference_results/`) |
|---|---|
| Table I and Fig. 1 (stages versus speed, single stage on both guards, same frames as Table II) | p5_r3_std2.json, p5_r3_k11.json |
| Second frame batch quoted in Setup and Sec. IV-B, cascade on the larger guard (Sec. IV-C) | p5_cascade.json, p5_std1.json, p5_std1_s10.json, p5_k11.json, p5_k11_s10.json, p5_cas_k11.json |
| Table II, ablation on common frames, C+1 and C+2 controls, data interference (CPU) | p5_r3_w14.json, p5_r3_std2.json, p5_r3_k11.json; row B is p5_cas_k7.json |
| Rate proxy | computed from the per-frame bit errors in p5_r3_*.json |
| Sec. IV-E, data leakage after cancellation split into the channel-error and decision-error terms (CPU) | p5m_leak_snr20.json, p5m_leak_snr10.json, p5m_leak_summary.json |
| Linear cascade (window width, sensitivity to decision errors) | p5_twostage_lmmse_snr20.json, p5_iter_lmmse_*.json |
| Guard sweep | p5_sweep.json |
| Singular-mode energy | rank_stats.json |

`bash run_all.sh check` compares every result file with its reference and lists the largest difference. Retrained networks and a different GPU give small differences, typically a few hundredths to a tenth of a dB; the conclusions of the paper should not change.

## Notes

- Every command behind a result is in `pipeline/steps.sh`, in the order of the paper, and can be copied out and run on its own.
- Steps marked `(CPU)` run on the CPU as in the paper (`OTFS_DEV=cpu`). CPU and GPU random generators draw different test frames, so compare those steps with the CPU reference values.

## License

Code: MIT (see `LICENSE`). Ray-tracing paths: see `paths/README.md`.
