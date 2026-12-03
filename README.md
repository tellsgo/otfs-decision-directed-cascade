# Decision-Directed Multistage Channel Estimation Beyond the Design Doppler of OTFS Embedded Pilots

Code for the paper of the same title (under review). The preprint link will be added here.

The guard region of an embedded pilot is sized for a design Doppler, and a single-stage receiver fails above it. The paper proposes a decision-directed cascade: each stage detects and cancels the data with the previous estimate, reads a pilot window of twice the Doppler half-width, and re-estimates with its own linear anchor and network. Stage-matched ablations separate the wide window from the cancellation, and the cascade is compared fairly with a larger guard region and with smaller guards designed for lower speeds.

**Speeds and carrier.** The code simulates a 3.5 GHz carrier, the band of the DeepMIMO ray tracing, and speeds from 30 to 800 km/h. The paper states every speed for a 28 GHz carrier. The Doppler depends on speed and carrier only through their product, so a speed `v` in the code and in the result files is `v/8` in the paper: 500 km/h here is the design speed of 62.5 km/h there, 800 km/h here is 100 km/h there, and the guards designed for 200 and 300 km/h here are those for 25 and 37.5 km/h there.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Simulator and models (`otfs5/` is the shared library, the other scripts are the experiments of this paper) |
| `paths/` | DeepMIMO v3 ray-tracing paths, nine cities, New York held out as the unseen city (see `paths/README.md` for terms) |
| `configs/runs/` | Training configuration of every network of the paper (the `config.json` saved at training time) |
| `pipeline/` | The one-command steps: `train_run.py` trains, `steps.sh` evaluates, `check_results.py` compares |
| `reference_results/` | The raw results behind the numbers in the paper, to compare your run against |
| `results/v22/`, `runs_v22/`, `lmmse_v22/`, `lin_anchors_v22/` | Created by a run: results, networks, LMMSE anchors, anchors of the linear benchmarks |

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
bash run_all.sh weights                   # download the trained networks of the paper (433 MB release asset)
bash run_all.sh eval && bash run_all.sh check   # rerun every evaluation and compare with the paper
bash run_all.sh                           # or the full reproduction: train every network, evaluate, compare
```

The stages can also be run one at a time: `train`, `eval`, `check`. `CUDA_VISIBLE_DEVICES` picks the GPU and `PY` the python, for example

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

Rerunning the same command after an interruption continues where it stopped: finished networks (a `DONE` file in their folder) and existing results are skipped, and a network that was half trained resumes from `last.pt`. A failed evaluation step does not stop the others: `eval` reports it, runs the remaining steps and lists every failure at the end (its log is in `results/v22/`). Run long jobs inside `tmux` or `screen`.

## Compute

The 19 networks of `pipeline/runs.txt` were trained on one RTX PRO 6000, 1 to 2.5 hours each and about 25 GPU hours in all (`reg_std_ss_v800` on an A100, the two networks of the re-read control with micro-batches of 32 frames). Anchors and evaluation take a few hours more. With `run_all.sh weights` the training is skipped and only the evaluation remains: building the anchors and rerunning every evaluation still takes a few GPU hours and more than 100 GB of disk. The LMMSE anchors of the ten cascade stage networks (`stage_anchor_snr*.pt`, seven per network, 1.9 GB each for the six networks of the 6.73% and 10.44% guards and 0.9 to 1.1 GB each for the four of the smaller guards, about 112 GB in all) are too large for the release, so `eval` first rebuilds them from the released networks (`code/build_stage_anchors.py`, a few minutes per network on the GPU). Build them on the GPU: the frames come from the CUDA random generator, in a check with an earlier set of networks the rebuilt anchors differed from the original ones by 1 to 2.5% in Frobenius norm and the NMSE of the cascade rows moved by at most 0.004 dB. A CPU build draws other frames and does not match the paper. The LMMSE anchors are cached per SNR in `lmmse_v22/` and can take tens of GB of disk; building the joint anchor needs at least 48 GB of GPU memory. The CPU steps of Tables III to VI take several CPU hours each, and the anchors of the linear benchmarks in `lin_anchors_v22/` take about 9 GB of disk per SNR.

## Results and the paper

Table, figure and section numbers refer to the paper. Every script is in `code/`, every command in `pipeline/steps.sh`.

| In the paper | Script | Result file (`results/v22/`, reference in `reference_results/`) |
|---|---|---|
| Fig. 1 (inputs of stages 1 and 3 on one frame) | fig_system_data.py | fig1_system_frame.npz |
| Fig. 2 (stages versus speed, single stage on both guards) | p5_r3_eval.py | p5_r3_std2.json, p5_r3_k11.json |
| Sec. V-C and Fig. 3, guards designed for a lower speed, one and three stages (CPU) | p5_r3_eval.py | p5_r3_k3.json, p5_r3_k4.json, p5_r3_std2.json, p5_r3_k11.json |
| Table II, rows A, C, C+1, C+2, proposed, the 10.44% guard and the leakage row (CPU) | p5_r3_eval.py | p5_r3_w14.json, p5_r3_std2.json, p5_r3_k11.json |
| Table II, row B and the independent Monte Carlo set of frames of Sec. V-A and V-B | otfs5/cascade.py, otfs5/evaluate.py | p5_cas_k7.json, p5_cascade.json, p5_std1.json, p5_std1_s10.json, p5_k11.json, p5_k11_s10.json, p5_cas_k11.json |
| Table II, rows Re-read, stage 2 and stage 3, and Sec. V-D | p5m_reread.py, p5m_analyze_reread.py | p5m_reread.json, p5m_reread_summary.json |
| Sec. V-D, last residual block of every stage network (CPU) | p5m_lastblock.py | p5m_lastblock.json |
| Table III, Sec. IV and V-E, leakage after cancellation term by term and its closed forms (CPU) | p5m_leak.py, p5m_analyze_leak.py | p5m_leak_snr20.json, p5m_leak_snr10.json, p5m_leak_summary.json |
| Sec. V-E, decision errors per frame; Sec. V-G, leakage of Lit-W; Sec. V-H, linear R² of the stage-2 residual (CPU) | p5m_checks.py | p5m_checks.json |
| Table IV and Sec. V-F, linear benchmarks and the clean-window ceiling, 32768 training frames per anchor (CPU) | p5m_linear.py, p5m_analyze_linear.py | p5m_linear32k_snr20.json, p5m_linear32k_snr10.json, p5m_linear32k_summary.json |
| Table V and Sec. V-G, iterative read-out of the literature (CPU); row S3-lin from Table IV, row Learned S3 from p5_r3_std2.json | p5m_lit.py, p5m_analyze_lit.py | p5m_lit.json, p5m_lit_summary.json |
| Table VI and Sec. V-H, residual structure after the anchor of every stage (CPU) | p5m_resid.py, residual_test/residual_test.py | resid_snr20_v250_S{1,2,3}.json, resid_snr20_v800_S{1,2,3}.json and their _summary.json |
| Sec. V-I, rate proxy | computed from the per-frame bit errors | p5_r3_*.json |
| Sec. V-A, window width, and Sec. V-J, sensitivity to decision errors (linear cascade) | p5_iter_lmmse.py, p5_twostage_lmmse.py | p5_iter_lmmse_*.json, p5_twostage_lmmse_snr20.json |
| Sec. II, singular-mode energy | rank_stats.py | rank_stats.json |
| Layout sweep behind the choice of frame (not quoted in the paper) | sweep_p5.py | p5_sweep.json |

`bash run_all.sh check` compares every result file with its reference and lists the largest difference. Retrained networks and a different GPU give small differences, typically a few hundredths to a tenth of a dB; the conclusions of the paper should not change.

## Notes

- Every command behind a result is in `pipeline/steps.sh`, in the order of the paper, and can be copied out and run on its own.
- Steps marked `(CPU)` run on the CPU as in the paper (`OTFS_DEV=cpu`). CPU and GPU random generators draw different test frames, so compare those steps with the CPU reference values.

## License

Code: MIT (see `LICENSE`). Ray-tracing paths: see `paths/README.md`.
