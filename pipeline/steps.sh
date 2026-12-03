#!/bin/bash
# Evaluations behind the paper, in order.  A result that already exists is skipped (delete it to recompute).
# Run through run_all.sh (it sets ROOT and PY).  CPU-only steps use OTFS_THREADS threads (default 16).
# A failed step is reported and the next steps still run; the summary at the end lists the failures (exit 1 if any).
cd "$ROOT/code" || exit 1; R="$ROOT/runs_v22"; O="$ROOT/results/v22"
ev() { local out="$O/$1"; shift; if [ -f "$out" ]; then echo "[skip] $(basename "$out")"; return; fi
       echo "[eval] $(basename "$out")"; "$@" > "$out.log" 2>&1 && { DONE_N=$((DONE_N+1)); return; }
       echo "[FAILED] $(basename "$out"), see $out.log"; FAILED+=("$(basename "$out")"); }
DONE_N=0; FAILED=()
summary() { echo "== $DONE_N steps computed now, ${#FAILED[@]} failed${FAILED:+: ${FAILED[*]}}"; [ ${#FAILED[@]} -eq 0 ]; }
CPU="env CUDA_VISIBLE_DEVICES= OTFS_DEV=cpu OTFS_THREADS=${OTFS_THREADS:-16}"
EV="$PY -m otfs5.evaluate"
S1=$R/reg_std_ss_v800/best.pt; SP="--snrs 10,20 --speeds 120,250,500,650,800 --n 512"
# LMMSE anchors of the six cascade stage networks (7 x 1.9 GB each, about 82 GB, too large for the release):
# rebuilt from the released networks before every step that reads them, a few minutes per network on the GPU
echo "[anchors] stage_anchor_snr*.pt of the cascade networks"
$PY build_stage_anchors.py "$ROOT" $(grep '^cas' "$ROOT/pipeline/runs.txt") > "$O/stage_anchors.log" 2>&1 \
  || { echo "[FAILED] stage anchors, see $O/stage_anchors.log"; FAILED+=(stage_anchors); }
# Table I and Fig. 2: cascade on the 6.73% guard, single stages, cascade on the 10.44% guard
ev p5_cascade.json $PY -m otfs5.cascade eval --out $O/p5_cascade.json --stage1 $S1 --prev $R/cas2_std_ss_v800,$R/cas3_std_ss_v800 $SP
ev p5_std1.json $EV --out $O/p5_std1.json --layout std --single_stream --train_speed_hi 800 --methods ls,lmmse --nets reg=$S1 --snrs 10,20 --speeds 120,250,500,650,800 --speed_snr 20 --n 512 --ber
ev p5_k11.json $EV --out $O/p5_k11.json --layout k11 --single_stream --train_speed_hi 800 --methods ls,lmmse --nets reg=$R/reg_k11_ss_v800/best.pt --snrs 10,20 --speeds 120,250,500,650,800 --speed_snr 20 --n 512 --ber
ev p5_std1_s10.json $EV --out $O/p5_std1_s10.json --layout std --single_stream --train_speed_hi 800 --methods lmmse --nets reg=$S1 --snrs 10 --speeds 120,250,500,650,800 --speed_snr 10 --n 512 --ber
ev p5_k11_s10.json $EV --out $O/p5_k11_s10.json --layout k11 --single_stream --train_speed_hi 800 --methods lmmse --nets reg=$R/reg_k11_ss_v800/best.pt --snrs 10 --speeds 120,250,500,650,800 --speed_snr 10 --n 512 --ber
ev p5_cas_k11.json $PY -m otfs5.cascade eval --out $O/p5_cas_k11.json --stage1 $R/reg_k11_ss_v800/best.pt --layout k11 --kmax2 22 --prev $R/cas2_k11_ss_v800,$R/cas3_k11_ss_v800 $SP
# Table II on common frames (CPU): ablation rows, stacked controls C+1 and C+2, data interference
ev p5_cas_k7.json $PY -m otfs5.cascade eval --out $O/p5_cas_k7.json --stage1 $S1 --kmax2 7 --prev $R/cas2_k7_ss_v800,$R/cas3_k7_ss_v800 $SP
ev p5_w14.json $EV --out $O/p5_w14.json --layout w14 --single_stream --train_speed_hi 800 --methods lmmse --nets reg=$R/reg_w14_ss_v800/best.pt --snrs 10,20 --speeds 120,250,500,650,800 --speed_snr 20 --n 512 --ber
ev p5_w14_s10.json $EV --out $O/p5_w14_s10.json --layout w14 --single_stream --train_speed_hi 800 --methods lmmse --nets reg=$R/reg_w14_ss_v800/best.pt --snrs 10 --speeds 120,250,500,650,800 --speed_snr 10 --n 512 --ber --anchor_snrs 10
ev p5_r3_w14.json $CPU $PY p5_r3_eval.py w14 $O/p5_r3_w14.json
ev p5_r3_std2.json $CPU $PY p5_r3_eval.py std $O/p5_r3_std2.json
ev p5_r3_k11.json $CPU $PY p5_r3_eval.py k11 $O/p5_r3_k11.json
# Sec. V-C and Fig. 3, guards designed for a lower speed (k_max = 3 and 4), on the frames of Table II (CPU)
ev p5_r3_k3.json $CPU $PY p5_r3_eval.py k3 $O/p5_r3_k3.json
ev p5_r3_k4.json $CPU $PY p5_r3_eval.py k4 $O/p5_r3_k4.json
# Table III, Sec. IV and V-D, data leakage after cancellation term by term (CPU, same frames as Table II)
ev p5m_leak_snr20.json $CPU P5M_SNRS=20 $PY p5m_leak.py $O/p5m_leak_snr20.json 8
ev p5m_leak_snr10.json $CPU P5M_SNRS=10 $PY p5m_leak.py $O/p5m_leak_snr10.json 8
ev p5m_leak_summary.json $PY p5m_analyze_leak.py $O $O/p5m_leak_summary.json
# Table II rows Re-read, stage 2 and 3, and Sec. V-C (GPU; the frames of Table II are drawn on the CPU)
ev p5m_reread.json $PY p5m_reread.py eval --out $O/p5m_reread.json --prev $R/reread2_w14_ss_v800,$R/reread3_w14_ss_v800
ev p5m_reread_summary.json $PY p5m_analyze_reread.py $O/p5m_reread.json $O/p5m_reread_summary.json
# Sec. V-C, last residual block of every stage network (CPU, 2 threads)
ev p5m_lastblock.json $CPU $PY p5m_lastblock.py $O/p5m_lastblock.json
# Table IV and Sec. V-E, linear controls and clean-window ceiling, 32768 training frames per anchor (CPU, about 9 GB disk per SNR)
ev p5m_linear32k_snr20.json $CPU P5M_SNRS=20 P5M_SAME_N=1 P5M_NDRAW=32768 $PY p5m_linear.py $O/p5m_linear32k_snr20.json 8
ev p5m_linear32k_snr10.json $CPU P5M_SNRS=10 P5M_SAME_N=1 P5M_NDRAW=32768 $PY p5m_linear.py $O/p5m_linear32k_snr10.json 8
ev p5m_linear32k_summary.json $PY p5m_analyze_linear.py $O $O/p5m_linear32k_summary.json p5m_linear32k
# Table V and Sec. V-F, iterative read-out of the literature (CPU)
ev p5m_lit.json $CPU P5M_SNRS=10,20 $PY p5m_lit.py $O/p5m_lit.json 8
ev p5m_lit_summary.json $PY p5m_analyze_lit.py $O/p5m_lit.json $O/p5m_lit_summary.json
# Table VI and Sec. V-G, residual structure after the anchor of every stage (CPU)
ev resid_snr20_v250_summary.json $CPU P5M_SNRS=20 $PY p5m_resid.py 250 $O
ev resid_snr20_v800_summary.json $CPU P5M_SNRS=20 $PY p5m_resid.py 800 $O
# Sec. V-D (decision errors per frame), V-F (leakage of the literature read-out), V-G (linear R^2 of stage 2) (CPU)
ev p5m_checks.json $CPU P5M_SNRS=20 $PY p5m_checks.py $O/p5m_checks.json
# linear cascade (window width and decision errors), guard sweep, singular-mode energies
ev p5_twostage_lmmse_snr20.json $PY p5_twostage_lmmse.py 20
ev p5_iter_lmmse_snr20_k14_L4.json $PY p5_iter_lmmse.py 20 14 4
ev p5_iter_lmmse_snr20_k31_L3.json $PY p5_iter_lmmse.py 20 31 3
ev p5_iter_lmmse_snr10_k14_L3.json $PY p5_iter_lmmse.py 10 14 3
ev p5_sweep.json $PY sweep_p5.py
ev rank_stats.json $PY rank_stats.py
# Fig. 1, one frame of Table II (seen cities, 20 dB, batch 0) split into pilot response, data and leakage after stages 1 and 2 (CPU)
ev fig1_system_frame.npz $CPU OTFS_REPO=$ROOT $PY fig_system_data.py $O/fig1_system_frame.npz
echo P5 EVALUATIONS FINISHED; summary
