#!/bin/bash
# Evaluations behind the paper, in order.  A result that already exists is skipped (delete it to recompute).
# Run through run_all.sh (it sets ROOT and PY).  CPU-only steps use OTFS_THREADS threads (default 16).
set -e
cd "$ROOT/code"; R="$ROOT/runs_v21"; O="$ROOT/results/v21"
ev() { local out="$O/$1"; shift; if [ -f "$out" ]; then echo "[skip] $(basename "$out")"; return; fi
       echo "[eval] $(basename "$out")"; "$@" > "$out.log" 2>&1 || { echo "failed, see $out.log"; exit 1; }; }
CPU="env CUDA_VISIBLE_DEVICES= OTFS_DEV=cpu OTFS_THREADS=${OTFS_THREADS:-16}"
EV="$PY -m otfs5.evaluate"
S1=$R/reg_std_ss_v800/best.pt; SP="--snrs 10,20 --speeds 120,250,500,650,800 --n 512"
# Table I and Fig. 1: cascade on the 6.73% guard, single stages, cascade on the 10.44% guard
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
# Sec. IV-E, data leakage after cancellation term by term (CPU, same frames as Table II)
ev p5m_leak_snr20.json $CPU P5M_SNRS=20 $PY p5m_leak.py $O/p5m_leak_snr20.json 8
ev p5m_leak_snr10.json $CPU P5M_SNRS=10 $PY p5m_leak.py $O/p5m_leak_snr10.json 8
ev p5m_leak_summary.json $PY p5m_analyze_leak.py $O $O/p5m_leak_summary.json
# linear cascade (window width and decision errors), guard sweep, singular-mode energies
ev p5_twostage_lmmse_snr20.json $PY p5_twostage_lmmse.py 20
ev p5_iter_lmmse_snr20_k14_L4.json $PY p5_iter_lmmse.py 20 14 4
ev p5_iter_lmmse_snr20_k31_L3.json $PY p5_iter_lmmse.py 20 31 3
ev p5_iter_lmmse_snr10_k14_L3.json $PY p5_iter_lmmse.py 10 14 3
ev p5_sweep.json $PY sweep_p5.py
ev rank_stats.json $PY rank_stats.py
echo P5 EVALUATIONS DONE
