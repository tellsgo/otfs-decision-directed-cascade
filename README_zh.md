# Decision-Directed Multistage Channel Estimation Beyond the Design Doppler of OTFS Embedded Pilots

English: [README.md](README.md)

嵌入式导频的保护区按设计多普勒划定，超速后单级接收机失效。论文提出判决引导的级联：每一级用上一级的信道估计检测并抵消数据，读两倍多普勒半宽的导频窗，再用本级的线性锚点和网络重新估计。消融实验区分了“宽窗”和“抵消”两个因素，并与更大的保护区、按更低速度设计的更小保护区公平比较。

**速度与载频。**代码按3.5 GHz载频仿真（DeepMIMO射线追踪的频段），速度30到800 km/h。论文按28 GHz载频陈述所有速度。多普勒只通过速度与载频的乘积起作用，所以代码和结果文件里的速度`v`对应论文里的`v/8`：这里的500 km/h是论文的设计速度62.5 km/h，800 km/h是100 km/h，按200、300 km/h设计的保护区是论文的25、37.5 km/h。


## 目录

| 目录 | 内容 |
|---|---|
| `code/` | 仿真与模型代码（`otfs5/`是公共库，其余是本文的实验脚本） |
| `paths/` | DeepMIMO v3射线追踪路径（9个城市，纽约作为未见城市；使用条款见`paths/README.md`） |
| `configs/runs/` | 本文每个网络的训练配置（原始训练时保存的config.json） |
| `pipeline/` | 一键运行的步骤：`train_run.py`训练，`steps.sh`评估，`check_results.py`对比 |
| `reference_results/` | 论文里数字的出处（原始结果），用于对比你复现的结果 |
| `results/v22/`，`runs_v22/`，`lmmse_v22/`，`lin_anchors_v22/` | 运行后生成：结果、网络、LMMSE锚点、线性对照的锚点 |

## 环境

需要Linux和NVIDIA GPU（论文结果在RTX PRO 6000 96 GB上得到）。

```
conda create -n otfs python=3.10 -y && conda activate otfs
# 先按 https://pytorch.org 安装与你的CUDA匹配的torch 2.9.1，再：
pip install -r requirements.txt
```

## 一键运行

```
bash run_all.sh smoke    # 先做环境检查：GPU上几分钟；没有GPU时加 OTFS_DEV=cpu，约半小时
bash run_all.sh weights  # 下载论文训练好的网络（433 MB，GitHub release），之后 eval、check 不必训练
bash run_all.sh          # 完整复现：训练全部网络，跑全部评估，最后和论文数字对比
```

也可以分步：`bash run_all.sh train`、`bash run_all.sh eval`、`bash run_all.sh check`。用哪块GPU由`CUDA_VISIBLE_DEVICES`决定，python由`PY`指定，例如：

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

中断后重新运行同一条命令即可：训练好的网络（目录里有`DONE`）和已有的结果会自动跳过，训练到一半的网络从`last.pt`继续。某一步评估失败不会中断其余步骤：`eval`会报告它、继续跑完剩下的步骤，并在最后列出全部失败项（日志在`results/v22/`）。长任务请放在`tmux`或`screen`里跑。

## 需要的算力

`pipeline/runs.txt`的19个网络在一块RTX PRO 6000上训练，每个1到2.5小时，共约25 GPU小时（`reg_std_ss_v800`在A100上训练，重读对照的2个网络每批32帧）。另加锚点构建和评估若干小时。用`run_all.sh weights`可免去训练，只需评估，但锚点构建和全部评估仍要若干GPU小时、占100 GB以上硬盘。级联十个阶段网络的LMMSE锚点（`stage_anchor_snr*.pt`，每个网络7个；6.73%与10.44%保护区的六个网络各1.9 GB，更小保护区的四个网络各0.9到1.1 GB，共约112 GB）太大，不随release发布，`eval`会先用发布的网络重建它们（`code/build_stage_anchors.py`，GPU上每个网络几分钟）。请在GPU上重建：训练帧由CUDA随机数生成器抽取，在早先一版网络上核对过：重建的锚点与原锚点相差1%到2.5%（Frobenius范数），级联各行的NMSE变化不超过0.004 dB。在CPU上重建会抽到另一批帧，结果对不上论文。LMMSE锚点按信噪比网格缓存在`lmmse_v22/`，可能占用数十GB硬盘，构建联合锚点时显存建议不少于48 GB。表III至表VI的CPU步骤各需若干CPU小时，线性对照的锚点缓存在`lin_anchors_v22/`，每个信噪比约9 GB。

## 结果与论文的对应

表、图、节号以论文为准。脚本都在`code/`，每条命令都在`pipeline/steps.sh`。

| 论文内容 | 脚本 | 结果文件（`results/v22/`，参考值在`reference_results/`） |
|---|---|---|
| 图1（同一帧上第1级与第3级的输入，CPU） | fig_system_data.py | fig1_system_frame.npz |
| 图2（各级随速度，两种保护区上的单级） | p5_r3_eval.py | p5_r3_std2.json，p5_r3_k11.json |
| V-B节与图3，按更低速度设计的保护区，单级与三级（CPU） | p5_r3_eval.py | p5_r3_k3.json，p5_r3_k4.json，p5_r3_std2.json，p5_r3_k11.json |
| 表II中A、C、C+1、C+2、本文级联、10.44%保护区各行与泄漏行（CPU） | p5_r3_eval.py | p5_r3_w14.json，p5_r3_std2.json，p5_r3_k11.json |
| 表II中B行，V-A至V-C节引用的独立Monte Carlo帧集 | otfs5/cascade.py，otfs5/evaluate.py | p5_cas_k7.json，p5_cascade.json，p5_std1.json，p5_std1_s10.json，p5_k11.json，p5_k11_s10.json，p5_cas_k11.json |
| 表II中Re-read第2、3级两行，V-C节 | p5m_reread.py，p5m_analyze_reread.py | p5m_reread.json，p5m_reread_summary.json |
| V-C节，各级网络最后一个残差块的统计（CPU） | p5m_lastblock.py | p5m_lastblock.json |
| 表III，第IV节与V-D节，抵消后泄漏的逐项分解与闭式（CPU） | p5m_leak.py，p5m_analyze_leak.py | p5m_leak_snr20.json，p5m_leak_snr10.json，p5m_leak_summary.json |
| V-D节判决错误是否落在信道弱处，V-E节Lit-W的泄漏，V-F节第2级残差的线性R²（CPU） | p5m_checks.py | p5m_checks.json |
| 表IV与V-E节，线性对照与无数据窗上限，每个锚点32768帧统计（CPU） | p5m_linear.py，p5m_analyze_linear.py | p5m_linear32k_snr20.json，p5m_linear32k_snr10.json，p5m_linear32k_summary.json |
| 表V与V-E节，文献中的迭代读出（CPU）；S3-lin行取自表IV，Learned S3行取自p5_r3_std2.json | p5m_lit.py，p5m_analyze_lit.py | p5m_lit.json，p5m_lit_summary.json |
| 表VI与V-F节，各级锚点之后的残差结构（CPU） | p5m_resid.py，residual_test/residual_test.py | resid_snr20_v250_S{1,2,3}.json，resid_snr20_v800_S{1,2,3}.json及对应_summary.json |
| V-G节速率代理 | 由逐帧误码计算 | p5_r3_*.json |
| V-D节窗口宽度与判决错误敏感性（线性级联） | p5_iter_lmmse.py，p5_twostage_lmmse.py | p5_iter_lmmse_*.json，p5_twostage_lmmse_snr20.json |
| 第II节奇异模能量 | rank_stats.py | rank_stats.json |
| 选定帧结构时的布局扫描（论文未引用） | sweep_p5.py | p5_sweep.json |

`bash run_all.sh check`会逐个文件比较你的结果和参考值，列出最大差值。重新训练的网络和不同的GPU会带来小差异，一般在百分之几到十分之一dB，论文的结论不应改变。

## 注意

- 每个结果对应的命令都在`pipeline/steps.sh`里，按论文顺序排列，可以单独复制出来运行。
- 带`(CPU)`的步骤按论文的做法在CPU上运行（`OTFS_DEV=cpu`）。CPU和GPU的随机数生成器不同，抽到的测试帧也不同，所以这些步骤要和CPU的参考值比。
- 路径数据来自DeepMIMO v3数据集（ITA 2019），使用时请引用。

## 许可

代码：MIT（见`LICENSE`）。射线追踪路径：见`paths/README.md`。
