# BlackJack 六人平均名次优化

这个项目为课程 BlackJack 瑞士轮比赛优化平均名次。本届每桌六人、六副牌、guard 60、100 手，每位初始 1000 筹码。正式规则见[比赛指南](Guide.pdf)，公共引擎见 [blackjack.py](blackjack.py)。

**正式推荐 Flex，提交入口在 [submission](submission/)。** 第五轮把原三模型直接部署为 Torch 版 Flex-MLP，完成了 16,800 状态的数值对齐、六席同步回放和独立赛程。在 1,156 组有效瑞士轮里，Flex-MLP 比 Flex 好 0.0055 名，95% 区间 [−0.0171, +0.0062]，未达到替换条件。可独立部署的 [Flex-MLP](round5/agents/FlexMLP/)和其他神经候选保留作为对照。

## 提交包与一键测试

在仓库根目录使用 Python 3.12，按提示输入本人资料。输出到本地 `local_submission/`。同名文件存在时，指定新的 `--out` 目录。

```bash
python -m round5.package
python -m round5.clean
```

第一条生成默认 Flex 的正式 ZIP，第二条用临时身份打包并在原版引擎连续跑 50 局。若要同样验收已经生成的个人包，运行 `python -m round5.clean --archive 个人包路径.zip`。需要神经候选时可显式指定 `--variant FlexMLP`。个人包、本人信息与本地生成数据由 Git 忽略。

## 比较与训练

离线复现环境是 WSL Ubuntu、GCC 15.2、Python 3.12、NumPy 2.6 和 CPU Torch 2.16。训练用 Python 3.11、CUDA 12.8、PyTorch 2.11 与一张 RTX 4060，也可用 CPU。出图另需 Matplotlib。从仓库根目录运行以下命令。

```bash
bash round5/quick.sh verify    # 构建、模型转换对齐、六席回放与 50 局验收
bash round5/quick.sh dev       # 24 桌型配对快速横评
bash round5/quick.sh final     # 校验锁定哈希并重跑瑞士轮
bash round5/quick.sh collect   # 重生成训练与验证分片，可续跑
python -m round5.fit --seed 17
python -m round5.fit --seed 43
python -m round5.export Iter Blend
```

在**独立副本**执行重训，归档的权重、终局结果和校验哈希对应该次锁定的模型。继续训练时保留检查点，增大 `--epochs` 即可。原始三个教师可从[第三轮复现入口](round3/reproduce.sh)重训。额外的 960 对官方原生牌使用 `BJ_NATIVE_SEED=1331000000 bash round5/native.sh official_holdout 960 Flex FlexMLP Blend Ensemble Lite`。

## 仓库导航

| 位置 | 用途 |
|---|---|
| [submission/](submission/) | 唯一默认比赛入口、依赖、模型资源和资料模板 |
| [round5/](round5/) | 神经网络导出、模拟器、训练、统计、验证和打包 |
| [round5/results/](round5/results/) | 本轮成对原始记录、训练日志、图、失败编号与锁定哈希 |
| [round5/models/](round5/models/) | 两个续训模型和含优化器状态的检查点 |
| [round4/](round4/) | 更早的续跑与蒸馏试验，已归档分片可用 `python -m round4.restore_data` 校验 |
| [round3/](round3/) | MLP、Double DQN、PPO、Lite、Flex 的训练、权重与历史评测 |
| [candidate/](candidate/) 与 [pilot/](pilot/) | 111 与原型 M4 |
| [dev/](dev/)、[blind/](blind/)、[official/](official/) 与 [regression/](regression/) | 首轮开发、盲测、验收和回归结果 |
| [docs/](docs/) | 数学推导、结果解读和个人讲解 |

历史路径从规则 M4 到表格策略 111，再到反事实 MLP、Lite 蒸馏和 Flex 回退。第五轮补齐了直接运行神经网络的部署与独立横评。下一步若有更多真实策略样本，可重点验证学习型对手密集桌及尾部风险。现有结论基于人工对手池。本轮无可用组员文件参与评测，均值优势尚不足以换包。

建议先看[一页讲解](docs/从零理解最终策略.md)，再看[完整研究报告](docs/final_report.md)、[锁定统计](round5/results/league_final.summary.csv)、[运行入口](submission/player.py)。早期原型与复现细节仍保留在下节。

## 首轮 111 与 M4 的使用及复现

候选只需 player.py 和助教提供的 blackjack.py，环境需要 numpy。可从仓库根目录执行以下命令。打包前请理解并能说明策略。身份资料仅写入本地 ZIP，不要提交到 Git。

```bash
python package.py              # 隔离导入，六个候选连续跑 50 局
python package.py --fallback   # 原 M4 的同样验收
python package.py --pinyin "$PINYIN" --name "$NAME" --student "$STUDENT"
```

正式打包需先给三个变量赋本人真实值。输出同名 zip，内层同名目录仅含 player.py、info.txt、requirements.txt。原型备用包需另加 --fallback。脚本不覆盖已有压缩包。未提供姓名等信息，仓库只附模板。

完整复现实测环境为 WSL Ubuntu、GCC 15.2、CPython 3.12.13、numpy 2.6.0、Black 26.12.0。需 bash、git、tar、gzip、sha256sum。不同标准库的随机数映射可能不同。以下从已提交 HEAD 导出至新临时目录，不覆盖实验原件。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.6.0 black==26.12.0
bash run.sh
```

原版环境 SHA-256 为 ee13029c94048658a0681904aa676aa933530aa955ab2fef5f6e94c1f559f1de。pilot 保留输入，regression 存本机复跑。原七模式筛选 20,000 组中 2 组耗靴，M4 宏均值 2.3368；官方 600 对 M0/M4 从 2.93 到 2.34。原 replay 只查终局，通过 280 局。audit.py 在副本插桩，发现庄家 BJ 跳过清零检查后，助教返回非正注码会被环境改成 1。按官方分支修正离线夹具后，28,000 手六席注码、有效行动、余额、出局、重洗和最终名次一致。因资金不足而无效的 Double 按实际执行的后续行动核对。历史 pilot 复跑保留未修正数字。新模拟器按官方顺序截注。我方始终建议正注，能接收实际 0 注。

## 实验索引

- [预注册](manifest.md)定义种子、权重、晋级条件。research.cpp 复用 pilot.cpp 的点数、DP、Forecast、Last、Shoe。编译时旧 main 被重命名且不会调用，GCC 可能提示旧入口缺显式 return。所有训练、日志和并行进程仅在离线使用。
- train/branches.csv 是每个独立前缀的四个终局名次，q.csv 的 gain 为基准名次减动作名次，choice 是截至当前行的最好动作，组末行是本桶选择。policy.txt 存 17 个非默认桶。export.py 将表嵌入候选，lock.sha256 锁定导出文件。三个时点各 5,000 次前缀，尾部分支共 240,000 手。每门前 20 局验证快照连续性。四个分支复制同一随机数状态，从剩余多重集继续随机抽牌。此前门控约一半用 M4，其余均匀探索。终局一次奖励，折扣 1，不做逐步 Q-learning。
- 键从左到右为手号、领先对手数档 0/1–2/3–5、最近上方距离档 ≤1/≤3/更大（领先时看下方）、风格、最大余额方差是否 ≥100。距离除以至少 10 的预测尺度上中位数。近五手无人下注 ≥5 为安静，五手峰值注码均值超过长期指数均值两倍为突变，其余活跃。低支持或无正增益超过一个标准误时，依次去掉风格和不确定性、再去掉距离，最后回 M4。动作 0 默认，1 等待，2 追上四分之三分位，3 追最近目标。沿用原型保护，末手加倍仍可能清零。
- [U](dev/U.summary.csv)、[L](dev/L.summary.csv)、[C](dev/C.summary.csv) 按顺序比较。三位编号依次代表学习下注开关、观察 0/1/2（关闭、原型、安全递归）、末手 0/1/2（无排名、原型、混合并列修正）。011 即 M4。L2 安全要牌递归，首动允许安全加倍。terminal.hpp 将后手取整 DP 与助教打法各占一半，按每个共同庄家结果合并对手终局分数概率。同分只扣一次，余额用五点二项权重近似，忽略既往误差相关性。先平均隐藏结果，再比较动作，平分选筹码期望高者。两项新模型均未晋级，不扩展下注前模拟。
- [独立测试](blind/test.summary.csv)含 M0、押 1 DP、助教。固定阵容和 M4 克隆只隔离种子，new 为去掉桌 0、2、8 的剩余桌等权。宏权重见 manifest。按桌内独立种子配对抽样 2,000 次，未校正多重比较。原始 csv.gz 的 us 为含轨迹记录的整桌模拟微秒，seen 是看见庄家的手数，mae 为结算后对上手在场对手的误差（含刚出局者），cost 是观察触发机会的累计理论代价，未必实际付出。trail 保存末八手和观察机会，依次为手号、余额、注码、点数、明牌、行动、庄家、结算余额、当时名次、代价。S/H/D/X 表示停、要、加倍、投降。庄家 0 爆牌、1–5 对应 17–21、6 自然 BJ。代价 −1 表示未触发。耗靴只丢弃整组，见各 drop 文件。
- [瑞士轮](blind/league.csv)每次独立生成 30 人，12 名不同启动时间的动态玩家、7 名响应者、7 名追目标、3 名固定注和我方。初始打乱，按累计名次稳定排序，同分沿用前序，榜位取严格更优人数加一。5 轮每桌 20 局，每次替换我方重跑整个赛程。100 对中两对耗靴。按整次模拟赛配对抽样 10,000 次。
- [官方验收](official/summary.csv)四桌各 300 对，前 150 对复用，后 150 对重建。mix、clone、peers、self 分别为混合、五 M4、五原型动态、五候选。verify.py 另核对 200 条候选牌流与末段账本，并检查零注和隐藏信息。候选导入在已加载官方库后约 13–106 ms，冷局自身回调 7.6–36.8 ms，平均每百手 4.8–5.0 ms，尾局决策 p95 201–215 μs、p99 269–325 μs。并行验收整桌约 78–85 ms/局，每进程约 1,200 手/秒。单进程原快仿 1,050 局耗时 0.275 s，约 38 万手/秒。时间随硬件和进程负载变化。
