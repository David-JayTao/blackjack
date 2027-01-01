# Flex 与 Quint-HR 的代码结构

指定 Flex 与 submission 中的 player.py，以及 Quint-HR 内的 base.py，三个文件逐字节一致。三处 rank.json 也一致。Quint-HR 的 neural.py 对应五网络混合的 Flex5 分支，权重与本仓库 Blend 同源，入口代码单独校验。所有文件哈希保存在 [assets.json](../results/assets.json)。

```mermaid
flowchart TD
  O[比赛合法回调] --> F[Flex 公开账本]
  O --> Q[Quint-HR 单一真实回调流]
  F --> F1[前 92 手通常押 1]
  F --> F2[第 93 至 99 手用候选树及 111 回退]
  F --> F3[第 100 手梯度提升树比较具体筹码]
  F1 --> D[筹码或末手排名动态规划]
  F2 --> D
  F3 --> D
  Q --> E[Cloud / Accord / Forecast / Flex / Flex5 / Horizon]
  E --> G[公开风格突变和回撤分析]
  G --> B[专家择优、资金上界、Reach/Pursuit/Protect]
  G --> W[末手 Weigh 与压力情景]
  B --> H[实际开牌后复核]
  W --> H
  H --> R[CloseRank / Swerve / Balance / Count / 其他]
```

## 与正式环境的交互

两者均只接受比赛回调，自己保存筹码及估计。Quint-HR 的六个专家在下注时各自结算上手并报价。无论采用哪个报价，它们随后看到真实开牌和实际的 Double、Hit、Stand 或投降结果，形成一致的观察流。手牌阶段只向 Cloud 和当前负责人取原生动作。替换器算出跟随表时在轻量局部对象上构造计划，保持专家的私有决策状态。

Flex 的估计量有筹码均值、赔率方差、下注平方的指数均值。后段为每位对手推算终局分布，按排名近似收益生成候选。未触发集体抬注或稳定固定注回退时，用一棵 80 叶分类树对七种候选排序，树由三 MLP 蒸馏。末手以 90 棵梯度提升树给具体金额打分。拿到牌后，普通局面用无限牌靴期望收益，末手在同一个庄家结局下估计相对名次。

Quint-HR 的开局至少包含同源 Flex 以及五个网络 Flex5。Forecast 是 continuation.Agent，独立 Cloud 是 cloud.Agent，Accord 另有预算和分步下注。Horizon 的末手从顶层临时子类改用 Weigh。代码和报告中的“Forecast”名称可能指两层，顶层专家是继续策略，里面另有 Deep Sets 的对手响应估计。独立压测调用这六路中各个真实入口。模型文件中的数组布局与调用次数见 [资产清单](../results/assets.json)及[运行调用表](../results/model_calls.csv)。

## 额外模块怎样介入

| 模块 | 实际入口 | 行为 |
|---|---|---|
| Drawdown、Shock、Mirror | 顶层回撤计数、qh_adapt.analyze 与 qh_budget | 追踪连续亏损和峰值，检测公开注码突变，近距离镜像才允许小额偏移 |
| 资金预算、Buffer、Ladder | qh_budget | 余额限制计入加倍可能造成的损失，必要时缩小注码或手牌风险上界 |
| Reach、Pursuit、Protect | qhr_budget | 第 97～99 手复核在若干公开筹码层级下的向上跨越与防追风险 |
| CloseRank | qhr_play.first | 近距离多对手情况下按共享庄家和稠密排名重新做首次动作及后续策略 |
| Count、Balance、Merit、Reserve | qh_play.first | 在可见牌组成、观察价值或加倍超限时复核首次动作 |
| Swerve | qh_play.first | 对第 98、99 手大注，或第 100 手被风险上界挡住的加倍，改用排名成本 |
| Weigh 与末手压力测试 | 顶层 Horizon、qh_end、qhr_end | 在观测误差、跟注放缩等压力情形下比较报价和加倍上界 |

## 原版规则边界

正常大局为六人、100 手、1000 筹码，6 副牌，余额非正便出局。庄家 17 停牌。Double 资金不足会回落普通要牌环节，Surrender 损失向下取整。庄家起手 BJ 走提前结算路径，此路径可延后淘汰和洗靴。若仍存活但余额为零，正下注提案在下注夹取的第一分支会变成 0。官方终局使用稠密排名。上述边界有独立样例测试。

两种提交的尾段时点都有常数。Flex 第 93 手开始变化，第 100 手固定为末局。Quint-HR 又增加第 65 手等阈值和六座的模型参数。因此规则变化只做分布外观察，不能替代正式赛制结论。

