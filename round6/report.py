"""Generate reports from completed, frozen phases only."""
import csv
import json
from math import ceil,isnan
from pathlib import Path

from .adapters import ROOT
from .design import FLEX,QUINT

OUT=ROOT/"round6/results"
REPORT=ROOT/"round6/reports"
TARGETS=dict(e1=25000,e2=24000,e3=120000,native=2880,swiss_pair=1104,
             swiss_joint=240,swiss_sens=96,abl=384,abl_holdout=2400,abl_combo=288,ood=864,generalize=864)


def read(p):
    return list(csv.DictReader(p.open(encoding="utf-8"))) if p.is_file() else []


def summaries(phase):
    return read(OUT/(phase+"_summary.csv"))


def metric(rows,m,scope="macro",arm=FLEX):
    return next((r for r in rows if (r["scope"],r["metric"],r["arm"])==(scope,m,arm)),None)


def passed(phase):
    root=OUT/"shards"
    cfg=root/f"{phase}.config.json"
    if not cfg.exists():
        return 0,TARGETS.get(phase,0),0
    cfg=json.loads(cfg.read_text())
    target=cfg["n"]*len(cfg["families"])
    rows=[json.loads(p.read_text()) for p in (root/phase).glob("*.done")]
    return sum(r["end"]-r["start"] for r in rows),target,sum(r["valid"] for r in rows)


def fmt(v,d=4):
    return f"{float(v):.{d}f}" if v is not None and not isnan(float(v)) else "—"


def ci(r,factor=1,digits=4):
    if not r:
        return "待完成"
    return "["+", ".join(fmt(float(r[k])*factor,digits) for k in ("lo95","hi95"))+"]"


def winner(r,low=True,equiv_rank=True):
    if not r:
        return "待完成"
    l,h=[float(r[k]) for k in ("lo95","hi95")]
    if isnan(l) or isnan(h):return "区间未估计"
    if l>0:return QUINT if low else FLEX
    if h<0:return FLEX if low else QUINT
    if l>-.01 and h<.01 and low and equiv_rank:return "±0.01 名等效"
    if l>-.03 and h<.03 and low and equiv_rank:return "±0.03 名等效"
    return "区间跨零"


def effect_level(value):
    size=abs(float(value))
    for limit,name in ((.005,"极小"),(.01,"很小"),(.03,"小幅"),(.05,"有竞争价值"),(.1,"明显")):
        if size<limit:return name
    return "较大"


def proof(r):
    low,high=map(float,[r["lo95"],r["hi95"]])
    if low>0 or high<0:
        return "区间排除零"
    return "区间包含零"


def verdicts(E):
    pair=metric(E["e3"],"rank")
    league=metric(E["swiss_pair"],"rank")
    title=metric(E["swiss_pair"],"champion")
    direct=metric(E["e2"],"up")
    bounds=[]
    if pair:
        lo,hi=map(float,[pair["lo95"],pair["hi95"]])
        n=int(pair["n"])
        half=(hi-lo)/2
        total=ceil(n*(half/.01)**2)
        bounds.append(f"严格替换中，{proof(pair)}，点估计差异属于{effect_level(pair['difference'])}。"
                      f"在既定桌权重下，95% 区间排除了超过 {max(0.,hi):.4f} 名的 Quint-HR 优势"
                      f"和超过 {max(0.,-lo):.4f} 名的 Flex 优势。若维持实测方差，半宽达到 0.01 名"
                      f"约需 {total:,} 对，较本批增加 {max(0,total-n):,} 对。"
                      f"配对标准误 {fmt(pair['se'],5)}，标准化效应 {fmt(pair['effect_dz'],5)}。")
    if direct:
        bounds.append(f"直接同桌逐局超越率差为 {100*float(direct['difference']):+.2f} 个百分点，"
                      f"95% 区间 {ci(direct,100,2)}，判定为{winner(direct,False)}。")
    if league and title:
        bounds.append(f"模拟瑞士轮均名{proof(league)}，夺冠率{proof(title)}。"
                      f"冠军率点估计领先者为 {FLEX if float(title['difference'])>0 else QUINT if float(title['difference'])<0 else '并列'}。")
    risk=OUT/"e3_risk.json"
    if pair and risk.exists():
        r=json.loads(risk.read_text())
        f,q=r["arm_risk"][FLEX],r["arm_risk"][QUINT]
        w,t,l=map(lambda v:f"{100*v:.2f}%",r["f_t_q_equal_group"])
        bounds.append(f"严格替换逐种子中 Flex 胜 {w}、并列 {t}、Quint-HR 胜 {l}。"
                      f"桌内名次方差为 Flex {f[0]:.3f}、Quint-HR {q[0]:.3f}，"
                      f"最差十分位平均名次为 {f[1]:.3f}、{q[1]:.3f}，"
                      f"终局破产率为 {100*f[2]:.2f}%、{100*q[2]:.2f}%。"
                      "稳定性按各尺度分别比较，这些风险统计为描述性估计。")
    ood=metric(E["ood"],"rank")
    if ood:
        bounds.append(f"独立规则变化测试共 {ood['n']} 对，名次差 {fmt(ood['difference'])}，"
                      f"95% 区间 {ci(ood)}，区间判定为{winner(ood)}。泛化覆盖范围见预注册。")
    novel=metric(E["generalize"],"rank")
    if novel:
        bounds.append(f"正式规则下的新阵容与参数测试共 {novel['n']} 对，名次差 {fmt(novel['difference'])}，"
                      f"95% 区间 {ci(novel)}，区间判定为{winner(novel)}。")
    abl=subset_rank(summaries("abl_holdout"))
    if abl:
        positives=sorted((r for r in abl if r["arm"].startswith("no_") and float(r["lo95"])>0
                          and r["p_holm"] and float(r["p_holm"])<.05),
                         key=lambda r:float(r["difference"]),reverse=True)
        confirmed="、".join(f"{r['arm'][3:]}（{float(r['difference']):+.4f} 名）" for r in positives[:3])
        bounds.append("按独立消融证据排序，检出的正贡献项为"+(confirmed or "零项")+"。"
                      "移植候选以消融和可重放案例共同支持的机制为优先。")
        cloud=next((r for r in abl if r["arm"]=="Cloud"),None)
        arb=next((r for r in abl if r["arm"]=="cloud_only"),None)
        for name,r in (("独立 Cloud",cloud),("仅 Cloud 报价的 Quint-HR",arb)):
            if r:
                bounds.append(f"{name}减完整 Quint-HR 为 {float(r['difference']):+.4f} 名，"
                              f"95% 区间 {ci(r)}，Holm p 为 {fmt(r['p_holm'],4)}。")
    return "\n\n".join(bounds)


def select(swiss,paired):
    if swiss is None or paired is None:
        return "完整赛程与严格替换均完成后给出提交建议。"
    sw=winner(swiss)
    pw=winner(paired)
    if sw in (FLEX,QUINT) and pw in (sw,"区间跨零","±0.01 名等效","±0.03 名等效"):
        return f"以完整瑞士轮平均名次为优先，推荐 **{sw}**。严格替换同时为 {pw}。"
    if sw not in (FLEX,QUINT) and pw in (FLEX,QUINT) and abs(float(paired["difference"]))>=.03:
        return f"如果以本轮严格替换的有一定竞争价值的差异决策，可优先 {pw}。瑞士轮差异仍不确定。"
    return "两项证据尚未共同支持为收益切换策略。若只能选一个，保留成本更低且已长期验收的 Flex。"


def save(name,content):
    REPORT.mkdir(exist_ok=True,parents=True)
    (REPORT/name).write_text(content.rstrip()+"\n",encoding="utf-8")


def comparison_line(title,r,ratio=False,low=True):
    if not r:return f"| {title} | — | — | — | — | 待完成 |"
    factor=100 if ratio else 1
    dp=2 if ratio else 4
    if ratio and max(abs(float(r[k])) for k in ("arm_mean","reference_mean"))<.001:
        dp=4
    unit="%" if ratio else ""
    return "| "+ " | ".join((title,
      fmt(float(r["arm_mean"])*factor,dp)+unit,fmt(float(r["reference_mean"])*factor,dp)+unit,
      fmt(float(r["difference"])*factor,dp)+(" 个百分点" if ratio else ""),
      ci(r,factor,dp),winner(r,low,equiv_rank=not ratio)))+" |"


def complexity():
    a=json.loads((OUT/"assets.json").read_text())
    f,q=a["flex"],a["quint"]
    rows=["| 指标 | Flex | Quint-HR | Q/F |","|---|---:|---:|---:|"]
    vals=[("Python 文件数","py_files"),("有效代码行","code_lines"),("文件数","files"),
          ("解压字节","bytes"),("模型文件数","model_files"),("模型字节","model_bytes"),
          ("决策树","trees"),("树节点","tree_nodes")]
    for label,k in vals:
        rows.append(f"| {label} | {f[k]:,} | {q[k]:,} | {q[k]/f[k]:.2f} |")
    rows.append("| Declared dependencies | 1 | 2 | 2.00 |")
    sums=sum(v["scalar_count"]-2 for v in a["checked_archives"].values())
    rows.append(f"| 神经模型数组元素 | 0 | {a['torch_parameters']+sums:,} | — |")
    archivepath=ROOT/"Wang Bo/WangBo.zip"
    flexzip=ROOT/"LiuYunxiao/Flex.zip"
    if not flexzip.exists():
        flexzip=ROOT/"LiuYunxiao.zip"
    rows.append(f"| 原包压缩字节 | {flexzip.stat().st_size:,} | {archivepath.stat().st_size:,} | {archivepath.stat().st_size/flexzip.stat().st_size:.2f} |")
    rr={}
    for n in (FLEX,QUINT,"Cloud"):
        path=OUT/f"runtime_{n}.json"
        if path.exists():rr[n]=json.loads(path.read_text())
    if FLEX in rr and QUINT in rr:
        f,q=rr[FLEX],rr[QUINT]
        def add(k,x,y):
            rows.append(f"| {k} | {x:.3f} | {y:.3f} | {y/x:.2f} |")
        for label,key in [("模块导入 ms","import_ms"),("首次实例 ms","cold_factory_ms"),
                          ("热实例 ms","warm_factory_ms"),("峰值进程 KiB","max_rss_kib"),
                          ("单进程实测局/秒","throughput"),("CPU 平均核心占用","cpu_fraction")]:
            add(label,f[key],q[key])
        for label,key in [("完整混合桌 ms","game_ms"),("自身每局决策 ms","policy_ms_per_game"),
                          ("每百手均摊 每手 μs","policy_us_per_hand"),("动作回调 μs","total_timed_act_us")]:
            for p in ("mean","p50","p95","p99"):
                add(label+" "+p,f[key][p],q[key][p])
        for s in ("bet","first_act","act"):
            for p in ("p50","p95","p99"):
                add(s+" μs "+p,f["act_us"][s][p],q["act_us"][s][p])
    body="# 复杂度、运行成本和边际收益\n\n"+"\n".join(rows)+"\n\n"
    body+="源码行数去掉空白与单独注释，保留文档字符串。神经数组元素统计含 Torch buffer 与 NPZ 网络权重，扣除各档案两个门槛标量。树按磁盘中唯一模型计算。两个提交均在测试台按一核限制库线程运行，峰值内存包含 Python 与依赖，完整混合桌含环境和其他席位。基准与并行评测同机运行，绝对时间受资源竞争影响。\n\n"
    body+="独立 Cloud 与 Quint-HR 使用同一套包内资源。Cloud 自身调用范围较小，磁盘依赖按原包共享计价，配置和可选模型未做裁剪。\n"
    for phase in ("abl_holdout","abl"):
        cloud=metric(summaries(phase),"rank",arm="Cloud")
        if cloud:
            body+=f"\n在 {phase} 的 {cloud['n']} 个配对前缀上，Cloud {fmt(cloud['arm_mean'])}，Quint-HR {fmt(cloud['reference_mean'])}，Cloud 减 Quint-HR {fmt(cloud['difference'])}，95% 区间 {ci(cloud)}。\n"
    extra=read(OUT/"cost_tradeoffs.csv")
    if extra:
        body+="\n逐步加复杂度的比较使用完全相同的独立消融种子。名次差按后一个更复杂版本减前一个版本计算。\n\n"
        body+="| 候选 | 基准 | 配对 | 名次差 | 95% CI |\n|---|---|---:|---:|---|\n"
        for r in extra:
            body+=f"| {r['arm']} | {r['reference']} | {r['n']} | {fmt(r['difference'])} | {ci(r)} |\n"
    if "Cloud" in rr:
        c=rr["Cloud"]
        body+=f"\nCloud 独立回调均值为 {c['policy_ms_per_game']['mean']:.2f} ms/大局，峰值 {c['max_rss_kib']/1024:.1f} MiB。\n"
    body+="\n复杂度及实测收益应并列考量。若存在显著但极小的均名优势，统计意义与工程成本仍分别报告。见 [复杂度图](../figures/17_complexity.png) 和 [Pareto 图](../figures/18_pareto.png)。\n"
    save("complexity_report.md",body)
    return a,rr


def ablation():
    title="# 模块消融与触发统计\n"
    compose=[]
    for phase in ("abl","abl_holdout","abl_combo"):
        done,total,valid=passed(phase)
        rows=subset_rank(summaries(phase))
        title+=f"\n## {phase}\n\n有效 {valid} 组，已完成 {done}/{total} 个预定簇。\n\n"
        if not rows:
            title+="该阶段还没有完整结论。\n"
            continue
        title+="| 版本 | 平均名次 | 相对完整 Quint-HR 的差 | 95% CI | Holm p |\n|---|---:|---:|---|---:|\n"
        for r in sorted(rows,key=lambda x:float(x["difference"])):
            title+=f"| {r['arm']} | {fmt(r['arm_mean'])} | {fmt(r['difference'])} | {ci(r)} | {fmt(r['p_holm'],3) if r['p_holm'] else '—'} |\n"
        if phase=="abl_holdout":compose=rows
    observed=read(OUT/"routes.csv")
    if observed:
        wagers=sum(int(r["count"]) for r in observed if r["category"]=="bet_total")
        title+=f"\n## 报价、控制者和动作\n\n预定 E3 轨迹抽样中观测到 {wagers:,} 个 Quint-HR 报价。\n\n"
        totals={}
        for r in observed:
            key=(r["category"],r["choice"])
            totals[key]=totals.get(key,0)+int(r["count"])
        title+="| 类别 | 标签 | 次数 |\n|---|---|---:|\n"
        for (category,label),count in sorted(totals.items()):
            if category=="quote_sum":continue
            title+=f"| {category} | {label} | {count:,} |\n"
        cloud=sum(int(r["count"]) for r in observed if r["category"]=="route" and r["choice"]=="Cloud" and r["hand"]=="100")
        n=sum(int(r["count"]) for r in observed if r["category"]=="bet_total" and r["hand"]=="100")
        title+=f"\n末手 Cloud 路由 {cloud:,}/{n:,}。原报告的 40 局均归 Cloud，当前以抽样复核为准。\n"
    title+="\n普通路由标签表示最终生效、且未被随后规则覆盖的来源。触发条件和模型调用另有计数。赔率预算也可能只影响后续加倍上界。消融差异是同前缀分布上的总影响，不能把几个模块效果相加。\n"
    if compose:
        pos=[r for r in compose if r["arm"].startswith("no_") and float(r["lo95"])>0 and r["p_holm"]
             and float(r["p_holm"])<.05]
        title+="\n独立复核后达到 Holm 标准的正贡献项为 "+("、".join(r["arm"] for r in pos) if pos else "零项")+"。\n"
    branch=read(OUT/"module_branch_audit.csv")
    if branch:
        counts={(r["module"],r["statistic"]):int(r["count"]) for r in branch}
        title+=f"\n## 原版分支与同状态动作改变\n\n在 {branch[0]['games']} 个原版完整大局中，逐事件核对插桩前后的动作、观察、筹码及名次。取消单模块后的报价或动作只用于比较。真实前缀始终沿原版动作推进。\n\n"
        title+="| 模块 | 条件检查 | 条件通过 | 改变下注 | 改变首动 | 改变续动 | 改动且原版异于 Cloud |\n|---|---:|---:|---:|---:|---:|---:|\n"
        for m in sorted({r["module"] for r in branch}):
            reached={"Drawdown":"cloud_gate","Weigh":"protect"}.get(m,"entered")
            fields=("tested",reached,
                    "changed_bet","changed_first_act","changed_act")
            cells=[str(counts[m,k]) if (m,k) in counts else "—" for k in fields]
            n=sum(counts.get((m,"changed_vs_cloud_"+k),0) for k in ("bet","first_act","act"))
            title+="| "+" | ".join([m,*cells,str(n)])+" |\n"
        title+="\n部分规则同一手会被多个分支评估，调用次数与独立手数有区别。Weigh 的通过计数对应进入其保护路径，影响通过切换 Horizon 自身末手报价复核。\n"
    save("ablation_report.md",title)


def subset_rank(rows):
    return [r for r in rows if r["scope"]=="macro" and r["metric"]=="rank"]


def case_report():
    rows=read(OUT/"cases/confirmed.csv")
    extra=read(OUT/"cases/extended.csv")
    extra.extend(read(OUT/"cases/leaders_confirmed.csv"))
    trailers=read(OUT/"cases/trailers_confirmed.csv")
    extra.extend(trailers)
    p=OUT/"cases/scan.json"
    t="# 相同公开前缀的反事实残局\n"
    if p.exists():
        v=json.loads(p.read_text())
        t+=f"\n发现阶段运行 {v['n']} 个独立真实前缀，耗靴 {len(v['fail'])} 个。保存 {len(v['rows'])} 个下注或首次动作分歧点。\n"
    audit=OUT/"cases/audit.json"
    if audit.exists():
        v=json.loads(audit.read_text())
        t+=f"\n通过回放保存 {v['snapshots']} 份分支前完整环境和公开回调，私有环境快照由离线审计采集。"
        for stage,n in v["eligible_windows"].items():
            k=v["selected_window_disagreements"].get(stage,0)
            t+=f" {stage} 预设窗口的分歧率为 {k}/{n}（{100*k/n:.2f}%）。"
        t+="\n"
    t+="\n两个原版 Agent 都收到实际参与者看到的同一合法回调流。分支重放至目标，并校验公共回调哈希。只切换当前动作时，后续统一使用 Flex。完整切换时，在目标起分别用双方原策略。投注前分歧对当时可用的剩余牌进行共同打散。首次动作分歧保留已发开局及当手原序列，从下一手重新抽样未知顺序。固定状态分析条件化于已抽到的隐含鞋组成，各场景的初始牌局覆盖不同可见历史，没有为单状态拟合完整后验。\n"
    if rows:
        t+="\n| 种子 | 手数 | 阶段 | F 动作 | Q 动作 | 当前动作差及 95% CI | 策略差及 95% CI | 标签 |\n|---|---:|---|---|---|---:|---:|---|\n"
        for z in rows+extra:
            def estimate(k):
                d,s=float(z[k+"_delta"]),float(z[k+"_se"])
                return f"{d:+.3f} [{d-1.96*s:+.3f}, {d+1.96*s:+.3f}]，{z[k+'_n']} 对"
            t+=f"| {z['seed']} | {z['hand']} | {z['stage']} | {z['first']} | {z['second']} | {estimate('current')} | {estimate('complete')} | {z['route']} |\n"
        t+="\n案例区间用配对标准误的正态近似。末手领先补查预先按种子找前 12 个公开估计前二、Quint-HR 报价超过 Flex 两倍的真实局面，筛选和复核后的随机流分开。"
        if trailers:
            t+=f" 末手追赶补查覆盖满足固定公开条件的全部 {len(trailers)} 个状态，每态 96 对独立续跑。"
            favored=[r for r in trailers if float(r["current_delta"])+2.576*float(r["current_se"])<0]
            if favored:
                t+=" 在对五个状态的当前动作比较作 Bonferroni 校正后，Flex 仍领先的种子为 "++                   "、".join(r["seed"] for r in favored)+"。"
            else:
                t+=" 在对五个状态的当前动作比较作 Bonferroni 校正后，未检出 Flex 明确领先的局面。"
        t+="\n续跑结果为 Flex 减 Quint-HR 的终局名次。上表使用独立续跑种子重新评估筛选的极端及近零局面。只展示真实可重放状态。报价标签本身不支持归因给某一路机制，模块因果证据看独立消融。\n"
    else:
        t+="\n独立复核仍待完成。已完成的逐状态分支和配置保存在 results/cases。\n"
    module=read(OUT/"module_cases/summary.csv")
    module.extend(read(OUT/"module_cases/extended.csv"))
    if module:
        t+="\n## 单次模块干预\n\n只切换当前目标模块的决策，其余阶段都由原版 Quint-HR 继续。模块收益以移除模块后的名次减原版名次表示，正值表示该状态有利。首动分支继续重抽尚未发出的牌。未改变动作的状态只做重放确认。\n\n"
        t+="| 模块 | 前缀种子 | 手数 | 原动作 | 移除后 | 续跑配对 | 名次收益 | 95% CI |\n|---|---|---:|---|---|---:|---:|---|\n"
        for r in module:
            delta=fmt(r["effect_of_module"]) if r["pairs"]!="0" else "—"
            bound=ci(r) if r["pairs"]!="0" else "—"
            t+=f"| {r['route']} | {r['seed']} | {r['hand']} | {r['original']} | {r['ablated']} | {r['pairs']} | {delta} | {bound} |\n"
        t+="\n以上是选定状态的反事实，模块的总体收益使用独立 E8 汇总估计。\n"
    save("case_studies.md",t)


def trajectory_report():
    rows=read(OUT/"stages.csv")
    if not rows:return "\n## 阶段轨迹\n\n预定的严格替换遥测抽样尚在生成。\n"
    arms={n:{r["phase"]:r for r in rows if r["arm"]==n} for n in (FLEX,QUINT)}
    f,q=arms[FLEX],arms[QUINT]
    body=f"\n## 阶段轨迹\n\n严格替换每隔 16 个种子抽一对，共 {rows[0]['pairs']} 对。"
    body+="已出局者后续筹码和下注记零，排名与回撤延用最后状态，行动率用当手有筹码者作分母。\n\n"
    body+="| 手数 | Flex 均名变化 | Quint-HR 均名变化 | Flex 均注 | Quint-HR 均注 | Flex 期末筹码 | Quint-HR 期末筹码 |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for p in f:
        data=[f[p]["rank_change"],q[p]["rank_change"],f[p]["bet_mean"],q[p]["bet_mean"],
              f[p]["cash_mean"],q[p]["cash_mean"]]
        body+="| "+" | ".join([p,*[fmt(x,2) for x in data]])+" |\n"
    p=max(f,key=lambda p:abs(float(f[p]["rank_change"])-float(q[p]["rank_change"])))
    body+=f"\n两边阶段均名变化分歧最大的是第 {p} 手。区段内筹码、下注分位数、回撤、破产和动作次数率见 stages.csv，逐手轨迹见 hands.csv。起始领先保持率与从第四及以后进入前三的比例均按各策略实际状态计算。\n"
    return body


def appendix(E):
    t="\n## 全量对照\n"
    for label,phase in (("直接同桌人数比例","e1"),("混合桌型","e2"),("瑞士轮人口","swiss_pair"),
                        ("瑞士轮同场","swiss_joint"),("未见阵容","generalize")):
        rows=[r for r in E[phase] if r["scope"]!="macro" and r["metric"]=="rank"]
        if not rows:continue
        t+=f"\n### {label}\n\n| 阵容 | 独立簇 | Flex | Quint-HR | 差 | 95% CI |\n|---|---:|---:|---:|---:|---|\n"
        for r in rows:
            t+=f"| {r['scope']} | {r['n']} | {fmt(r['arm_mean'])} | {fmt(r['reference_mean'])} | {fmt(r['difference'])} | {ci(r)} |\n"
    for phase in ("swiss_pair","swiss_joint","swiss_sens"):
        if not E[phase]:continue
        p=OUT/f"{phase}_risk.json"
        v=json.loads(p.read_text()) if p.exists() else {}
        t+=f"\n### {phase} 赛程结果\n\n"
        t+=f"有效赛程中实际执行官方完整大局 {v.get('executed_valid_worlds',0):,} 局。"
        t+=" 无焦点席位、输入完全相同的成对场次复用同一条官方执行结果。\n\n"
        t+="| 指标 | Flex | Quint-HR | 差 | 95% CI | 判定 |\n|---|---:|---:|---:|---|---|\n"
        for label,m,isp,low in (("总榜名次","place",False,True),("含并列冠军率","champion",True,False),
                ("独占冠军率","sole",True,False),("冠位份额","share",True,False),
                ("前五率","top5",True,False),("末五率","last",True,True),
                ("进入强桌大局数","strong",False,False),("强桌平均单局名次","strong_rank",False,True)):
            t+=comparison_line(label,metric(E[phase],m),isp,low)+"\n"
        ints=v.get("intervals",{})
        if ints:
            for arm in (FLEX,QUINT):
                a,b=ints[arm]["champion"]
                t+=f"\n{arm} 的含并列冠军率 95% 区间为 [{100*a:.2f}%, {100*b:.2f}%]。"
            t+="\n"
    rules=read(OUT/"ood_rules.csv")
    if rules:
        t+="\n### 非正式赛制单独细分\n\n| 规则组合 | 配对 | Flex | Quint-HR | 差 | 95% CI |\n|---|---:|---:|---:|---:|---|\n"
        for r in rules:
            t+=f"| {r['test']} | {r['n']} | {fmt(r['arm_mean'])} | {fmt(r['reference_mean'])} | {fmt(r['difference'])} | {ci(r)} |\n"
    return t


def main():
    a,runtime=complexity()
    ablation();case_report()
    E={p:summaries(p) for p in ("e1","e2","e3","native","swiss_pair","swiss_joint","swiss_sens","ood","generalize")}
    pair=metric(E["e3"],"rank");direct=metric(E["e2"],"rank")
    league=metric(E["swiss_pair"],"rank");win=metric(E["swiss_pair"],"champion")
    lines=["| 指标 | Flex | Quint-HR | Flex − Quint-HR | 95% CI | 判定 |","|---|---:|---:|---:|---|---|"]
    for label,row,is_percent,low in [
      ("E3 严格替换平均名次",pair,False,True),("E2 混合直接平均名次",direct,False,True),
      ("E3 官方原生平均名次",metric(E["native"],"rank"),False,True),
      ("E3 严格替换第一率",metric(E["e3"],"first"),True,False),
      ("E3 严格替换破产率",metric(E["e3"],"zero"),True,True),
      ("E4 瑞士轮平均名次",league,False,True),("E4 模拟冠军率",win,True,False),
      ("E4 独占冠军率",metric(E["swiss_pair"],"sole"),True,False),
      ("E4 前三率",metric(E["swiss_pair"],"top3"),True,False),
      ("E4 破产率",metric(E["swiss_pair"],"zero"),True,True),
      ("E4 同场总榜名次差",metric(E["swiss_joint"],"place"),False,True),
      ("E4 同场超越率差",metric(E["swiss_joint"],"up"),True,False),
      ("E4 25 人瑞士轮均名",metric(E["swiss_sens"],"rank"),False,True)]:
        lines.append(comparison_line(label,row,is_percent,low))
    mainline=select(league,pair)
    head="# Round 6 核心结论\n\n"+mainline+"\n\n"
    if pair:
        head+=f"严格替换差为 **{fmt(pair['difference'])} 名**，95% 区间 {ci(pair)}，共 {pair['n']} 个有效配对种子。"
        head+=f" 双侧随机化 p 为 {fmt(pair['p_randomization'],5)}。\n\n"
    if direct:
        up=metric(E["e2"],"up");tie=metric(E["e2"],"tie")
        head+=f"混合直接同桌在 {direct['n']} 个镜像簇中，Flex 超越 {100*float(up['arm_mean']):.2f}%，Quint-HR 超越 {100*float(up['reference_mean']):.2f}%，并列 {100*float(tie['arm_mean']):.2f}%。\n\n"
    if win:
        head+=f"独立瑞士轮的模拟夺冠率差以 Flex 减 Quint-HR 表示为 {100*float(win['difference']):+.2f} 个百分点，95% 区间 {ci(win,100,2)}。\n\n"
    head+="\n".join(lines)+"\n\n"
    q=a["quint"];f=a["flex"]
    head+=f"Quint-HR 为 {q['py_files']} 个 Python 文件、{q['code_lines']:,} 行有效代码，Flex 为 {f['py_files']} 个文件、{f['code_lines']} 行。代码约 {q['code_lines']/f['code_lines']:.2f} 倍，模型字节约 {q['model_bytes']/f['model_bytes']:.2f} 倍。"
    if FLEX in runtime and QUINT in runtime:
        head+=f" 实测自身回调成本约 {runtime[QUINT]['policy_ms_per_game']['mean']/runtime[FLEX]['policy_ms_per_game']['mean']:.2f} 倍。"
    head+="\n\n全部数值只解释锁定的人工对手池。赛后研究与已交的参赛包分开。"
    save("executive_summary.md",head)
    full=head.replace("# Round 6 核心结论","# Round 6 实战评测与复杂度收益",1)
    full+="\n\n## 效应、统计精度和风险\n\n"+verdicts(E)+"\n"
    full+="\n\n## 样本与实验状态\n\n| 阶段 | 完成簇 | 预定簇 | 有效簇 |\n|---|---:|---:|---:|\n"
    for phase in TARGETS:
        d,t,v=passed(phase);full+=f"| {phase} | {d:,} | {t:,} | {v:,} |\n"
    full+="\n## 方法\n\n指定目录的代码及模型均按字节冻结。原版官方 Python 循环负责分数、结算、动作有效性和发牌消耗规则。加速档按物理牌无放回均匀洗牌，以私有环境随机流控制。原生 NumPy 发牌单独验证。镜像换座属于同一簇。替换赛程两边使用相同初始人群与桌号、局号种子，允许自适应分桌。所有无效样本按完整种子剔除。\n"
    full+="\n双侧 95% 分层 bootstrap 重采样 10,000 次。平均名次以桌型或阵容等权，按原始独立种子或整场比赛采样。各模块候选采用 Holm 校正。差异区间包含零不表示性能一样，只有整段落在预设等效区间才做同等尺度的结论。\n"
    full+="\n指南 4.3 节规定按当前均名排序、6 人一桌、每轮 20 个大局、默认 5 轮、轮空下轮优先。实际参赛人数、人群策略分布及分桌同分处理由本地模拟指定。主赛程设 30 人，初始并列位置随机，后续同分保持既有顺序。25 人敏感性赛程改用随机同分顺序。总榜按精确均名并列。\n"
    full+="\n## 各轮平均名次\n\n"
    if league:
        full+="| 轮次 | Flex | Quint-HR | 相差 |\n|---:|---:|---:|---:|\n"
        for k in range(1,6):
            r=metric(E["swiss_pair"],f"r{k}")
            full+=f"| {k} | {fmt(r['arm_mean'])} | {fmt(r['reference_mean'])} | {fmt(r['difference'])} |\n"
    else:
        full+="完整瑞士轮仍在运行。\n"
    full+="\n## 场景异质性与泛化\n"
    if pair:
        by=[r for r in E["e3"] if r["scope"]!="macro" and r["metric"]=="rank"]
        strong=max(by,key=lambda r:float(r["difference"]))
        weak=min(by,key=lambda r:float(r["difference"]))
        n=sum(float(r["difference"])>0 for r in by)
        full+=f"\nQuint-HR 在 {n}/{len(by)} 类桌上的均名点估计领先。最有利为 {strong['scope']}，差 {fmt(strong['difference'])} 名，最不利为 {weak['scope']}，差 {fmt(weak['difference'])} 名。场景级区间和 Holm p 在 E3 汇总表。"
    if league:
        by=[r for r in E["swiss_pair"] if r["scope"]!="macro" and r["metric"]=="rank"]
        for k in ("arm_mean","reference_mean"):
            r=max(by,key=lambda r:float(r[k]))
            full+=f"\n{'Flex' if k=='arm_mean' else 'Quint-HR'} 的最差瑞士人口为 {r['scope']}，平均名次 {fmt(r[k])}。"
    full+="\n\n分布外规则独立编号，与正式成绩分开。政策均存在固定尾段手号，缩短局数时会使上层触发窗口不完整。合成规则的泛化证据和线下组员策略的成绩是不同条件。\n"
    full+=trajectory_report()
    full+=appendix(E)
    full+="\n## 阅读顺序\n\n首先看 [核心结论](executive_summary.md)，然后阅读 [真实架构](architecture_comparison.md)、[模块消融](ablation_report.md)、[复杂度](complexity_report.md) 和 [案例](case_studies.md)。原始 CSV、分片和失败编号在 results。图表数据与 PNG、PDF 配对存于 figures。\n"
    save("final_report.md",full)
    print(mainline)


if __name__=="__main__":
    main()

