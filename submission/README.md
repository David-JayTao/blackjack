# 默认参赛入口

本轮锁定默认是 **Flex**。资源逐字节来自经过验证的原始 Flex，部署只依赖课程环境的 NumPy。另有 [Flex-MLP](../round5/agents/FlexMLP/)可作神经对照，需要 Torch。模型比较和选择见[研究报告](../docs/final_report.md)。

从仓库根目录执行 `python -m round5.package`，填写真实姓名和学号。打包器只纳入本目录校验清单里的运行资源以及新生成的 `info.txt`。目录名和 ZIP 都用姓名拼音，学号保留前导零。使用 `python -m round5.clean` 做一次临时身份的原版验收。

