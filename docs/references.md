# 参考文献与模型来源

> DOI 在可可靠确认时列出；书籍使用 ISBN。CES Pro 没有把任何文献“写进 README 就算实现”；每篇文献对应的代码/测试状态见“在 CES Pro 中的状态”。

## A. 核心密码子模型

1. **Goldman N, Yang Z (1994).** A codon-based model of nucleotide substitution for protein-coding DNA sequences. *Molecular Biology and Evolution* 11(5):725–736. DOI: [10.1093/oxfordjournals.molbev.a040153](https://doi.org/10.1093/oxfordjournals.molbev.a040153)  
   **状态：完整实现**（`core/model_gy94.py`，Model D）。仅单碱基直接替换，κ/ω/密码子频率。

2. **Muse SV, Gaut BS (1994).** A likelihood approach for comparing synonymous and nonsynonymous nucleotide substitution rates, with application to the chloroplast genome. *Molecular Biology and Evolution* 11(5):715–724. DOI: [10.1093/oxfordjournals.molbev.a040152](https://doi.org/10.1093/oxfordjournals.molbev.a040152)  
   **状态：完整实现**（`core/model_mg94.py`，Model E）。靶核苷酸频率参数化，乘积平衡密码子频率。

3. **Yang Z, Nielsen R (2000).** Estimating synonymous and nonsynonymous substitution rates under realistic evolutionary models. *Molecular Biology and Evolution* 17(1):32–43. DOI: [10.1093/oxfordjournals.molbev.a026236](https://doi.org/10.1093/oxfordjournals.molbev.a026236)  
   **状态：理论背景**。用于理解 κ/ω 与密码子模型参数化；未实现该文的全部位点模型。

4. **Kosakovsky Pond SL, Frost SDW, Muse SV (2005).** HyPhy: hypothesis testing using phylogenies. *Bioinformatics* 21(5):676–679. DOI: [10.1093/bioinformatics/bti079](https://doi.org/10.1093/bioinformatics/bti079)  
   **状态：外部生态参考**。CES Pro 不是 HyPhy 的替代品；用于方法学对照。

## B. 系统发生似然、树与距离

5. **Felsenstein J (1981).** Evolutionary trees from DNA sequences: a maximum likelihood approach. *Journal of Molecular Evolution* 17:368–376. DOI: [10.1007/BF01734359](https://doi.org/10.1007/BF01734359)  
   **状态：完整实现**（`core/likelihood.py` 的剪枝思想；实现为密码子状态，非该文原始核苷酸模型）。

6. **Felsenstein J (2004).** *Inferring Phylogenies*. Sinauer Associates. ISBN 978-0-87893-177-4.  
   **状态：理论背景**。剪枝、树似然和祖先重建的标准参考。

7. **Saitou N, Nei M (1987).** The neighbor-joining method: a new method for reconstructing phylogenetic trees. *Molecular Biology and Evolution* 4(4):406–425. DOI: [10.1093/oxfordjournals.molbev.a040454](https://doi.org/10.1093/oxfordjournals.molbev.a040454)  
   **状态：完整实现**（`analysis/phylogenetics.py`，内置 NJ 回退）。

8. **Robinson DF, Foulds LR (1981).** Comparison of phylogenetic trees. *Mathematical Biosciences* 53:131–147. DOI: [10.1016/0025-5564(81)90043-2](https://doi.org/10.1016/0025-5564(81)90043-2)  
   **状态：完整实现**（RF 距离）。

9. **Nguyen LT, Schmidt HA, von Haeseler A, Minh BQ (2015).** IQ-TREE: a fast and effective stochastic algorithm for estimating maximum-likelihood phylogenies. *Molecular Biology and Evolution* 32(1):268–274. DOI: [10.1093/molbev/msu300](https://doi.org/10.1093/molbev/msu300)  
   **状态：外部程序封装**（`analysis/phylogenetics.py::run_iqtree`）。

10. **Minh BQ, Schmidt HA, Chernomor O, Schrempf D, Woodhams MD, von Haeseler A, Lanfear R (2020).** IQ-TREE 2: new models and efficient methods for phylogenetic inference in the genomic era. *Molecular Biology and Evolution* 37(5):1530–1534. DOI: [10.1093/molbev/msaa015](https://doi.org/10.1093/molbev/msaa015)  
    **状态：外部程序封装**。未安装时回退 NJ，并明确标记。

11. **Kalyaanamoorthy S, Minh BQ, Wong TKF, von Haeseler A, Jermiin LS (2017).** ModelFinder: fast model selection for accurate phylogenetic estimates. *Nature Methods* 14(6):587–589. DOI: [10.1038/nmeth.4285](https://doi.org/10.1038/nmeth.4285)  
    **状态：外部生态参考**。CES Pro 自有的 AIC/BIC 比较不等同于 ModelFinder 的完整模型选择流程。

12. **Hoang DT, Chernomor O, von Haeseler A, Minh BQ, Vinh LS (2018).** UFBoot2: improving the ultrafast bootstrap approximation. *Molecular Biology and Evolution* 35(2):518–522. DOI: [10.1093/molbev/msx281](https://doi.org/10.1093/molbev/msx281)  
    **状态：外部生态参考**。界面通过 IQ-TREE 的 `-B` 调用；内置 NJ bootstrap 不是 UFBoot2。

## C. 模型比较与边界统计

13. **Self SG, Liang KY (1987).** Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions. *Journal of the American Statistical Association* 82(398):605–610. DOI: [10.1080/01621459.1987.10478472](https://doi.org/10.1080/01621459.1987.10478472)  
    **状态：完整实现**（chi-bar-square 边界 LRT；`analysis/model_comparison.py`）。

14. **Burnham KP, Anderson DR (2002).** *Model Selection and Multimodel Inference: A Practical Information-Theoretic Approach* (2nd ed.). Springer. ISBN 978-0-387-95364-9. DOI: [10.1007/b97636](https://doi.org/10.1007/b97636)  
    **状态：完整实现**（AIC/AICc/权重；BIC 使用其标准形式但 n 的定义由用户记录）。

15. **Kass RE, Raftery AE (1995).** Bayes factors. *Journal of the American Statistical Association* 90(430):773–795. DOI: [10.1080/01621459.1995.10476572](https://doi.org/10.1080/01621459.1995.10476572)  
    **状态：解释参考**。CES Pro 的 AIC/BIC 不是贝叶斯因子；未实现 MCMC/Bayes factor。

## D. 密码子使用与描述统计

16. **Wright F (1990).** The 'effective number of codons' used in a gene. *Gene* 87(1):23–29. DOI: [10.1016/0378-1119(90)90491-9](https://doi.org/10.1016/0378-1119(90)90491-9)  
    **状态：部分实现**。CES Pro 计算家族内 `1/Σp²` 的平均作为透明的描述统计；**不是** Wright 有限样本校正的完整 Nc。文档和界面已明确标注。

17. **Sharp PM, Li WH (1987).** The codon adaptation index—a measure of directional synonymous codon usage bias, and its potential applications. *Nucleic Acids Research* 15(3):1281–1295. DOI: [10.1093/nar/15.3.1281](https://doi.org/10.1093/nar/15.3.1281)  
    **状态：未实现**。CAI 需要参考基因集；当前只提供 RSCU/频率/GC3 等描述统计。

## E. 扩展模型与外部软件（未完整实现，只作研究路线）

18. **Yang Z (2006).** *Computational Molecular Evolution*. Oxford University Press. ISBN 978-0-19-856702-8.  
    **状态：理论背景**。Gamma 位点异质性、非平稳模型、贝叶斯系统发生等扩展的理论参考。

19. **Yang Z (2007).** PAML 4: phylogenetic analysis by maximum likelihood. *Molecular Biology and Evolution* 24(8):1586–1591. DOI: [10.1093/molbev/msm088](https://doi.org/10.1093/molbev/msm088)  
    **状态：外部生态参考**。PAML 的位点/分支-位点模型未在 CES Pro 中实现。

20. **Stamatakis A (2014).** RAxML version 8: a tool for phylogenetic analysis and post-analysis of large phylogenies. *Bioinformatics* 30(9):1312–1313. DOI: [10.1093/bioinformatics/btu033](https://doi.org/10.1093/bioinformatics/btu033)  
    **状态：外部生态参考**。CES Pro 不封装 RAxML。

21. **Ronquist F, Teslenko M, van der Mark P, Ayres DL, Darling A, Höhna S, Larget B, Liu L, Suchard MA, Huelsenbeck JP (2012).** MrBayes 3.2: efficient Bayesian phylogenetic inference and model choice across a large model space. *Systematic Biology* 61(3):539–542. DOI: [10.1093/sysbio/sys029](https://doi.org/10.1093/sysbio/sys029)  
    **状态：未实现**。CES Pro 当前没有贝叶斯 MCMC。

22. **Kosiol C, Vinar T, da Fonseca RR, Hubisz MJ, Bustamante CD, Nielsen R, Siepel A (2008).** Patterns of positive selection in six mammalian genomes. *PLoS Genetics* 4(8):e1000144. DOI: [10.1371/journal.pgen.1000144](https://doi.org/10.1371/journal.pgen.1000144)  
    **状态：外部生态参考**。用于理解密码子模型在真实基因组扫描中的使用；未实现其全部模型。

> DOI/卷期以出版方页面为准。若读者发现元数据差异，以 DOI 解析结果为准。CES Pro 的代码状态以仓库中实际实现和测试为准。

---

## F. 模型实现状态总表

| 模型/方法 | 代码位置 | 状态 |
|---|---|---|
| CES-MNV（Q1/Q2/Q3） | `core/model_mnv.py` | 完整实现 |
| GY94 | `core/model_gy94.py` | 完整实现 |
| MG94 | `core/model_mg94.py` | 完整实现 |
| 经验/F1x4/F3x4 频率 | `core/frequencies.py` | 完整实现 |
| 事件/核苷酸标准化 | `core/rate_matrix.py` | 完整实现 |
| `P(t)=exp(Qt)` | `core/model_base.py` | 完整实现 |
| Gillespie / 矩阵抽样 | `core/gillespie.py`, `core/transition_matrix.py` | 完整实现 |
| 树模拟（逐分支模型） | `core/evolution_simulator.py` | 完整实现 |
| Felsenstein 密码子似然 | `core/likelihood.py` | 完整实现（固定树） |
| ML 参数估计 | `core/parameter_estimation.py` | 完整实现（固定树/频率） |
| 祖先后验 | `core/ancestral_reconstruction.py` | 完整实现 |
| NJ / RF / IQ-TREE 封装 | `analysis/phylogenetics.py` | 完整实现/外部依赖 |
| AIC/BIC/边界 LRT | `analysis/model_comparison.py` | 完整实现 |
| 参数恢复 / bootstrap / 残差 | `analysis/model_validation.py` | 完整实现（实验性诊断） |
| 非平稳 Q(t) | — | 未实现，接口说明 |
| Gamma 位点异质性 | — | 未实现，接口说明 |
| ECMK07 / 密码子 GTR | — | 未实现 |
| 分支-位点/位点选择模型 | — | 未实现 |
| 贝叶斯 MCMC | — | 未实现 |
| CAI | — | 未实现 |
| 上下文/密码子对模型 | — | 未实现（仅可选对称 B 矩阵） |
