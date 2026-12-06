# CES Pro — Codon Evolution Simulator Pro
## 密码子多核苷酸替换与分子进化模拟平台

CES Pro 是一个可运行的 Python 科研软件，用于研究密码子水平上的 **单碱基（Q1）、双碱基（Q2）与三碱基（Q3）直接替换**。它把密码子替换矩阵、连续时间马尔可夫链、Gillespie 模拟、系统发生似然、祖先状态重建、模型比较与交互式科研界面放在同一个可追溯框架中。

> 重要：`data/demo_sequences.fasta` 是**合成模拟数据**，只用于方法演示与软件验证，不能作为真实物种进化证据。真实数据必须由用户提供并自行确认同源性、比对方法、分类命名和许可。

---

## 1. 能回答什么

| 科学问题 | CES Pro 的实现 |
|---|---|
| 单碱基替换的规律 | Q1 速率矩阵；κ（转换/颠换）、ω（非同义/同义）、密码子频率、CSV 长表 |
| 双/三碱基同时替换是否独立 | CES-MNV 的 r2/r3 直接事件层；Q2/Q3 矩阵；边界似然比；参数可识别性诊断 |
| 多核苷酸替换是否改善模型 | 同一数据/树/标准化下的 AIC、BIC、AICc、Δ、权重，A/B/C 嵌套比较 |
| 模型是否影响系统发生树 | IQ-TREE 2 封装 + 内置 NJ 回退；支持率、树文件、RF 距离 |
| 真实同源 CDS 的参数与祖先 | FASTA/PHYLIP/NEXUS/CSV 导入；Felsenstein 剪枝似然；多起点 ML；内部节点完整后验 |

### 关键科学区分

- **直接 Q2/Q3 事件**：一次马尔可夫跳跃中同时改变 2/3 个核苷酸位置。
- **多步连续 Q1 事件**：两次/三次单碱基跳跃，在 `P(t)=exp(Qt)` 中同样会产生汉明距离 2/3 的差异。
- 两者在事件表、似然模型和矩阵分解中严格分开。序列间 Q2/Q3 差异计数不等于直接 Q2/Q3 事件数。

---

## 2. 一分钟运行

要求 Python **3.11+**（本次验证使用 Python 3.12.14，Windows）。

```bash
cd CES_Pro
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

浏览器打开终端显示的地址（默认 `http://localhost:8501`）。界面默认载入合成演示数据。

![CES Pro 工作台](results/screenshots/light_dashboard.png)

### 已提供的可执行证据

```bash
# 重新生成合成演示数据
python scripts/build_demo_data.py

# 重新运行完整演示分析（模型比较、祖先重建、NJ、图表、PDF）
python scripts/run_demo_analysis.py

# 全量测试
python -m pytest -q
```

本次开发环境的实际结果：

- `pytest -q`：**94 passed**
- Streamlit 页面：通过 Streamlit AppTest 逐页启动；交互式模拟、NJ、参数拟合、祖先重建、模型比较与报告导出均可运行
- 演示分析输出：`results/demo/`
- 演示 PDF：`results/demo/CES_Pro_demo_report.pdf`

---

## 2A. 部署到其他电脑的浏览器

完整部署说明见 [deploy/README.md](deploy/README.md)；使用 GitHub 的 Streamlit Community Cloud 逐步操作见 [deploy/streamlit_cloud.md](deploy/streamlit_cloud.md)。三种方式：

- **同一局域网**：`streamlit` 监听 `0.0.0.0:8501`，另一台电脑访问 `http://<本机局域网IP>:8501`；Windows 防火墙需管理员放行 8501。
- **公网临时链接**：Cloudflare Quick Tunnel（`deploy/start_public_tunnel.ps1`），无需域名；链接在进程停止后失效。
- **长期公网**：Render Blueprint（`render.yaml`）、Streamlit Community Cloud、或 VPS + Docker（`Dockerfile`）。

公网部署请设置访问密码：

```powershell
$env:CES_ACCESS_PASSWORD = "一个足够长的随机密码"
```

应用检测到该环境变量（或 `st.secrets["CES_ACCESS_PASSWORD"]`）时会先显示密码页。密码页使用常数时间比较，不写入日志。

当前已验证的 Quick Tunnel 是临时链接；要固定域名，请使用具名 Cloudflare Tunnel 或 Render/VPS。

---

## 3. 界面

| 页面 | 功能 |
|---|---|
| 01 科研工作台 | 当前模型、参数、层级、状态空间、任务、科学问题 |
| 02 密码子矩阵实验室 | Q1/Q2/Q3/Q_total 热图；起始/目标筛选；同义/非同义与距离筛选；CSV |
| 03 多模型实验室 | GY94、MG94、CES-MNV 的矩阵、参数、解释、当前数据拟合 |
| 04 进化模拟实验室 | 单密码子/序列 Gillespie 与矩阵抽样；多物种分化模拟（逐分支模型与速率倍数） |
| 05 概率演化分析 | P(t)、目标概率曲线、直接事件期望、Gillespie 与矩阵一致性 |
| 06 多物种进化分析 | 数据校验、密码子统计、NJ/IQ-TREE、参数估计、祖先重建 |
| 07 模型比较 | A/B/C/D/E 的 AIC/BIC、参数、边界 LRT、可识别性 |
| 08 科研报告中心 | Markdown 预览；PDF、JSON、CSV 压缩包导出 |

界面使用 Streamlit + Plotly，自动跟随 Streamlit 原生浅色/深色主题（右上角 `⋮ → Settings → Theme`）。

![深色主题](results/screenshots/dark_dashboard.png)

![模型比较](results/demo/figures/model_comparison.png)

![Q2 矩阵](results/demo/figures/rate_Q2.png)

---

## 4. 模型

### 4.1 CES-MNV（自定义）

对任意有义密码子 i、j，汉明距离 `h = d(i,j) ∈ {1,2,3}`：

```
Q = r1 Q1 + r2 Q2 + r3 Q3
q_ij^(h) = r_h · π_j · κ^(#transitions) · ω^(nonsynonymous) · B_ij
```

- `B_ij` 为可选对称 4×4 核苷酸交换性因子的逐位置乘积，默认全 1。
- 对角线 `q_ii = -Σ_{j≠i} q_ij`。
- 默认固定 `r1 = 1`；`r2/r1`、`r3/r1` 才是可解释的相对量。
- 默认按**单位时间期望替换事件数**标准化；也可按**单位时间期望核苷酸替换数**标准化。

### 4.2 GY94（Goldman & Yang 1994）

```
q_ij = π_j · κ^(#transitions) · ω^(nonsynonymous),   d(i,j)=1
```

只允许单碱基瞬时替换；使用完整经验密码子频率。P(t) 仍允许多步单碱基路径造成多位点差异。

### 4.3 MG94（Muse & Gaut 1994）

```
q_ij = π_(j_k)^(k) · κ^(#transitions) · ω^(nonsynonymous),   d(i,j)=1
```

在位置 k 改变时使用**目标核苷酸**的频率 `π_(j_k)^(k)`。其平衡密码子频率是三个位置核苷酸频率的乘积（去终止密码子后归一化），这是与 GY94 的核心区别。

### 4.4 频率模型

- **经验密码子频率**：61 个自由密码子频率。
- **F3x4**：三个位置分别估计 4 个核苷酸频率，`π_ijk = π_i^(1) π_j^(2) π_k^(3)`，剔除终止密码子后归一化。
- **F1x4**：三个位置共享一个核苷酸频率向量。
- **均匀频率**：仅用于演示/先验敏感性，不应作为真实数据分析默认。

### 4.5 模型预设与实现状态

| 预设 | 名称 | Q2/Q3 | 状态 |
|---|---|---|---|
| A | Q1-only CES | 否 | 完整实现 |
| B | CES-Q12 | Q2 | 完整实现 |
| C | CES-MNV | Q2 + Q3 | 完整实现 |
| D | GY94 | 否 | 完整实现 |
| E | MG94 | 否 | 完整实现 |
| — | 非平稳、Gamma 位点异质性、ECMK07、贝叶斯、分支-位点 | — | **接口说明，未完整实现** |

未实现模型不会在界面中生成假结果；页面会明确标注“接口预留/未实现”。

---

## 5. 目录

```text
CES_Pro/
├── app.py
├── requirements.txt
├── pyproject.toml
├── core/
│   ├── genetic_code.py        # NCBI 遗传密码表
│   ├── codon_space.py         # 61 状态空间
│   ├── mutation_classifier.py # Q1/Q2/Q3、转换/颠换、同义/非同义
│   ├── frequencies.py         # 经验、F1x4、F3x4
│   ├── rate_matrix.py         # Q 组装、标准化、可逆性
│   ├── model_base.py          # 统一接口
│   ├── model_gy94.py
│   ├── model_mg94.py
│   ├── model_mnv.py
│   ├── model_factory.py
│   ├── transition_matrix.py   # expm、精确直接事件期望
│   ├── gillespie.py
│   ├── evolution_simulator.py
│   ├── likelihood.py          # Felsenstein 剪枝
│   ├── parameter_estimation.py
│   ├── ancestral_reconstruction.py
│   └── tree.py
├── analysis/
│   ├── sequence_analysis.py
│   ├── codon_statistics.py
│   ├── phylogenetics.py
│   ├── model_comparison.py
│   ├── model_validation.py
│   └── reporting.py
├── visualization/
├── ui/
├── deploy/                    # 局域网、公网隧道、Render/Docker 部署
├── data/
│   ├── demo_sequences.fasta   # 明确标记的合成数据
│   ├── demo_tree.nwk
│   └── demo_parameters.json
├── results/demo/              # 实际运行输出
├── docs/
├── scripts/
└── tests/
```

---

## 6. 数据导入与校验

支持 **FASTA、PHYLIP、NEXUS、CSV**，优先使用 Biopython。导入后执行：

1. 序列等长（否则不是比对文件）；
2. 长度是 3 的倍数；
3. 只允许 `A/C/G/T/N/-`（`?` 转 N）；
4. 完整密码子缺口；不完整缺口破坏阅读框，直接拒绝；
5. 内部终止密码子拒绝；末端终止密码子可移除/置缺失；
6. 阅读框检查：若 frame 0 出现大量内部终止而其他框明显更少，则拒绝；
7. 密码子状态只能落在有义密码子集合中；
8. 名称唯一、树与叶节点一致。

普通核苷酸比对不会被自动当作密码子比对使用；`docs/user_manual.md` 给出了更完整说明。

---

## 7. 参数估计与比较

- 固定树、固定频率，多起点 **L-BFGS-B** 最大化剪枝对数似然。
- 参数边界：κ、ω > 0；r2/r1、r3/r1 ≥ 0。
- 数值 Hessian 仅在参数不在边界且矩阵正定时给出 Wald 标准误；否则报告不可识别/边界状态。
- AIC `= 2k - 2lnL`；BIC `= k ln(n) - 2lnL`。
- BIC 的 n 默认取**密码子位点数**，并明确记录 `sites / patterns / taxa_x_sites` 三种定义。系统发生位点不独立，BIC 只是启发式证据。
- 模型比较会同时报告“是否把频率参数计入 k”的敏感性。计入经验频率时，GY/CES 有 60 个频率参数，MG94/F3x4 只有 9 个；这会显著改变 BIC，必须如实披露。
- 嵌套 A→B、B→C 的 r=0 在边界，使用 **chi-bar-square 混合分布**，不机械套用普通卡方。

演示数据（合成）结果：

| 模型 | lnL | AIC | BIC (计入频率) | 结论 |
|---|---:|---:|---:|---|
| A Q1 | -1150.367 | 2424.734 | 2572.420 | 基准 |
| B Q1+Q2 | -1109.513 | 2345.025 | 2495.093 | Q2 显著改善 |
| C Q1+Q2+Q3 | -1106.999 | 2341.999 | 2494.448 | AIC 最佳；Q3 边际改善 |
| D GY94 | -1150.367 | 2424.734 | 2572.420 | 与 A 数值等价（一致性检查） |
| E MG94 | -1199.649 | 2421.298 | 2447.500 | BIC 因频率参数更少而最佳 |

- A→B：2ΔlnL=81.71，边界混合 p≈7.9×10⁻²⁰。
- B→C：2ΔlnL=5.03，边界混合 p≈0.0125。
- 不计频率参数时，AIC/BIC 均选择 C；计入频率时 BIC 选择 E。这个冲突本身是重要结果：**频率参数化会主导复杂度惩罚**。合成数据由 CES-MNV 生成，因此 Q2/Q3 的改善是模型恢复，不是自然界证据。

---

## 8. 测试

```bash
python -m pytest -q
```

覆盖（不限于）：

- 64 密码子枚举、61 有义、3 终止、替代 NCBI 表；
- 汉明距离、Q1/Q2/Q3、转换/颠换、同义/非同义、位置；
- 行和为零、对角线、Q 分解、标准化、可逆性；
- P(0)=I、P(t) 行和、非负、Q1-only 仍可多步；
- GY94/MG94/CES-MNV 独立运行与频率结构；
- Gillespie 复现、Q1/Q2/Q3 直接事件限制、与 P(t) 一致性；
- 树模拟、每分支模型；
- 似然、ML 拟合、边界状态、参数恢复、模型比较、祖先后验；
- FASTA/PHYLIP/NEXUS/CSV 与非法数据；
- NJ、RF、IQ-TREE 缺失时的优雅降级；
- PDF/JSON/CSV 报告；
- Streamlit 页面 smoke test。

测试输出保存在 `results/test_report.txt`。

---

## 9. IQ-TREE 2

界面自动检查 `iqtree2`/`iqtree`，也支持 `IQTREE_BIN` 环境变量。未安装时使用内置 NJ 回退，并明确标记 NJ 不是最大似然树。

IQ-TREE 不实现 CES-MNV；在 IQ-TREE 中只能使用 GY/MG 代理模型，界面会明确提示。运行时会保留：

- 原始比对 `.phy`
- 完整命令 `.command.txt`
- 日志 `.log`
- 树文件 `.treefile`
- 控制台 stdout/stderr

开发环境实际使用 **IQ-TREE 2.4.0 Windows 版**对合成演示比对运行了 `GY+F3X4` + 20 次标准 bootstrap；完整命令、日志、ML 树和一致树保存在 `results/iqtree/`。该二进制不在项目中分发；设置 `IQTREE_BIN` 或将其加入 `PATH` 即可复现。界面中的默认 bootstrap 数为 100：`<1000` 时封装自动使用 `-b`，`>=1000` 时使用 `-B`（UFBoot 要求至少 1000 次）。

---

## 10. 科学严谨性与限制

1. **速率不是概率**；Q 是瞬时速率，P(t) 是转移概率。
2. **r2/r3 不是自然绝对突变率**；它们是在给定参数化与标准化下的相对速率，并受可识别性限制。
3. **直接 Q2/Q3 与连续 Q1 严格区分**；观察到的多位点差异不足以证明直接事件。
4. **总体速率与枝长不可同时识别**；模型内部标准化会吸收整体尺度。
5. **祖先状态是后验重建**；MAP 不是观察到的历史。
6. **模型比较依赖 n 的定义与频率参数计数**；本软件强制记录，并提示 BIC 在系统发生数据中的局限。
7. **合成数据不是真实物种证据**；不得把演示结果写入物种进化结论。
8. **外部分析可追溯**：模型参数、频率、树、随机种子、命令、日志均保留。
9. **未实现模型明确标记**；界面不伪造贝叶斯、Gamma 异质性、非平稳等结果。
10. **数据责任**：用户负责同源性、比对、分类命名、伦理与数据许可。

---

## 11. 文档

- [科学背景](docs/scientific_background.md)
- [数学模型](docs/mathematical_models.md)
- [模型比较与边界检验](docs/model_comparison.md)
- [扩展模型与理论](docs/extended_models.md)
- [用户手册](docs/user_manual.md)
- [参考文献](docs/references.md)

---

## 12. 主要文献

- Goldman N, Yang Z (1994). *A codon-based model of nucleotide substitution for protein-coding DNA sequences.* Molecular Biology and Evolution 11(5):725–736. DOI: [10.1093/oxfordjournals.molbev.a040153](https://doi.org/10.1093/oxfordjournals.molbev.a040153)
- Muse SV, Gaut BS (1994). *A likelihood approach for comparing synonymous and nonsynonymous nucleotide substitution rates, with application to the chloroplast genome.* Molecular Biology and Evolution 11(5):715–724. DOI: [10.1093/oxfordjournals.molbev.a040152](https://doi.org/10.1093/oxfordjournals.molbev.a040152)
- Felsenstein J (1981). *Evolutionary trees from DNA sequences: a maximum likelihood approach.* Journal of Molecular Evolution 17:368–376. DOI: [10.1007/BF01734359](https://doi.org/10.1007/BF01734359)
- Self SG, Liang KY (1987). *Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions.* JASA 82:605–610. DOI: [10.1080/01621459.1987.10478472](https://doi.org/10.1080/01621459.1987.10478472)
- Minh BQ et al. (2020). *IQ-TREE 2.* Molecular Biology and Evolution 37(5):1530–1534. DOI: [10.1093/molbev/msaa015](https://doi.org/10.1093/molbev/msaa015)
- Saitou N, Nei M (1987). *The neighbor-joining method.* Molecular Biology and Evolution 4(4):406–425. DOI: [10.1093/oxfordjournals.molbev.a040454](https://doi.org/10.1093/oxfordjournals.molbev.a040454)
- Robinson DF, Foulds LR (1981). *Comparison of phylogenetic trees.* Mathematical Biosciences 53:131–147. DOI: [10.1016/0025-5564(81)90043-2](https://doi.org/10.1016/0025-5564(81)90043-2)
- Wright F (1990). *The 'effective number of codons' used in a gene.* Gene 87:23–29. DOI: [10.1016/0378-1119(90)90491-9](https://doi.org/10.1016/0378-1119(90)90491-9)

完整文献、DOI 与“实现/未实现”边界见 [docs/references.md](docs/references.md)。

---

## 13. 许可与引用

本项目为科研/教学原型。代码以 MIT 许可发布（如无另行声明）。使用于论文时请同时引用上述原始模型文献，并报告 CES Pro 版本、模型参数、频率方案、树、随机种子与比较设置。
