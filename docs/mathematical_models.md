# 数学模型与实现

本文档对应 `core/` 中的实际代码。所有公式均在代码中实现；未实现的部分明确标记。

---

## 1. 状态空间与记号

设遗传密码表的有义密码子集合为

\[
\mathcal{C}=\{c_1,\dots,c_n\},\qquad n=61\ \text{(standard table 1)}.
\]

密码子 i 与 j 的汉明距离为

\[
d(i,j)=\sum_{k=1}^{3}\mathbf{1}[i_k\neq j_k].
\]

定义：

- `t_ij = # transitions`（A↔G 或 C↔T 的位置数）；
- `n_ij = 1` 若氨基酸不同，否则 0；
- `π_j`：目标密码子 j 的平衡频率；
- `B_ij = ∏_{k:i_k≠j_k} B_{i_k,j_k}`，B 为可选对称 4×4 核苷酸交换性矩阵。

---

## 2. CES-MNV

### 2.1 生成元

\[
Q = r_1 Q^{(1)} + r_2 Q^{(2)} + r_3 Q^{(3)}
\]

对 `d(i,j)=h`：

\[
q_{ij}^{(h)} = r_h\,\pi_j\,\kappa^{t_{ij}}\,\omega^{n_{ij}}\,B_{ij},
\qquad h\in\{1,2,3\},
\]

\[
q_{ii}^{(h)} = -\sum_{j\neq i} q_{ij}^{(h)},\qquad
q_{ij}=0\ \text{if }d(i,j)\notin\{1,2,3\}.
\]

代码位置：`core/model_mnv.py::CESMNVModel._build_components_raw`。

### 2.2 可逆性

当 B 对称时，`π_i q_ij = π_i π_j κ^{t} ω^{n} B_ij` 关于 i,j 对称，因此 Q 关于 π 可逆。若 B 不对称，代码会拒绝（防止在未声明的情况下破坏平稳性）。

### 2.3 Q2/Q3 的语义

Q2/Q3 是**一次跳跃**的速率。它们不是“两个/三个 Q1 事件的和”。在 Q1-only 模型中：

\[
q_{ij}=0\quad(d(i,j)>1),
\]

但

\[
P(t)=e^{Qt}
\]

仍可给出 `P_ij(t)>0` 对 `d(i,j)=2,3`，因为存在多步路径。这是矩阵指数与直接事件的关键区别。

### 2.4 标准化

令 `offdiag(Q)` 为把对角线置零后的矩阵。

- 事件标准化：

\[
s_{\text{event}}=\sum_i \pi_i \sum_{j\neq i} q_{ij},
\qquad Q\leftarrow Q/s_{\text{event}}.
\]

- 核苷酸标准化：

\[
s_{\text{nuc}}=\sum_i \pi_i \sum_{j\neq i} q_{ij}d(i,j),
\qquad Q\leftarrow Q/s_{\text{nuc}}.
\]

代码：`core/rate_matrix.py::normalize_rate_matrix`，由 `core/model_base.py::_normalisation_divisor` 调用。

标准化后 `r1,r2,r3` 的公共尺度被吸收；只有比例 `r2/r1`、`r3/r1` 有意义。代码在拟合中固定 `r1=1`。

---

## 3. GY94

Goldman–Yang 1994：

\[
q_{ij}=
\begin{cases}
\pi_j\,\kappa^{t_{ij}}\,\omega^{n_{ij}}, & d(i,j)=1,\\
0, & d(i,j)>1,
\end{cases}
\]

\[
q_{ii}=-\sum_{j\neq i}q_{ij}.
\]

- `π_j` 为完整的目标密码子频率（经验频率或指定频率）。
- 只允许单碱基瞬时替换。
- 代码：`core/model_gy94.py`。

GY94 与 Q1-only CES 在相同 π、κ、ω 下数学等价。CES Pro 的模型比较把 A 与 D 作为实现一致性检查；演示中两者 lnL 相同（差 <10⁻⁷）。

---

## 4. MG94

Muse–Gaut 1994 的靶核苷酸频率形式。对单碱基改变，改变位置为 k：

\[
q_{ij}=\pi^{(k)}_{j_k}\,\kappa^{t_{ij}}\,\omega^{n_{ij}},
\qquad d(i,j)=1,
\]

其中 `π^{(k)}_{j_k}` 是第 k 个密码子位置上目标核苷酸 `j_k` 的频率。

其平衡密码子频率为：

\[
\pi_{ijk}=\frac{\pi^{(1)}_i\pi^{(2)}_j\pi^{(3)}_k}{Z},
\]

Z 为剔除终止密码子后的归一化常数。代码在 `core/model_mg94.py` 中验证并构造该乘积分布。

### GY94 vs MG94

- GY94 使用完整的 61 维经验密码子频率；可编码任意密码子使用模式。
- MG94 将密码子频率约束为三个位置核苷酸频率的乘积；参数更少，但可能欠拟合复杂密码子偏好。
- 两者都只允许单碱基瞬时替换。

---

## 5. F1x4 / F3x4

令位置 k 的核苷酸频率为 `π^{(k)}_b`，b∈{A,C,G,T}。

\[
\pi_{ijk}=\frac{\pi^{(1)}_i\pi^{(2)}_j\pi^{(3)}_k}{\sum_{(a,b,c)\in\mathcal{C}}\pi^{(1)}_a\pi^{(2)}_b\pi^{(3)}_c}.
\]

- F3x4：三个位置分别估计。
- F1x4：三个位置共享同一个向量。
- 经验：直接数 61 个密码子。

代码：`core/frequencies.py`。伪计数 `pseudocount` 可加入计数以避免零频率；默认 0，界面演示使用 0.5。

零频率会导致某些状态不可达、Q 行可能为零。CES Pro 在标准化或似然阶段会报错/警告，而不是静默修正。

---

## 6. 矩阵指数

\[
P(t)=\exp(Qt)=\sum_{m=0}^{\infty}\frac{(Qt)^m}{m!}.
\]

代码使用 `scipy.linalg.expm`（`core/model_base.py::calculate_transition_matrix`）。数值处理：

1. 计算 P；
2. 若最小元素 < -10⁻⁸，报错（显著负概率）；
3. 截断微小负值到 0；
4. 逐行归一化，保证行和 1；
5. 缓存最多 48 个时间点。

`P(0)=I` 精确返回单位矩阵。

### 6.1 直接事件期望数

对层级 h，定义 `A_h` 为 Qh 的非对角部分，`v_h(i)=Σ_j (A_h)_ij`。从状态 i 出发，在 [0,t] 内 h 类直接事件的期望数为：

\[
N_h(t)=\left[\exp\left(
\begin{pmatrix}Q & v_h\\ 0 & 0\end{pmatrix}t
\right)\right]_{i,n+1}.
\]

等价地：

\[
N_h(t)=\int_0^t \left(e^{Qs}v_h\right)_i ds.
\]

代码：`core/transition_matrix.py::expected_direct_event_counts`。它计算的是**精确期望**，不是随机模拟观测值。

---

## 7. 似然

### 7.1 Felsenstein 剪枝

给定树 T、枝长 t_b、根分布 π，叶状态 y。对每个位点：

- 叶节点：`L_leaf(j)=1` 若观测为 j，否则 0；缺失数据时全为 1；
- 内部节点：

\[
L_u(i)=\prod_{c\in children(u)}\sum_j P^{(c)}_{ij}(t_c)L_c(j);
\]

- 根：

\[
L_{\text{site}}=\sum_i \pi_i L_{root}(i);
\]

- 总对数似然：

\[
\ln L=\sum_{s=1}^{S}\ln L_s.
\]

代码按唯一 site pattern 压缩，并在每个内部节点做 scaling，避免下溢。位置：`core/likelihood.py`。

### 7.2 固定与估计

- 树拓扑与枝长固定；
- 密码子频率固定为模型构造时的值；
- 估计 κ、ω（以及 CES-MNV 的 r2/r1、r3/r1）；
- 使用 L-BFGS-B，多起点，参数边界非负；
- 标准误来自数值 Hessian 的逆；仅在 Hessian 正定且参数不在边界时解释 Wald 区间；
- 若 Hessian 奇异/负定，报告“不可识别/数值不稳定”，而不是强行给出标准误。

代码：`core/parameter_estimation.py`。

---

## 8. 祖先状态重建

对内部节点 u 和位点 s，边际后验：

\[
P(X_u=s\mid Y)\propto D_u(s)L_u(s),
\]

其中：

- `L_u(s)` 是 u 以下子树的似然；
- `D_u(s)` 是从根到 u 的向上消息：

\[
D_{root}(s)=\pi_s,
\]

\[
D_{c}(j)=\sum_i D_{parent}(i)P_{ij}(t_c)
\prod_{sibling\ s\neq c}L_s(j).
\]

CES Pro 返回：

- 每个内部节点的完整后验矩阵 `n_sites × n_states`；
- MAP 状态与后验概率；
- 熵；
- 每个位点的前三个替代状态；
- 平均置信度与低置信比例警告。

代码：`core/ancestral_reconstruction.py`。

**解释边界**：MAP 是后验众数，不是历史事实。完整后验分布才能表达不确定性。

---

## 9. Gillespie 模拟

给定状态 i，总离开速率：

\[
\lambda_i=-q_{ii}.
\]

1. 抽取等待时间 `Δt ~ Exp(λ_i)`；
2. 若 `t+Δt>t_end`，停止；
3. 按 `q_ij/λ_i (j≠i)` 抽取目标状态；
4. 记录事件：起始/目标密码子、时间、汉明距离、改变位置、转换/颠换、同义/非同义、Q1/Q2/Q3；
5. 更新状态，重复。

代码：`core/gillespie.py`。它记录的是**直接跳跃类别**，不是事后比较序列差异得到的类别。

矩阵概率模拟则按 `P(t)` 的行独立抽样终点状态，不产生事件历史。两者在统计上应一致；`core/transition_matrix.py::gillespie_vs_matrix` 用总变差距离和（在期望频数足够时的）卡方检验比较。

---

## 10. 模型比较

对每个模型：

\[
\mathrm{AIC}=2k-2\ln L,
\]

\[
\mathrm{BIC}=k\ln(n)-2\ln L,
\]

\[
\mathrm{AICc}=\mathrm{AIC}+\frac{2k(k+1)}{n-k-1}\quad(n>k+1).
\]

- `k` 必须明确是否包含从数据估计的频率参数；
- `n` 在 CES Pro 中可选密码子位点数、唯一位点模式数、物种数×位点数；默认密码子位点数；
- 系统发生位点不是独立样本，BIC 的 n 没有唯一正确答案，因此结果必须附带定义与警告。

### 边界似然比

对 `r2=0` 或 `r3=0`，参数在参数空间边界。零假设下检验统计量的渐近分布不是普通 χ²，而是 chi-bar-square 混合：

\[
\bar\chi^2_q=\sum_{j=0}^{q}\binom{q}{j}2^{-q}\chi^2_j.
\]

正统计量的 p 值：

\[
p=\sum_{j=1}^{q}\binom{q}{j}2^{-q}P(\chi^2_j>\mathrm{LR}).
\]

代码：`analysis/model_comparison.py::boundary_lrt_p_value`。这只是渐近近似；更稳健的做法是参数自助或贝叶斯比较，CES Pro 提供参数恢复/自助框架但不会自动宣称等价。

---

## 11. 树与距离

- **NJ**：Biopython `DistanceTreeConstructor`；距离可选 JC69 或 identity；NJ 可能产生负枝长，代码截断到 0 并注释。
- **Bootstrap**：密码子位点重采样，重新建 NJ，统计内部 clade 频率。
- **RF 距离**：非平凡 unrooted split 的对称差；用于比较不同模型/方法得到的树。
- **IQ-TREE 2**：外部分析，保留命令和日志；CES-MNV 在 IQ-TREE 中不可用，必须用 GY/MG 代理。

代码：`analysis/phylogenetics.py`、`core/tree.py`。

---

## 12. 参数可识别性

可识别性问题来源：

1. `r1:r2:r3` 的共同尺度被标准化吸收；
2. 枝长与总速率尺度不可同时识别；
3. 数据中没有观测到 h2/h3 差异时，r2/r3 缺少信息；
4. 经验频率有 60 个参数，小样本时不稳定；
5. r2/r3 在 0 边界时，Wald 标准误不适用；
6. 若 Hessian 奇异或条件数很大，参数间强相关。

CES Pro 的做法：

- 固定 r1=1；
- 标准化总速率；
- 多起点；
- 报告边界；
- 计算 Hessian 条件数与参数相关性；
- 报告观测差异计数；
- 无标准误/边界时明确标记不可识别，不输出“看似精确”的区间。

---

## 13. 未实现模型与扩展点

以下只提供文档/接口说明，不是完整实现：

- 非平稳/非齐次 Q(t)；
- 位点间 Gamma 速率异质性；
- 密码子 GTR / ECMK07 等更一般的交换性参数化；
- 分支-位点、位点模型（M1a/M2a/M7/M8）等选择模型；
- 贝叶斯 MCMC 参数估计；
- 树拓扑不确定性下的联合推断；
- 上下文依赖/密码子对模型；
- 插入删除与重排；
- 多序列重组/基因转换。

扩展时应保持统一接口：`build_rate_matrix()`、`calculate_transition_matrix()`、`estimate_parameters()`、`simulate_evolution()`、`get_model_description()`。未实现模型必须在界面和报告中明确标记。
