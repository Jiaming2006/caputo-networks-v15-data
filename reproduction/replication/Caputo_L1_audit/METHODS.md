# 计算方法与数据字典

## 1　双节点模型

$W=\left(\begin{smallmatrix}0&2\\1/2&0\end{smallmatrix}\right)$，$Q$ 为单位矩阵，$G=0.6\,\mathrm{Id}+0.4W$。取 $g=\xi=\delta=1,\ a=0.2,\ \kappa=0.3$。初值为 $S^0=(0.6,0.9), I^0=(0.4,0.1),R^0=B^0=0$，反馈为 $b=(B_1+B_2)/2$。表中的 $c$ 专指观察时间的比例常数，传播参数直接由 $\lambda$ 表示。向量乘除逐分量进行。

$$
L=\frac{\lambda WI}{(1+0.2WI)(1+0.3 B)},\qquad
D^q(S,I,R,B)=(-L^\circ S+R,\ L^\circ S-I,\ I-R,\ GI^\circ-B).
$$

连续算子在 t 取 $q=\Phi(b(t))$，上标圆圈表示当前状态。对全部过去用同一个 q 积分 $X'(s)(t-s)^{-q}/\Gamma(1-q)$。离散算子用 $q_n=\Phi(b^{n-1})$，圆圈量取前一步，其余量取第 n 步。用 $a_j(q)=(j+1)^{1-q}-j^{1-q}$，离散左端为

$$
\frac{\sum_{i=1}^n a_{n-i}(q_n)(X^i-X^{i-1})}{\Gamma(2-q_n)h^{q_n}}.
$$

在 $b>0$ 令 $r=\log(2/b)$。零点均按连续延拓。所有对数均为自然对数。

| 阶律 | $\Phi(b)$ | $\alpha$ | 演示目的 |
|---|---|---|---|
| A | $0.5-0.09/r$ | 0.5 | 有限非零对数修正 |
| B | $0.5-\log(\pi/4)/(2r)$ | 0.5 | $m_h$ 趋于 $\pi/4$，首步极限系数抵消 |
| C | $0.5+[-0.065+0.05\sin(2\log r)]/r$ | 0.5 | 不收敛的慢振荡 |
| D | $0.7+0.4b/(1+2b)$ | 0.7 | 光滑阶律 |

记 $p=\alpha/2,\ h=2^{-k},\ T=ch^{-2},\ \lambda=1-zT^{-p}$。$z<0$ 对应超临界。每组由给定初值重新求解。$T_f$ 是计算最大误差的有限终点，$T$ 是振幅的观察时刻。只有指定为同一步长远期计算的组才有 $T/h$ 步离散轨迹。

## 2　需要检验的量

$w=(1/2,1)^\top,\ v=(1,1/2)^\top$，$w^\top v=1$。本例 $K=2.5\,w^\top(v_i^2)_i=1.875$，$C_0=w^\top I^0/\Gamma(1-\alpha)=0.3/\Gamma(1-\alpha)$。$Z=T^p w^\top I(T)$，`direction` 为 $T^p(I,R,B)/Z$ 与 $(v,v,v)$ 的最大坐标差。短时 $N=T_f/h$，$E_N$ 为全部节点、全部八分量最大绝对误差。`E` 存 $E_N$，`Enorm` 存 $E_N/(0.4h^\alpha)$。本网络 $\|f(X^0)\|_\infty=0.4$，在所取参数中不变。

$$
\psi(s)=s[\Phi(e^{-s})-\alpha],\quad
m_h=e^{-\psi(\alpha\log(1/h))/\alpha},\quad
m_T=e^{-\psi(p\log T)/\alpha},\quad
M_h=\frac{b^2}{b^1}-(2-2^{1-\alpha}).
$$

上标 1、2 表示步号。$c=1$ 时 $m_h=m_T$，其余情况下两列分别给出。D 也使用上述 $m_h$ 以便在重合的假设下统一比较，它与光滑情形的 1 相差 $o(1)$。$A(z,m)$ 取 $K A^2+z A=C_0m^2$ 的正根。记 $G_\alpha=\Gamma(2-\alpha), L_\alpha=\Gamma(1+\alpha), k_i=a_{i-1}(\alpha)-a_i(\alpha)$。以

$$
p_1=G_\alpha,\quad p_j=G_\alpha m+\sum_{i=1}^{j-1}k_i p_{j-i},\qquad
F_\alpha(m)=\max_{1\le j\le J}|p_j-mj^\alpha/L_\alpha|
$$

计算误差首项。$J=76$ 和 $3171$ 分别用于半阶和 0.7 阶。只在计算理论系数时使用 J，实际峰值逐步遍历至 N。`coeff5.csv`、`coeff7.csv` 给出取绝对值前的截距和斜率的负值。独立增量卷积重算了连续振幅配对表中的 1,268 个有效函数值及对应的最大分支，函数值最大差约 $1.03\times 10^{-15}$。

| 字段 | 定义 |
|---|---|
| M、mh、mT | 两步实测量、短时理论因子、远期理论因子 |
| Z、Zhat、Ztheory | 主表的连续振幅、$A(z,M_h)$、$A(z,m_T)$ |
| Zlinear_rel、Zplain_rel | 分别把二次平衡右侧的 $M_h^2$ 换为 $M_h$ 和 1 后的偏差 |
| Ehat、Etheory | $F_\alpha(M_h)$、$F_\alpha(m_h)$ |
| radicand、MZ、EfromZ | $R=(KZ^2+zZ)/C_0$，取 $M_Z=\sqrt R$ 和 $F_\alpha(M_Z)$。仅在 $R>0$ 时求后两项 |
| E1 至 E4、runner、margin | 前四个归一化节点误差、全程次大值、前两名之差。每个节点先对八分量取最大值 |
| nstar、jhat、jtheory、jZ | 全程实测峰值步号，随后三列为由 $M_h,m_h,M_Z$ 选取的理论分支 |
| one_minus_lambda、lambda_double、rounded | 分开存储的参数偏移、浮点传播数及非零偏移被舍去的标志 |
| gap_est_scaled、gap_separation | 两档参考与两档离散的最大差之和按误差单位缩放，峰值间距与此和之比。两者均为经验诊断 |
| Zgap、refine_peak_delta、shared_t1_gap | 两层振幅差、归一化峰值差、独立长短时参考在 t=1 处的状态差。短终点小于 1 时末列置 0 表示未比较 |

主表 `_rel` 表示 $|\text{预测}-\text{实测}|/|\text{实测}|$ 的比例。`fixed_summary.csv` 的 `_pct` 乘 100。`reported_comparison.csv` 对原先按百分数展示的 `_rel` 字段也乘 100。旧版原始表保留各自分母。`orders.csv` 首档的观测阶留空。非适用项不参与最大偏差统计。

`elimination.csv` 在取范数之前检验两步消元。令 $u_j=e^j/h^\alpha,\ d=2^\alpha-G_\alpha L_\alpha,\ k_1=2-2^{1-\alpha}$。`elimination_defect` 为 $\|u_2-du_1+G_\alpha(d-k_1)f_0\|_\infty/0.4$。`two_step_lower_asymptotic` 是 $G_\alpha(d-k_1)/(1+d)$，不能直接当作每一有限步长下的严格下界。

`conditioning.csv` 分别在连续和离散振幅上计算反推。对 $R>0$，

$$
\frac{d\log M_Z}{d\log Z}=\frac{2KZ+z}{2(KZ+z)}.
$$

另一因子是唯一活动分支上的 $|d\log F_\alpha/d\log m|$，两者的积仅度量局部敏感性。B、$k=6,c=1/4,z=-1$ 时 $Z_{\rm disc}=0.54841718$，距正反推边界 $1/K=0.53333333$ 只有 0.015084，第一因子约 18.68。实测 $M_h=0.859237$，反推 $M_Z=0.302719$。局部导数不能作为该有限差值的误差估计。

## 3　独立求解和计算精度

- `collocation.cpp` 与 `reference.py` 用右 Radau 六次分段配点直接解连续 Caputo 方程，牛顿迭代同时更新当前状态和阶数。历史相近时用多项式积分，远段在时间比不超过 0.21 后用 36 项历史矩。对 I、R、B 各自使用坐标 $Y=X_1/2+X_2,\ D=X_1/2-X_2$，逐分量重构原解。长时解从初值重新积分，并单独存储 $1-\lambda$，未代入远期预测。短时采用 $t/h$ 及 $U=(X-X^0)/h^\alpha$。主层每个时间倍增区间分 8 段，初始深度 110，对照层分 4 段，深度 92。首个正节点约为缩放时间 $2^{-\mathrm{depth}}$。
- `extremes.csv` 另取七次配点、分段数 7、深度 127，对 90 个长时解重算，振幅最大差 $3.50\times10^{-15}$。`offgrid.csv` 在 $k=20$ 的三层非配点上独立重算原方程积分。每层 192 点，48 点求积下，分段数 4、8、12 的最大绝对残差依次约 $1.77\times10^{-10},2.30\times10^{-12},1.81\times10^{-13}$。这些点不覆盖整个连续时间轴。
- `alternative/quad.cpp` 另用原节点坐标，在非均匀网格做二次和四次端点乘积积分。$k=20,24$ 的 24 组窗口参数中，四次最细档与主参考的振幅差小于 $4.52\times10^{-13}$，$t=1$ 状态差小于 $4.54\times10^{-11}$，前四步归一化误差差小于 $5.90\times10^{-10}$。另 78 组极小步长和峰值迁移算例各核前八步，峰值位置与主解一致。精度依据来自算法差、网格差和方程残差，无全轨迹严格区间界。
- `disc/solve.cpp` 以两档正权求积计算当前阶的全历史卷积，全程不丢弃旧时间段。`disc/check.py` 在八个原变量上直接逐项求和，`disc/highprecision.py` 另用 100 位精度和正历史权求解。`disc/long.py` 与 `matched.py` 对长轨迹的三个时刻用原权重直接重算方程。`stress.py` 在三条异常轨迹的全部正节点进行独立八分量直接卷积，并以每倍增区间 16 段、深度 130 的七次配点作连续参考。最差例的离散振幅差 $3.89\times10^{-15}$，归一化峰值差 $3.62\times10^{-14}$。

## 4　数据覆盖及连接

以 `data/` 为基准目录。各批次的 `tag` 为行标识，`group` 为设计组，同一物理参数可能由多个设计复用。`unique_cases.csv` 按 (law,k,z,c,Tf) 去重，在原始 423 行中取 393 个唯一设置。重复记录除组名和编号外逐字段一致。跨表匹配时对重复设计优先用参数键，勿把复用行再计一次。

| 表或组 | 行数 | 参数范围 |
|---|---:|---|
| paired / main | 84 | $T_f=c=1$，A、B、C 取 $k=6,8,\ldots,20$，D 取 8、12、16、20，三个 z |
| extended | 24 | 同一终点、同一 c，四律取 $k=22,24$，三个 z |
| paired / window | 81 | A、B、C，$k=16$，$c=1/4,1,4$，z 从 −1 到 1 间隔 1/4，$T_f=1$ |
| paired / diagonal | 30 | A、B，$k=4,\ldots,8$，三个 z，$T_f=c=1$ |
| paired / tiny | 54 | A、B、C，$k=48,56$ 取 $T_f=2^{-36}$，$k=96,104$ 取 $2^{-84}$，$k=192,200$ 取 $2^{-180}$，三个 z，$c=1$ |
| paired / peak | 24 | B，$k=58,60,\ldots,72$，三个 z，$T_f=2^{-52},c=1$ |
| matched_short / match | 30 | C、D，参数与 diagonal 对应 |
| matched_short / scan | 96 | 四律，$k=6$，三个 c、九个 z，扣除上述两组已算的 12 条，$T_f=1$ |

三个 z 指 −1、0、1。`orders.csv` 和 `fixed_summary.csv` 仅使用 main 与 extended。其余变终点结果不能拼为同一固定终点的精度序列。`nodes.csv`、`extended_nodes.csv`、`matched_nodes.csv` 按 tag 和 n 连接，保存前八步、2 的整数次幂及实际峰值。`disc_` 和 `ref_` 是各自的 U，列序 I1、I2、R1、R2、B1、B2。`signed_e_` 为两者之差再除以 0.4，补入易感分量。`blocks.csv` 及另两批同名后缀表按不超过 65,536 步的无重叠分块，保存最小值、最大值及其位置、分量和块末值，覆盖完整误差区间。

`same_step.csv` 连接 `disc/long.csv` 中的 30 条与 `data/matched_long.csv` 中的 126 条。这里 `Z_disc` 是同一条离散路径的终点振幅，`Z_cont` 为独立连续振幅，`Zpred_rel` 用离散振幅作分母。`disc/checkpoints.csv` 与 `data/matched_checkpoints.csv` 共 13,968 个节点，保留短时全段及此后所有 2 的整数次幂。`stress_nodes.csv` 保留三条直接求和轨迹在 $(0,1]$ 内的全部 112 个节点。`direct_` 与 `refined_` 为缩放增量，按字段名匹配分量。

`single.csv` 和 `single_nodes.csv` 是单节点半阶抵消例。$h=10^{-j}$，$j=4,5,6,7$ 取固定终点 $10^{-3}$，$j=8,32,128,512,2048$ 只计算前八步。共 11,150 个正时间节点。`j` 是指数，`n` 是步号。单节点解采用 $(X-X^0)/\sqrt h$。极端步长请按文本或多精度读取。$j=2048$ 时主程序的 $\sqrt h$ 在双精度下成为零，保留 $\log h$ 计算阶数乘子。该点只比较缩放量，另用宽指数范围求积和多精度离散解复核，不能据此识别小于双精度范围的原始反馈差。模型、闭式解和旧表的详细定义分别在 `legacy/README.md`、`early/README.md`。区间证书限于所列标量系数和解析尾界。
