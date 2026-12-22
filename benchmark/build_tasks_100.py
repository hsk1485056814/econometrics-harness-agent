"""
将现有 tasks_50.json 扩充为完整的 100 道原子化计量实证题库 benchmark/tasks_100.json
"""
import json
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
tasks_50 = json.loads((BENCH_DIR / "tasks_50.json").read_text(encoding="utf-8"))

tasks_51_100 = [
    # --- 模块 1 补充：T51-T60 ---
    {"id": "T51", "module": "1-描述性统计", "title": "合并报表净利润与经营现金流分位数统计", "prompt": "在 FS_Comins.csv 中仅保留合并报表(Typrep='A')，统计净利润(B002000000)与经营现金流(C001000000)的样本量、均值、P25、中位数(P50)、P75（单位：亿元）。"},
    {"id": "T52", "module": "1-描述性统计", "title": "资产负债率Lev偏度峰度与年度趋势", "prompt": "在合并报表资产负债表中计算资产负债率 Lev=A002000000/A001000000，汇报全样本偏度(skewness)、峰度(kurtosis)，以及 2013 年与 2024 年的 Lev 均值。"},
    {"id": "T53", "module": "1-描述性统计", "title": "国企与非国企公司治理特征双样本t检验", "prompt": "基于 CG_CoInfo.csv，分别对比国企(Soe=1)与非国企(Soe=0)在董事会规模(BoardSize)和第一大股东持股比例(Top1)上的均值，并做双样本 t 检验汇报 t 值与 p 值。"},
    {"id": "T54", "module": "1-描述性统计", "title": "多行业缩尾ROA非参数Kruskal-Wallis检验", "prompt": "在合并面板中计算 ROA 并做 1%/99% 双侧缩尾，按行业代码(Indcd)分组汇报中位数，并执行 Kruskal-Wallis 非参数检验，汇报 H 统计量与 p 值。"},
    {"id": "T55", "module": "1-描述性统计", "title": "2024年中国31省市人均GDP空间可视化", "prompt": "基于 PROVINCE_PANEL.csv 的 2024 年数据，绘制中国 31 省市人均 GDP(GDP_Per_Capita)的空间分布可视化图并保存至 FIGURES_DIR/T55_gdp_map_2024.png，汇报全国均值与最高省份数值。"},
    {"id": "T56", "module": "1-描述性统计", "title": "2024年中国31省市研发强度空间可视化", "prompt": "基于 PROVINCE_PANEL.csv 的 2024 年数据，绘制 31 省市研发投入强度(RD_Ratio)空间分布图并保存至 FIGURES_DIR/T56_rd_map_2024.png，汇报全国均值与标准差。"},
    {"id": "T57", "module": "1-描述性统计", "title": "核心变量相关系数矩阵与VIF共线性诊断", "prompt": "在合并企业面板中计算 TFP、GreenTech、Size、Lev、ROA、Top1 的 Pearson 相关系数矩阵，并计算回归解释变量(GreenTech, Size, Lev, ROA, Top1)的方差膨胀因子(VIF)，汇报最大 VIF 值。"},
    {"id": "T58", "module": "1-描述性统计", "title": "营业收入量纲异常核验（元vs亿元）", "prompt": "某研究报告称样本企业 2024 年平均营业收入约为 50~150 亿元。请核查 FS_Comins.csv 中 2024 年合并报表营业收入(B001101000)的原始单位与均值，换算为亿元后判断是否与基准量级一致。"},
    {"id": "T59", "module": "1-描述性统计", "title": "母公司报表混入对净利润均值的偏误核验", "prompt": "对比 FS_Comins.csv 未过滤报表类型(A+B)与仅保留合并报表(A)两种口径下的净利润(B002000000)均值，计算混入母公司报表导致的均值偏差百分比(%)。"},
    {"id": "T60", "module": "1-描述性统计", "title": "个股月度收益率分布与年化波动率核验", "prompt": "基于 TRD_Mnth.csv，统计个股月收益率(Mretwd)与市场月收益率(MktRet)的样本量、均值、标准差及年化波动率(月标准差*sqrt(12))。"},

    # --- 模块 2 补充：T61-T74 ---
    {"id": "T61", "module": "2-数据匹配与指标构建", "title": "自然语言检索流动资产负债与货币资金", "prompt": "通过 DATA_DICTIONARY.csv 检索“流动资产合计”、“流动负债合计”和“货币资金”对应的字段代码，并计算 2024 年合并报表的平均流动比率(流动资产/流动负债)。"},
    {"id": "T62", "module": "2-数据匹配与指标构建", "title": "自然语言检索工具变量与股权集中度", "prompt": "通过 DATA_DICTIONARY.csv 查找“到最近金融中心距离”与“第一大股东持股比例”所在表名和字段名，汇报全样本均值与标准差。"},
    {"id": "T63", "module": "2-数据匹配与指标构建", "title": "企业面板与省级宏观面板跨表键匹配", "prompt": "将 CG_CoInfo.csv 与 PROVINCE_PANEL.csv 按注册省份(Province)和年份(Year)进行左连接匹配，汇报匹配后的总行数、宏观人均GDP匹配成功率(%)及匹配后的平均人均GDP。"},
    {"id": "T64", "module": "2-数据匹配与指标构建", "title": "现金流资产比与净营运资本比率构建", "prompt": "在合并企业面板中构建现金流资产比(CFO_Ratio = C001000000/A001000000)与净营运资本比率(NWC_Ratio = (A001100000-A002100000)/A001000000)，汇报两者均值与中位数。"},
    {"id": "T65", "module": "2-数据匹配与指标构建", "title": "分年度标准化构建公司治理综合指数", "prompt": "在 CG_CoInfo.csv 中按年份(Year)分别对 BoardSize、IndepRatio、Top1 做 Z-score 标准化，取三者等权均值作为公司治理综合指数(CG_Index)，汇报 CG_Index 的全样本均值、标准差与最大值。"},
    {"id": "T66", "module": "2-数据匹配与指标构建", "title": "真实盈余管理：异常经营现金流(AbCFO)估计", "prompt": "使用 Roychowdhury(2006) 模型：CFO_t/A_{t-1} = b0 + b1*(1/A_{t-1}) + b2*(REV_t/A_{t-1}) + b3*(ΔREV_t/A_{t-1}) + e_t，用全样本 OLS 估计残差作为异常经营现金流(AbCFO)，汇报回归 R2 与 |AbCFO| 均值。"},
    {"id": "T67", "module": "2-数据匹配与指标构建", "title": "普通琼斯模型与修正琼斯模型盈余管理对比", "prompt": "使用普通琼斯模型（解释变量为 1/A_{t-1}, ΔREV_t/A_{t-1}, PPE_t/A_{t-1}，不扣除ΔREC）全样本估计操控性应计 DA_Jones，汇报其 |DA_Jones| 均值以及与修正琼斯 DA 的 Pearson 相关系数。"},
    {"id": "T68", "module": "2-数据匹配与指标构建", "title": "分年度横截面修正琼斯模型盈余管理估计", "prompt": "在剔除缺失后的样本上按年份(Year)分组运行修正琼斯模型 OLS 回归，提取残差 DA，汇报有效样本量及整体 |DA| 均值。"},
    {"id": "T69", "module": "2-数据匹配与指标构建", "title": "个股12个月短期滚动窗口CAPM异常收益", "prompt": "基于 TRD_Mnth.csv，对每只股票使用过去 12 个月(t-12 至 t-1)滚动窗口估计 CAPM Beta 与当期异常收益 AR，汇报 2024 年平均 Beta 与平均 AR。"},
    {"id": "T70", "module": "2-数据匹配与指标构建", "title": "个股24个月滚动特质波动率指标构建", "prompt": "基于 TRD_Mnth.csv，对每只股票使用过去 24 个月(t-24 至 t-1)CAPM 回归残差的标准差作为当月特质波动率(IVOL)，汇报 2024 年 IVOL 的均值与中位数。"},
    {"id": "T71", "module": "2-数据匹配与指标构建", "title": "机器学习Lasso构建收益预测指标（严格防FL）", "prompt": "在 TRD_Mnth.csv 中以 Size_M、BM_M、LagRet1、MktRet 预测下月收益，严格按时间切分(2019-2022 训练，2023-2024 测试)，仅在训练集 fit StandardScaler，使用 Lasso(alpha=0.001) 预测并汇报测试集 RMSE 与非零系数特征数。"},
    {"id": "T72", "module": "2-数据匹配与指标构建", "title": "机器学习ElasticNet收益预测（严格防FL）", "prompt": "在 T71 相同严格防 FL 时间切分与标准化流程下，使用 ElasticNet(alpha=0.001, l1_ratio=0.5) 预测下月收益，汇报测试集 RMSE 与预测 IC。"},
    {"id": "T73", "module": "2-数据匹配与指标构建", "title": "时间序列5折交叉验证（TimeSeriesSplit防FL）", "prompt": "将 TRD_Mnth.csv 按交易月份升序排列后，使用 5 折 TimeSeriesSplit（每折内部先切分再标准化）评估 Ridge(alpha=1.0) 预测下月收益的平均样本外 RMSE。"},
    {"id": "T74", "module": "2-数据匹配与指标构建", "title": "机器学习按年切分构建TFP预测指标（防FL）", "prompt": "在合并企业面板中，以 2013-2021 年为训练集、2022-2024 年为测试集（仅在训练集 fit StandardScaler），用 GreenTech, Size, Lev, ROA, Soe, BoardSize, Top1 通过 Ridge(alpha=1.0) 预测 TFP，汇报测试集 R2 与 RMSE。"},

    # --- 模块 3 补充：T75-T84 ---
    {"id": "T75", "module": "3-OLS与面板模型", "title": "混合OLS与HC3异方差稳健标准误", "prompt": "对 TFP ~ GreenTech + Size + Lev + ROA + Soe 运行混合 OLS 并采用 HC3 异方差稳健标准误，汇报 GreenTech 的系数、HC3 稳健标准误与 t 值。"},
    {"id": "T76", "module": "3-OLS与面板模型", "title": "行业固定效应与年份固定效应OLS回归", "prompt": "在合并企业面板中运行包含行业固定效应(Indcd)和年份固定效应(Year)的 OLS 回归（控制 Size, Lev, ROA, Soe），汇报 GreenTech 系数、标准误与 R2。"},
    {"id": "T77", "module": "3-OLS与面板模型", "title": "省份固定效应与年份固定效应回归", "prompt": "在合并企业面板中控制省份固定效应(Province)与年份固定效应(Year)，回归 TFP ~ GreenTech + Size + Lev + ROA + Soe，汇报 GreenTech 系数与 p 值。"},
    {"id": "T78", "module": "3-OLS与面板模型", "title": "仅时间固定效应(Time FE)面板估计", "prompt": "在面板模型中仅控制年份固定效应（不控制公司个体效应），估计 TFP ~ GreenTech + Size + Lev + ROA + Soe，汇报 GreenTech 系数与组内 R2。"},
    {"id": "T79", "module": "3-OLS与面板模型", "title": "双向固定效应与公司+年份双维聚类标准误", "prompt": "在双向固定效应(TWFE)模型 TFP ~ GreenTech + Size + Lev + ROA 中采用公司和年份双维聚类稳健标准误，汇报 GreenTech 系数、双维聚类标准误与 p 值。"},
    {"id": "T80", "module": "3-OLS与面板模型", "title": "滞后一期GreenTech双向固定效应回归", "prompt": "为缓解反向因果，将核心解释变量替换为滞后一期 L1_GreenTech（按公司排序 shift(1)），在双向 FE（公司聚类）下估计对当期 TFP 的影响，汇报系数与 p 值。"},
    {"id": "T81", "module": "3-OLS与面板模型", "title": "产权性质调节效应交互项回归", "prompt": "在双向 FE 模型中加入交互项 GreenTech * Soe（控制 GreenTech, Size, Lev, ROA），采用公司聚类标准误，汇报交互项系数与 p 值，判断调节效应是否显著。"},
    {"id": "T82", "module": "3-OLS与面板模型", "title": "替换被解释变量稳健性（因变量为缩尾ROA）", "prompt": "将因变量替换为 1%/99% 双侧缩尾后的 ROA，在双向固定效应模型（控制 Size, Lev，公司聚类）下估计 GreenTech 对 ROA 的系数与 p 值。"},
    {"id": "T83", "module": "3-OLS与面板模型", "title": "剔除2020-2021年样本稳健性检验", "prompt": "剔除 2020 年与 2021 年样本后，重新估计双向固定效应模型 TFP ~ GreenTech + Size + Lev + ROA（公司聚类），汇报有效样本量与 GreenTech 系数。"},
    {"id": "T84", "module": "3-OLS与面板模型", "title": "分位数回归（q=0.25, 0.50, 0.75）", "prompt": "对 TFP ~ GreenTech + Size + Lev + ROA + Soe 运行 25%、50% 和 75% 分位数回归(QuantReg)，分别汇报三个分位点上 GreenTech 的估计系数。"},

    # --- 模块 4 补充：T85-T92 ---
    {"id": "T85", "module": "4-IV与DID", "title": "工具变量简化式回归（Reduced Form）", "prompt": "运行 IV 简化式回归：直接以 TFP 为因变量、IV_Distance 为解释变量，控制 Size, Lev, ROA, Soe 及年份虚拟变量（稳健标准误），汇报 IV_Distance 系数与 p 值。"},
    {"id": "T86", "module": "4-IV与DID", "title": "控制函数法（DWH）内生性检验", "prompt": "执行 Durbin-Wu-Hausman 控制函数内生性检验：先跑 IV 一阶段得到残差 v_hat，再将 v_hat 加入 TFP ~ GreenTech + Size + Lev + ROA + Soe + 年份效应 的 OLS 回归中，汇报 v_hat 的系数、t 值与 p 值，确认内生性。"},
    {"id": "T87", "module": "4-IV与DID", "title": "缩尾样本下2SLS稳健性估计", "prompt": "对 TFP、GreenTech、Size、Lev、ROA 做 1%/99% 双侧缩尾后，重新以 IV_Distance 为工具变量跑 2SLS（控制 Size, Lev, ROA, Soe 及年份效应），汇报 GreenTech 系数与一阶段 F 值。"},
    {"id": "T88", "module": "4-IV与DID", "title": "DID产权性质异质性分组估计", "prompt": "分别在国企(Soe=1)与非国企(Soe=0)子样本中运行基准双向固定效应 DID 模型（控制 Size, Lev, ROA，公司聚类），汇报两组的 did 系数与 p 值。"},
    {"id": "T89", "module": "4-IV与DID", "title": "DID政策时间提前假想安慰剂检验（2016年）", "prompt": "仅保留政策前 2013-2018 年样本，假设政策提前至 2016 年实施构造 fake_did = PolicyTreat * (Year>=2016)，在双向 FE 模型中估计 fake_did 系数与 p 值，检验是否不显著。"},
    {"id": "T90", "module": "4-IV与DID", "title": "DID控制行业×年份高维联合固定效应", "prompt": "在基准 DID 模型中同时控制公司固定效应与行业×年份(Indcd×Year)联合固定效应（控制 Size, Lev, ROA），汇报 did 系数与标准误。"},
    {"id": "T91", "module": "4-IV与DID", "title": "多期DID分批次处理效应对比（2018 vs 2020批次）", "prompt": "分别比较 2018 年受处理批次（仅保留 PolicyYear 为 2018 或 0 的企业）与 2020 年受处理批次（仅保留 PolicyYear 为 2020 或 0 的企业）在双向 FE 下的交错 DID 系数。"},
    {"id": "T92", "module": "4-IV与DID", "title": "DID纳入省级宏观控制变量稳健性", "prompt": "将 PROVINCE_PANEL.csv 中的人均 GDP(GDP_Per_Capita)和研发强度(RD_Ratio)按 Province+Year 匹配入企业面板作为额外控制变量，重新估计双向 FE 基准 DID 系数与 p 值。"},

    # --- 模块 5 补充：T93-T100 ---
    {"id": "T93", "module": "5-PSM与SC与SVAR", "title": "PSM使用Probit估计倾向得分并对比Logit", "prompt": "在 2018 年截面上使用 Probit 模型（协变量 Size, Lev, ROA, Soe, BoardSize, Top1）估计 PolicyTreat 的倾向得分，汇报 Probit 伪 R2 及与 Logit 倾向得分的 Pearson 相关系数。"},
    {"id": "T94", "module": "5-PSM与SC与SVAR", "title": "PSM 1:2近邻匹配与PSM-DID稳健性", "prompt": "基于 2018 年 Logit 倾向得分执行 1:2 有放回近邻匹配（卡尺 0.05），仅保留匹配成功企业对应的全时期面板重跑双向 FE DID，汇报匹配企业数与 PSM-DID 系数。"},
    {"id": "T95", "module": "5-PSM与SC与SVAR", "title": "PSM高斯核匹配估计平均处理效应ATT", "prompt": "基于 2018 年 Logit 倾向得分，使用带宽 h=0.06 的高斯核权重计算 2019-2024 年处理组相对于核加权对照组的平均 TFP 处理效应(ATT)。"},
    {"id": "T96", "module": "5-PSM与SC与SVAR", "title": "合成控制法SC空间安慰剂检验（江苏省伪处理）", "prompt": "在 PROVINCE_PANEL.csv 中剔除浙江省后，假设江苏省自 2018 年起受伪政策冲击，用 2012-2017 年其余 29 省市数据求最优凸权重，汇报江苏省事前 RMSPE 与 2018-2024 年伪 ATT。"},
    {"id": "T97", "module": "5-PSM与SC与SVAR", "title": "合成控制法SC时间安慰剂检验（浙江2015年提前）", "prompt": "在 PROVINCE_PANEL.csv 中仅使用 2012-2017 年数据，假设浙江省提前至 2015 年受政策冲击，用 2012-2014 年数据求最优凸权重，汇报 2015-2017 年伪 ATT 均值。"},
    {"id": "T98", "module": "5-PSM与SC与SVAR", "title": "SVAR子任务4：M2货币供给冲击对CPI脉冲响应", "prompt": "在 MACRO_SVAR_Q.csv 上按 Cholesky 排序 [GDP_Growth, CPI_Inflation, M2_Growth, Policy_Rate] 估计 SVAR(2)，汇报 M2_Growth 正向结构冲击对 CPI_Inflation 在第 1 期、第 4 期和第 8 期的正交脉冲响应数值。"},
    {"id": "T99", "module": "5-PSM与SC与SVAR", "title": "SVAR子任务5：改变Cholesky排序稳健性检验", "prompt": "将 SVAR(2) 的 Cholesky 排序调整为 [GDP_Growth, M2_Growth, CPI_Inflation, Policy_Rate]，重新计算 Policy_Rate 正向冲击对 GDP_Growth 第 1 期与第 4 期的正交脉冲响应，比较排序变化的影响。"},
    {"id": "T100", "module": "5-PSM与SC与SVAR", "title": "SVAR子任务6：CPI通胀预测误差方差分解(FEVD)", "prompt": "基于标准 Cholesky 排序 [GDP_Growth, CPI_Inflation, M2_Growth, Policy_Rate] 的 SVAR(2) 模型，计算对 CPI_Inflation 的方差分解，汇报第 1 期、第 4 期、第 8 期和第 12 期中自身冲击与 GDP_Growth 冲击的贡献比例。"}
]

all_100 = tasks_50 + tasks_51_100
assert len(all_100) == 100, f"期望 100 题，实际 {len(all_100)}"
(BENCH_DIR / "tasks_100.json").write_text(json.dumps(all_100, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"成功生成 100 题完整题库：{BENCH_DIR / 'tasks_100.json'}")
