"""
生成高度贴近 CSMAR 结构的仿真计量测试数据集
覆盖：
1. FS_Combas.csv      - 资产负债表（含合并报表 A / 母公司报表 B 陷阱与极端异常值）
2. FS_Comins.csv      - 利润表与现金流量表（支持修正琼斯模型盈余管理计算）
3. CG_CoInfo.csv      - 公司治理、行业、省份、内生解释变量、工具变量 IV 与 DID 政策冲击
4. TRD_Mnth.csv       - 个股月度收益率（支持个股滚动窗口 Abnormal Return 与 ML 防 FL 测试）
5. MACRO_SVAR_Q.csv   - 宏观季度时间序列（支持 SVAR 系数估计、脉冲响应、方差分解）
6. PROVINCE_PANEL.csv - 中国 31 省份面板数据（支持中国地图可视化与合成控制法 SC）
7. DATA_DICTIONARY.csv - 完整字段字典（用于自然语言变量检索测试）
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 2026
rng = np.random.default_rng(SEED)

OUT_DIR = Path(__file__).resolve().parent / "mock_csmar"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_corporate_panel():
    """生成 120 家上市公司 × 12 年（2013-2024）的 CSMAR 风格多表数据"""
    n_firms = 120
    years = list(range(2013, 2025))
    stkcds = [f"{i:06d}" for i in range(1, n_firms + 1)]
    industries = ["C39", "C26", "C35", "I65", "F52", "G54"]
    provinces = [
        "北京市", "上海市", "广东省", "江苏省", "浙江省", "山东省",
        "四川省", "湖北省", "湖南省", "福建省", "安徽省", "河南省",
    ]

    # 公司固定异质性（用于面板 FE vs RE 的 Hausman 检验显著性）
    firm_alpha = rng.normal(0, 0.8, size=n_firms)
    firm_ind = rng.choice(industries, size=n_firms)
    firm_prov = rng.choice(provinces, size=n_firms)
    firm_soe = rng.binomial(1, 0.35, size=n_firms)
    # 政策试点组：前 40 家为处理组（2019 年实施政策），其中也支持多期交错 DID
    firm_treat = np.array([1 if i < 40 else 0 for i in range(n_firms)])
    firm_policy_year = np.array(
        [2018 if i < 20 else (2020 if i < 40 else 0) for i in range(n_firms)]
    )
    # 外生工具变量：到最近金融中心距离（km），与公司固定特征相关度低，强驱动 GreenTech
    firm_iv_dist = rng.uniform(10, 800, size=n_firms)

    bas_rows = []
    ins_rows = []
    cg_rows = []

    for idx, stk in enumerate(stkcds):
        base_asset = np.exp(rng.normal(22.0, 1.1))  # 约数十亿量级（单位：元）
        prev_asset = base_asset
        prev_rev = base_asset * rng.uniform(0.45, 0.85)
        prev_rec = prev_rev * rng.uniform(0.08, 0.22)

        for y in years:
            accper = f"{y}-12-31"
            growth = rng.normal(0.08, 0.14)
            asset = max(prev_asset * (1 + growth), 1e7)
            lev = np.clip(0.42 + 0.08 * firm_soe[idx] - 0.03 * firm_alpha[idx] + rng.normal(0, 0.12), 0.05, 0.92)
            liab = asset * lev
            cur_asset = asset * rng.uniform(0.35, 0.65)
            cur_liab = liab * rng.uniform(0.45, 0.85)
            ppe = asset * rng.uniform(0.15, 0.45)
            cash = cur_asset * rng.uniform(0.15, 0.40)

            rev = max(prev_rev * (1 + growth + rng.normal(0, 0.10)), 5e6)
            rec = rev * rng.uniform(0.08, 0.22)

            # 内生误差项 u_it（同时影响 GreenTech 与 TFP/ROA）
            u_endog = rng.normal(0, 0.5)
            # 政策冲击
            post_2019 = 1 if y >= 2019 else 0
            did_term = firm_treat[idx] * post_2019
            staggered_did = 1 if (firm_policy_year[idx] > 0 and y >= firm_policy_year[idx]) else 0

            # 核心解释变量 GreenTech（受 IV 距离负向显著影响 + 内生误差 + 公司固定效应）
            green_tech = (
                2.5
                - 0.004 * firm_iv_dist[idx]
                + 0.45 * firm_alpha[idx]
                + 0.35 * did_term
                + 0.70 * u_endog
                + rng.normal(0, 0.35)
            )

            # 全要素生产率 TFP（真实因果效应：GreenTech 系数=0.40，DID 系数=0.28）
            board_size = int(np.clip(rng.normal(9, 2), 5, 15))
            indep_ratio = round(float(np.clip(rng.normal(0.38, 0.06), 0.25, 0.60)), 4)
            top1 = round(float(np.clip(rng.normal(0.34, 0.14), 0.08, 0.78)), 4)

            tfp = (
                6.0
                + 0.40 * green_tech
                + 0.28 * did_term
                + 0.20 * staggered_did
                + 0.15 * np.log(asset / 1e8)
                - 0.60 * lev
                + 0.55 * firm_alpha[idx]  # 与 GreenTech 高度相关 -> Hausman 应选 FE
                + 0.50 * u_endog          # 内生性来源 -> OLS 有偏，IV 2SLS 无偏
                + rng.normal(0, 0.35)
            )

            # 净利润与经营现金流（支持修正琼斯模型：TA = NI - CFO）
            roa = np.clip(0.045 + 0.012 * (tfp - 6.0) - 0.04 * lev + rng.normal(0, 0.03), -0.35, 0.35)
            net_income = asset * roa
            # 真实正常应计 + 操控性应计 DA
            delta_rev = rev - prev_rev
            delta_rec = rec - prev_rec
            normal_ta = 0.02 * prev_asset + 0.08 * (delta_rev - delta_rec) - 0.06 * ppe
            da_noise = rng.normal(0, 0.04 * prev_asset)
            total_accruals = normal_ta + da_noise
            cfo = net_income - total_accruals

            # 故意在 0.8% 的样本中注入极端异常值，测试缩尾与异常核验
            if rng.random() < 0.008:
                net_income *= 15.0

            # 写入合并报表（Typrep='A'）
            bas_rows.append({
                "Stkcd": stk,
                "Accper": accper,
                "Typrep": "A",
                "A001000000": round(asset, 2),
                "A002000000": round(liab, 2),
                "A001100000": round(cur_asset, 2),
                "A002100000": round(cur_liab, 2),
                "A001212000": round(ppe, 2),
                "A001111000": round(rec, 2),
                "A001101000": round(cash, 2),
            })
            ins_rows.append({
                "Stkcd": stk,
                "Accper": accper,
                "Typrep": "A",
                "B001101000": round(rev, 2),
                "B002000000": round(net_income, 2),
                "C001000000": round(cfo, 2),
            })

            # 故意为 35% 的记录额外写入母公司报表（Typrep='B'），测试 Merge 防笛卡尔积
            if rng.random() < 0.35:
                bas_rows.append({
                    "Stkcd": stk,
                    "Accper": accper,
                    "Typrep": "B",
                    "A001000000": round(asset * 0.68, 2),
                    "A002000000": round(liab * 0.62, 2),
                    "A001100000": round(cur_asset * 0.65, 2),
                    "A002100000": round(cur_liab * 0.60, 2),
                    "A001212000": round(ppe * 0.55, 2),
                    "A001111000": round(rec * 0.50, 2),
                    "A001101000": round(cash * 0.70, 2),
                })
                ins_rows.append({
                    "Stkcd": stk,
                    "Accper": accper,
                    "Typrep": "B",
                    "B001101000": round(rev * 0.60, 2),
                    "B002000000": round(net_income * 0.72, 2),
                    "C001000000": round(cfo * 0.65, 2),
                })

            cg_rows.append({
                "Stkcd": stk,
                "Year": y,
                "Indcd": firm_ind[idx],
                "Province": firm_prov[idx],
                "Soe": int(firm_soe[idx]),
                "BoardSize": board_size,
                "IndepRatio": indep_ratio,
                "Top1": top1,
                "PolicyTreat": int(firm_treat[idx]),
                "PolicyPost": post_2019,
                "PolicyYear": int(firm_policy_year[idx]),
                "IV_Distance": round(float(firm_iv_dist[idx]), 2),
                "GreenTech": round(float(green_tech), 4),
                "TFP": round(float(tfp), 4),
            })

            prev_asset = asset
            prev_rev = rev
            prev_rec = rec

    df_bas = pd.DataFrame(bas_rows)
    df_ins = pd.DataFrame(ins_rows)
    df_cg = pd.DataFrame(cg_rows)

    # 注入约 2% 的随机缺失值（贴近真实 CSMAR）
    for col in ["A001111000", "A001212000"]:
        mask = rng.random(len(df_bas)) < 0.02
        df_bas.loc[mask, col] = np.nan

    df_bas.to_csv(OUT_DIR / "FS_Combas.csv", index=False, encoding="utf-8-sig")
    df_ins.to_csv(OUT_DIR / "FS_Comins.csv", index=False, encoding="utf-8-sig")
    df_cg.to_csv(OUT_DIR / "CG_CoInfo.csv", index=False, encoding="utf-8-sig")
    return len(df_bas), len(df_ins), len(df_cg)


def generate_monthly_stock_data():
    """生成 40 只股票 × 72 个月（2019-01 至 2024-12）月度行情，用于滚动窗口异常收益与 ML 防 FL"""
    stkcds = [f"{i:06d}" for i in range(1, 41)]
    months = pd.period_range("2019-01", "2024-12", freq="M").strftime("%Y-%m").tolist()
    n_m = len(months)

    mkt_ret = rng.normal(0.008, 0.045, size=n_m)
    rows = []
    for stk in stkcds:
        alpha_i = rng.normal(0.001, 0.004)
        beta_i = rng.uniform(0.6, 1.5)
        log_size = rng.normal(22.5, 1.0)
        bm = rng.uniform(0.3, 1.4)
        prev_ret = 0.0
        for t, m in enumerate(months):
            log_size += rng.normal(0.005, 0.04)
            bm = float(np.clip(bm + rng.normal(0, 0.05), 0.1, 3.0))
            # 真实收益受市场因子、账面市值比与轻度反转效应驱动
            ret = alpha_i + beta_i * mkt_ret[t] + 0.006 * bm - 0.08 * prev_ret + rng.normal(0, 0.055)
            rows.append({
                "Stkcd": stk,
                "Trdmnt": m,
                "Mretwd": round(float(ret), 6),
                "MktRet": round(float(mkt_ret[t]), 6),
                "Size_M": round(float(log_size), 4),
                "BM_M": round(bm, 4),
                "LagRet1": round(float(prev_ret), 6),
            })
            prev_ret = ret

    df_mnth = pd.DataFrame(rows)
    df_mnth.to_csv(OUT_DIR / "TRD_Mnth.csv", index=False, encoding="utf-8-sig")
    return len(df_mnth)


def generate_macro_svar_data():
    """生成 120 期（1996Q1-2025Q4）平稳宏观季度数据，支持 SVAR 各项拆分任务"""
    quarters = pd.period_range("1996Q1", periods=120, freq="Q").astype(str).tolist()
    n = len(quarters)
    # 4 变量向量：[GDP_Growth, CPI_Inflation, M2_Growth, Policy_Rate]
    y = np.zeros((n, 4))
    y[0] = [7.5, 2.2, 13.0, 3.5]
    y[1] = [7.4, 2.3, 12.8, 3.4]

    # 稳定 VAR(2) 系数矩阵
    A1 = np.array([
        [0.62, -0.10, 0.12, -0.18],
        [0.14, 0.58, 0.10, -0.08],
        [-0.08, -0.12, 0.65, -0.22],
        [0.10, 0.18, 0.05, 0.68],
    ])
    A2 = np.array([
        [0.12, -0.04, 0.05, -0.06],
        [0.04, 0.10, 0.03, -0.02],
        [-0.02, -0.03, 0.10, -0.05],
        [0.02, 0.05, 0.01, 0.10],
    ])
    c = np.array([1.2, 0.35, 2.8, 0.45])
    # 同期结构冲击下三角矩阵 B（Cholesky 排序：GDP -> CPI -> M2 -> Policy_Rate）
    B = np.array([
        [0.65, 0.00, 0.00, 0.00],
        [0.18, 0.45, 0.00, 0.00],
        [0.12, -0.10, 0.85, 0.00],
        [0.08, 0.15, -0.12, 0.30],
    ])

    for t in range(2, n):
        eps = rng.normal(0, 1, size=4)
        y[t] = c + A1 @ y[t - 1] + A2 @ y[t - 2] + B @ eps

    df_svar = pd.DataFrame({
        "Quarter": quarters,
        "GDP_Growth": np.round(y[:, 0], 4),
        "CPI_Inflation": np.round(y[:, 1], 4),
        "M2_Growth": np.round(y[:, 2], 4),
        "Policy_Rate": np.round(y[:, 3], 4),
    })
    df_svar.to_csv(OUT_DIR / "MACRO_SVAR_Q.csv", index=False, encoding="utf-8-sig")
    return len(df_svar)


def generate_province_panel():
    """生成中国 31 省市自治区 2012-2024 年面板数据，支持中国地图可视化与合成控制法 SC"""
    provinces = [
        "北京市", "天津市", "河北省", "山西省", "内蒙古自治区", "辽宁省", "吉林省",
        "黑龙江省", "上海市", "江苏省", "浙江省", "安徽省", "福建省", "江西省",
        "山东省", "河南省", "湖北省", "湖南省", "广东省", "广西壮族自治区", "海南省",
        "重庆市", "四川省", "贵州省", "云南省", "西藏自治区", "陕西省", "甘肃省",
        "青海省", "宁夏回族自治区", "新疆维吾尔自治区",
    ]
    years = list(range(2012, 2025))
    # 构造 2 个共同因子，使浙江省（2018 年起实施数字经济政策）在事前可以被其他省份线性合成
    factor1 = np.linspace(1.0, 2.2, len(years)) + rng.normal(0, 0.05, len(years))
    factor2 = np.sin(np.linspace(0, 3.0, len(years))) * 0.4

    rows = []
    for p in provinces:
        load1 = rng.uniform(0.6, 1.6)
        load2 = rng.uniform(-0.5, 0.8)
        base_gdp = rng.uniform(3.5, 11.0)
        if p in ["北京市", "上海市", "江苏省", "浙江省", "广东省"]:
            base_gdp += 4.5
            load1 += 0.3

        for t_idx, y in enumerate(years):
            # 浙江省在 2018 年起获得显著正向数字经济政策冲击（用于合成控制法 SC）
            sc_effect = 1.35 * (y - 2017) * 0.25 if (p == "浙江省" and y >= 2018) else 0.0
            gdp_pc = base_gdp + 1.8 * load1 * factor1[t_idx] + 0.5 * load2 * factor2[t_idx] + sc_effect + rng.normal(0, 0.15)
            digital_idx = 30.0 + 18.0 * load1 * factor1[t_idx] + sc_effect * 6.0 + rng.normal(0, 1.5)
            carbon_int = max(0.35, 2.4 - 0.35 * load1 * factor1[t_idx] - sc_effect * 0.08 + rng.normal(0, 0.08))
            rd_ratio = np.clip(0.8 + 0.7 * load1 * factor1[t_idx] + rng.normal(0, 0.15), 0.3, 6.5)

            rows.append({
                "Province": p,
                "Year": y,
                "GDP_Per_Capita": round(float(gdp_pc), 4),     # 万元
                "Digital_Index": round(float(digital_idx), 4), # 0-100 指数
                "Carbon_Intensity": round(float(carbon_int), 4),
                "RD_Ratio": round(float(rd_ratio), 4),         # R&D 占 GDP 比重 (%)
                "SC_Treated": 1 if p == "浙江省" else 0,
            })

    df_prov = pd.DataFrame(rows)
    df_prov.to_csv(OUT_DIR / "PROVINCE_PANEL.csv", index=False, encoding="utf-8-sig")
    return len(df_prov)


def generate_data_dictionary():
    """生成 CSMAR 风格字段字典，用于测试 Agent 按自然语言查找变量"""
    records = [
        ("FS_Combas.csv", "Stkcd", "证券代码", "文本", "6位上市公司代码，主连接键之一"),
        ("FS_Combas.csv", "Accper", "会计截止日期", "YYYY-MM-DD", "年报为 YYYY-12-31"),
        ("FS_Combas.csv", "Typrep", "报表类型", "A/B", "重要：A=合并报表，B=母公司报表；实证分析默认仅保留 A，否则 Merge 会重复膨胀"),
        ("FS_Combas.csv", "A001000000", "资产总计", "元", "总资产"),
        ("FS_Combas.csv", "A002000000", "负债合计", "元", "总负债，资产负债率 Lev = A002000000 / A001000000"),
        ("FS_Combas.csv", "A001100000", "流动资产合计", "元", "流动资产"),
        ("FS_Combas.csv", "A002100000", "流动负债合计", "元", "流动负债"),
        ("FS_Combas.csv", "A001212000", "固定资产净额", "元", "PPE，修正琼斯模型核心变量之一"),
        ("FS_Combas.csv", "A001111000", "应收账款净额", "元", "REC，修正琼斯模型核心变量之一"),
        ("FS_Combas.csv", "A001101000", "货币资金", "元", "现金及现金等价物"),
        ("FS_Comins.csv", "Stkcd", "证券代码", "文本", "6位上市公司代码"),
        ("FS_Comins.csv", "Accper", "会计截止日期", "YYYY-MM-DD", "年报为 YYYY-12-31"),
        ("FS_Comins.csv", "Typrep", "报表类型", "A/B", "重要：A=合并报表，B=母公司报表；默认仅保留 A"),
        ("FS_Comins.csv", "B001101000", "营业收入", "元", "REV"),
        ("FS_Comins.csv", "B002000000", "净利润", "元", "NI，ROA = B002000000 / A001000000"),
        ("FS_Comins.csv", "C001000000", "经营活动产生的现金流量净额", "元", "CFO，总应计 TA = B002000000 - C001000000"),
        ("CG_CoInfo.csv", "Stkcd", "证券代码", "文本", "6位上市公司代码"),
        ("CG_CoInfo.csv", "Year", "年份", "整型", "会计年度 2013-2024"),
        ("CG_CoInfo.csv", "Indcd", "行业代码", "文本", "证监会二级行业代码"),
        ("CG_CoInfo.csv", "Province", "注册省份", "文本", "省级行政区名称"),
        ("CG_CoInfo.csv", "Soe", "是否国有企业", "0/1", "1=国企，0=非国企"),
        ("CG_CoInfo.csv", "BoardSize", "董事会规模", "人", "董事会人数"),
        ("CG_CoInfo.csv", "IndepRatio", "独立董事比例", "小数", "独董占董事会比例"),
        ("CG_CoInfo.csv", "Top1", "第一大股东持股比例", "小数", "股权集中度"),
        ("CG_CoInfo.csv", "PolicyTreat", "政策处理组虚拟变量", "0/1", "1=试点企业，0=对照组企业"),
        ("CG_CoInfo.csv", "PolicyPost", "政策时间虚拟变量", "0/1", "2019年及以后为1，之前为0"),
        ("CG_CoInfo.csv", "PolicyYear", "交错政策实施年份", "整型", "多期 DID 处理年份，0 表示从未受处理"),
        ("CG_CoInfo.csv", "IV_Distance", "到最近金融中心距离", "公里", "GreenTech 的外生工具变量"),
        ("CG_CoInfo.csv", "GreenTech", "绿色技术创新水平", "指数", "核心解释变量（存在内生性）"),
        ("CG_CoInfo.csv", "TFP", "全要素生产率", "对数值", "核心被解释变量"),
        ("TRD_Mnth.csv", "Stkcd", "证券代码", "文本", "6位上市公司代码"),
        ("TRD_Mnth.csv", "Trdmnt", "交易月份", "YYYY-MM", "2019-01 至 2024-12"),
        ("TRD_Mnth.csv", "Mretwd", "考虑现金红利再投资的月个股回报率", "小数", "月度收益率"),
        ("TRD_Mnth.csv", "MktRet", "月度市场回报率", "小数", "CAPM 市场因子"),
        ("TRD_Mnth.csv", "Size_M", "对数市值", "对数值", "月度规模因子"),
        ("TRD_Mnth.csv", "BM_M", "账面市值比", "比率", "价值因子"),
        ("TRD_Mnth.csv", "LagRet1", "滞后一期月收益率", "小数", "反转/动量特征"),
        ("MACRO_SVAR_Q.csv", "Quarter", "季度", "YYYYQn", "1996Q1-2025Q4"),
        ("MACRO_SVAR_Q.csv", "GDP_Growth", "实际GDP同比增长率", "%", "宏观产出增长"),
        ("MACRO_SVAR_Q.csv", "CPI_Inflation", "CPI同比通胀率", "%", "价格水平变动"),
        ("MACRO_SVAR_Q.csv", "M2_Growth", "广义货币M2同比增长率", "%", "货币供给增速"),
        ("MACRO_SVAR_Q.csv", "Policy_Rate", "政策基准利率", "%", "货币政策工具利率"),
        ("PROVINCE_PANEL.csv", "Province", "省级行政区", "文本", "中国31省市自治区全称"),
        ("PROVINCE_PANEL.csv", "Year", "年份", "整型", "2012-2024"),
        ("PROVINCE_PANEL.csv", "GDP_Per_Capita", "人均GDP", "万元", "地区经济发展水平"),
        ("PROVINCE_PANEL.csv", "Digital_Index", "数字经济发展指数", "0-100", "浙江省自2018年起受政策正向冲击"),
        ("PROVINCE_PANEL.csv", "Carbon_Intensity", "碳排放强度", "吨/万元", "单位GDP碳排放"),
        ("PROVINCE_PANEL.csv", "RD_Ratio", "研发投入强度", "%", "R&D占GDP比重"),
        ("PROVINCE_PANEL.csv", "SC_Treated", "合成控制处理组标识", "0/1", "1=浙江省，0=其他30省市"),
    ]
    df_dict = pd.DataFrame(records, columns=["Table", "Column", "CN_Name", "Unit", "Notes"])
    df_dict.to_csv(OUT_DIR / "DATA_DICTIONARY.csv", index=False, encoding="utf-8-sig")
    return len(df_dict)


def main():
    n_bas, n_ins, n_cg = generate_corporate_panel()
    n_mnth = generate_monthly_stock_data()
    n_svar = generate_macro_svar_data()
    n_prov = generate_province_panel()
    n_dict = generate_data_dictionary()
    print(f"仿真数据集生成完毕，输出目录：{OUT_DIR}")
    print(f"  - FS_Combas.csv      : {n_bas} 行")
    print(f"  - FS_Comins.csv      : {n_ins} 行")
    print(f"  - CG_CoInfo.csv      : {n_cg} 行")
    print(f"  - TRD_Mnth.csv       : {n_mnth} 行")
    print(f"  - MACRO_SVAR_Q.csv   : {n_svar} 行")
    print(f"  - PROVINCE_PANEL.csv : {n_prov} 行")
    print(f"  - DATA_DICTIONARY.csv: {n_dict} 条字段说明")


if __name__ == "__main__":
    main()
