# 数据来源和完整历史回放

[English](data-and-replay.en.md) · **简体中文**

本仓库的回测截止 2026-11-30。结果依赖冻结的输入日期和文件内容。列出的渠道可用于核对数据口径。提供商可能修订历史，今天重新下载的文件可能和当时快照不同。

| 市场数据 | 来源与用途 |
| --- | --- |
| 标普价格、总回报收盘 | [标普 500 指数](https://www.spglobal.com/spdji/en/indices/equity/sp-500/)，经 [Yahoo 价格历史](https://finance.yahoo.com/quote/%5EGSPC/history/) 与 [Yahoo 总回报历史](https://finance.yahoo.com/quote/%5ESP500TR/history/) 获取 |
| 历史价格对账 | [CRAN gt S&P 500 历史](https://gt.rstudio.com/reference/sp500.html)和 [FRED SP500](https://fred.stlouisfed.org/series/SP500) |
| 早期估算分红和独立对账 | [Robert Shiller 月度数据](https://shillerdata.com/)与 [NYU Damodaran 年度总回报](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.htm) |
| 现金代理 | [FRED DTB3](https://fred.stlouisfed.org/series/DTB3)与 [FRED DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) |
| 信用利差 | Moody’s 经 FRED 发布的 [AAA](https://fred.stlouisfed.org/series/AAA)、[BAA](https://fred.stlouisfed.org/series/BAA)、[DAAA](https://fred.stlouisfed.org/series/DAAA)、[DBAA](https://fred.stlouisfed.org/series/DBAA) |
| 波动率和较晚市场数据 | [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS)、[Cboe VIX](https://www.cboe.com/tradable_products/vix/)以及上一轮冻结的行业 ETF 和经济数据输入 |
| 1957 年前状态估计 | [Kenneth R. French 数据库](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html)的日频宽基数据 |

FRED 的信用数据页面列有 Moody’s 再分发限制。任何外部快照请按各数据提供方条款使用。Git 忽略这些本地文件、输入目录和由回测生成的日级结果。

## 使用原始研究快照

如果已有上一轮的本地研究目录，或已将原始研究包解压，可在仓库根目录用以下命令导入。导入器只读取清单中的输入，先验证 SHA-256，再写入 Git 忽略的本地路径。旧数据包中的策略 Python 源代码已单独整理到 `reference/`。

```sh
python3.12 -m pip install -r requirements.txt
python3.12 -B prepare_inputs.py --from-study /path/to/local/inception-study
python3.12 -B dataset.py
python3.12 -B backtest.py
python3.12 -B monthly_credit.py
python3.12 -B verify_external.py
python3.12 -B thresholds/threshold_study.py
python3.12 -B verify_publication.py --compare-replay
```

如已合法持有匹配的单独快照，也可按 `input_hashes.txt` 和 `monthly_credit_freeze.sha256` 中的输入路径放置。`results/launch_daily_ledger.csv` 会由 `backtest.py` 生成。主脚本校验输入文件，独立核验脚本再读取生成的日账本复算成交费用与净值。阈值试验将主场景和压力场景的 CSV 写入 `thresholds/`。`published_results/` 是仓库随附的冻结汇总结果。
