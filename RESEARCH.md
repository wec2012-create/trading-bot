# Strategy research: about 10% CAGR with max drawdown under 20%

Date: 2026-12-10. Scope: daily OHLCV from Databento (US ETFs on NYSE Arca / Nasdaq, or CME futures on GLBX.MDP3), 2018 to present.
This is not investment advice. Every figure below is a published backtest or a third-party estimate, not a forecast.

## TL;DR

- **The baseline is sound on risk, but it probably cannot reach the return target.** It uses a 200-day SMA filter on six assets, inverse-volatility weights, and SHY as cash. Faber's GTAA, its closest published relative, returned about 6% CAGR out of sample, with a max drawdown near 12% (Concretum, through March 2025). Inverse-volatility weighting also tilts the portfolio toward bonds and gold, which lowers returns further.
- **2022 is the key stress test.** Allocate Smartly's composite of 72 TAA strategies had a -12.1% drawdown in 2022, against -7.1% in 2007-08. The cause was the defensive asset, not the timing: strategies that moved blindly into Treasuries lost about -17.3%, while those that momentum-filtered their bonds and fell back to T-bills lost about -8.0%. The design rule that follows is to **momentum-filter every defensive asset and use BIL (T-bills) as the final cash fallback, not SHY or AGG.**
- **Recommendation: Trend-filtered relative momentum ("GTAA Aggressive-6 style").** Hold the top 6 of 12 ETFs by 1/3/6/12-month momentum. Any pick below its 10-month SMA goes to BIL. The rules are Faber's published ones, with few parameters.
- **Runner-up: Keller's Bold Asset Allocation (BAA), Balanced version.** It has the best reported numbers (14.6% CAGR, -8.7% max drawdown, 1970-2022) and was built to handle 2022, but Allocate Smartly flags "a larger than usual helping of overfitting," and it returned only 7.8% CAGR over its last 10 years.
- **Be realistic.** Most ETF TAA strategies that were published at 10% or more and then tracked out of sample have delivered roughly 6-8% CAGR since publication. Treat 10% as a stretch goal, and treat the 20% drawdown limit as the binding constraint.

## Critical data caveat (affects every candidate)

The existing `fetch.py` downloads **unadjusted** prices; dividends are optional through `data/dividends.csv`. Momentum rules that compare bond ETFs or BIL on price alone are biased:

- TLT, IEF, LQD and HYG distribute roughly 3-6% a year. Price-only momentum understates them, so the strategy will hold them too rarely.
- BIL's price is close to flat, because its yield is paid as distributions. Any rule like "assets ranking below BIL go to cash" is meaningless on price-only data.

**Build a total-return series for every ETF before computing signals.** Supply complete dividend data, or use a corporate-actions/adjustment source. Signals have to come from total-return series; fills can still use raw prices.

The warm-up period also matters. A 12-month lookback, or a 10-month SMA, means the first real signal arrives around mid-2019. Out of a 2018 start that leaves about 6.5 years, so the backtest contains only one real bear market for each asset class (2020 and 2022). That is far too short to select between strategies statistically. It is enough to sanity-check a published strategy, but **not** enough to optimise parameters on.

## Comparison table

The figures are as reported by each source, so sample periods and cost assumptions differ and the rows are not strictly comparable. "n/r" means not reported in the text I could access.

| # | Candidate | Reported CAGR | Reported MaxDD | Sharpe | Sample | After publication / 2022 | Free params (approx.) | Overfit risk | Turnover | Databento-testable |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **Baseline**: 200d SMA on SPY/EFA/IEF/TLT/GLD/VNQ, inverse-vol, SHY cash | No published source for this exact mix. GTAA-5 analog: about 10.5% (1973-2012) | GTAA-5: about -9.5% | GTAA-5: about 0.6-0.8 | 1973-2012 (Faber) | OOS through Mar 2025: **6.05% CAGR, Sharpe 0.68, MaxDD -11.7%** (monthly data). In 2022 the bond trend filter moves IEF/TLT to SHY, but SHY itself fell about 4% | 3-4 (SMA length, vol window, 35% cap, universe) | Low | Low (about 1 switch per asset per year is typical for a 10-month SMA; my estimate) | Yes (all on Arca) |
| 1 | **Faber GTAA base (GTAA-5 / 13)** | 10.5% vs 9.9% buy-and-hold (5-asset, 1973-2012) | about -9.4% | about 0.6 (blog summary of the 2013 paper) | 1973-2012 | Same Concretum OOS: 6.05% / -11.7%. The Cambria GTAA ETF lagged its benchmarks for years after launch | 2 (SMA 10 months, universe) | Very low | Low | Yes |
| 2 | **Faber GTAA Aggressive (Agg-3 / Agg-6)**: top N by average 1/3/6/12-month return, 10-month SMA filter | Paper figures not verified. Allocate Smartly's ETF-proxy replication came in **2.6% (Agg-3) and 3.7% (Agg-6) a year below the paper**, even at zero costs | n/r in text (charts only) | Agg-3 and Agg-6 Sharpe "similar"; Agg-3 more volatile | 1981-2016 (Allocate Smartly) | The SMA filter acts in about 5% of months (Agg-3) and about 20% (Agg-6). Agg-3 can go all-equity | 3 (N, lookback set, SMA) | Low-moderate | Moderate (monthly full rebalance) | Yes |
| 3 | **Antonacci GEM (dual momentum)**: SPY vs ACWX vs T-bills on 12-month momentum, AGG as fallback | 17.4% avg annual (1974-2013, as reported) | n/r. Worst 1-year real loss about -33% (one analysis) | n/r | 1974-2013 | OOS results "migrated toward the median" of 1,226 variants (Investresolve). Whipsawed in 2020. **Falls back to AGG without a momentum filter**, which is exactly the failure mode of 2022 | 2-3 (12-month lookback, assets) | Moderate: high sensitivity to the specification and timing luck from holding one asset | Low (a few switches a year), but all-in single positions | Yes (SPY, EFA/ACWX, AGG, BIL) |
| 4 | **Keller VAA-G4**: 13612W momentum, all-in on the top asset, breadth B=1 | Paper: OOS CAGR >10% | Paper: generally better than -15%. Allocate Smartly: **-16.1%** | Allocate Smartly: **1.10** (1971 onward) | In-sample 1971-1993, OOS 1994-2016 | Out of the market about 60%+ of months. The defensive pick (LQD/IEF/SHY) has no sign test. Allocate Smartly: "especially susceptible" to timing luck, and AGG as a canary "smelled like potential overfitting" | 4-5 (weights 12/4/2/1, T, B, two universes) | Moderate-high | **High** | Yes |
| 5 | **Keller DAA (canary VWO + BND)** | Higher CAGR than VAA in 3 of 4 universes | **Larger MaxDD than VAA in all 4** | n/r | OOS 1994-2018 | Lower cash fraction and turnover than VAA. The canary was selected on 1926-1970 data | 5-6 (canary, B, T, universes) | Moderate-high | Moderate-high | Yes |
| 6 | **Keller BAA Balanced (G12, top 6 / defensive top 3, BIL floor)** | **14.6%** (last 10 years: **7.8%**) | **-8.7%** | n/r (Calmar about 1.7) | Dec 1970 - Jun 2022, 0.1% one-way costs | Published mid-2022. TuringTrader: gains concentrated in 2008 and **2022**. The momentum-filtered defensive set with a BIL floor is the right design for 2022. Allocate Smartly warns of "a larger than usual helping of overfitting" | 7+ (canary set, two momentum definitions, two universes, two top-N values, BIL rule) | **High** | **472%/year** | Yes (all Arca/Nasdaq ETFs; BIL needs total return) |
| 6b | **Keller BAA Aggressive (top 1 of QQQ/EEM/EFA/AGG)** | Paper claims ≥20%. Forum citation: 19.5% | Paper: ≤15% (monthly). Forum: -14.5% | n/r | 1970-2022 | All-in on one risk asset, and "incredibly tax inefficient" (Allocate Smartly) | 7+ | Very high | High | Yes |
| 7 | **Time-series momentum on futures** (Hurst/Ooi/Pedersen) | Positive in every decade since 1880, **net of 2/20 fees** | Up to about -25% over extended periods | about 0.4 per market; higher diversified | 1880-2016 | SG Trend Index **+27.3% in 2022 (record)**, then **-20.4% from May 2024 to May 2025** (second-worst since 2000). Has had 16 drawdowns >10% since 2000 | 2-3 per market (lookback, vol target), plus universe | Low (the most replicated anomaly) | Moderate, plus rolls | Yes (GLBX.MDP3 continuous contracts). **But** a diversified micro-futures book needs roughly $100k+ and roll logic, and on its own it does not meet MaxDD <20% |
| 8 | **Volatility-targeted SPY** | Not a stand-alone published strategy | Reduces tail risk and MaxDD for risk assets | US equities: **0.40 → 0.48-0.51** | 1926 onward (Harvey et al. 2018) | 2022 was a slow grind with moderate volatility, so a 10-12% vol target cuts exposure only partly. A 2022-like path can still produce a drawdown in the high teens. CAGR at 10% vol is roughly 6-8% (my estimate, not from the source) | 2 (vol window, target) | Low | Moderate (frequent small rebalances) | Yes (SPY, BIL) |
| 9 | **Risk parity with trend overlay** | Clare et al. 2013: trend plus risk parity beat each alone (UK study) | Quantpedia ETF "CTA proxy" with risk-contribution weights: **-31.55%** MaxDD at 6.8% vol | Quantpedia trend: 1.06 | Various | Plain risk parity (RPAR) **fell about 32% in 2022**. A trend overlay helps, but heavy bond weight is the core 2022 problem. Unlevered risk parity struggles to reach 10% | 3-5 | Moderate | Moderate | Yes (ETFs); leverage via futures is optional |

## Analysis of each candidate

1. **Baseline / GTAA base.** This is the most robust family. Its trend filter on bonds did de-risk in 2022, since TLT and IEF sat below their SMAs for most of the year. But it parks money in SHY (down about 4% in 2022 on total return), and out-of-sample CAGR is about 6%. Inverse-volatility weighting gives the most weight to the low-return assets. **It meets the drawdown limit but not the return target.**
2. **GTAA Aggressive.** Adds relative momentum (top N) to the trend filter. This is the simplest published way to raise returns above GTAA base while keeping the per-asset SMA, which is what protected the strategy in 2008 and 2022. The main risks are concentration and timing luck. Allocate Smartly's replication shows the paper overstated returns by about 3 points a year, so expect paper-minus-3.
3. **GEM.** A single position and a bond fallback with no filter. That fallback is exactly what failed in 2022, and the 1,226-variant study shows its edge is not separable from neighbouring specifications. **Rejected.**
4. **VAA / DAA.** Strong reported ratios, but high turnover, a single-asset or crash-to-cash design that is sensitive to timing luck, and a defensive pick with no sign test in VAA. DAA trades lower turnover for larger drawdowns. They are superseded by BAA.
5. **BAA.** Keller's own successor to VAA and DAA, and the only Keller model whose defensive sleeve has a BIL floor, the fix that 2022 called for. The reported numbers are excellent. The concerns are its post-2012 CAGR of 7.8%, 472% turnover, and explicit overfitting warnings. It is a good candidate for a runner-up or a 50/50 blend, not for blind trust.
6. **Futures TSMOM.** It has the best academic pedigree and the best 2022 result, but its 10-20% drawdowns are routine (-20% in 2024-25), its returns come in long lumpy cycles, and the capital and roll engineering are heavy for a retail bot. It works better as a diversifier sleeve than as the core.
7. **Vol-targeted SPY.** Real but modest Sharpe gains on one asset. No diversification and no bond-crash protection beyond cutting exposure. It is better as an overlay, for example scaling the whole portfolio to a 10% volatility ceiling, than as a stand-alone strategy.
8. **Risk parity + trend.** Duration-heavy, which made 2022 its worst environment, and it needs leverage to reach 10%. Rejected as a core strategy.

## Recommended strategy: Trend-filtered relative momentum (GTAA Agg-6 style, BIL cash)

**Why:** It keeps the baseline's proven per-asset trend filter, which gives low overfitting risk and the published Faber rule. It adds Faber's published relative-momentum ranking (top 6) to raise returns, and replaces SHY with BIL so the cash sleeve carries no duration. Bonds stay in the universe but must win on momentum and pass the SMA filter, which matches the 2022 lesson of momentum-filtering defensive assets. It has 3 parameters, all taken from the publication with no tuning. Expected after-cost CAGR is probably 7-10%, with a historical MaxDD of roughly -10 to -18% (an estimate built from the sources above, not a measured result).

**Tickers (all trade on Arca/Nasdaq and have full history since 2018):**
Risk universe (12): `SPY QQQ IWM VGK EWJ EEM VNQ DBC GLD TLT HYG LQD`
Cash: `BIL`

```
# Data: daily total-return-adjusted closes (dividends reinvested) for signals;
#       raw opens for fills.
PARAMS: N_TOP = 6, SMA_MONTHS = 10, LOOKBACKS = [1, 3, 6, 12]   # months; do NOT tune
UNIVERSE = [SPY, QQQ, IWM, VGK, EWJ, EEM, VNQ, DBC, GLD, TLT, HYG, LQD]
CASH = BIL

on last trading day of each month (t):
    for a in UNIVERSE:
        p = month_end_total_return_closes(a)          # p[0] = today, p[k] = k month-ends ago
        if len(p) < 13: skip a                        # needs 12 months history
        mom[a] = mean( p[0]/p[k] - 1 for k in LOOKBACKS )
        sma[a] = mean( p[0..SMA_MONTHS-1] )           # 10 month-end closes incl. today
    ranked = sort UNIVERSE by mom descending
    picks  = ranked[0:N_TOP]
    weights = {}
    for a in picks:
        if p_a[0] > sma[a] and mom[a] > 0:            # trend filter (+ abs momentum guard)
            weights[a] += 1/N_TOP
        else:
            weights[CASH] += 1/N_TOP
    target = weights                                  # equal weight, 1/6 slots

execute at next day's open; skip trades with |w_new - w_old| < 2% (existing rule)
costs: 2 bp/side liquid ETFs, 5 bp for VGK, EWJ, EEM, VNQ, DBC, HYG
```

Optional add-ons. Test each one separately and keep it only if it helps without tuning:

- **Tranching against timing luck:** run 4 sub-portfolios that rebalance in different weeks of the month, and average their weights.
- **Volatility ceiling:** if the portfolio's 60-day realised volatility exceeds 12%, scale all risk slots down pro rata and move the difference to BIL. Never lever above 1.0.
- **Hard drawdown stop for the bot:** if equity falls 15% from its peak, go to 100% BIL until the next month-end signal. This is a safety net for live trading only; leave it out of the strategy evaluation.

Acceptance test for the 2018 to present backtest (signals from about mid-2019): MaxDD should be better than -20%, and 2022 should show no worse than about -12% from peak to trough. CAGR should beat the baseline over the same window. Do **not** change N, the lookbacks or the SMA length to fit this window.

## Runner-up: Keller Bold Asset Allocation, Balanced (BAA-G12)

**Why:** It has the strongest reported risk/return (14.6% / -8.7%), and its defensive sleeve design with a BIL floor is exactly what 2022 rewarded. It ranks second because of its explicit overfitting warnings, the 7.8% CAGR over its last 10 years in-paper, about 472% turnover, and tax inefficiency.

```
CANARY    = [SPY, EFA, EEM, AGG]
OFFENSIVE = [SPY, QQQ, IWM, VGK, EWJ, EEM, VNQ, DBC, GLD, TLT, HYG, LQD]   # top 6
DEFENSIVE = [TIP, DBC, BIL, IEF, TLT, LQD, AGG]                          # top 3

monthly at last close (total-return prices, month-end p0..p12):
    m13612w(a) = 12*(p0/p1-1) + 4*(p0/p3-1) + 2*(p0/p6-1) + (p0/p12-1)
    rel(a)     = p0 / mean(p0..p12)                    # SMA(13 month-ends)
    if all(m13612w(c) > 0 for c in CANARY):
        hold top 6 of OFFENSIVE by rel, 1/6 each
    else:
        top3 = top 3 of DEFENSIVE by rel
        for a in top3: hold a at 1/3 if rel(a) >= rel(BIL) else BIL at 1/3
execute next open
```

A 50/50 blend of the recommended strategy and BAA is a reasonable third option. They share a universe, the trend part and the canary part diversify each other's timing, and the blend halves BAA-specific overfitting risk.

## Sources

- Keller, W. (2022), "Relative and Absolute Momentum in Times of Rising/Low Yields: Bold Asset Allocation (BAA)", SSRN 4166845. Copy: https://thechartist.com.au/wp-content/uploads/2024/12/5369/SSRN-id4166845.pdf (the text could not be extracted here, so figures come from the summaries below)
- CXO Advisory summary of BAA (14.6% CAGR, -8.7% MaxDD, 472% turnover, 7.8% last 10 years): https://cxoadvisory.com/momentum-investing/complex-offensive-defensive-asset-class-momentum
- Allocate Smartly, Bold Asset Allocation (rules, overfitting warning): https://allocatesmartly.com/bold-asset-allocation/
- TuringTrader, Keller's BAA (performance concentrated in 2008 and 2022): https://turingtrader-com.web.app/portfolios/keller-bold-asset-allocation
- Keller & Keuning (2017), "Breadth Momentum and Vigilant Asset Allocation (VAA)", SSRN 3002624: https://indexswingtrader.blogspot.com/2017/07/breadth-momentum-and-vigilant-asset.html
- Allocate Smartly, VAA (Sharpe 1.10, MaxDD -16.1%, timing luck): https://allocatesmartly.com/vigilant-asset-allocation-dr-wouter-keller-jw-keuning/
- CXO Advisory, DAA summary: https://www.cxoadvisory.com/strategic-allocation/multi-class-momentum-portfolio-with-canary-crash-protection/
- Allocate Smartly, Aggressive GTAA (Agg-3/Agg-6 rules, 2.6-3.7% shortfall vs paper): https://allocatesmartly.com/aggressive-global-tactical-asset-allocation/
- Faber, M. (2007/2013), "A Quantitative Approach to Tactical Asset Allocation", SSRN 962461. Summary: https://www.cxoadvisory.com/technical-trading/long-term-outperformance-from-trends-defined-by-moving-averages
- Concretum Group, GTAA out of sample through March 2025 (6.05% / 0.68 / -11.7%): https://concretumgroup.com/global-tactical-asset-allocation/
- Canadian Couch Potato, "The failed promise of market timing" (GTAA ETF live record): https://canadiancouchpotato.com/2013/12/30/the-failed-promise-of-market-timing/
- Allocate Smartly, TAA performance during the 2022 bear market (-12.1% composite; -8.0% vs -17.3%): https://allocatesmartly.com/tactical-asset-allocation-performance-during-the-2022-bear-market/
- Allocate Smartly, "Dynamic Bond" variations: https://allocatesmartly.com/dynamic-bond-variations-of-10-taa-strategies/
- Advisor Perspectives / Newfound-Investresolve, "Global Equity Momentum: A Craftsman's Perspective" (1,226 GEM variants): https://files.advisorperspectives.com/articles/2019/05/06/global-equity-momentum-a-craftsmans-perspective
- Adam Butler thread on GEM out-of-sample results: https://threadreaderapp.com/thread/1110908075333038081
- Hurst, Ooi & Pedersen (2017), "A Century of Evidence on Trend-Following Investing", AQR: https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing
- Alpha Architect, TSMOM historical evidence: https://alphaarchitect.com/2018/02/time-series-momentum-aka-trend-following-the-historical-evidence/
- SG Trend Index 2022 +27.3%: https://thefullfx.com/year-end-drop-fails-to-dampen-stellar-2022-for-trend-followers/
- Cambridge Associates, trend-following drawdown of 2024-25 (-20.4%): https://publishedresearch.cambridgeassociates.com/?p=19140
- Harvey et al. (2018), "The Impact of Volatility Targeting", JPM: https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf
- Quantpedia, volatility targeting summary: https://quantpedia.com/the-impact-of-volatility-targeting-on-equities-bonds-commodities-and-currencies
- Alpha Architect, volatility targeting: https://alphaarchitect.com/2019/05/22/volatility-targeting-improves-risk-adjusted-returns/
- Quantpedia, asset class trend following: https://quantpedia.com/strategies/asset-class-trend-following
- Bloomberg, RPAR risk parity fell 32% in 2022: https://www.bloomberg.com/news/articles/2022-09-28/-perfect-storm-for-risk-parity-has-etf-posting-record-32-drop
- Clare, Seaton, Smith & Thomas (2013), "The Trend is our Friend: Risk Parity, Momentum and Trend Following in Global Asset Allocation": https://www.bayes.citystgeorges.ac.uk/faculties-and-research/research/bayes-knowledge/2013/july/the-trend-is-our-friend-risk-parity-momentum-and-trend-following-in-global-asset-allocation

Unverified items, flagged above: the paper-level CAGR and MaxDD for GTAA Agg-3/Agg-6 (Allocate Smartly shows them only in charts), DAA numeric results, BAA Aggressive figures (a forum citation), and the GEM 2022 return. My own estimates are labelled as such.
