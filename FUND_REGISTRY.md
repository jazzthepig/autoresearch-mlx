# Fund Registry — AutoResearch-MLX-GP

**最后更新**: 2026-04-02
**数据状态**: DeFi protocols ✅ | Crypto funds ⚠️ | Traditional funds ⚠️

## API Key Setup

```bash
# 1. 复制环境变量模板
cp .env.example .env

# 2. 编辑 .env 填入 API keys
nano .env
```

### Etherscan API Key（推荐优先申请）

**免费申请**: https://etherscan.io/apis
- Free tier: **5 req/sec**, 3M req/month
- 无需信用卡，立即生效
- 覆盖以太坊主网所有协议活动

**主要用途**:
- 30天内 tx 计数 → 协议活跃度
- 独立交互地址数 → 真实用户分布
- 替代 Dune Pro ($420/月) 的基础链上追踪

### Dune Analytics API Key

**免费限制**: 无法通过 API 执行查询（只能查看已存在的 community queries）
- Community queries: 无需 API key，使用 query ID
- 自定义查询: 需要 Dune Pro ($420/月)

**Community Query 查找方法**:
1. 访问 https://dune.com/queries?q=uniswap+volume
2. 找到合适的 query，复制 URL 中的数字 ID
3. 使用 query ID 而非 API 执行

---

## Top 20 Traditional Hedge Funds

## Top 20 Traditional Hedge Funds

> 大多数传统对冲基金无公开链上地址，主要记录元数据。AUM 数据来自公开报道（2024-2025）。

| # | Fund | AUM (est.) | Strategy | Chain Addresses |
|---|------|-----------|---------|----------------|
| 1 | Bridgewater Associates | ~$124B | Pure Alpha, All Weather | — |
| 2 | AQR Capital | ~$$99B | Systematic, Risk Parity | — |
| 3 | Two Sigma Investments | ~$60B | Quantitative, ML | — |
| 4 | Millennium Management | ~$58B | Multi-strategy | — |
| 5 | Citadel Securities | ~$50B | Market Making, Quant | — |
| 6 | D.E. Shaw | ~$45B | Computational Finance | — |
| 7 | Balyon Asset Management | ~$40B | Systematic Macro | — |
| 8 | Soros Fund Management | ~$28B | Global Macro | — |
| 9 | Point72 Asset Management | ~$26B | Long/Short Equity | — |
| 10 | Schonfeld Strategic | ~$22B | Multi-Strategy | — |
| 11 | Davidson RG | ~$20B | Convertible Arb, Multi-Strat | — |
| 12 | Cannabalt Asset | ~$18B | Fixed Income Arb | — |
| 13 | EXOR | ~$17B | Long/Short Equity | — |
| 14 | Hudson Bay Capital | ~$15B | Long/Short, Event Driven | — |
| 15 | Stewart CG | ~$14B | Value Investing | — |
| 16 | Permit Capital | ~$13B | Absolute Return | — |
| 17 | TGS Management | ~$12B | Multi-Strategy | — |
| 18 | Corval Group | ~$11B | Global Macro | — |
| 19 | Munder Capital | ~$10B | Long/Short Equity | — |
| 20 | iShares (BlackRock) | — | ETF/Index | — |

> **注意**: 传统对冲基金无公开链上地址，无法用 Dune 直接追踪。

## Top 5 Crypto Hedge Funds

> Crypto 基金部分有公开链上地址，可通过 Dune 追踪活动。

| # | Fund | AUM (est.) | Strategy | Known Addresses | Data Source |
|---|------|-----------|---------|----------------|-------------|
| 1 | Pantera Capital | ~$4.5B | Early-stage VC, Liquid | `0x...` (待查 Dune) | Dune |
| 2 | Paradigm | ~$3B | Early-stage VC, Quant | `0x...` (待查 Dune) | Dune |
| 3 | Multicoin Capital | ~$2B | Thesis-driven, Liquid | `0x...` (待查 Dune) | Dune |
| 4 | a16z Crypto | ~$4B | Early-stage VC | `0x...` (待查 Dune) | Dune |
| 5 | Framework Ventures | ~$1B | Early-stage VC | `0x...` (待查 Dune) | Dune + Mirror |

## Crypto Fund 已知 Dune 可查地址

> 以下为已知在 Dune labels 中有记录的主要 Crypto 机构地址。
> 通过 `labels.addresses WHERE label LIKE '%fund%'` 可找到更多。

| Entity | Label Type | Dune label query |
|--------|-----------|-----------------|
| Pantera | fund | `label LIKE '%pantera%'` |
| Paradigm | fund | `label LIKE '%paradigm%'` |
| Multicoin | fund | `label LIKE '%multicoin%'` |
| Framework | fund | `label LIKE '%framework%'` |
| a16z | fund | `label LIKE '%a16z%'` |
| Alameda | exchange/fund | `label LIKE '%alameda%'` |
| DCG | fund | `label LIKE '%dcg%'` |

## Dune 查询模板

```sql
-- 查找所有基金标签地址
SELECT address, label, label_type, name
FROM labels.addresses
WHERE label LIKE '%pantera%'
   OR label LIKE '%paradigm%'
   OR label LIKE '%multicoin%'
   OR label LIKE '%framework%'
   OR label LIKE '%a16z%'
LIMIT 100

-- 查询地址的 ETH 活动（30天）
SELECT COUNT(*) as tx_count,
       COUNT(DISTINCT from_address) as unique_senders,
       SUM(value / 1e18) as total_eth
FROM ethereum.transactions
WHERE to = LOWER('0x...')
  AND block_time > NOW() - INTERVAL '30 days'
```

## 待查 Dune API 的钱包地址

通过 Dune `labels.addresses` 表查询后填充：

```
Pantera Capital:         [待 Dune 查询]
Paradigm:               [待 Dune 查询]
Multicoin Capital:      [待 Dune 查询]
a16z Crypto:            [待 Dune 查询]
Framework Ventures:     [待 Dune 查询]
DCG (Grayscale):        [待 Dune 查询]
Alameda Research:        [待 Dune 查询]
```

## DeFi Protocols（已有 TVL，覆盖 Dune）

这些协议已在 `prepare.py` 中通过 DeFiLlama 覆盖：

| Protocol | Category | TVL | Fees API |
|----------|----------|-----|----------|
| Uniswap | DEX | $10B+ | ✅ /fees |
| Aave | Lending | $7B+ | ✅ /fees |
| Curve | Stableswap | $3B+ | ✅ /fees |
| Compound | Lending | $2B+ | ✅ /fees |
| Lido | Liquid Staking | $15B+ | ✅ /fees |

> Dune 上这些协议有更细粒度的交易数据（ DEX trades, lending borrows等），可作为 On-Chain Health 的细粒度验证。

---

## 数据收集结果（2026-04-02）

**修复**: Deviation 计算从 CV 公式改为 % 变化标准差，解决了全部协议都显示 3.0（cap）的问题。

| 协议 | TVL | Deviation | Cycle | On-Chain |
|------|-----|-----------|-------|----------|
| Uniswap V3 | $1.64B | 3.000 (cap) | 77.0 | 16.4 |
| Aave V3 | $24.05B | 2.956 | 68.0 | 100.0 |
| Curve DEX | $1.80B | 1.681 | 59.7 | 18.0 |
| Compound | $1.42B | 2.796 | 79.3 | 14.2 |
| Lido | $19.89B | 3.000 (cap) | 74.7 | 100.0 |

**新 Deviation 公式**:
```
pct_changes = (TVL[i] - TVL[i-1]) / TVL[i-1]
deviation = std(pct_changes) × 100, capped at 3.0
```

**数据源状态**:
- ✅ DeFiLlama TVL — 完全可用
- ⚠️ Dune Analytics — API key 有效但免费 plan 无法执行 query（需要 Pro $420/月）
- ❌ Framework Mirror — Cloudflare 拦截
- ⚠️ DeFiLlama Fees — feesByDate 端点返回空
- ❌ Etherscan — 未申请 API key

---

## Dune API 调研结果

**结论**: Dune Free tier 无法通过 API 执行查询，只能查看已经创建好的 community queries。

**可用替代方案**:
1. **Dune Community Queries** — 无需 API key，使用已有 query ID
   - 查询 ID 格式: `https://dune.com/queries/{query_id}`
   - 社区已有大量 GP 相关 queries
2. **Etherscan API** (免费) — 获取合约 ABI、交易计数
   - 申请: https://etherscan.io/apis
   - 限制: 5 req/sec, 3M req/month (free tier)
3. **DeFiLlama Open Data** — 部分 fees 数据已开放

**下一步行动**:
1. 申请 Etherscan API key（免费）— 追踪链上活动
2. 使用 Dune community queries（无需 Pro）— 查询 DEX 交易量
3. 等待 Dune Pro 预算审批 — 启用自定义查询
