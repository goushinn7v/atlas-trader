# Atlas Trader — Cross-Market Paper Trading MVP

Modular Python starter for researching and paper-trading stocks and crypto from one control plane.

## Safety defaults
- Paper trading only. The included broker is simulated and cannot submit live orders.
- No exchange/broker credentials required; no withdrawals or wallet signing.
- Live execution is intentionally not implemented.
- Free read-only daily historical adapters: US equities via Stooq CSV and Binance spot crypto via its unauthenticated public klines endpoint. Availability and coverage depend on third-party services.

## Features
- Common asset, quote, signal, order, position and portfolio models.
- Five signal engines plus signal router: order flow, momentum, volatility, whale-flow, arbitrage.
- Risk checks, simulated execution, FastAPI API, Streamlit dashboard.
- Unit tests for routing, risk limits and paper fills.

## Run locally
Python 3.11+:
```bash
pip install -r requirements.txt
uvicorn atlas.api:app --reload
```
API docs: http://127.0.0.1:8000/docs

Cloud dashboard:
```bash
streamlit run dashboard/app_cloud.py
```

Tests: `pytest -q`

## Free Streamlit Community Cloud
1. Sign in at https://share.streamlit.io/ with GitHub.
2. Create app from this repository.
3. Main file path: `dashboard/app_cloud.py`.
4. Deploy and open the app URL on iPhone.

Free apps can sleep after inactivity; in-memory paper state may reset after restarts. Not suitable for 24/7 or live trading.

## Limitations / next steps
QuantConnect LEAN is the selected future backtesting foundation but is not embedded yet. Real-time streaming feeds, order-book depth, on-chain whale data, cross-venue executable depth, and institutional fee schedules are not implemented. The free Stooq/Yahoo/Binance adapters provide read-only daily historical bars for research; they are not real-time feeds and are not wired as a live execution signal source. Synthetic demo quotes validate the signal/risk/paper plumbing. Never connect live credentials to this starter.


## v0.2.1 paper-risk hardening

- Added a daily mark-to-market loss circuit breaker (default: 2% of start-of-day equity).
- When tripped, new buy orders are blocked while sell orders remain permitted to reduce exposure.
- Added broker-level idempotency keys and stable keys for synthetic demo signals, preventing repeat demo runs from duplicating the same fills.
- The Streamlit cloud dashboard keeps the risk manager in session state and displays rejected orders / circuit-breaker status.
- These controls are paper-trading safeguards only; they are not a substitute for exchange-side risk controls and have not been validated for live execution.


## v0.4 free historical-data backtesting

- Added read-only daily history adapters: US-listed symbols through Stooq CSV (for example AAPL, MSFT, SPY) and spot crypto pairs through Binance public market-data klines (for example BTCUSDT, ETHUSDT).
- No API key, account login, broker connection, or exchange credentials are used. The adapters only issue public GET requests.
- Dashboard supports selecting market, symbol/pair, date range, and daily close series; existing SMA backtest applies fees and slippage and shows the equity curve/trade log.
- Binance's current unfinished UTC daily candle is excluded. The adapters validate symbol syntax, returned columns, positive prices, duplicate dates, and minimum history length.
- Data may be incomplete, delayed, unavailable, subject to provider terms/rate limits, and is not a consolidated or guaranteed institutional-grade feed. Stooq coverage is provider-dependent; Binance spot prices represent Binance only.
- Backtests remain paper research only. Results are not investment advice or evidence of future performance. No live trading path is included.


## Durable paper-account storage (free-tier setup)

Streamlit Community Cloud's local filesystem (including `/tmp`) is ephemeral.
Without a remote database, the dashboard explicitly warns that paper-account
history may be lost after a container restart or redeploy. For durable storage,
configure a Supabase project (its free tier may be sufficient for a personal,
low-volume paper account; provider limits can change).

1. In Supabase SQL Editor, run:

```sql
create table if not exists public.atlas_paper_state (
  account_id text primary key,
  state jsonb not null,
  updated_at timestamptz not null default now()
);
alter table public.atlas_paper_state enable row level security;
```

2. In Streamlit Community Cloud, open this app's **Settings → Secrets** and add
   the project URL and the **service_role** key (never put this key in GitHub,
   source code, screenshots, or a public issue):

```toml
ATLAS_SUPABASE_URL = "https://YOUR-PROJECT.supabase.co"
ATLAS_SUPABASE_SERVICE_ROLE_KEY = "YOUR_SUPABASE_SERVICE_ROLE_KEY"
```

3. Save Secrets and reboot the app. The dashboard should show
   **账户存储：Supabase 云端持久化已配置**. If it still shows a warning, do not
   assume account data is durable. Check the Streamlit logs and Supabase table.

The app uses a single personal paper-account row named `default`. The
service-role key has elevated database permissions and must remain private.
Supabase free-tier availability, quotas, inactivity policies, and terms may
change. This is simulated account state only; it does not connect to a broker
or exchange and cannot place live orders. Existing local temporary files are
not automatically recoverable if their container has already been replaced.
