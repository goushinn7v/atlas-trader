from fastapi import FastAPI
from atlas.paper_broker import PaperBroker
from atlas.demo import run_demo

app = FastAPI(title="Atlas Trader", version="0.2.0", description="Paper-only cross-market MVP. No live order endpoint.")
broker = PaperBroker()
last_run = {"signals": [], "fills": [], "quotes": []}

@app.get("/health")
def health():
    return {"status": "ok", "mode": "paper_only", "live_trading": False}

@app.get("/portfolio")
def portfolio():
    return broker.portfolio()

@app.get("/signals")
def signals():
    return last_run["signals"]

@app.get("/trades")
def trades():
    return broker.fills

@app.post("/demo/tick")
def demo_tick():
    global last_run
    result = run_demo(broker)
    last_run = result
    return {"mode": "paper_only", "quotes": result["quotes"], "signals": result["signals"], "approved_signals": result["approved"], "fills": result["fills"], "portfolio": broker.portfolio()}
