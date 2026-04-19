import sys
import os
import time
import numpy as np

# Ensure root index for shared imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.global_config import GRID_DIR, DOM_TOKENS, VISION_TOKENS, VISION_STRUCT_DTYPE
from shared.dom_memory import DOMMemoryEngine
from shared.memory_vault import MemoryVault
from core import mmap_reader

REVERSE_VISION_MAP = {v: k for k, v in VISION_TOKENS.items()}

def token_to_str(token: int) -> str:
    return REVERSE_VISION_MAP.get(token, f"UNKNOWN({token})")

def price_str(p: float) -> str:
    if p >= 1.0: return f"${p:,.2f}"
    if p >= 0.01: return f"${p:,.4f}"
    return f"${p:,.6f}"

def format_row(label: str, v1m, v15m, explanation: str = "") -> str:
    # Handle floats gracefully
    def fmt(v):
        if isinstance(v, float): 
            # If extremely small, use extended fixed-point decimals instead of scientific notation
            if abs(v) > 0 and abs(v) < 0.0001: return f"{v:.10f}"
            return f"{v:.5f}"
        return str(v)

    s1m, s15m = fmt(v1m), fmt(v15m)
    base = f"  {label:<25} 1m: {s1m:<15} | 15m: {s15m:<15}"
    if explanation:
        return f"{base:<65} # {explanation}"
    return base

def render_dashboard(symbol: str, dom_results: dict, vision_results: dict, ticks: int):
    """The Visualization Node: Renders the 128-byte Thermodynamic Grid and 64-byte Vision Structure."""
    os.system('cls' if os.name == 'nt' else 'clear')
    print(f"=========================================================================================================================")
    print(f" 100x ARCHITECTURE DASHBOARD | Asset: {symbol} | Local Node: {time.strftime('%H:%M:%S')} | Heartbeat: {ticks}")
    print(f" VALIDATING: Synchronized Physics (DOM) and Institutional Footprints (Vision)")
    print(f"=========================================================================================================================")
    
    r1m, r15m = dom_results['1m'], dom_results['15m']
    
    # ─── PART 1: THERMODYNAMIC PHYSICS (DOM MEMORY - 128 Byte) ───
    print("\n[DOM PHYSICS ENGINES] - 128-Byte Raw Vector Stream")
    if r1m is None or r1m['timestamp'] == 0:
        print("  --> Waiting for DOM Controller Pulse...")
    else:
        print(f"  [1. Network Identity & Temporal Grid]")
        print(format_row("Timestamp MS", r1m['timestamp'], r15m['timestamp'], "MTF Synchronized Epoch."))
        print(format_row("Symbol Token", r1m['symbol_token'], r15m['symbol_token'], "Unique hash identifying the asset."))
        print(format_row("Timeframe Code", r1m['timeframe'], r15m['timeframe'], "1=1min, 15=15min."))
        print(format_row("Cluster Token", r1m['cluster_token'], r15m['cluster_token'], "Current state classifier (Iceberg, Exhaustion, etc)."))

        print(f"\n  [2. Kinetic Flow Physics]")
        print(format_row("Anchor Price", price_str(r1m['anchor_price']), price_str(r15m['anchor_price']), "Thermodynamic center of mass."))
        print(format_row("Market Buy Vol", r1m['market_buy_vol'], r15m['market_buy_vol'], "Cumulative Tick Buyers."))
        print(format_row("Market Sell Vol", r1m['market_sell_vol'], r15m['market_sell_vol'], "Cumulative Tick Sellers."))
        print(format_row("CVD Anchored", r1m['cvd_anchored'], r15m['cvd_anchored'], "Anchored Cumulative Volume Delta."))
        print(format_row("CVD Acceleration", r1m['cvd_acceleration'], r15m['cvd_acceleration'], "Velocity of CVD change."))
        print(format_row("Stacking Velocity", r1m['stacking_velocity'], r15m['stacking_velocity'], "Rate of Volume aggregation."))
        print(format_row("Market Efficiency", r1m['market_efficiency'], r15m['market_efficiency'], "Price movement per unit of volume."))

        print(f"\n  [3. Institutional Z-Scores & Force]")
        print(format_row("Price Range Z", r1m['price_range_z'], r15m['price_range_z'], "Current displacement relative to MAD volatility."))
        print(format_row("OI Delta Z", r1m['oi_delta_z'], r15m['oi_delta_z'], "Open Interest swing relative to normal flow."))
        print(format_row("Volatility (MAD)", r1m.get('volatility_unit', 0.0), r15m.get('volatility_unit', 0.0), "Zero-lag noise threshold."))
        print(format_row("Elastic Modulus", r1m.get('elastic_modulus', 0.0), r15m.get('elastic_modulus', 0.0), "OI Volatility vs Price Volatility."))

        print(f"\n  [4. Liquidation Depth & Orderbook Gravity]")
        print(format_row("Liq Pool Longs", r1m['liq_pool_longs_sqrt_usd'], r15m['liq_pool_longs_sqrt_usd'], "Kinetic mass of trapped longs."))
        print(format_row("Liq Pool Shorts", r1m['liq_pool_shorts_sqrt_usd'], r15m['liq_pool_shorts_sqrt_usd'], "Kinetic mass of trapped shorts."))
        print(format_row("Net Stack Pull", r1m['net_stack_pull'], r15m['net_stack_pull'], "Real-time Orderbook spoof/intent delta."))
        print(format_row("Bid Gravity", r1m['bid_kinetic_gravity'], r15m['bid_kinetic_gravity'], "Raw buy-side spatial pull."))
        print(format_row("Ask Gravity", r1m['ask_kinetic_gravity'], r15m['ask_kinetic_gravity'], "Raw sell-side spatial pull."))

    # ─── PART 2: INSTITUTIONAL FOOTPRINTS (VISION KERNELS) ───
    print("\n\n[VISION KERNEL] - 64-Byte Structural Tracker")
    v1m, v15m = vision_results['1m'], vision_results['15m']
    
    if len(v1m) == 0 and len(v15m) == 0:
        print("  --> Waiting for Vision Controller Geometry...")
    else:
        def extract_latest(struct_array, token_name=None, group=None):
            if len(struct_array) == 0: return "N/A"
            if group == 'market_state':
                return token_to_str(struct_array[-1]['market_state'])
            if group == 'fib':
                fibs = struct_array[(struct_array['pd_array_type'] == VISION_TOKENS['FIB_PREMIUM']) | 
                                    (struct_array['pd_array_type'] == VISION_TOKENS['FIB_DISCOUNT']) | 
                                    (struct_array['pd_array_type'] == VISION_TOKENS['FIB_EQ'])]
                if len(fibs) > 0: return token_to_str(fibs[-1]['pd_array_type']).split('_')[1]
                return "N/A"
            if token_name:
                matches = struct_array[struct_array['pd_array_type'] == VISION_TOKENS[token_name]]
                if len(matches) > 0:
                    latest = matches[-1]
                    price = latest['anchor_price']
                    mitig = latest['mitigation_pct']
                    flag = " (DESTROYED)" if mitig >= 0.99 else ""
                    return f"{price_str(price)}{flag}"
                return "N/A"
            return "N/A"
            
        print(f"  [1. Macro Direction & Zone Calibration]")
        print(format_row("Market State", extract_latest(v1m, group='market_state'), extract_latest(v15m, group='market_state'), "Trend vs Consolidation: Defines how loosely traps are sprung."))
        print(format_row("Fibonacci Zone", extract_latest(v1m, group='fib'), extract_latest(v15m, group='fib'), "Are we trading in Premium (expensive) or Discount (cheap)?"))

        print(f"\n  [2. Fractal Footprints (Swings)]")
        print(format_row("Higher High (HH)", extract_latest(v1m, 'SWING_HH'), extract_latest(v15m, 'SWING_HH'), "Last macro bullish containment level."))
        print(format_row("Higher Low (HL)", extract_latest(v1m, 'SWING_HL'), extract_latest(v15m, 'SWING_HL'), "Last structural demand node."))
        print(format_row("Lower High (LH)", extract_latest(v1m, 'SWING_LH'), extract_latest(v15m, 'SWING_LH'), "Last structural supply node."))
        print(format_row("Lower Low (LL)", extract_latest(v1m, 'SWING_LL'), extract_latest(v15m, 'SWING_LL'), "Last macro bearish containment level."))

        print(f"\n  [3. Active Smart Money Traps (PD Arrays)]")
        print(format_row("FVG (Bullish Void)", extract_latest(v1m, 'FVG_BULL'), extract_latest(v15m, 'FVG_BULL'), "Institutional speed gaps. Magnets for price accumulation."))
        print(format_row("FVG (Bearish Void)", extract_latest(v1m, 'FVG_BEAR'), extract_latest(v15m, 'FVG_BEAR'), "Institutional speed gaps. Magnets for price distribution."))
        print(format_row("Order Block (BULL)", extract_latest(v1m, 'OB_BULL'), extract_latest(v15m, 'OB_BULL'), "The last bearish sell-off before a bullish structural run."))
        print(format_row("Order Block (BEAR)", extract_latest(v1m, 'OB_BEAR'), extract_latest(v15m, 'OB_BEAR'), "The last bullish rally before a bearish structural crash."))
        
        print(f"\n  [4. Liquidity Engine Traps]")
        print(format_row("Equal Highs (EQH)", extract_latest(v1m, 'LIQ_EQH'), extract_latest(v15m, 'LIQ_EQH'), "Stop-loss engineered walls ready to be hunted."))
        print(format_row("Equal Lows (EQL)", extract_latest(v1m, 'LIQ_EQL'), extract_latest(v15m, 'LIQ_EQL'), "Stop-loss engineered floors ready to be hunted."))
        print(format_row("Bull Trap (Induce)", extract_latest(v1m, 'IDM_BULLISH'), extract_latest(v15m, 'IDM_BULLISH'), "A fake breakout explicitly created to kill retail long positions."))

    print(f"\n=========================================================================================================================")
    print(f" [Awaiting Price Displacement Vectors] ...")

def get_vision_array(vault):
    raw_bytes = vault.mm[:]
    struct_array = np.frombuffer(raw_bytes, dtype=VISION_STRUCT_DTYPE)
    valid_mask = struct_array['timestamp'] > 0
    valid_records = struct_array[valid_mask]
    # Sort chronologically
    if len(valid_records) > 0:
        sorted_indices = np.argsort(valid_records['timestamp'])
        return valid_records[sorted_indices]
    return valid_records

def run_live_audit(symbol: str):
    dom_engines = {
        '1m': DOMMemoryEngine(symbol, '1m', GRID_DIR),
        '15m': DOMMemoryEngine(symbol, '15m', GRID_DIR)
    }
    vision_engines = {
        '1m': MemoryVault(symbol, '1m', GRID_DIR),
        '15m': MemoryVault(symbol, '15m', GRID_DIR)
    }
    
    ticks = 0

    try:
        while True:
            # 1. Fetch DOM Vectors
            dom_results = {
                '1m': dom_engines['1m'].recall_latest_state(),
                '15m': dom_engines['15m'].recall_latest_state()
            }
            # Append dynamic calculations for full diagnostics
            if dom_results['1m'] is not None and dom_results['1m']['timestamp'] > 0:
                dom_results['1m'] = dict(zip(dom_results['1m'].dtype.names, dom_results['1m']))
                dom_results['1m']['volatility_unit'] = dom_engines['1m'].get_dynamic_volatility()
                # Z-scores are now stored in the 128-byte block!
                price_z = dom_results['1m']['price_range_z']
                oi_z = dom_results['1m']['oi_delta_z']
                dom_results['1m']['elastic_modulus'] = max(oi_z, 0.0) / (abs(price_z) + 1e-9)

            if dom_results['15m'] is not None and dom_results['15m']['timestamp'] > 0:
                dom_results['15m'] = dict(zip(dom_results['15m'].dtype.names, dom_results['15m']))
                dom_results['15m']['volatility_unit'] = dom_engines['15m'].get_dynamic_volatility()
                price_z = dom_results['15m']['price_range_z']
                oi_z = dom_results['15m']['oi_delta_z']
                dom_results['15m']['elastic_modulus'] = max(oi_z, 0.0) / (abs(price_z) + 1e-9)

            # 2. Fetch Vision Structure
            vision_results = {
                '1m': get_vision_array(vision_engines['1m']),
                '15m': get_vision_array(vision_engines['15m'])
            }
            
            render_dashboard(symbol, dom_results, vision_results, ticks)
            
            ticks += 1
            time.sleep(1) # Visual UI refresh rate

    except KeyboardInterrupt:
        print("\n[Dashboard] Auditor shutdown requested.")
    finally:
        for eng in dom_engines.values(): eng.close()
        for v in vision_engines.values(): v.close()

if __name__ == "__main__":
    active_symbols = mmap_reader.list_symbols(GRID_DIR)
    if not active_symbols:
        print("[!] No active symbols detected. Ensuring data_collector.py is running...")
        
    # FORCE SYNC: Match dom_controller.py default target EXACTLY to avoid disjoint monitoring
    target = sys.argv[1].upper() if len(sys.argv) > 1 else "RIVERUSDT"
    run_live_audit(target)
