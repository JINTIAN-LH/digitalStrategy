"""
Fast grid search for optimal momentum strategy parameters.
Run: python -u rl/grid_search.py
"""
import sys, warnings, json, os
import numpy as np
np.seterr(all='ignore')
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.fetcher import ETFFetcher
from strategy.momentum_rotation import MomentumRotation
from backtest.engine import BacktestEngine
from utils.metrics import calculate_metrics
from config import BACKTEST, STRATEGY_ENHANCE, STRATEGY


def main():
    print('[1] Fetching data...', flush=True)
    f = ETFFetcher()
    data = f.get_all_etf_history('20230101', '20260605', use_cache=True, apply_filters=True)
    print(f'  {len(data)} ETFs', flush=True)

    # Focused grid
    lookbacks = [10, 15, 20, 30]
    top_ks = [3, 4, 5]
    rebals = [5, 10, 20]
    min_moms = [-0.08, -0.05, -0.02, 0.00]

    total = len(lookbacks) * len(top_ks) * len(rebals) * len(min_moms)
    print(f'[2] Grid: {total} combos ({len(lookbacks)}x{len(top_ks)}x{len(rebals)}x{len(min_moms)})', flush=True)

    results = []
    count = 0
    for lb in lookbacks:
        for tk in top_ks:
            for rb in rebals:
                for mm in min_moms:
                    count += 1
                    params = {'lookback_days': lb, 'top_k': tk, 'rebalance_days': rb, 'min_momentum': mm}
                    strategy = MomentumRotation(params, STRATEGY_ENHANCE, fast_mode=True)
                    engine = BacktestEngine(strategy, BACKTEST)
                    result = engine.run(data, verbose=False)
                    if result:
                        metrics = calculate_metrics(result['portfolio_values'], result['trades'], BACKTEST)
                        try:
                            ret_str = str(metrics.get('总收益率', '-999%'))
                            ret = float(ret_str.replace('%', '')) / 100
                            dd_str = str(metrics.get('最大回撤', '100%'))
                            dd = float(dd_str.replace('%', '')) / 100
                            sharpe = float(str(metrics.get('夏普比率', '-999')))
                        except Exception:
                            ret, dd, sharpe = -999, 1.0, -999
                        results.append({**params, 'return': ret, 'max_dd': dd, 'sharpe': sharpe})

                    if count % 10 == 0:
                        best = max(results, key=lambda r: r['return']) if results else None
                        if best:
                            print(f'  [{count}/{total}] best: ret={best["return"]:.2%} dd={best["max_dd"]:.2%} '
                                  f'(lb={best["lookback_days"]} tk={best["top_k"]} '
                                  f'rb={best["rebalance_days"]} mm={best["min_momentum"]:.3f})', flush=True)

    if not results:
        print('NO RESULTS', flush=True)
        return

    results.sort(key=lambda r: r['return'], reverse=True)
    print(f'\n[3] Top 10:', flush=True)
    header = f'{"#":4s} {"lb":>5s} {"tk":>3s} {"rb":>3s} {"min_mom":>8s} {"return":>9s} {"max_dd":>9s} {"sharpe":>8s}'
    print(header)
    print('-' * len(header))
    for i, r in enumerate(results[:10]):
        print(f'{i+1:4d} {r["lookback_days"]:5d} {r["top_k"]:3d} {r["rebalance_days"]:3d} '
              f'{r["min_momentum"]:8.3f} {r["return"]:9.2%} {r["max_dd"]:9.2%} {r["sharpe"]:8.2f}')

    # Save
    out_path = os.path.join(os.path.dirname(__file__), 'best_params.json')
    with open(out_path, 'w') as fp:
        json.dump({'method': 'grid_search', 'original': STRATEGY,
                   'best': results[0], 'all': results[:20]},
                  fp, indent=2, ensure_ascii=False)
    print(f'\nSaved: {out_path}')
    print(f'Best params: {results[0]}')


if __name__ == '__main__':
    main()
