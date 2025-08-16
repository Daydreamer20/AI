import importlib.util
from pathlib import Path
from pathlib import Path as P


def load_local_bybit():
    repo_root = P(__file__).resolve().parents[1]
    mod_path = repo_root / 'src' / 'bybit.py'
    spec = importlib.util.spec_from_file_location('local_bybit', str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f'Could not load local bybit at {mod_path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    Path('data').mkdir(exist_ok=True)
    mod = load_local_bybit()
    df = mod.fetch_klines('BTCUSDT', interval='1', limit=200)
    out = 'data/bybit_BTCUSDT_1m.csv'
    df.to_csv(out, index=False)
    print('Wrote', out)


if __name__ == '__main__':
    main()
