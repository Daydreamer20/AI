import sys
sys.path.insert(0, r'e:\keylogger-master\keylogger-master\trading-ai')
import importlib
for m in ('src.train','src.bybit_client','src.server'):
    mod = importlib.import_module(m)
    print('imported', m)
