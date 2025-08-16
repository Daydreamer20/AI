import time

import sys
from pathlib import Path

# ensure local repo root is first on sys.path so imports resolve locally
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

# optionally load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from scripts.fetch_and_train import main


def run_loop(interval=60):
    try:
        while True:
            main()
            time.sleep(interval)
    except KeyboardInterrupt:
        print('Stopped')


if __name__ == '__main__':
    run_loop(300)  # default every 5 minutes
