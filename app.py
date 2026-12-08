#!/usr/bin/env python3
"""One command runs the data, model, and web-app pipeline:  python app.py

  1. gets the ISOT dataset (data/raw/ if present, otherwise downloads it)
  2. cleans it and builds train/val/test splits (skipped if already done)
  3. trains the LSTM + a TF-IDF baseline and integrates an available BiRNN checkpoint
  4. starts the web app without opening a browser tab
"""
import argparse, os, sys, threading, warnings, webbrowser
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore", message=".*passed an input with a mask.*")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def step(msg):
    print(f"\n=== {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="tiny synthetic dataset, ~1 minute, NOT a real model (kept in demo_run/)")
    ap.add_argument("--retrain", action="store_true", help="train the models again")
    ap.add_argument("--rebuild-data", action="store_true", help="redo cleaning and splits")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5057)
    browser = ap.add_mutually_exclusive_group()
    browser.add_argument("--open-browser", dest="open_browser", action="store_true",
                         help="open the app in your default browser")
    browser.add_argument("--no-browser", dest="open_browser", action="store_false",
                         help=argparse.SUPPRESS)
    ap.set_defaults(open_browser=False)
    ap.add_argument("--no-serve", action="store_true", help="only prepare data and train")
    a = ap.parse_args()

    base = ROOT / "demo_run" if a.demo else ROOT
    raw, proc, models, results = (base / p for p in ("data/raw", "data/processed", "models", "results"))
    from src import data, train

    step("1/4 Dataset")
    if a.demo:
        from src.demo_data import make_demo
        if not (raw / "True.csv").exists():
            make_demo(raw)
        print("  using synthetic demo data")
    else:
        data.ensure_raw(raw)

    step("2/4 Cleaning and splits")
    if a.rebuild_data or not data.splits_exist(proc):
        data.build_splits(raw, proc)
        a.retrain = True        # new splits invalidate old models
    else:
        print("  already done (use --rebuild-data to redo)")

    step("3/4 Training")
    if a.retrain or not train.is_trained(models):
        train.run(proc, models, results, epochs=a.epochs, batch_size=a.batch_size, demo=a.demo)
    else:
        print("  trained models found (use --retrain to train again)")

    if not a.demo and (models / "best_model.pt.zip").is_file():
        step("Integrating teammate BiRNN")
        from src.birnn import integrate_checkpoint
        integrate_checkpoint(proc, models, results)

    if a.no_serve:
        return
    step("4/4 Web app")
    from webapp.server import create_app
    app = create_app(models)
    url = f"http://{a.host}:{a.port}"
    print(f"  open {url}   (Ctrl+C to stop)")
    if a.open_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        app.run(host=a.host, port=a.port, threaded=True)
    except OSError as e:
        raise SystemExit(f"Cannot start on port {a.port}: {e}\nTry: python app.py --port {a.port + 1}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
