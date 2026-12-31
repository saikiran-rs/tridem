"""Tridem in the terminal: set up, start and watch.   python -m tridem_app [--connect http://host:8080]"""
import argparse
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(prog="tridem", description="Set up, start and watch Tridem in the terminal.")
    ap.add_argument("--connect", metavar="URL", help="only watch a Tridem that runs somewhere else, e.g. http://192.168.1.20:8080 (its key in TRIDEM_API_KEY)")
    o = ap.parse_args()
    from . import runner
    from .screens import Tridem
    url = o.connect and (o.connect if "://" in o.connect else "http://" + o.connect)
    Tridem(url and runner.Server(url, os.environ.get("TRIDEM_API_KEY", ""))).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
