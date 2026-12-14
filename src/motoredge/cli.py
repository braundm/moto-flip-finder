import argparse
import json
from pathlib import Path
from motoredge.engine import command, connect


def main():
    parser = argparse.ArgumentParser(prog="motoredge")
    parser.add_argument("action", choices=["scan", "list", "kas", "predictions"])
    parser.add_argument("--source", choices=["OLX", "OTOMOTO", "OTOMOTO_MOTO", "KRK", "Moto"], default="OLX")
    parser.add_argument("--url", default="")
    parser.add_argument("--pages", choices=["1", "2", "3", "4", "5", "all"], default="1")
    parser.add_argument("--file", type=Path)
    args = vars(parser.parse_args())
    if args["action"] in ("kas", "predictions"):
        if not args["file"]:
            parser.error("Podaj --file")
        args["text"] = args["file"].read_text(encoding="utf-8-sig")
    print(json.dumps(command(connect(), args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
