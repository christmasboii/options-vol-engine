"""Command line: ``optvol download | price | iv | run | figures``."""

from __future__ import annotations

import argparse
import importlib
import math
import sys
from pathlib import Path

from . import black, mc, tree

STAGES = {"validation": "validate", "surface": "surface", "forecast": "forecast", "hedging": "hedging"}


def _positive(text: str) -> float:
    value = float(text)  # argparse turns a ValueError into a usage message
    if not (value > 0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError(f"must be a positive number, got {text}")
    return value


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="optvol", description="Options pricing and volatility research.")
    commands = parser.add_subparsers(dest="command", required=True)

    contract = argparse.ArgumentParser(add_help=False)
    underlying = contract.add_mutually_exclusive_group(required=True)
    underlying.add_argument("--forward", type=_positive, help="forward price (Black-76)")
    underlying.add_argument("--spot", type=_positive, help="spot price (Black-Scholes-Merton)")
    contract.add_argument("--strike", type=_positive, required=True)
    expiry = contract.add_mutually_exclusive_group(required=True)
    expiry.add_argument("--days", type=_positive, help="calendar days to expiry")
    expiry.add_argument("--tau", type=_positive, help="years to expiry")
    contract.add_argument("--type", choices=("call", "put"), required=True)
    contract.add_argument("--rate", type=_finite, default=0.0, help="continuous interest rate, e.g. 0.05")
    contract.add_argument("--div", type=_finite, default=0.0, help="continuous dividend yield (with --spot)")

    p = commands.add_parser("price", parents=[contract], help="price one option and show its greeks")
    p.add_argument("--vol", type=_positive, required=True, help="annual vol as a decimal, e.g. 0.55")
    p.add_argument("--model", choices=("black", "bs", "tree", "mc"),
                   help="default: black with --forward, else bs")
    p.add_argument("--american", action="store_true", help="early exercise (tree only)")
    p.add_argument("--steps", type=int, default=500, help="tree steps")
    p.add_argument("--paths", type=int, default=200_000, help="Monte Carlo paths")
    p.add_argument("--seed", type=int, default=0, help="Monte Carlo seed")

    p = commands.add_parser("iv", parents=[contract], help="implied vol from a price")
    p.add_argument("--price", type=_positive, required=True)

    commands.add_parser("download", help="download the public Binance files")
    p = commands.add_parser("run", help="reproduce results/*.json")
    p.add_argument("stage", nargs="?", default="all", choices=(*STAGES, "all"))
    commands.add_parser("figures", help="draw figures/ from results/")
    return parser


def _price(args) -> None:
    tau, is_call = args.tau or args.days / 365.25, args.type == "call"
    model = args.model or ("black" if args.forward else "bs")
    if args.american and model != "tree":
        raise ValueError("--american needs --model tree")
    if model == "black":
        if args.forward is None:
            raise ValueError("--model black needs --forward")
        inputs = (args.forward, args.strike, tau, args.vol, is_call, math.exp(-args.rate * tau))
        value, greeks = black.price(*inputs), black.greeks(*inputs)
    else:
        # A forward behaves like a spot whose dividend yield equals the interest rate: it has no drift.
        spot, q = (args.spot, args.div) if args.spot else (args.forward, args.rate)
        inputs = (spot, args.strike, tau, args.vol, is_call, args.rate, q)
        if model == "bs":
            value, greeks = black.bs_price(*inputs), black.bs_greeks(*inputs)
        elif model == "tree":
            value = tree.binomial_price(*inputs, args.steps, args.american)
            greeks = tree.binomial_greeks(*inputs, args.steps, args.american)
            if math.isnan(value):
                raise ValueError("up probability is outside [0, 1]; use more --steps")
        else:
            result = mc.mc_european(*inputs, n_paths=args.paths, seed=args.seed)
            value, greeks = result.price, {"stderr": result.stderr}  # no greeks from Monte Carlo
    if not math.isfinite(value):
        raise ValueError("no finite price for these inputs")
    for name, x in {"price": value, **greeks}.items():
        print(f"{name:<7}{x:>16.6f}")


def _iv(args) -> None:
    tau = args.tau or args.days / 365.25
    forward = args.forward or args.spot * math.exp((args.rate - args.div) * tau)
    df = math.exp(-args.rate * tau)
    vol = black.implied_vol(args.price, forward, args.strike, tau, args.type == "call", df)
    if math.isnan(vol):
        raise ValueError("no implied vol: the price is outside the no-arbitrage bounds")
    print(f"{vol:.6f}")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if getattr(args, "forward", None) and args.div:
        parser.error("--div only applies to --spot; a forward already includes dividends")
    try:
        if args.command == "price":
            _price(args)
        elif args.command == "iv":
            _iv(args)
        elif args.command == "download":
            from . import data

            data.download()
        elif args.command == "run":
            for stage in STAGES if args.stage == "all" else [args.stage]:
                print(f"running {stage} ...", flush=True)
                importlib.import_module(f"optvol.{STAGES[stage]}").run(Path("results"))
        else:
            importlib.import_module("optvol.plots").make_all(Path("results"), Path("figures"))
    except MemoryError:
        print("optvol: error: not enough memory; use fewer --paths or --steps", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        # In research runs a ValueError would be a bug, so let its traceback through.
        if isinstance(error, ValueError) and args.command not in ("price", "iv"):
            raise
        print(f"optvol: error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
