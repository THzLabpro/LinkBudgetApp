"""Desktop and batch entry point for LinkBudgetApp."""
import sys


def run(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] != '--open':
        from link_budget_app.cli import main
        return main(args)
    from link_budget_app.link_gui import main
    if args:
        from argparse import ArgumentParser
        from pathlib import Path
        from link_budget_app.link_cases import load_case
        parser = ArgumentParser(description='打开链路方案')
        parser.add_argument('--open', type=Path, required=True)
        path = parser.parse_args(args).open
        try:
            case, scan = load_case(path, with_scan=True)
        except FileNotFoundError:
            parser.exit(2, '找不到方案文件。\n')
        except ValueError as error:
            parser.exit(2, f'{error}\n')
        return main(case, scan)
    return main()


if __name__ == '__main__':
    raise SystemExit(run())
