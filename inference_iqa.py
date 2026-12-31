"""Compatibility entry point for the original single-metric demo."""

from pyiqa import pyiqa_cmd


def main():
    """Run the shared CLI with the demo defaults and legacy CSV option."""
    pyiqa_cmd.main(demo=True)


if __name__ == '__main__':
    main()
