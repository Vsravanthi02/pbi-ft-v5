"""
utils/logging.py
================
Lightweight terminal output helpers used across all pipeline modules.
"""

from __future__ import annotations

from src.constants import _LINE_WIDTH


def _banner(text: str) -> None:
    print(f"\n{'=' * _LINE_WIDTH}\n  {text}\n{'=' * _LINE_WIDTH}")


def _phase(n: int, total: int, msg: str) -> None:
    print(f"\n  +-- PHASE {n}/{total} " + "-" * 50)
    print(f"  |  {msg}")
    print(f"  +" + "-" * 58)


def _ok(msg: str) -> None:
    print(f"  [OK]  {msg}")


def _info(msg: str) -> None:
    print(f"  [..]  {msg}")


def _warn(msg: str) -> None:
    print(f"  [!!]  {msg}")
