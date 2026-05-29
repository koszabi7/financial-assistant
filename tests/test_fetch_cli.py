from __future__ import annotations

import pytest

from market_digest.fetch import main


def test_fetch_cli_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as ei:
        main(["--help"])
    assert ei.value.code == 0
