"""Guards that keep results files honest: one network environment and one
terminal protocol per results.json."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

import t4_fast  # noqa: E402


@pytest.mark.parametrize('rows, env, ok', [
    ([{'env': 'ddpm:fast'}], 'ddpm:fast', True),
    ([{'env': 'ddpm:fast'}], 'ddpmpp:fast', False),
    ([{'env': 'ddpmpp:eager'}], 'ddpmpp:compile', True),   # both are the paper's fp32 maths
    ([{'env': 'ddpmpp:compile'}], 'ddpmpp:fast', False),
])
def test_check_environment(rows, env, ok):
    if ok:
        t4_fast.check_environment(rows, env)
    else:
        with pytest.raises(SystemExit):
            t4_fast.check_environment(rows, env)


@pytest.mark.parametrize('rows, terminal, ok', [
    ([{'terminal': 'none'}], 'none', True),
    ([{'terminal': 'none'}], 'tweedie', False),
    ([{'terminal': 'paper_table1'}], 'paper_table1', True),
    ([{'terminal': 'paper_table2'}], 'paper_table1', False),
])
def test_check_terminal(rows, terminal, ok):
    if ok:
        t4_fast.check_terminal(rows, terminal)
    else:
        with pytest.raises(SystemExit):
            t4_fast.check_terminal(rows, terminal)
