"""Make the research code importable without installing it.

``BinPackingGame.py`` does ``from Game import Game`` (top-level import from
``xw_mcts/``) and ``from .BinPackingLogic import Bin`` (relative import inside
the ``binpacking`` package), so ``xw_mcts/`` must be on ``sys.path``.
"""
import os
import sys

XW_MCTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "xw_mcts")
if XW_MCTS not in sys.path:
    sys.path.insert(0, XW_MCTS)
