"""Unit tests for the 2D bin-packing game and the self-play MCTS.

These tests use numpy and pytest only. They never import torch, wandb,
``main_bpp.py`` (which calls ``wandb.init`` at import time) or the PyTorch
network: MCTS is driven by a dummy network instead.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from binpacking.BinPackingGame import BinPackingGame, ItemsGenerator
from MCTS_bpp import MCTS

# Small problems keep the suite fast: (bin_width, bin_height, num_items).
SIZES = [(6, 6, 3), (6, 6, 4), (5, 8, 4)]
SEEDS = range(25)
ALPHA = 0.75  # ranked-reward percentile used in main_bpp.py


def item_area(item_board):
    return int(np.sum(item_board))


def bin_area(board):
    return int(np.sum(board))


def random_rollout(game, items, rng):
    """Play uniformly random valid moves until the game has no valid moves.

    Returns the final (bin + items) state and the number of moves made.
    """
    board = game.getInitBoard()
    items_board = game.getInitItems(items)
    steps = 0
    while True:
        state = game.getBinItem(board, items_board)
        if not game.has_valid_moves(state):
            return state, steps
        action = rng.choice(np.flatnonzero(game.getValidMoves(state)))
        board, items_board = game.getNextState(board, action, items_board)
        steps += 1
        assert steps <= game.num_items, "rollout made more moves than there are items"


# --------------------------------------------------------------------------
# ItemsGenerator
# --------------------------------------------------------------------------

@pytest.mark.parametrize("w,h,n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_generator_is_deterministic_per_seed(w, h, n, seed):
    gen = ItemsGenerator(w, h, n)
    assert gen.items_generator(seed) == gen.items_generator(seed)


@pytest.mark.parametrize("w,h,n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_generator_returns_n_items_that_tile_the_bin(w, h, n, seed):
    # The generator starts from one item equal to the bin and repeatedly
    # splits an item in two along x or y (a guillotine cut), so the items
    # are a partition of the bin.
    items = ItemsGenerator(w, h, n).items_generator(seed)
    assert len(items) == n
    assert sum(iw * ih for iw, ih, _, _ in items) == w * h

    covered = np.zeros((h, w), dtype=int)
    for iw, ih, x, y in items:
        assert iw >= 1 and ih >= 1
        assert 0 <= x and x + iw <= w and 0 <= y and y + ih <= h
        covered[y:y + ih, x:x + iw] += 1
    assert np.all(covered == 1), "items must cover the bin exactly once"


# --------------------------------------------------------------------------
# Board and item representation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("w,h,n", SIZES)
def test_init_board_is_empty_and_has_board_size(w, h, n):
    game = BinPackingGame(w, h, n, 1)
    board = game.getInitBoard()
    assert board.shape == game.getBoardSize() == (h, w)
    assert bin_area(board) == 0
    assert game.getActionSize() == w * n


@pytest.mark.parametrize("w,h,n", SIZES)
def test_bin_and_items_stack_to_state_tensor(w, h, n):
    game = BinPackingGame(w, h, n, 1)
    items = ItemsGenerator(w, h, n).items_generator(0)
    items_board = game.getInitItems(items)
    state = game.getBinItem(game.getInitBoard(), items_board)

    assert state.shape == (n + 1, h, w)
    assert bin_area(state[0]) == 0
    for k, (iw, ih, _, _) in enumerate(items):
        # Each item plane is an iw x ih block of ones in the top-left corner.
        expected = np.zeros((h, w), dtype=int)
        expected[:ih, :iw] = 1
        np.testing.assert_array_equal(state[k + 1], expected)


def test_string_representation_is_bytes_and_distinguishes_states():
    game = BinPackingGame(6, 6, 3, 1)
    items_board = game.getInitItems(ItemsGenerator(6, 6, 3).items_generator(0))
    s0 = game.getBinItem(game.getInitBoard(), items_board)
    action = int(np.flatnonzero(game.getValidMoves(s0))[0])
    s1 = game.getBinItem(*game.getNextState(s0[0], action, s0[1:]))

    assert isinstance(game.stringRepresentation(s0), bytes)
    assert game.stringRepresentation(s0) == game.stringRepresentation(s0.copy())
    assert game.stringRepresentation(s0) != game.stringRepresentation(s1)


# --------------------------------------------------------------------------
# Moves
# --------------------------------------------------------------------------

@pytest.mark.parametrize("w,h,n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_valid_first_move_places_the_whole_item(w, h, n, seed):
    game = BinPackingGame(w, h, n, 1)
    board = game.getInitBoard()
    items_board = game.getInitItems(ItemsGenerator(w, h, n).items_generator(seed))
    state = game.getBinItem(board, items_board)

    valid = np.flatnonzero(game.getValidMoves(state))
    assert len(valid) > 0
    for action in valid:
        item_idx, x = divmod(int(action), w)  # action = item_index * bin_width + x
        area = item_area(items_board[item_idx])
        assert area > 0, "a valid move must use an item that is not yet placed"

        new_board, new_items = game.getNextState(board, action, items_board)

        assert bin_area(new_board) - bin_area(board) == area
        assert item_area(new_items[item_idx]) == 0
        # Only the chosen item is consumed, and the inputs are not mutated.
        for k in range(n):
            if k != item_idx:
                np.testing.assert_array_equal(new_items[k], items_board[k])
        assert bin_area(board) == 0


def test_actions_index_item_then_x_position():
    # Item 0 is 2 wide, item 1 is 4 wide; an empty 6-wide bin accepts both
    # only at x = 0 (the left-adjacency rule).
    game = BinPackingGame(6, 6, 2, 1)
    items_board = game.getInitItems([[2, 3, 0, 0], [4, 3, 2, 0]])
    valid = game.getValidMoves(game.getBinItem(game.getInitBoard(), items_board))
    assert valid.shape == (game.getActionSize(),)
    assert list(np.flatnonzero(valid)) == [0 * 6 + 0, 1 * 6 + 0]


@pytest.mark.xfail(strict=True, reason=(
    "Known issue: get_moves_for_square only checks that the columns "
    "[x, x+w) hold at least w*h empty cells, not h fully empty rows. "
    "execute_move then fills fewer than h rows and the rest of the item "
    "is dropped. The episode still scores r = 0 because the packing is "
    "incomplete."))
def test_valid_move_on_partly_filled_bin_places_the_whole_item():
    # Bin 6x6 after placing a 2x4 item at x = 0: columns 0-1, rows 0-3 are full.
    game = BinPackingGame(6, 6, 2, 1)
    items_board = game.getInitItems([[2, 4, 0, 0], [4, 4, 2, 0]])
    board, items_board = game.getNextState(game.getInitBoard(), 0, items_board)
    assert bin_area(board) == 8

    # The 4x4 item at x = 0 is offered as valid, but only rows 4-5 are free.
    action = 1 * 6 + 0
    assert game.getValidMoves(game.getBinItem(board, items_board))[action] == 1
    new_board, _ = game.getNextState(board, action, items_board)
    assert bin_area(new_board) - bin_area(board) == 16


# --------------------------------------------------------------------------
# Episode end and reward
# --------------------------------------------------------------------------

@pytest.mark.parametrize("w,h,n", SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_random_rollout_terminates_and_reward_reflects_completeness(w, h, n, seed):
    game = BinPackingGame(w, h, n, 1)
    items = ItemsGenerator(w, h, n).items_generator(seed)
    total_area = w * h
    state, steps = random_rollout(game, items, np.random.default_rng(seed))

    assert steps <= n
    outcome, reward = game.getGameEnded(state, total_area, [], ALPHA)
    assert outcome == 1, "with an empty reward history every finished game is a win"

    complete = bin_area(state[0]) == total_area
    if complete:
        assert all(item_area(p) == 0 for p in state[1:])
    assert (reward > 0) == complete, "incomplete packing must give zero reward"
    assert 0 <= reward <= 1


@pytest.mark.parametrize("item_h", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", SEEDS)
def test_reward_in_taller_bin_is_bounded_by_one(item_h, seed):
    # As in training (CoachBPP.learn), items are generated for a bin of random
    # height and packed into a taller "virtual" bin, so 0 < r <= 1 is possible.
    w, h, n = 6, 6, 3
    game = BinPackingGame(w, h, n, 1)
    items = ItemsGenerator(w, item_h, n).items_generator(seed)
    total_area = w * item_h
    state, _ = random_rollout(game, items, np.random.default_rng(seed))

    _, reward = game.getGameEnded(state, total_area, [], ALPHA)
    complete = bin_area(state[0]) == total_area
    assert (reward > 0) == complete
    assert 0 <= reward <= 1


def test_game_not_ended_while_moves_remain():
    game = BinPackingGame(6, 6, 3, 1)
    items_board = game.getInitItems(ItemsGenerator(6, 6, 3).items_generator(0))
    state = game.getBinItem(game.getInitBoard(), items_board)
    assert game.getGameEnded(state, 36, [], ALPHA) == (0, [])


# --------------------------------------------------------------------------
# Ranked reward
# --------------------------------------------------------------------------

def _stacked_half_packing():
    """Two 2x2 items stacked in a 4-wide bin: area 8, height 4, so r = 2/4."""
    game = BinPackingGame(4, 6, 2, 1)
    game.getInitItems([[2, 2, 0, 0], [2, 2, 2, 0]])  # sets max_h = 2
    board = np.zeros((6, 4), dtype=int)
    board[0:4, 0:2] = 1
    total_board = np.array([board, np.zeros_like(board), np.zeros_like(board)])
    return game, total_board, 8


def test_ranked_reward_raw_score():
    game, total_board, area = _stacked_half_packing()
    outcome, r = game.getRankedReward(total_board, area, [], ALPHA)
    assert r == pytest.approx(0.5)
    assert outcome == 1


def test_ranked_reward_compares_with_alpha_percentile():
    game, total_board, area = _stacked_half_packing()
    # Threshold is sorted(history)[floor(len * alpha) - 1].
    history = [0.1, 0.2, 0.3, 0.9]  # floor(4 * 0.75) - 1 = 2 -> threshold 0.3
    assert game.getRankedReward(total_board, area, history, ALPHA)[0] == 1
    history = [0.6, 0.7, 0.8, 0.9]  # threshold 0.8
    assert game.getRankedReward(total_board, area, history, ALPHA)[0] == -1


def test_ranked_reward_does_not_mutate_history():
    game, total_board, area = _stacked_half_packing()
    history = [0.9, 0.1, 0.5]
    game.getRankedReward(total_board, area, history, ALPHA)
    assert history == [0.9, 0.1, 0.5]


def test_ranked_reward_short_history_wraps_to_maximum():
    """Documents current behaviour when floor(len(history) * alpha) == 0.

    The index becomes -1, so the threshold is the *largest* reward in the
    history, not the smallest. With alpha = 0.75 (the value used in
    main_bpp.py) this only happens for a history of length 1, where the
    smallest and largest reward are the same, so training is not affected.
    It does matter for alpha < 0.5.
    """
    game, total_board, area = _stacked_half_packing()  # r = 0.5

    # alpha = 0.75, one entry: index -1 == index 0, no difference.
    assert game.getRankedReward(total_board, area, [0.4], ALPHA)[0] == 1
    assert game.getRankedReward(total_board, area, [0.6], ALPHA)[0] == -1

    # alpha = 0.4, two entries: floor(0.8) - 1 = -1 -> threshold is max = 0.9,
    # so r = 0.5 counts as a loss even though it beats the lower reward 0.2.
    assert game.getRankedReward(total_board, area, [0.2, 0.9], 0.4)[0] == -1


# --------------------------------------------------------------------------
# MCTS with a dummy network
# --------------------------------------------------------------------------

class ZeroNet:
    """Stand-in for the PyTorch network: all-zero policy and zero value.

    All-zero priors make MCTS fall back to a uniform prior over legal moves.
    """

    def __init__(self, action_size):
        self.action_size = action_size
        self.calls = 0

    def predict(self, board):
        self.calls += 1
        return np.zeros(self.action_size), 0.0


@pytest.mark.parametrize("w,h,n", SIZES)
@pytest.mark.parametrize("seed", range(5))
def test_mcts_action_prob_is_a_distribution_over_legal_moves(w, h, n, seed):
    np.random.seed(seed)
    game = BinPackingGame(w, h, n, 1)
    items_board = game.getInitItems(ItemsGenerator(w, h, n).items_generator(seed))
    state = game.getBinItem(game.getInitBoard(), items_board)
    net = ZeroNet(game.getActionSize())
    args = SimpleNamespace(numMCTSSims=15, cpuct=1.0, alpha=ALPHA)

    probs = np.array(MCTS(game, net, args).getActionProb(state, w * h, [], greedy_a=1))

    valid = game.getValidMoves(state)
    assert probs.shape == (game.getActionSize(),)
    assert probs.sum() == pytest.approx(1.0)
    assert np.all(probs >= 0)
    assert np.all(probs[valid == 0] == 0), "illegal moves must get zero probability"
    assert net.calls > 0


def test_mcts_greedy_returns_one_hot_on_legal_move():
    np.random.seed(0)
    game = BinPackingGame(6, 6, 3, 1)
    items_board = game.getInitItems(ItemsGenerator(6, 6, 3).items_generator(0))
    state = game.getBinItem(game.getInitBoard(), items_board)
    args = SimpleNamespace(numMCTSSims=15, cpuct=1.0, alpha=ALPHA)

    probs = np.array(MCTS(game, ZeroNet(game.getActionSize()), args)
                     .getActionProb(state, 36, [], greedy_a=0))

    assert probs.sum() == 1 and np.count_nonzero(probs) == 1
    assert game.getValidMoves(state)[int(np.argmax(probs))] == 1
