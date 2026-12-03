## resource_packing_self_play

![tests](https://github.com/Wang-Xiaoyang/resource_packing_self_play/actions/workflows/tests.yml/badge.svg)

This is the code of our paper "Self-play learning strategies for resource assignment in Open-RAN networks".

Please use different branches for training, testing (validation), and comparison with heuristic methods.

`bin_packing_various_height`: training.

`validate_bin_packing`: validation of trained models.

`vanilla-MCTS`: vanilla MCTS method. This branch also contains a file for generating .gif files of bin packing results (for demo).

`HVRAA-heuristics`: heuristic method.

`lego-heuristic`: heuristic method.

### Running the tests

The tests need only numpy and pytest (no GPU, torch or wandb). From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy<2" pytest
.\.venv\Scripts\python.exe -m pytest -q
```

On Linux or macOS, use `python3.11 -m venv .venv` and `.venv/bin/python` instead.

They check that the item generator tiles the bin, that legal moves on an empty bin place the whole item, that random episodes terminate with zero reward for incomplete packings and at most 1 otherwise, and that MCTS (driven by a dummy network) returns a probability distribution over legal moves only.

### Known issues

`Bin.get_moves_for_square` (`xw_mcts/binpacking/BinPackingLogic.py`) accepts a placement when the item's columns contain enough empty cells, without checking that enough whole rows are free. In that case only part of the item is placed and the rest is discarded. The results in the paper were produced with this behaviour, and it is kept unchanged so that the code matches the paper. It can only lower rewards, never raise them: an episode that discards part of an item ends with an incomplete packing, which scores 0. The test `test_valid_move_on_partly_filled_bin_places_the_whole_item` documents the issue and is marked as an expected failure.

----Please ignore----

`master`: not in use.

`bin_packing_single_height`: training using single height samples. This is not what we did in the paper.

```
@article{wang2022self,  
  title={Self-play learning strategies for resource assignment in Open-RAN networks},  
  author={Wang, Xiaoyang and Thomas, Jonathan D and Piechocki, Robert J and Kapoor, Shipra and Santos-Rodr{\'\i}guez, Ra{\'u}l and Parekh, Arjun},  
  journal={Computer Networks},  
  pages={108682},  
  year={2022},  
  publisher={Elsevier}  
}
```
