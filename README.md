# skillgym

Text games for testing whether a language model can learn a skill from practice levels and use it on harder levels it has not seen.

There is one game so far, the Dungeon. A level is a grid of rooms with keys, doors, traps, monsters and crafting. Every level is generated with a seed and checked by a solver, so we know it can be finished.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

## Try it

```
uv run skillgym games list
uv run skillgym play --game dungeon --level tests/fixtures/dungeon/keys_basic.json --policy oracle
```

`play` runs one level and prints each move. `run` runs an experiment from a config in `configs/experiment/`, and `ui` opens a small web page for looking at past runs.

## Folders

- `src/skillgym/` - the game, level generator, solver, learner loop and grading
- `levels/` - fixed level sets (train, probe and test)
- `configs/` - experiment configs
- `prompts/` - prompts for the learner model
- `skills_oracle/`, `placebo/` - hand-written notes used as comparison points
- `rl/` - a C port of the Dungeon for training with [PufferLib-Transformer](https://github.com/niloyir06/PufferLib-Transformer), plus scripts to build level files and run curricula
- `tests/` - tests

## RL track

```
bash rl/make_levels.sh                       # build level files into rl/levels/
bash rl/install.sh /path/to/PufferLib-Transformer   # copy the game into that repo and build it
```

`rl/install.sh` runs under Linux or WSL.
