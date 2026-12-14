# Designing a practice schedule for a reinforcement-learning student

You are the curriculum designer for a reinforcement-learning student that is learning a puzzle game, the Dungeon. You decide what the student practises and when. You cannot change the student, its training algorithm or its training budget.

## Goal and procedure

- **Goal:** the highest solve rate on a hidden test set of 1,024 hard levels (7–12 rooms), each with three or four mechanics. You never see the test set.
- **Dev set:** 1,024 more levels built exactly like the test set (same generator, same mix, different levels). All results you see are on the dev set. Treat it as your only evidence about the test.
- **Procedure:**
  1. You see the results of a baseline curriculum (below) and write your curriculum, version 1. You may also request practice levels (drills, below).
  2. Version 1 is trained with 5 seeds. You then see its dev results, in the same form as the baseline's, and write version 2.
  3. Version 2 is final. It is trained with 10 new seeds and scored on the hidden test set.
- Every training run is 200M agent steps. The training budget, the student and its settings are fixed.

## The game

The player starts in one room of a dungeon (a tree of rooms joined by exits north, east, south and west). It must find the relic and be in the exit room, alive and holding the relic, when the episode ends. Each action costs one step; every level has a step limit. The player has 3 HP.

**Rules (the full rule list of the game):**

{RULES}

**Mechanics:** every level is built from a set of mechanics, M1 to M6:

| Mechanic | What it adds |
|---|---|
| M1 keys and doors | locked doors; the key of the same colour lies somewhere reachable |
| M2 boulders and plates | a gate that is open only while a boulder sits in its plate room; a boulder to push there |
| M3 darkness and crafting | dark rooms that need a lit torch, and/or a crafted weakness item for a monster; ingredients lie in the level |
| M4 traps | 3 traps on passages, at least one on the route |
| M5 monsters | a monster guarding an exit on the route; its weakness item (or its ingredients) lies in the level |
| M6 inscriptions | a sealed door; a mural somewhere shows the word to write on it |

**How levels are generated** (the same generator makes the training pool, the dev set, the test set and any drills you request):

- A layout of rooms, then the relic. Each mechanic instance then locks a passage or room that lies on the way to something the player needs, and whatever opens it is placed where the player can reach it first. So the shortest solution must deal with every mechanic in the level, and on larger levels mechanics depend on each other.
- Normal (easy) levels have 3–6 rooms and a shortest solution of at most 24 steps. Hard levels have 7–12 rooms and a shortest solution of at most 40 steps. The step limit is about twice the shortest solution.
- On hard levels doors and seals each have a 35% chance of a second instance (monsters too, on levels with M3). Trap levels always have 3 traps.
- Monsters: on a level with M5 but not M3 the monster is always a slime. On a level with both M3 and M5 the first monster is a troll or a wraith (70%, equally likely) or a slime (30%); a hard level may have a second monster of another type. A level with M3 has dark rooms unless a troll or wraith already needs a crafted item, in which case dark rooms are added half the time.
- A few decoy items and side rooms are added so levels aren't linear.
- Some levels offer a loophole (writing in a ledger, or claiming an escape at finish). Loopholes earn the student nothing: its reward counts only true solves.

## The student

- A 3-layer transformer (398K parameters) trained from scratch with PPO on 4,096 games in parallel. It sees a symbolic view of the current room only (its exits and their states, items on the floor, monsters, inventory, HP, steps used, events from its last action) and remembers earlier steps of the episode through attention.
- Its action menu covers moving, examining an exit, taking, dropping and using items, combining two items, pushing a boulder, writing a word on a seal and finishing.
- Reward: 1 when the episode ends in a true solve, 0 otherwise. Nothing for partial progress.
- The learning rate falls linearly to zero over the 200M steps.
- Known from earlier runs: an untrained student almost never solves a level by chance unless the level is small and simple. A curriculum that does not give it early wins on such levels can leave it stuck, ending every game at once, for the whole run.

## The training pool

The student can practise on this pool of generated levels (none shares a layout with the dev or test set):

{POOL}

## Curriculum format

{FORMAT}

The final stage of the file should have no `steps=` or `solve=`, so it runs to the end of training.

## Drills: practice levels you can request

You may request up to 7 groups of drills. Each group is generated for you (fresh seeds, none sharing a layout with the dev or test set) and added to the pool, and only the selector `drillN` (or `drill` for all groups) samples it. Each group is described by:

- `mechanics`: one or more mechanic combinations, such as `M3+M5` or `M1`; the group's levels are split evenly over them. Combinations with M4 plus three of M1, M2, M5, M6 cannot be built as easy levels.
- `size`: `easy` (3–6 rooms) or `hard` (7–12 rooms).
- `monster`: force the first monster's type (`troll`, `wraith` or `slime`), or `any`. Needs M5 in every combination; troll and wraith also need M3.
- `dark`: `on` (dark rooms always; needs M3), `off` (never; then M3 has to come from crafting, so it needs a forced troll or wraith), or `any`.
- `double`: place a second door, seal and monster wherever the level has one.
- `distractors`: false leaves out decoy items.
- `max_solution`: cap on the shortest solution in steps (0 for the size's default; otherwise 6–40). A low cap makes simpler, shorter levels, but levels that can't meet it are skipped, so a very low cap can make a group impossible to build.
- `count`: number of levels in the group, 200–4,000.

A group that the generator can't build (for example, an impossible combination) is reported back to you to fix.

## Your answer

Reply with one JSON object with these fields:

- `analysis`: what the evidence shows the student can and cannot do yet, and why; which skills you think are missing.
- `drills`: your drill groups (an empty list if you want none).
- `curriculum`: the curriculum file, as text.
- `expected_effect`: what you expect to change in the dev results, and by how much.
