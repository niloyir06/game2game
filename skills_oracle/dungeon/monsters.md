# Monsters

- A monster guards one exit of its room, e.g. `north (guarded by troll)`. Its other exits are free.
- Make it flee with its weakness item from your inventory:
  - `use(lit_torch, troll)`
  - `use(silver_dagger, wraith)`
  - `use(salt, slime)`
- Weakness items are not used up; you keep them.
- Using the wrong item on a monster, or walking into the exit it guards, costs 1 HP and you do not pass. Never try to walk past.
- Unsure which item? `examine(troll)` (or wraith, slime) gives a hint.
- Crafted weaknesses: `combine(torch, flint)` makes lit_torch, `combine(dagger, silver_dust)` makes silver_dagger. Salt is picked up as is.
- Once the monster flees, the exit it guarded is clear.
