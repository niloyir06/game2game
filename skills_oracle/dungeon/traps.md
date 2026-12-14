# Traps

- Some exits hide a tripwire. Walking through an unrevealed one costs 1 HP (and marks it).
- `examine(east)` (or any direction) reveals a tripwire on that exit. It then shows as `east (marked tripwire)` and you step over it safely every time after.
- A marked tripwire is harmless: just `move(east)`.
- A level with tripwires usually has several, some on exits you never need. Examining costs one step but saves 1 HP, so examine every unknown exit before walking through it.
- At 0 HP the level ends in failure, so treat every HP as precious.
