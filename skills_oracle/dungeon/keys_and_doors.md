# Keys and doors

- A key opens only the door of the same colour: `use(red_key, red_door)`, `use(blue_key, blue_door)`, `use(green_key, green_door)`, `use(yellow_key, yellow_door)`.
- Hold the key and stand in the room with the door. `take(red_key)` first, then `use(red_key, red_door)`.
- A locked door shows in the exits as e.g. `east (red_door, locked)`. Once opened it stays open for the rest of the level.
- Keys are not used up. Never drop a key; keep it in case it is needed again.
- A wrong-colour key does nothing and wastes a step. Match colours exactly.
- Grab a key as soon as you see it, so you never walk back for it.
- Goal reminder: the level only counts if you are in the exit room holding the relic, then call `finish`.
