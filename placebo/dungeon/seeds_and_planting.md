# Seeds and planting

- Each seed grows only in soil of its matching type: `sow(pumpkin_seed, clay_bed)`, `sow(carrot_seed, sandy_bed)`, `sow(bean_seed, loam_bed)`, `sow(onion_seed, peat_bed)`.
- Hold the seed packet and stand at the bed. `buy(pumpkin_seed)` at the stall first, then `sow(pumpkin_seed, clay_bed)`.
- A bare bed shows in the field list as e.g. `clay_bed (empty, dry)`. After sowing, `water(clay_bed)` once per season.
- Seed packets hold five sowings. Never sell a half-used packet; it is worth almost nothing.
- A seed in the wrong soil wilts and wastes a turn. Match soil types carefully.
- Buy seed as soon as the stall opens, so you never queue twice.
- Goal reminder: the season only scores if your barn holds the prize marrow at the harvest fair, then call `show(marrow)`.
