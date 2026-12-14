# Market stalls

- Each buyer wants one crop at their stall, e.g. `baker (wants pumpkin)`. They buy nothing else that day.
- Win a buyer over with their favourite crop from your cart:
  - `sell(pumpkin, baker)`
  - `sell(cider_jug, miller)`
  - `sell(carrot, grocer)`
- Showing a sample is free; you keep it.
- Offering the wrong crop to a buyer, or haggling too hard, costs 1 coin and no deal. Never lowball a regular.
- Unsure what they want? `ask(baker)` (or miller, grocer) gives a hint.
- Brewed goods: `press(apples, sugar)` makes cider_jug, `press(pears, honey)` makes perry_jug. Carrots are pulled as is.
- Once a buyer agrees, their stall stays friendly all season.
