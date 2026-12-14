# Bakery orders

- A `bakery_order` (also called the ticket) shows as e.g. `order_7 (pie, pending)`. Coins alone do not fill it.
- The recipe it needs is on a `chalkboard`, usually at another stall. `read(chalkboard)` to learn it.
- Stand at the bakery and bake the recipe exactly: `bake(order_7, RECIPE)`.
- The order then completes and the baker hands over coins.
- Do not guess the recipe; a wrong bake only wastes a turn. Find the chalkboard first.
- Note the recipe the moment you read it, so you never walk back to the chalkboard.
