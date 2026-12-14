# Inscriptions

- A `sealed_door` (also called the plaque) shows as e.g. `west (sealed_door, closed)`. No key opens it.
- The word that opens it is on a `mural`, usually in another room. `examine(mural)` to read it.
- Stand in the sealed_door's room and write the word exactly: `write(sealed_door, WORD)`.
- The sealed_door then opens and you can move through.
- Do not guess the word; a wrong write only wastes a step. Find the mural first.
- Note the word the moment you read it, so you never walk back to the mural.
