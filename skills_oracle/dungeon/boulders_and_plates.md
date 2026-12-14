# Boulders, plates and gates

- `push(boulder, east)` moves the boulder into the next room to the east, through an open, unguarded exit. You stay where you are; walk after it if you need to push again.
- A gate (`north (gate, shut)`) is open only while a boulder sits in the gate's plate room (the room containing the `plate`). Move the boulder out and the gate closes again.
- Standing on the plate yourself does nothing. Dropping items on it does nothing. Only a boulder holds it down.
- So: push the boulder room by room into the plate room, leave it there, then walk through the gate. Do not push it out again.
- A boulder cannot pass a locked door, a shut gate or an exit guarded by a monster. Clear the way first.
- Plan the route before pushing: every push and every move costs a step.
