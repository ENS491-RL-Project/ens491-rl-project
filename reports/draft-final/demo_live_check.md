# Live demo check (2026-12-20)

Run while updating Section 4.7 of the Draft Final Report, to check what the report says about the
two live scenes. `python scripts/demo_server.py --port 8765` from `main` @ `6498e43`, Windows laptop, CPU.
Claims D4, D5 in `claims.md`. Nothing was written to `runs/` (the server uses a temp folder).

| Request | Response (abridged) |
|---|---|
| `GET /api/run?arm=system&task=unlockpickup&seed=123456` | success, 23 steps, recognised as UnlockPickup after 12 steps, root `{2,2} unlock_pickup` |
| `GET /api/run?arm=system&task=doorkey&seed=271136090` (a final-test layout) | `{"error": "this seed belongs to the final test set and is never used in the demo"}` |
| `POST /api/add_task` (train seed 3738) | state `registered`, STABLE; skill `{2,1} live_doorkey_composite` over `get_key`, `open_door`, `go_to_goal`, `unlock_door`; own env steps 42,639; wall 55.9 s including the 50-episode acceptance checks; held-out 50/50 (Wilson lower 0.929), mean length 14.24 |

One run on one machine: an illustration of the demo, not a measurement. The report's cost numbers
come from the growth pilot (claims G1–G5).
