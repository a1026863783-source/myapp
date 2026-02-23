# PerfectDou WSL Backend

This backend exposes an HTTP API compatible with the frontend request schema:

- `POST /decide`
- `GET /health`

It runs under `python3.7` because `PerfectDou-main/perfectdou/env/encode.cpython-37m-...so` is Python 3.7 ABI.

## Bidding Policy (Calling Landlord)

`phase=calling` now prefers AlphaDou's supervised bidding model:

- weights default: `AlphaDou-main/baseline/SLModel/bid_weights_new.pkl`
- model architecture: AlphaDou `Net2`
- output mapping: score -> bid level `[0..3]`
- calling priority: external bidding endpoint -> local AlphaDou adapter -> heuristic fallback

If AlphaDou model cannot be loaded (e.g. no `torch` / missing weights), backend auto-falls back to the previous heuristic policy.

### Bid Level to Frontend Action Mapping

- `0`: click `不叫` or `不抢`
- `1`: click `叫地主` or `抢地主`, then click `不加倍`
- `2`: click `叫地主` or `抢地主`, then click `加倍`
- `3`: click `叫地主` or `抢地主`, then click `超级加倍`

Backend `phase=calling` response now includes:

```json
{
  "action": "call",
  "value": true,
  "bid_level": 2
}
```

### External Bidding Endpoint (Optional)

If you already run an external AlphaDou bidding service, backend can call it first:

```bash
PERFECTDOU_ALPHADOU_BID_ENDPOINT=http://127.0.0.1:5001 ./scripts/run_perfectdou_backend_wsl.sh
```

Optional environment variables:

- `PERFECTDOU_DISABLE_ALPHADOU_BID=1` force disable AlphaDou bidding
- `PERFECTDOU_ALPHADOU_BID_WEIGHTS=/abs/or/relative/path/to/bid_weights_new.pkl`
- `PERFECTDOU_ALPHADOU_BID_ENDPOINT=http://127.0.0.1:5001` (or direct `/bid` path)
- `PERFECTDOU_ALPHADOU_BID_TIMEOUT=0.4`
- `PERFECTDOU_ALPHADOU_CALL_MIN_LEVEL=1|2|3` (default `1`)
- `PERFECTDOU_ALPHADOU_BID_ONE`, `PERFECTDOU_ALPHADOU_BID_TWO`, `PERFECTDOU_ALPHADOU_BID_THREE` to override score thresholds

## Start (WSL)

```bash
./scripts/run_perfectdou_backend_wsl.sh
```

Server default:

- `http://0.0.0.0:5000`
- `http://localhost:5000` (reachable from Windows via WSL localhost forwarding)

## Smoke Check

After the backend is up:

```bash
python3 scripts/project_self_check.py --skip-tests --smoke-base-url http://127.0.0.1:5000
```

## Request example

```json
{
  "phase": "playing",
  "my_position": "landlord",
  "my_hand": ["3", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "小王", "大王"],
  "played_history": [
    {"player": "left", "cards": ["3", "3"]},
    {"player": "top", "cards": []}
  ],
  "last_played": ["3", "3"],
  "is_my_turn": true
}
```

## Response example

```json
{
  "action": "play",
  "cards": ["4", "4"]
}
```

or

```json
{
  "action": "pass"
}
```
