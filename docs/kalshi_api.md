# Kalshi API Reference

> Load this file on demand — not loaded by default.

## SDK

Package: `kalshi-python-client` (wraps the REST API with RSA-PSS auth)

## Auth Flow

1. Generate RSA key pair: `openssl genrsa -out keys/kalshi_private.pem 2048`
2. Upload public key to Kalshi dashboard → get `API_KEY_ID`
3. Set `KALSHI_API_KEY_ID` and `KALSHI_PRIVATE_KEY_PATH` in `.env`

## Rate Limits (Basic tier)

- Read: 20 req/sec
- Write: 10 req/sec

## Weather Market Ticker Format

`KXTEMP-[CITY]-[DATE]-[BRACKET]` — fill in once confirmed from Kalshi docs.

## TODO

- Document exact SDK initialization pattern
- Document market lookup by ticker
- Document limit order placement + cancellation
