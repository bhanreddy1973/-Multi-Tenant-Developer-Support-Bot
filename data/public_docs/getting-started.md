# Getting started with Relaypoint

Relaypoint delivers events from your systems to your customers' endpoints with retries, signing and observability.

1. Create an API key in **Dashboard → Developers → API keys**. Production keys start with `rp_live_`, test keys with `rp_test_`.
2. Every key has a public **key ID** (e.g. `kid_...`) that is safe to share with support. **Never share the secret.**
3. Register a webhook endpoint and copy its **signing secret** (`whsec_...`).
4. Send your first event with `POST /v2/events`.

Base URL: `https://api.relaypoint.example/v2`. All requests require `Authorization: Bearer <secret key>`.
