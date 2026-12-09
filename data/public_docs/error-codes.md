# Error codes

| Code | HTTP | Meaning | What to do |
| --- | --- | --- | --- |
| `ERR_KEY_INVALID` | 401 | Key not recognised. | Check for typos and test/live mix-ups. |
| `ERR_KEY_REVOKED` | 401 | Key was revoked. | Create a new key; revocation is permanent. |
| `ERR_KEY_EXPIRED` | 401 | Key passed its expiry date. | Create a new key. |
| `ERR_KEY_SCOPE` | 403 | Key lacks the scope for this call. | Add the scope or use a different key. |
| `ERR_RATE_LIMITED` | 429 | Too many requests. | Honour `Retry-After`; back off with jitter. |
| `ERR_PAYLOAD_TOO_LARGE` | 413 | Event body over 256 KB. | Send a reference URL instead of the full payload. |
| `ERR_IDEMPOTENCY_CONFLICT` | 409 | Same `Idempotency-Key` reused with a different body within 24 h. | Generate a new key per logical operation. |
| `ERR_WH_SIG_MISMATCH` | 401 (from your endpoint) | Your endpoint rejected the signature. | Verify with the current secret over raw body bytes; check for a recent rotation. |
| `ERR_WH_TIMEOUT` | n/a | Endpoint did not answer within 10 s. | Acknowledge fast, process async. |
| `ERR_WH_ENDPOINT_GONE` | 410 (from your endpoint) | Endpoint returned 410; it has been disabled. | Fix the URL and re-enable the endpoint. |
| `ERR_WH_TLS` | n/a | TLS handshake to your endpoint failed. | Check the certificate chain and expiry. |
