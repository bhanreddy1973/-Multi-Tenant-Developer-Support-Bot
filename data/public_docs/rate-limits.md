# Rate limits

| Plan | Requests per minute (per key) | Burst |
| --- | --- | --- |
| Sandbox (`rp_test_`) | 100 | 20 |
| Growth | 600 | 100 |
| Enterprise | Custom (by contract) | Custom |

Exceeding the limit returns HTTP 429 with `ERR_RATE_LIMITED` and a `Retry-After` header (seconds).
Use exponential backoff with jitter. To request a higher limit, contact your account manager. Limits
are set per contract and **are not shared or published across customers**.
