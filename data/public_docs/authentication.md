# Authentication and API keys

## Key types
| Prefix | Environment | Notes |
| --- | --- | --- |
| `rp_live_` | Production | Billable. Subject to production rate limits. |
| `rp_test_` | Sandbox | Free. Events are never delivered to external endpoints. |

## Key IDs
Each key has an ID like `kid_9f2a...`. Key IDs appear in logs and are safe to share with support.

## Scopes
Keys carry scopes: `events:write`, `events:read`, `webhooks:manage`, `logs:read`.
A request outside the key's scopes fails with `ERR_KEY_SCOPE` (HTTP 403).

## Revocation and expiry
Revoked keys fail immediately with `ERR_KEY_REVOKED` (HTTP 401). Keys can carry an optional expiry date;
expired keys fail with `ERR_KEY_EXPIRED` (HTTP 401). Revocation cannot be undone. Create a new key instead.
