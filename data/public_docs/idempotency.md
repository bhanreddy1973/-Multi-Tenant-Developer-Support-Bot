# Idempotency

Send `Idempotency-Key: <uuid>` on `POST /v2/events`. Replays with the same key and identical body within 24 hours
return the original response. Reusing a key with a **different** body returns `ERR_IDEMPOTENCY_CONFLICT` (409).
