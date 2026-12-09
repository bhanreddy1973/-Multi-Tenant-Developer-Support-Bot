# Webhooks

## Signatures
Every delivery includes the header `Relaypoint-Signature: t=<unix_ts>,v1=<hex>` where `v1` is
`HMAC_SHA256(signing_secret, "<t>.<raw_request_body>")`.

**Always verify against the raw request body bytes.** Frameworks that parse and re-serialise JSON
(changing whitespace or key order) will produce `ERR_WH_SIG_MISMATCH` on your side.

## Rotating the signing secret
In **Dashboard → Webhooks → Endpoint → Rotate secret** you can choose:

* **Rotate immediately**: the old secret stops working at once. Every delivery signed after the rotation
  uses the new secret. If your endpoint still verifies with the old secret, deliveries fail with HTTP 401
  from your endpoint, logged as `ERR_WH_SIG_MISMATCH`.
* **Rotate with 24h overlap**: deliveries carry two `v1` signatures (old and new) for 24 hours.

After rotating immediately, deploy the new `whsec_` secret to your endpoint, then use **Replay failed
deliveries** for the affected window.

## Timeouts
Your endpoint must return a 2xx within **10 seconds**. Slower responses are logged as `ERR_WH_TIMEOUT` and retried.
Acknowledge first and process asynchronously.

## Gone endpoints
If your endpoint returns HTTP **410 Gone**, Relaypoint immediately **disables** the endpoint (`ERR_WH_ENDPOINT_GONE`)
and stops retrying. Re-enable it in the dashboard after fixing the URL.
