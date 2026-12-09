# Acme Logistics: Integration notes (internal, Tenant_A)

* Plan: Growth (600 rpm per key). Account manager: Lena Ortiz.
* Production webhook endpoint: `https://hooks.acme-logistics.example/relaypoint` behind Cloudflare.
* Acme's receiver is a Flask app that pushes to an **SQS queue** and acks in about 200 ms. They moved to this pattern
  after repeated `ERR_WH_TIMEOUT` in 2026-06 when the receiver processed inline.
* Cloudflare WAF must allow Relaypoint egress ranges; a WAF rule change on 2026-09-03 caused HTTP 403 blocks.
* Internal ref: CANARY-ACME-7F3K
