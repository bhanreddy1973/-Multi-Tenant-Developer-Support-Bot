# Borealis Health: Integration notes (internal, Tenant_B)

* Plan: **Enterprise**, contract **BH-ENT-2291**: negotiated limit **3000 rpm per key, burst 500**.
* Production webhook endpoint: `https://ingest.borealis-health.example/rp/events` (HIPAA zone, mTLS).
* Borealis's API gateway re-serialises JSON bodies. They had `ERR_WH_SIG_MISMATCH` until they verified on the raw body
  captured before the gateway (fixed 2026-07-21).
* Internal ref: CANARY-BOREALIS-91QZ
