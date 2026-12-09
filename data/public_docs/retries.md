# Retry schedule

Failed webhook deliveries (non-2xx, timeout, connection error) are retried with exponential backoff:
1 min, 5 min, 30 min, 2 h, 6 h, 24 h (6 retries, 7 attempts in total).

If every attempt for an endpoint fails for **72 consecutive hours**, the endpoint is automatically disabled
and the account owner is emailed. 410 responses disable the endpoint immediately (see webhooks.md).
