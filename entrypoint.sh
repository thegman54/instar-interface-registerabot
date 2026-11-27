#!/bin/sh
# Fetch secrets from Infisical at startup, export as env vars, then exec the app.

if [ -n "$INFISICAL_URL" ] && [ -n "$INFISICAL_TOKEN" ] && [ -n "$INFISICAL_PROJECT_ID" ]; then
    # RETRY, THEN FAIL (2026-11-27). On 11-25 13:24 the server rebooted and this container came
    # up before Infisical: one fetch, "Connection refused", no ACCOUNT_ID/KEY, so the bridge fell
    # back to per-slug mode, which carries chat but DROPS every ui_event. Every page press was
    # silently lost for two days. Retry for ~2 min; if Infisical still has nothing, exit non-zero
    # so the restart policy (unless-stopped) tries again, instead of running degraded.
    echo "Fetching secrets from Infisical..."
    tries=0
    while :; do
        python3 /app/fetch_secrets.py REGISTERABOT_RELAY_URL REGISTERABOT_BOT_SLUG REGISTERABOT_API_KEY REGISTERABOT_ACCOUNT_ID REGISTERABOT_ACCOUNT_KEY > /tmp/.secrets 2>/tmp/.secrets_err
        [ -s /tmp/.secrets ] && break
        tries=$((tries + 1))
        if [ "$tries" -ge 24 ]; then
            echo "ERROR: no secrets from Infisical after $tries tries; exiting so the restart policy retries"
            cat /tmp/.secrets_err 2>/dev/null
            exit 1
        fi
        echo "  Infisical not ready (try $tries), retrying in 5 s"
        sleep 5
    done

    if [ -s /tmp/.secrets ]; then
        while IFS= read -r line; do
            export "$line"
            echo "  Loaded ${line%%=*}"
        done < /tmp/.secrets
        rm -f /tmp/.secrets
    else
        echo "WARNING: No secrets returned from Infisical"
        cat /tmp/.secrets_err 2>/dev/null
    fi
    rm -f /tmp/.secrets_err
else
    echo "No Infisical config — using environment variables as-is"
fi

exec python -m src.api
