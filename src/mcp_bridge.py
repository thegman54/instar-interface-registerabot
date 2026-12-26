"""MCP over the relay: answer the relay's mcp_request with Instar's own tools.

The relay's POST /mcp/<slug> (registerabot relay/src/index.ts, handleMcp) lets an outside
MCP client, ChatGPT through a connector, reach a bot's host. It does not parse MCP: each
JSON-RPC request arrives here whole as an `mcp_request` envelope, and whatever this sends
back as `mcp_response` goes to the client verbatim. Until 2026-12-26 Instar ignored the
frame, so the request sat until the relay's 120 s timeout.

THIS IS NOT A SECOND TOOL PATH. Every call goes to Instar's own MCP server as an MCP client,
with the profile's operator token (op:<profile>:<secret>, gatekeeper/src/operator_token.py).
So the tool list is that profile's belt, the grant is recorded like any other, and the
image blocks, paging and the 'why' contract all behave exactly as for a bot. This file only
translates: one relay request in, one MCP call out.

WHICH PROFILE RUNS IS CONFIGURED, NEVER INFERRED. MCP_SLUG_PROFILES maps a relay slug to a
profile ("seven=chatgpt"). A slug that is not listed is refused. The profile is deliberately
not the bot's own: ChatGPT gets a house-only belt, not Seven's, which can drive the Mac.

WHICH SERVICE MAY CALL IS THE SECOND HALF. The relay lets any service authorized for a bot
reach /mcp/<slug>, and Seven's Slack adapter is one (verified 2026-12-26: its key listed and
ran the house tools). "seven=chatgpt@svc-a+svc-b" admits only those service slugs, which the
relay sets on the envelope from the key it validated, so a caller cannot claim one. With no
@ list any authorized service is admitted, and every answer logs the service that asked.

THE SERVER IS STATELESS PER REQUEST. The relay mints a fresh session_id for every JSON-RPC
call (parallel calls would collide otherwise), so there is no client session to keep: each
request opens an MCP session, makes one call and closes it. That costs a connection per
call and removes every stale-session failure.
"""

import asyncio
import json
import os
import time
import urllib.request

import structlog

log = structlog.get_logger()

MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://mcp-server:8085").rstrip("/")
# A call must answer inside the relay's 120 s wait, or the client gets a timeout and the
# work still happens. Leave headroom for the relay and the round trip.
CALL_TIMEOUT_S = float(os.environ.get("MCP_CALL_TIMEOUT_S", "110"))
TOKEN_CACHE_S = 60
PROTOCOL_VERSION = "2025-06-18"

_tokens: dict[str, tuple[str | None, float]] = {}


def slug_profiles() -> dict[str, tuple[str, set[str]]]:
    """MCP_SLUG_PROFILES="seven=chatgpt@svc-a+svc-b,lois=x" as {slug: (profile, services)}.

    An empty service set admits any service the relay has authorized for the slug."""
    out = {}
    for part in os.environ.get("MCP_SLUG_PROFILES", "").split(","):
        slug, _, rest = part.partition("=")
        profile, _, services = rest.partition("@")
        if slug.strip() and profile.strip():
            out[slug.strip()] = (profile.strip(),
                                 {x.strip() for x in services.split("+") if x.strip()})
    return out


def _operator_token(profile: str) -> str | None:
    """op:<profile>:<secret>, the secret read from Infisical as OPERATOR_TOKEN_<PROFILE>.

    Read at call time and cached briefly, the same as the gatekeeper does, so rotating or
    deleting the secret takes effect within a minute without restarting this container.
    """
    key = "OPERATOR_TOKEN_" + profile.upper().replace("-", "_")
    hit = _tokens.get(key)
    if hit and time.monotonic() - hit[1] < TOKEN_CACHE_S:
        secret = hit[0]
    else:
        secret = None
        url = os.environ.get("INFISICAL_URL", "")
        token = os.environ.get("INFISICAL_TOKEN", "")
        project = os.environ.get("INFISICAL_PROJECT_ID", "")
        env = os.environ.get("INFISICAL_ENVIRONMENT", "prod")
        if url and token and project:
            try:
                req = urllib.request.Request(
                    f"{url}/api/v3/secrets/raw/{key}?workspaceId={project}&environment={env}",
                    headers={"Authorization": f"Bearer {token}"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    secret = json.loads(resp.read()).get("secret", {}).get("secretValue") or None
            except Exception as e:  # noqa: BLE001 - reported as "not configured" below
                log.warning("mcp_bridge_token_read_failed", key=key, error=str(e)[:120])
        secret = secret or os.environ.get(key) or None
        _tokens[key] = (secret, time.monotonic())
    return f"op:{profile}:{secret}" if secret else None


def _rpc_error(rid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _dump(model) -> dict:
    return model.model_dump(mode="json", by_alias=True, exclude_none=True)


async def _with_session(profile: str, work):
    """Open an MCP session to Instar's server as `profile`, run work(session), close."""
    from mcp import ClientSession
    from mcp.client.sse import sse_client

    token = _operator_token(profile)
    if not token:
        raise PermissionError(f"no operator token configured for profile {profile}")
    async with sse_client(f"{MCP_SERVER_URL}/sse?token={token}") as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await work(session)


async def _answer(profile: str, req: dict) -> dict | None:
    """One JSON-RPC message to its response, or None for a notification."""
    rid, method = req.get("id"), req.get("method")
    params = req.get("params") or {}
    if rid is None:
        return None  # notifications/initialized and friends: nothing to answer
    if method == "initialize":
        # Echo the client's protocol version when it sends one: this bridge relays tool
        # calls and nothing version-specific, and a mismatch would only make a strict
        # client refuse to continue.
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": f"instar-{profile}", "version": "1.0"},
            "instructions": ("Tools for Alex's house record, served by his own Instar server. "
                             "Read before you advise, record what he tells you, and every "
                             "write is logged under this connector's name."),
        }}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    if method == "tools/list":
        tools = await _with_session(profile, lambda s: s.list_tools())
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": [_dump(t) for t in tools.tools]}}
    if method == "tools/call":
        name = params.get("name")
        if not name:
            return _rpc_error(rid, -32602, "tools/call needs params.name")
        args = dict(params.get("arguments") or {})
        # Instar's tools take a short 'why' on every call. A client that skips it still
        # gets the call made, with the reason recorded as unstated.
        args.setdefault("why", "called by an external MCP client")
        result = await _with_session(profile, lambda s: s.call_tool(name, args))
        return {"jsonrpc": "2.0", "id": rid, "result": _dump(result)}
    return _rpc_error(rid, -32601, f"method not supported here: {method}")


async def handle(envelope: dict, ws, slug: str) -> None:
    """Answer one mcp_request on the socket it came in on. Never raises."""
    frm = envelope.get("from") or {}
    service = frm.get("slug")
    profile, services = slug_profiles().get(slug, (None, set()))
    refused = None
    if not profile:
        refused = f"this host does not serve MCP for {slug}"
    elif services and service not in services:
        refused = f"service {service} may not call tools on {slug}"
    payload = envelope.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            payload = None
    started = time.monotonic()

    async def one(req):
        if not isinstance(req, dict):
            return _rpc_error(None, -32600, "invalid request")
        if refused:
            return _rpc_error(req.get("id"), -32003, refused)
        try:
            return await asyncio.wait_for(_answer(profile, req), CALL_TIMEOUT_S)
        except asyncio.TimeoutError:
            return _rpc_error(req.get("id"), -32000, f"timed out after {int(CALL_TIMEOUT_S)} s")
        except PermissionError as e:
            return _rpc_error(req.get("id"), -32003, str(e))
        except Exception as e:  # noqa: BLE001 - the client gets the reason, not a hang
            log.warning("mcp_bridge_call_failed", slug=slug, method=req.get("method"),
                        error=repr(e)[:300])
            return _rpc_error(req.get("id"), -32000, f"call failed: {str(e)[:200]}")

    if isinstance(payload, list):
        answers = [a for a in await asyncio.gather(*(one(r) for r in payload)) if a is not None]
        response = answers or {}
    else:
        response = await one(payload)

    reply = {
        "v": 1,
        "type": "mcp_response",
        "session_id": envelope.get("session_id"),
        "from": {"kind": "bot", "slug": slug},
        "to": {"kind": frm.get("kind") or "service", "slug": frm.get("slug")},
        "encrypted": False,
        # A notification has no reply, but the relay's waiting request still needs a body.
        "payload": response if response is not None else {},
    }
    try:
        await ws.send(json.dumps(reply))
    except Exception as e:  # noqa: BLE001 - the socket died; the relay times the call out
        log.warning("mcp_bridge_send_failed", slug=slug, error=str(e)[:120])
        return
    method = payload.get("method") if isinstance(payload, dict) else "batch"
    log.info("mcp_bridge_answered", slug=slug, profile=profile, service=service, method=method,
             tool=(payload.get("params") or {}).get("name") if isinstance(payload, dict) else None,
             ms=int((time.monotonic() - started) * 1000),
             error=(response or {}).get("error", {}).get("message") if isinstance(response, dict) else None)
