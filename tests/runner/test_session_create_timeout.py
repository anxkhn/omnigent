"""sys_session_create must wait out a busy server's create instead of stranding it."""

import json
from uuid import uuid4

import httpx
import pytest

from omnigent.runner.tool_dispatch import execute_tool

# A busy server was seen taking just over 30s to answer a managed create.
_SLOW_CREATE_SECONDS = 31.0


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", ["managed", "same_host"])
async def test_create_waits_for_a_server_slower_than_30s(placement):
    session_id = uuid4().hex
    creates = []

    def respond(request):
        if request.url.path == "/v1/info":
            return httpx.Response(200, json={"request_managed_sandbox_host_id": True})
        assert request.method == "POST" and request.url.path == "/v1/sessions/orchestrated"
        creates.append(request)
        # The mock answers instantly, so stand in for the slow server by failing
        # the way httpx would when the client stops reading before it answers.
        if request.extensions["timeout"]["read"] < _SLOW_CREATE_SECONDS:
            raise httpx.ReadTimeout("server still creating the session", request=request)
        return httpx.Response(201, json={"id": session_id, "agent_id": "worker"})

    arguments = {"agent_id": "worker", "placement": placement, "title": "Worker task"}
    if placement == "managed":
        arguments["message"] = "Start"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://server"
    ) as client:
        result = json.loads(
            await execute_tool(
                tool_name="sys_session_create",
                arguments=json.dumps(arguments),
                server_client=client,
                conversation_id="manager",
            )
        )

    assert "error" not in result, result
    assert result["conversation_id"] == session_id
    assert len(creates) == 1
    # Only the read budget grows; connecting, writing and pool waits still fail fast.
    assert creates[0].extensions["timeout"] == {
        "connect": 30.0,
        "read": 120.0,
        "write": 30.0,
        "pool": 30.0,
    }


@pytest.mark.asyncio
async def test_subagent_tool_create_waits_for_a_server_slower_than_30s():
    """_execute_subagent_tool must use the 120s session-create read timeout."""
    import asyncio

    from omnigent.runner.tool_dispatch import _execute_subagent_tool
    from omnigent.spec.types import AgentSpec

    child_id = uuid4().hex
    creates = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sessions":
            creates.append(request)
            if request.extensions["timeout"]["read"] < _SLOW_CREATE_SECONDS:
                raise httpx.ReadTimeout("server still creating the session", request=request)
            return httpx.Response(201, json={"id": child_id, "agent_id": "worker"})
        if request.method == "POST" and request.url.path.endswith("/events"):
            return httpx.Response(202, json={"queued": True})
        if request.method == "GET" and request.url.path == "/v1/sessions/parent_1":
            return httpx.Response(200, json={"id": "parent_1", "agent_id": "ag_parent"})
        if request.method == "GET" and request.url.path == f"/v1/sessions/{child_id}":
            return httpx.Response(
                200,
                json={"id": child_id, "status": "idle", "last_assistant_message": "done"},
            )
        return httpx.Response(200, json={"data": [], "items": []})

    spec = AgentSpec(
        spec_version=1,
        name="manager",
        sub_agents=[AgentSpec(spec_version=1, name="worker")],
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://server"
    ) as client:
        result = await _execute_subagent_tool(
            args={"agent": "worker", "args": "run task"},
            agent_spec=spec,
            server_client=client,
            conversation_id="parent_1",
            session_inbox=asyncio.Queue(),
        )

    assert child_id in result, result
    assert len(creates) == 1
    assert creates[0].extensions["timeout"] == {
        "connect": 30.0,
        "read": 120.0,
        "write": 30.0,
        "pool": 30.0,
    }


@pytest.mark.asyncio
async def test_sys_call_async_create_waits_for_a_server_slower_than_30s():
    """_execute_rest_tool(sys_call_async) must use the 120s session-create read timeout."""
    from omnigent.runner.tool_dispatch import _execute_rest_tool

    child_id = uuid4().hex
    creates = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sessions":
            creates.append(request)
            if request.extensions["timeout"]["read"] < _SLOW_CREATE_SECONDS:
                raise httpx.ReadTimeout("server still creating the session", request=request)
            return httpx.Response(201, json={"id": child_id, "agent_id": "ag_worker"})
        if request.method == "POST" and request.url.path.endswith("/events"):
            return httpx.Response(202, json={"queued": True})
        return httpx.Response(200, json={"id": child_id})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://server"
    ) as client:
        result = json.loads(
            await _execute_rest_tool(
                tool_name="sys_call_async",
                args={"prompt": "work"},
                server_client=client,
                agent_id="ag_worker",
                conversation_id="parent_1",
            )
        )

    assert result["handle_id"] == child_id
    assert len(creates) == 1
    assert creates[0].extensions["timeout"] == {
        "connect": 30.0,
        "read": 120.0,
        "write": 30.0,
        "pool": 30.0,
    }


@pytest.mark.asyncio
async def test_config_path_session_create_waits_for_a_server_slower_than_30s(tmp_path):
    """_session_create_from_config_path must use the 120s session-create read timeout."""
    from omnigent.runner.tool_dispatch import _session_create_from_config_path

    agent_dir = tmp_path / "worker"
    agent_dir.mkdir()
    (agent_dir / "agent.yaml").write_text("name: worker\n", encoding="utf-8")

    child_id = uuid4().hex
    creates = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sessions":
            creates.append(request)
            if request.extensions["timeout"]["read"] < 61.0:
                raise httpx.ReadTimeout("server still creating the session", request=request)
            return httpx.Response(201, json={"session_id": child_id, "agent_id": "worker"})
        return httpx.Response(200, json={"id": child_id})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://server"
    ) as client:
        result = json.loads(
            await _session_create_from_config_path(
                config_path=str(agent_dir),
                args={"title": "Worker task"},
                server_client=client,
                conversation_id="parent_1",
                publish_event=None,
                agent_spec=None,
                runner_workspace=tmp_path,
            )
        )

    assert "error" not in result, result
    assert result["conversation_id"] == child_id
    assert len(creates) == 1
    assert creates[0].extensions["timeout"] == {
        "connect": 30.0,
        "read": 120.0,
        "write": 30.0,
        "pool": 30.0,
    }
