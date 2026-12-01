"""
tests/test_agent_contracts.py
=============================
Contract tests for ctab.agent failure behaviour (P0 fixes):

1. AutonomousReActAgent must NOT default to a benign verdict when its step
   budget is exhausted without a finish_triage action. It abstains
   explicitly: is_malicious is None and an "error" key explains why.
2. AgentToolDispatcher must NOT report {"status": "ok"} for unknown or
   unimplemented tools. It returns an explicit error status so tool
   precision / hallucination accounting cannot count them as successes.
   Implemented tools keep their previous behaviour byte-identically.

No live API calls: the LLM and executor are stubs.
"""

from ctab.agent import AgentToolDispatcher, AutonomousReActAgent


class _NeverFinishingLLM:
    """Stub LLM that always requests another tool call, never finishes."""

    def decide_action(self, incident_alerts, history):
        return "extract_iocs", {"text": "connection from 10.0.0.1"}


class _FinishingLLM:
    """Stub LLM that finishes triage on the first step."""

    def decide_action(self, incident_alerts, history):
        return "finish_triage", {"is_malicious": True, "identified_techniques": ["T1071"]}


def test_react_step_exhaustion_abstains_instead_of_benign():
    agent = AutonomousReActAgent(_NeverFinishingLLM(), AgentToolDispatcher(), max_steps=3)
    result = agent.run([{"text": "alert"}])
    # The pre-fix code returned is_malicious=False here, i.e. a benign
    # verdict produced purely by running out of steps.
    assert result["is_malicious"] is None
    assert result["identified_techniques"] == []
    assert result["error"] == "max_steps_exceeded"


def test_react_finish_triage_verdict_unchanged():
    agent = AutonomousReActAgent(_FinishingLLM(), AgentToolDispatcher(), max_steps=3)
    result = agent.run([{"text": "alert"}])
    assert result == {"is_malicious": True, "identified_techniques": ["T1071"]}


def test_dispatcher_unknown_tool_returns_error():
    dispatcher = AgentToolDispatcher()
    result = dispatcher.execute("definitely_not_a_tool", {}, [])
    assert result["status"] == "error"
    assert "definitely_not_a_tool" in result["error"]


def test_dispatcher_known_tool_extract_iocs_unchanged():
    dispatcher = AgentToolDispatcher()
    result = dispatcher.execute(
        "extract_iocs", {"text": "seen 192.168.1.10 and evil.example.com"}, []
    )
    assert result == {"ips": ["192.168.1.10"], "domains": ["evil.example.com"]}


def test_dispatcher_known_tool_map_attack_technique_unchanged():
    # No mapper configured: the implemented tool still returns its
    # long-standing abstention payload, not an error and not "ok".
    dispatcher = AgentToolDispatcher()
    result = dispatcher.execute("map_attack_technique", {"text": "anything"}, [])
    assert result == {"attack_id": None, "score": 0.0}
