import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from rag.memory import SummarizingMemory
from rag.retrieval import ScoredDocument
from rag.service import AdvancedRAG, REFUSAL
from rag.web_search import NO_EVIDENCE, SEARCH_ERROR, WebSearchFallback


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.messages = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.messages.append(list(messages))
        return next(self.responses)


def search_call(query="spatial resolution", call_id="search-1"):
    return {"name": "search_web", "args": {"query": query}, "id": call_id, "type": "tool_call"}


def web_result(url="https://example.org/resolution"):
    return {"title": "Resolution guide", "url": url, "content": "Spatial resolution describes pixel size."}


def test_sufficient_document_evidence_does_not_search():
    model = ScriptedModel(AIMessage(content="GIS supports spatial analysis [1]."))
    agent = WebSearchFallback(model, "test-key")
    agent._search = Mock()
    source = {"citation": 1, "source": "gis.pdf", "page": 1}
    result = agent.run("What does GIS support?", "", "[1] GIS supports spatial analysis.", [source])
    assert result["sources"] == [source]
    assert result["web_searches"] == []
    agent._search.assert_not_called()


def test_agent_searches_then_refines_and_preserves_citation_ids():
    model = ScriptedModel(
        AIMessage(content="", tool_calls=[search_call()]),
        AIMessage(content="", tool_calls=[search_call("spatial resolution pixel size", "search-2")]),
        AIMessage(content="GIS supports analysis [1]. Spatial resolution describes pixel size [2]."),
    )
    agent = WebSearchFallback(model, "test-key")
    agent._search = Mock(side_effect=[[web_result()], [web_result()]])
    source = {"citation": 1, "source": "gis.pdf", "page": 1}
    result = agent.run("Explain GIS and spatial resolution", "", "[1] GIS supports analysis.", [source])
    assert [item["citation"] for item in result["sources"]] == [1, 2]
    assert result["sources"][1]["url"] == "https://example.org/resolution"
    assert result["sources"][1]["page"] is None
    assert [entry["query"] for entry in result["web_searches"]] == [
        "spatial resolution", "spatial resolution pixel size",
    ]
    observations = [message for message in model.messages[-1] if isinstance(message, ToolMessage)]
    assert len(observations) == 2
    assert json.loads(observations[0].content)["evidence"][0]["citation"] == 2
    assert len(agent._search.call_args_list) == 2


def test_parallel_tool_calls_cannot_exceed_search_budget():
    calls = [search_call(f"query {index}", str(index)) for index in range(4)]
    model = ScriptedModel(
        AIMessage(content="", tool_calls=calls),
        AIMessage(content="Spatial resolution describes pixel size [1]."),
    )
    agent = WebSearchFallback(model, "test-key")
    agent._search = Mock(return_value=[web_result()])
    result = agent.run("Explain spatial resolution", "", "", [])
    assert agent._search.call_count == 2
    assert len(result["web_searches"]) == 2
    observations = [message for message in model.messages[-1] if isinstance(message, ToolMessage)]
    assert len(observations) == 4
    assert "Search budget exhausted" in observations[-1].content


@pytest.mark.parametrize("answer", ["Unsupported answer.", "Invented citation [99].", "Mixed citations [1] [99]."])
def test_agent_rejects_missing_or_unknown_citations(answer):
    agent = WebSearchFallback(ScriptedModel(AIMessage(content=answer)), "test-key")
    result = agent.run("Question", "", "[1] Evidence", [{"citation": 1}])
    assert result["answer"] == NO_EVIDENCE
    assert result["sources"] == []


@pytest.mark.parametrize("results", [[], [web_result("javascript:alert(1)")], [web_result("https://")]])
def test_empty_or_unsafe_results_do_not_become_evidence(results):
    model = ScriptedModel(
        AIMessage(content="", tool_calls=[search_call()]),
        AIMessage(content="Unsupported answer [1]."),
    )
    agent = WebSearchFallback(model, "test-key")
    agent._search = Mock(return_value=results)
    result = agent.run("Question", "", "", [])
    assert result["answer"] == NO_EVIDENCE
    assert result["sources"] == []


def test_search_timeout_returns_refusal_and_notice_without_leaking_error():
    model = ScriptedModel(
        AIMessage(content="", tool_calls=[search_call()]),
        AIMessage(content="I could not find enough evidence."),
    )
    agent = WebSearchFallback(model, "test-key")
    agent._search = Mock(side_effect=httpx.ReadTimeout("sensitive error details"))
    result = agent.run("Question", "", "", [])
    assert result["answer"] == NO_EVIDENCE
    assert result["web_search_error"] == SEARCH_ERROR
    assert "sensitive" not in json.dumps(result)


def test_tavily_request_sends_only_the_query(monkeypatch):
    response = httpx.Response(200, json={"results": [web_result()]}, request=httpx.Request("POST", "https://api.tavily.com/search"))
    post = Mock(return_value=response)
    monkeypatch.setattr("rag.web_search.httpx.post", post)
    agent = WebSearchFallback(None, "test-key")
    assert agent._search("public topic") == [web_result()]
    args, kwargs = post.call_args
    assert args == ("https://api.tavily.com/search",)
    assert kwargs["headers"] == {"Authorization": "Bearer test-key"}
    assert kwargs["json"]["query"] == "public topic"
    assert kwargs["json"]["max_results"] == 3
    assert kwargs["timeout"] == 15.0
    assert "history" not in kwargs["json"]
    assert "document_context" not in kwargs["json"]


@pytest.fixture
def rag():
    instance = AdvancedRAG.__new__(AdvancedRAG)
    instance.settings = SimpleNamespace(confidence_threshold=0.38)
    instance.llm = None
    instance.web_search = None
    instance.generation_chain = Mock()
    instance.retrieval_chain = Mock()
    instance.retrieval_chain.invoke.return_value = {
        "confidence": 0.1,
        "results": [ScoredDocument(Document(page_content="Irrelevant passage", metadata={"source": "notes.pdf"}))],
    }
    return instance


def test_without_web_configuration_low_confidence_keeps_original_refusal(rag):
    result = rag.ask("Question")
    assert result == {"answer": REFUSAL, "confidence": 0.1, "sources": []}
    rag.generation_chain.invoke.assert_not_called()


def test_without_web_configuration_document_generation_is_unchanged(rag):
    rag.retrieval_chain.invoke.return_value["confidence"] = 0.9
    rag.generation_chain.invoke.return_value = "Document answer [1]."
    result = rag.ask("Question")
    assert result["answer"] == "Document answer [1]."
    assert result["sources"][0]["source"] == "notes.pdf"


def test_low_confidence_excludes_document_passages_from_agent(rag):
    model = ScriptedModel(
        AIMessage(content="", tool_calls=[search_call()]),
        AIMessage(content="Spatial resolution describes pixel size [1]."),
    )
    rag.web_search = WebSearchFallback(model, "test-key")
    rag.web_search._search = Mock(return_value=[web_result()])
    memory = SummarizingMemory()
    result = rag.ask("Explain spatial resolution", memory=memory)
    payload = json.loads(model.messages[0][1].content)
    assert payload["document_sources"] == []
    assert payload["document_context"] == ""
    assert result["confidence"] == 0.1
    assert result["sources"][0]["kind"] == "web"
    assert memory.messages[-1].content == result["answer"]


def test_high_confidence_incomplete_evidence_can_still_trigger_web_search(rag):
    rag.retrieval_chain.invoke.return_value["confidence"] = 0.9
    model = ScriptedModel(
        AIMessage(content="", tool_calls=[search_call()]),
        AIMessage(content="Spatial resolution describes pixel size [2]."),
    )
    rag.web_search = WebSearchFallback(model, "test-key")
    rag.web_search._search = Mock(return_value=[web_result()])
    result = rag.ask("Explain spatial resolution")
    assert result["sources"][0]["citation"] == 2
    assert result["sources"][0]["kind"] == "web"
    assert len(result["web_searches"]) == 1


@pytest.mark.parametrize("score", [0.1, 0.9])
def test_unsupported_tool_calling_falls_back_to_existing_document_path(rag, score):
    rag.retrieval_chain.invoke.return_value["confidence"] = score
    rag.generation_chain.invoke.return_value = "Document answer [1]."
    rag.web_search = Mock()
    rag.web_search.run.side_effect = NotImplementedError("tools unsupported")
    result = rag.ask("Question")
    assert result["web_search_error"] == SEARCH_ERROR
    assert result["answer"] == (REFUSAL if score < 0.38 else "Document answer [1].")


def test_greeting_skips_both_retrieval_and_web_search(rag):
    rag.web_search = Mock()
    assert rag.ask("hello")["sources"] == []
    rag.retrieval_chain.invoke.assert_not_called()
    rag.web_search.run.assert_not_called()
