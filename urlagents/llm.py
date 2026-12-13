"""Connection to the language model. One LoggedModel per agent, so every call is logged under its name."""
import ast
import json

from smolagents import OpenAIModel
from smolagents.models import (ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, TokenUsage,
                               get_tool_json_schema)

from .runlog import RunLog, Timer

# [TR] BU DOSYA NEDİR? LLM (Ollama'daki Qwen3 8B) ile konuşan katman. Her ajanın kendi LoggedModel'i vardır.
# [PDF 2.6] LLM ile iletişim:
#   GİDEN: rol + kurallar (sistem prompt'u), kullanabileceği araçların listesi ("tools"), görev,
#          önceki adımlar ve sonuçları (smolagents hafızası -> to_api_messages)
#   GELEN: bir sonraki eylem = bir araç çağrısı (ana ajan için: bir görev ajanını başlatmak) veya final_answer (rapor)
#   LOG  : "Record every LLM call (agent, message sent, answer received, duration)" -> generate() içindeki log.llm_call
# [TR] Örnek LLM mesajı raporda gösterilebilir: logs/<tarih>/llm_calls.jsonl veya arayüzde
#   "Language model calls: what every agent sent and received" bölümü.


def message_text(message) -> str:
    content = message.content if hasattr(message, "content") else message["content"]
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content)
    return content or ""


def to_api_messages(messages) -> list[dict]:
    """Converts the memory of a smolagents agent into chat messages with real tool calls.

    smolagents writes earlier tool calls into the prompt as text ("Calling tools: ..."). Small models
    copy that text instead of calling a tool, so the calls are sent in the format of the API.
    """
    result, open_call = [], None
    for m in messages:
        role, text = str(getattr(m.role, "value", m.role)), message_text(m).strip()
        if role == "tool-call":
            call = ast.literal_eval(text.split("Calling tools:\n", 1)[1])[0]
            open_call = call["id"]
            function = {"name": call["function"]["name"], "arguments": json.dumps(call["function"]["arguments"])}
            result.append({"role": "assistant", "content": "",
                           "tool_calls": [{"id": open_call, "type": "function", "function": function}]})
        elif role == "tool-response" and open_call and text.startswith("Observation:"):
            result.append({"role": "tool", "tool_call_id": open_call,
                           "content": text.removeprefix("Observation:").strip()})
            open_call = None
        elif text:
            result.append({"role": {"system": "system", "assistant": "assistant"}.get(role, "user"), "content": text})
    return result


# [TR] smolagents'ın OpenAIModel'ini genişletir: OpenAI uyumlu her sunucu çalışır (Ollama, Gemini ...).
#   Model, adres ve sıcaklık config.yaml -> llm bölümünden gelir.
class LoggedModel(OpenAIModel):
    def __init__(self, cfg: dict, agent_name: str, log: RunLog):
        llm = cfg["llm"]
        options = {"extra_body": llm["extra_body"]} if llm.get("extra_body") else {}
        super().__init__(model_id=llm["model"], api_base=llm["api_base"], api_key=llm["api_key"],
                         temperature=llm["temperature"], max_tokens=llm["max_tokens"],
                         client_kwargs={"timeout": llm["timeout_seconds"], "max_retries": 2}, **options)
        self.agent_name, self.log = agent_name, log

    # [TR] Bir ajanın LLM'e yaptığı TEK çağrı. smolagents her adımda bunu çağırır.
    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        request = {"model": self.model_id, "messages": to_api_messages(messages), **self.kwargs, **kwargs}
        if tools_to_call_from:
            # [TR] Araçların listesi JSON şeması olarak gider (tools.py'deki docstring'lerden üretilir).
            request["tools"] = [get_tool_json_schema(t) for t in tools_to_call_from]
        with Timer() as timer:                         # [TR] LLM çağrısının süresi (log'a yazılır)
            try:
                response = self.client.chat.completions.create(**request)
            except Exception as error:
                self.log.llm_call(agent=self.agent_name, seconds=timer.seconds, messages=request["messages"],
                                  tools=[t.name for t in tools_to_call_from or []],
                                  answer={"error": f"{type(error).__name__}: {error}"}, input_tokens=0, output_tokens=0)
                raise
            seconds = timer.seconds
        message, usage = response.choices[0].message, response.usage
        answer = ChatMessage(role="assistant", content=message.content, tool_calls=message.tool_calls, raw=response,
                             token_usage=TokenUsage(usage.prompt_tokens, usage.completion_tokens))
        # An answer in plain text means "I am finished": treat it as the report of the agent.
        if tools_to_call_from and not answer.tool_calls and (answer.content or "").strip():
            answer.tool_calls = [ChatMessageToolCall(id="text", type="function", function=ChatMessageToolCallFunction(
                name="final_answer", arguments={"answer": answer.content.strip()}))]
            answer.content = None
        # One action per step: the main agent starts ONE task agent at a time.
        # [PDF 2.2] "Start one task agent at a time and wait for its report." LLM aynı anda birden çok araç
        #   çağırmak isterse yalnızca İLKİ alınır; diğerleri atılır.
        if answer.tool_calls:
            answer.tool_calls = answer.tool_calls[:1]
        # [PDF 2.6] Her LLM çağrısı loglanır: ajan, gönderilen mesajlar, araç listesi, cevap, süre, token sayıları.
        self.log.llm_call(
            agent=self.agent_name, seconds=seconds,
            messages=request["messages"],
            tools=[t.name for t in tools_to_call_from or []],
            answer={"text": answer.content, "tool_calls": [
                {"name": c.function.name, "arguments": c.function.arguments} for c in answer.tool_calls or []]},
            input_tokens=answer.token_usage.input_tokens, output_tokens=answer.token_usage.output_tokens)
        return answer
