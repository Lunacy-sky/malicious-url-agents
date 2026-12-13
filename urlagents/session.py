"""The multi-agent system: one main agent that manages six task agents (smolagents).

The LLM decides what happens next. The program only enforces the rules of the workflow:
nothing starts without the approval of the user, tasks run in order, a failed task is
repeated once, parameter values come from the user, and numbers in a report come from the tools.
"""
import importlib.resources
import json
import re
import threading

import yaml
from smolagents import LogLevel, ToolCallingAgent, tool
from smolagents.models import ChatMessage, TokenUsage

from .config import load_config
from .llm import LoggedModel
from .number_check import missing_fields, unverified_numbers
from .parameter_check import default_parameters, differs_from_task, not_from_user
from .prompts import MAIN_AGENT_PROMPT, MAIN_AGENT_TASK, TASK_AGENT_PROMPT, TASK_AGENTS, TURKISH_HINT
from .runlog import RunLog, Timer
from .tools import build_tools
from .workspace import STEPS, Workspace

YES = {"yes", "y", "ok", "okay", "start", "sure", "approve", "approved", "evet", "tamam", "olur", "basla", "baslat",
       "baslayalim", "baslayabilirsin", "onayliyorum", "onayla", "elbette", "tabii"}
NO = {"no", "n", "not", "keep", "don't", "dont", "cancel", "reject", "hayir", "iptal", "kalsin", "olmaz", "istemem",
      "vazgec", "vazgectim"}
# Turkish negative verbs: silme, silmeyelim, silmeden, silmesin, istemiyorum, onaylamiyorum (but not: silmek, silmeyi)
NEGATIVE_VERB = re.compile(r"(sil|kaldir|cikar|basla|baslat|yap)m[ae](y(?!i$)\w+|d[ae]n|sin(ler)?)?$|\w+miyor\w*$")
PLAIN_LETTERS = str.maketrans("İIıçğöşü", "iiicgosu")
TURKISH_WORDS = {"ve", "ile", "bir", "veri", "verinin", "analizi", "calistir", "yap", "olsun", "tekrar", "yeniden",
                 "sadece", "hangi", "hangisi", "kac", "neden", "nasil", "icin", "hayir", "evet"}


class Stopped(Exception):
    """The user pressed Stop."""


def plain_words(text: str) -> set[str]:
    """The words in lower case and without Turkish letters: 'Hayır, SİLME!' -> {'hayir', 'silme'}"""
    return {w.strip(".,!?;:\"'") for w in text.translate(PLAIN_LETTERS).lower().translate(PLAIN_LETTERS).split()}


def is_approval(answer: str) -> bool | None:
    """True = yes, False = no, None = neither. A 'no' anywhere wins over a 'yes'."""
    words = plain_words(answer)
    if words & NO or any(NEGATIVE_VERB.match(w) for w in words):
        return False
    return True if words & YES else None


def one_item_per_line(plan: str) -> str:
    """'Shall I? 1. Load 2. Train' -> every numbered item on its own line. Follows the count 1, 2, 3, ..."""
    done, rest = "", plan
    for number in range(1, len(STEPS) + 1):
        item = re.search(rf"(?:^|\s+){number}[.)]\s", rest)
        if not item:
            break
        done += rest[:item.start()] + "\n" + item[0].strip() + " "
        rest = rest[item.end():]
    return (done + rest).strip()


def is_turkish(text: str) -> bool:
    return bool(re.search("[çğışöüÇĞİŞÖÜ]", text) or plain_words(text) & TURKISH_WORDS)


def prompt_templates(system_prompt: str) -> dict:
    """The smolagents templates with our own system prompt and plain task and report messages."""
    text = importlib.resources.files("smolagents.prompts").joinpath("toolcalling_agent.yaml").read_text(encoding="utf-8")
    templates = yaml.safe_load(text)
    templates["system_prompt"] = "{% raw %}" + system_prompt + "{% endraw %}"
    templates["managed_agent"] = {"task": "{{task}}", "report": "{{final_answer}}"}
    return templates


class TaskAgent(ToolCallingAgent):
    """A task agent. The main agent starts it by calling it like a function with a task description."""

    def __init__(self, step: str, tools: list, session: "Session"):
        spec = TASK_AGENTS[step]
        name = f"{step}_agent"
        super().__init__(
            tools=tools, model=LoggedModel(session.cfg, name, session.log), name=name, description=spec["role"],
            prompt_templates=prompt_templates(TASK_AGENT_PROMPT.format(name=step.replace("_", " "), **spec)),
            max_steps=session.cfg["agent_limits"]["task_agent_max_steps"],
            final_answer_checks=[self.tools_were_used, self.numbers_come_from_tools], verbosity_level=LogLevel.OFF)
        self.step, self.session = step, session
        self.used_tools: list[str] = []
        self.number_warnings = 0

    @property
    def sequence(self) -> list[str]:
        """The tools this agent has to run, in order. Agent 4 has two tasks: first detect, later remove."""
        if self.step == "outlier_detection":
            return ["remove_outliers"] if self.session.removal_is_due() else ["detect_outliers"]
        return TASK_AGENTS[self.step]["sequence"]

    # ---- checks before a report is accepted (smolagents calls them on final_answer) ----
    def tools_were_used(self, answer, memory, agent=None) -> bool:
        missing = [] if self.used_tools == ["remove_outliers"] else [t for t in self.sequence if t not in self.used_tools]
        if missing:
            raise ValueError(f"You cannot report yet. Call these tools first: {missing}")
        return True

    def numbers_come_from_tools(self, answer, memory, agent=None) -> bool:
        wrong = self.wrong_numbers(str(answer))
        if wrong and self.number_warnings < 2:
            self.number_warnings += 1
            raise ValueError(f"These numbers are in no tool output: {wrong}. Copy the numbers exactly from the tools.")
        return True

    def wrong_numbers(self, text: str) -> list[str]:
        return unverified_numbers(text, json.dumps(self.session.ws.facts(self.step)), self.task or "")

    # ---- start message in, report out ----
    def __call__(self, task: str, **_) -> str:
        s = self.session
        problem = s.why_not_start(self.step) or s.invented_parameters(task)
        if problem:
            s.log.event("refused", "system", "main_agent", problem, step=self.step)
            return f"NOT STARTED: {problem}"

        s.log.event("start", "main_agent", self.name, task, step=self.step)
        s.prepare(self.step)
        self.used_tools, self.number_warnings = [], 0
        required = self.sequence
        with Timer() as timer:
            try:
                text = str(self.run(task))
                missing = [t for t in required if t not in self.used_tools]
                status = "failed" if missing else "ok"
                if missing:                       # never pass on a report about work that was not done
                    text = f"The task was not done. These tools did not run successfully: {missing}."
            except Exception as error:                                  # LLM or agent failure
                text, status = f"{type(error).__name__}: {error}", "failed"
            seconds = timer.seconds
        if s.stopping:
            s.ws.set_status(self.step, "failed")
            raise Stopped()
        facts = {t: s.ws.facts(self.step)[t] for t in self.used_tools if t in s.ws.facts(self.step)}
        forgotten = missing_fields(text, facts, TASK_AGENTS[self.step]["must_report"]) if status == "ok" else []
        if forgotten:
            text += f" [Added by the program from the tool results: {', '.join(forgotten)}]"
        wrong = self.wrong_numbers(text) if status == "ok" else []
        s.attempts[self.step] = 0 if status == "ok" else s.attempts.get(self.step, 0) + 1
        s.ws.state["seconds"][self.step] = seconds
        s.ws.set_status(self.step, "done" if status == "ok" else "failed")
        s.current_agent = None
        report = {"agent": self.name, "status": status, "report": text, "tool_results": facts,
                  "number_check": f"not found in the tool results: {wrong}" if wrong else "passed"}
        s.log.event("report", self.name, "main_agent", text, step=self.step, status=status,
                    seconds=seconds, number_check=report["number_check"], facts=facts)
        return json.dumps(report, ensure_ascii=False)


class MainAgent(ToolCallingAgent):
    """The orchestrator. Its managed agents are the task agents."""

    def provide_final_answer(self, task: str) -> ChatMessage:
        """Called when the step limit is reached. smolagents lets the LLM write a last answer here, without tools;
        it then describes work that was never done. So the program states plainly what happened."""
        return ChatMessage(role="assistant", token_usage=TokenUsage(0, 0), content=(
            "I reached my step limit and stopped, so your request was not completed. "
            "Please write it again in other words. The messages above show which agents did finish."))


class Session:
    """One conversation with the user. The GUI and the terminal program both use this class."""

    def __init__(self, cfg: dict | None = None, workspace: Workspace | None = None):
        self.cfg = cfg or load_config()
        self.ws = workspace or Workspace(self.cfg["data"]["workspace"])
        self.log = RunLog()
        self.conversation: list[dict] = []        # what the user and the main agent said to each other
        self.question: dict | None = None         # the question that waits for an answer of the user
        self.running = self.stopping = False
        self.attempts: dict[str, int] = {}
        self.current_agent: str | None = None
        for step in STEPS:
            if not self.enabled(step):
                self.ws.forget(step)              # a switched-off agent must not leave old results in use
        self._answer, self._answered = "", threading.Event()
        self._approved_now = self._reminded = False
        self._first_event = 0
        self._user_text: list[str] = []           # what the user wrote or approved in the current request
        self.defaults = default_parameters(self.cfg)
        self._build_agents()

    # ---- agents ----------------------------------------------------------
    def enabled(self, step: str) -> bool:
        return bool(self.cfg["agents"].get(step, True))

    def _build_agents(self):
        tools = build_tools(self._run_tool)
        self.task_agents = {s: TaskAgent(s, tools[s], self) for s in STEPS if self.enabled(s)}
        agents = "\n".join(f"{i}. {a.name}: {a.description}" for i, a in enumerate(self.task_agents.values(), 1))
        defaults = {"sample_percent": self.cfg["data"]["sample_percent"], "test_size": self.cfg["data"]["test_size"],
                    **self.cfg["features"], **self.cfg["outliers"], **self.cfg["algorithms"],
                    "cv_folds": self.cfg["evaluation"]["cv_folds"]}
        self.main_agent = MainAgent(
            tools=[self._ask_user_tool()], model=LoggedModel(self.cfg, "main_agent", self.log),
            managed_agents=list(self.task_agents.values()), name="main_agent", description="Manages the workflow.",
            prompt_templates=prompt_templates(MAIN_AGENT_PROMPT.format(
                agents=agents, defaults=json.dumps(defaults),
                switched_off=", ".join(f"{s}_agent" for s in STEPS if not self.enabled(s)) or "none")),
            max_steps=self.cfg["agent_limits"]["main_agent_max_steps"],
            final_answer_checks=[self._workflow_is_complete], verbosity_level=LogLevel.OFF)
        for agent in self.task_agents.values():               # the main agent passes only an instruction
            agent.inputs = {"task": {"type": "string", "description": "The instruction, including parameter values."}}

    # ---- tools -----------------------------------------------------------
    def _run_tool(self, step: str, function, **parameters) -> str:
        """Runs a step function for a task agent, logs it, and returns its facts as JSON."""
        agent, name = self.task_agents[step], function.__name__
        for earlier in agent.sequence[:agent.sequence.index(name)] if name in agent.sequence else []:
            if earlier not in agent.used_tools:
                raise ValueError(f"Call {earlier} before {name}.")
        if name == "detect_outliers" and self.removal_is_due():
            raise ValueError("The outliers are already marked and the user approved the removal. Call remove_outliers.")
        given = {k: v for k, v in parameters.items() if v is not None}
        problem = differs_from_task(given, parameters, agent.task or "", self.defaults)
        with Timer() as timer:
            try:
                if problem:
                    raise ValueError(problem)
                facts, error = function(self.ws, self.cfg, **given), None
            except Exception as e:
                facts, error = None, e
            seconds = timer.seconds
        text = f"{name}({', '.join(f'{k}={v}' for k, v in given.items())})"
        self.log.event("tool", agent.name, "workspace", text, step=step, seconds=seconds,
                       facts=facts, error=str(error) if error else None)
        if error:
            raise error
        agent.used_tools.append(name)
        return json.dumps(facts)

    def _ask_user_tool(self):
        ask = self._ask

        @tool
        def ask_user(question: str, decision: str) -> str:
            """Asks the user a question and waits for the answer.

            Args:
                question: The text shown to the user.
                decision: What the user decides: "start_workflow", "remove_outliers" or "other".
            """
            return ask(question, decision)
        return ask_user

    def _ask(self, question: str, decision: str) -> str:
        details = None
        if decision == "start_workflow" and not re.search(r"(?m)^\W*2[.)]", question):      # list in one line
            question = one_item_per_line(question)
        if decision == "start_workflow" and not re.search(r"(?m)^\W*1[.)]", question):
            raise ValueError('The user has to see the plan. Ask again with a numbered list: "1. ...", "2. ...", '
                             "one line for every task agent that will run.")
        if decision == "remove_outliers":
            found = self.ws.facts("outlier_detection").get("detect_outliers")
            if not found or self.ws.state["status"]["outlier_detection"] != "done":
                return "There is nothing to decide: outlier_detection_agent has not reported outliers yet."
            details = (f"{found['outliers_found']:,} of {found['train_records']:,} training records are marked "
                       f"({found['outliers_percent']}%). Per class: "
                       + ", ".join(f"{label} {n:,}" for label, n in found["outliers_per_class"].items()) + ".")
        self.log.event("question", "main_agent", "user", question, decision=decision)
        self.conversation.append({"role": "main agent", "text": question})
        self._answered.clear()
        if self.stopping:
            raise Stopped()
        self.question = {"text": question, "decision": decision, "details": details}
        self._answered.wait()
        self.question = None
        if self.stopping:
            raise Stopped()
        answer = self._answer
        self.log.event("answer", "user", "main_agent", answer, decision=decision)
        self.conversation.append({"role": "user", "text": answer})
        self._user_text += [answer, question] if is_approval(answer) else [answer]
        if decision not in ("start_workflow", "remove_outliers"):
            return f'The user answered: "{answer}"'
        verdict = is_approval(answer)
        if verdict is None:
            return (f'The user answered: "{answer}". This is neither yes nor no. '
                    "Take it into account and ask again with the changed plan.")
        if decision == "start_workflow":
            self._approved_now = verdict
            self.ws.state["plan_approved"] = verdict or self.ws.state["plan_approved"]
        else:
            self.ws.state["outlier_decision"] = "remove" if verdict else "keep"
        self.ws.write_state()
        hint = ("" if verdict or decision != "start_workflow" else
                " Do what the user says instead. Only agents 5 and 6: start them now, no new plan is needed. Another "
                "change: ask again with the changed plan. No wish named: call final_answer and ask what the user wants.")
        return f'{"APPROVED" if verdict else "REJECTED"}. The user answered: "{answer}"{hint}'

    # ---- rules of the workflow -------------------------------------------
    def why_not_start(self, step: str) -> str | None:
        """None if the task agent may start, otherwise the reason why not."""
        status = self.ws.state["status"]
        if self.stopping:
            return "The user stopped the workflow."
        # Only agents 5 and 6 may run again in a follow-up request without a new approval.
        follow_up = STEPS.index(step) > STEPS.index("outlier_detection") and self.ws.state["plan_approved"]
        if not (self._approved_now or follow_up):
            return 'The user has not approved a plan yet. Call ask_user with decision="start_workflow" first.'
        if self.attempts.get(step, 0) >= self.cfg["agent_limits"]["max_attempts_per_task"]:
            return "This task failed too often. Stop here and tell the user with final_answer."
        for earlier in STEPS[:STEPS.index(step)]:
            if self.enabled(earlier) and status[earlier] != "done":
                return f"{earlier}_agent has to finish first (its status is {status[earlier]})."
        if STEPS.index(step) > STEPS.index("outlier_detection") and self.enabled("outlier_detection"):
            facts = self.ws.facts("outlier_detection")
            if facts["detect_outliers"]["outliers_found"] and not self.ws.state["outlier_decision"]:
                return 'The user has to decide about the outliers. Call ask_user with decision="remove_outliers" first.'
            if self.removal_is_due():
                return ("The user approved the removal, but it has not been done. Start outlier_detection_agent with the "
                        'task "The user approved the removal. Remove the marked outliers."')
        return None

    def invented_parameters(self, task: str) -> str | None:
        invented = not_from_user(task, "\n".join(self._user_text), self.defaults)
        return (f"The user did not ask for {', '.join(invented)}. Leave it out to use the default, or ask the user "
                'first with ask_user and decision="other".') if invented else None

    def removal_is_due(self) -> bool:
        """The user approved the removal of the outliers, and it has not been carried out yet."""
        return (self.ws.state["outlier_decision"] == "remove"
                and "remove_outliers" not in self.ws.facts("outlier_detection"))

    def prepare(self, step: str):
        """Called right before a task agent starts."""
        state = self.ws.state
        if step == STEPS[0]:                                  # a new full run: forget the old results
            self.ws.reset()
            self.ws.state["plan_approved"] = True
        elif step == "outlier_detection" and self.removal_is_due():
            pass                                              # second start: keep what was detected
        else:
            state["facts"][step] = {}
            if step == "outlier_detection":
                state["outlier_decision"] = None
        self.current_agent = f"{step}_agent"
        self.ws.set_status(step, "running")

    def quality_unknown(self) -> bool:
        """Models were trained, but not evaluated."""
        status = self.ws.state["status"]
        return status["algorithm_execution"] == "done" and status["evaluation"] != "done"

    def _workflow_is_complete(self, answer, memory, agent=None) -> bool:
        """Reminds the main agent once if it wants to finish although tasks are still open."""
        status = {s: v for s, v in self.ws.state["status"].items() if self.enabled(s)}
        unfinished = [s for s, v in status.items() if v in ("pending", "stale")]
        worked = any(e["kind"] == "start" for e in self.log.events[self._first_event:])
        if worked and unfinished and "failed" not in status.values() and not self._reminded:
            self._reminded = True
            raise ValueError(f"The workflow is not finished. Next: {unfinished[0]}_agent. Continue, "
                             "or call final_answer again if the user asked for this part only.")
        if self.quality_unknown() and re.search(r"accura|\bf1\b|\bbest\b|en iyi|doğruluk", str(answer), re.I) \
                and not self._reminded:
            self._reminded = True
            raise ValueError("evaluation_agent has not run, so nothing is known about accuracy, F1 or the best algorithm. "
                             "Write the answer again without such statements; report only time and memory.")
        return True

    # ---- conversation ----------------------------------------------------
    def _state_text(self) -> str:
        state = self.ws.state
        if all(v == "pending" for v in state["status"].values()):
            return "Nothing has run yet."
        lines = ["Results of the previous run. Its parameters are not the wishes of the user for a new run."]
        lines += [f"- {s}_agent: {state['status'][s] if self.enabled(s) else 'switched off'}" for s in STEPS]
        loaded = state["facts"]["data_transformation"].get("load_csv")
        outliers = state["facts"]["outlier_detection"].get("detect_outliers")
        execution = state["facts"]["algorithm_execution"].get("train_models")
        evaluation = state["facts"]["evaluation"].get("evaluate_models")
        if loaded:
            lines.append(f"Data used: sample_percent={loaded['sample_percent']}, records={loaded['records_loaded']}")
        if outliers:
            lines.append(f"Outliers found: {outliers['outliers_found']}; user decision: {state['outlier_decision']}")
        if execution:
            lines.append("Training: " + json.dumps(execution))
        if evaluation:
            lines.append("Evaluation: " + json.dumps(evaluation))
        return "\n".join(lines)

    def handle(self, request: str) -> str:
        """Runs the main agent on one user message and returns its answer. Blocks until it is finished."""
        self.running, self.stopping = True, False
        self._approved_now = self._reminded = False
        self.attempts = {}
        self._first_event = len(self.log.events)
        self._user_text = [request]
        history = "\n".join(f"{m['role']}: {m['text'][:600]}" for m in self.conversation[-6:]) or "(none)"
        task = MAIN_AGENT_TASK.format(state=self._state_text(), conversation=history, request=request)
        if is_turkish(request):
            task += TURKISH_HINT
        self.log.event("user", "user", "main_agent", request)
        self.conversation.append({"role": "user", "text": request})
        try:
            answer = str(self.main_agent.run(task, reset=True))
            answer = re.sub(r"^\W*final_answer\W*?\s+", "", answer)          # the LLM sometimes writes the tool name as a title
            wrong = unverified_numbers(answer, json.dumps(self.ws.state), json.dumps(self.cfg),
                                       " ".join(m["text"] for m in self.conversation if m["role"] == "user"))
            if wrong:
                answer += f"\n\n[Program check: these numbers are not in the tool results: {', '.join(wrong)}]"
            if not any(e["kind"] == "start" for e in self.log.events[self._first_event:]) and \
                    "done" in self.ws.state["status"].values():
                answer += "\n\n[Program check: no agent ran for this request; the results are unchanged.]"
            if self.quality_unknown():
                answer += ("\n\n[Program check: the models have not been evaluated. Statements about their quality "
                           "are not based on results.]")
        except Exception as error:
            answer = "Stopped by the user." if self.stopping else f"The run ended with an error: {error}"
        for step, status in self.ws.state["status"].items():
            if status == "running":
                self.ws.set_status(step, "failed")
        self.current_agent = self.question = None
        self.conversation.append({"role": "main agent", "text": answer})
        self.log.event("final", "main_agent", "user", answer)
        self.ws.save_json(self.log.summary(), "llm_usage.json")
        self.running = False
        return answer

    def submit(self, request: str):
        """Like handle(), but in the background (for the GUI)."""
        if self.running:
            raise RuntimeError("The main agent is still working.")
        self.running = True
        threading.Thread(target=self.handle, args=(request,), daemon=True).start()

    def answer(self, text: str):
        self._answer = text
        self._answered.set()

    def stop(self):
        self.stopping = True
        self.main_agent.interrupt()
        for agent in self.task_agents.values():
            agent.interrupt()
        self._answered.set()
