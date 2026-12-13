"""Tests without a language model:  python -m pytest -q

A scripted stand-in plays the LLM, so the rules of the workflow can be checked exactly.
"""
import copy
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, TokenUsage

from urlagents import session as session_module
from urlagents.config import load_config
from urlagents.number_check import missing_fields, unverified_numbers
from urlagents.parameter_check import default_parameters, differs_from_task, not_from_user
from urlagents.runlog import RunLog
from urlagents.session import Session, is_approval, is_turkish
from urlagents.steps import evaluation, features, filtering, outliers, transformation
from urlagents.workspace import STEPS, Workspace


# ---- a small artificial dataset --------------------------------------------------------------
@pytest.fixture
def cfg(tmp_path):
    rng, rows = np.random.default_rng(0), []
    for i in range(400):
        n = int(rng.integers(1, 9999))
        rows += [(f"site{n}.com/page/{i}.html", "benign"), (f"http://www.shop{n}.org/index.php?option=com_content&id={i}", "defacement"),
                 (f"login-secure{n}.bank.xyz/account/{i}", "phishing"), (f"http://10.0.{n % 255}.{i % 255}/{n}{i}.exe", "malware")]
    rows += [rows[0], ("'broken", "benign"), ("", "benign"), ("x.com/a", "benign"), ("http://x.com/a", "phishing")]
    file = tmp_path / "urls.csv"
    pd.DataFrame(rows, columns=["url", "type"]).to_csv(file, index=False)
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(raw_file=str(file), workspace=str(tmp_path / "ws"), sample_percent=100)
    cfg["algorithms"]["random_forest"]["n_estimators"] = 5
    return cfg


def prepare(cfg) -> Workspace:
    ws = Workspace(cfg["data"]["workspace"])
    for function in (transformation.load_csv, transformation.normalize_urls, transformation.encode_labels,
                     filtering.remove_invalid, filtering.remove_duplicates, filtering.split_train_test,
                     features.extract_url_features):
        function(ws, cfg)
    return ws


# ---- tools -----------------------------------------------------------------------------------
def test_cleaning_and_filtering(cfg):
    ws = prepare(cfg)
    assert ws.facts("data_transformation")["encode_labels"]["rows_dropped"] == 1            # the empty URL
    assert ws.facts("data_filtering")["remove_invalid"]["invalid_removed"] == 1             # 'broken
    duplicates = ws.facts("data_filtering")["remove_duplicates"]
    assert duplicates["conflicting_label_rows_removed"] == 2                                # x.com/a, two labels
    assert duplicates["duplicates_removed"] == 1
    train, test = ws.load("2_train.parquet"), ws.load("2_test.parquet")
    assert not set(train["url"]) & set(test["url"])                                         # no record in both parts
    assert not train["url"].str.contains(r"^(?:https?://|www\.)", regex=True).any()


def test_feature_values():
    df = pd.DataFrame({"url": ["a.b.example.com/x/login?id=12&k=%20", "192.168.0.1:8080/run.exe", "bit.ly/abc"],
                       "scheme": ["https", "none", "http"]})
    f = features.build_features(df, use_scheme=True)
    first, ip, short = (f.iloc[i] for i in range(3))
    assert (first["host_length"], first["path_length"], first["query_length"]) == (15, 8, 11)
    assert (first["n_subdomains"], first["n_suspicious_words"], first["n_digits"]) == (2, 1, 4)
    assert (ip["host_is_ip"], ip["n_subdomains"], short["is_shortener"]) == (1, 0, 1)
    assert list(f["is_https"]) == [1, 0, 0]
    assert features.entropy("aaaa") == 0 and features.entropy("abcd") == 2


def test_outliers_are_removed_only_with_approval(cfg):
    ws = prepare(cfg)
    found = outliers.detect_outliers(ws, cfg)["outliers_found"]
    assert found > 0 and len(ws.load("4_train.parquet")) == len(ws.load("3_train.parquet"))
    with pytest.raises(PermissionError):
        outliers.remove_outliers(ws, cfg)
    ws.state["outlier_decision"] = "remove"
    outliers.remove_outliers(ws, cfg)
    assert len(ws.load("4_train.parquet")) == len(ws.load("3_train.parquet")) - found


def test_mcnemar():
    y = np.zeros(100, int)
    a, b = y.copy(), y.copy()
    a[:40], b[40:50] = 1, 1                        # a has 40 errors, b has 10 other errors
    result = evaluation.mcnemar(y, a, b)
    assert (result["only_first_correct"], result["only_second_correct"]) == (10, 40)
    assert result["statistic"] == pytest.approx((30 - 1) ** 2 / 50, abs=0.01) and result["p_value"] < 0.001
    assert evaluation.mcnemar(y, a, a)["p_value"] == 1.0


# ---- number check and approvals --------------------------------------------------------------
def test_number_check():
    facts = json.dumps({"records": 651191, "f1": 0.7845, "share": 0.0155})
    assert unverified_numbers("651,191 records, macro F1 0.78 (78.5%), 1.55% outliers, 5 folds", facts) == []
    assert unverified_numbers("651.191 kayıt, F1 0,7845", facts) == []
    assert unverified_numbers("There are 601 records and F1 is 0.91", facts) == ["601", "0.91"]


@pytest.mark.parametrize("text, expected", [("Yes, start.", True), ("Evet, sil", True), ("No, keep them", False),
                                            ("yes but do not remove them", False), ("Hayır", False), ("use 50 trees", None)])
def test_is_approval(text, expected):
    assert is_approval(text) is expected


@pytest.mark.parametrize("text, expected", [
    ("Evet, sil", True), ("EVET", True), ("Tamam, başla", True), ("Evet, silmek istiyorum", True),
    ("Tamam, silmeyelim", False), ("Evet ama silmeden devam et", False), ("SİLME", False), ("İptal", False),
    ("Kalsın", False), ("Hayır", False), ("Silinmesini istemiyorum", False), ("Biraz daha açıkla", None)])
def test_is_approval_in_turkish(text, expected):
    assert is_approval(text) is expected


def test_language_of_the_request():
    assert is_turkish("Ağaç derinliğini 10 yap") and is_turkish("Analizi calistir")
    assert not is_turkish("Set max_depth to 10 and run only the last two agents again.")


def test_parameters_come_from_the_user(cfg):
    d = default_parameters(cfg)
    assert not_from_user("Train with max_depth=10.", "set the depth to 10", d) == []
    assert not_from_user("Train with max_depth=20, n_estimators=5.", "run it", d) == []             # the defaults
    assert not_from_user("Split with test_size=0.25.", "use 25% for testing", d) == []
    assert not_from_user("Train with max_depth=15.", "run the analysis", d) == ["max_depth=15"]
    assert not_from_user("Extract with use_scheme_features=True", "run the analysis", d) == ["use_scheme_features=True"]


def test_tool_arguments_follow_the_task(cfg):
    d, feature, train = default_parameters(cfg), ["use_scheme_features"], ["max_depth", "n_estimators"]
    assert "Leave it out" in differs_from_task({"use_scheme_features": True}, feature, "Convert URLs into features.", d)
    assert differs_from_task({"use_scheme_features": True}, feature, "Use use_scheme_features=true.", d) is None
    assert differs_from_task({"use_scheme_features": False}, feature, "Convert URLs into features.", d) is None
    assert differs_from_task({"sample_percent": 10}, ["sample_percent"], "Load 10% of the data.", d) is None
    outlier_args = {"contamination": 0.01, "iqr_factor": 3}
    assert differs_from_task(outlier_args, outlier_args, "Detect outliers (contamination=1%, iqr_factor=3.0).", d) is None
    assert differs_from_task({"contamination": 0.05}, outlier_args, "Use contamination=5%.", d) is None
    assert not_from_user("Use contamination=5%.", "mark 5% as outliers", d) == []
    assert "max_depth=10" in differs_from_task({}, train, "Train with max_depth=10.", d)               # forgotten
    assert differs_from_task({"max_depth": 10}, train, "Train with max_depth=10.", d) is None


# ---- the agents, with a scripted LLM ---------------------------------------------------------
class ScriptedModel:
    """Answers like an LLM, but follows a fixed list of (tool, arguments)."""
    script: list = []
    tool_order: dict = {}

    def __init__(self, cfg, agent_name, log):
        self.agent_name, self.position, self.model_id = agent_name, 0, "scripted"

    def generate(self, messages, tools_to_call_from=None, **_):
        if self.agent_name == "main_agent":
            name, arguments = ScriptedModel.script.pop(0)
        else:
            step = self.agent_name.removesuffix("_agent")
            plan = ScriptedModel.tool_order[step]
            name = plan[self.position % len(plan)]
            arguments = {"answer": "Finished."} if name == "final_answer" else {}
            self.position += 1
        call = ChatMessageToolCall(id="1", type="function", function=ChatMessageToolCallFunction(name=name, arguments=arguments))
        return ChatMessage(role="assistant", content=None, tool_calls=[call], token_usage=TokenUsage(1, 1))


@pytest.fixture
def scripted(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(session_module, "LoggedModel", ScriptedModel)
    monkeypatch.setattr(session_module, "RunLog", lambda: RunLog(tmp_path / "log"))
    ScriptedModel.tool_order = {s: spec["sequence"] + ["final_answer"] for s, spec in session_module.TASK_AGENTS.items()}
    ScriptedModel.tool_order["outlier_detection"] = ["detect_outliers", "final_answer", "remove_outliers", "final_answer"]
    return Session(cfg)


def talk(session, script, answers):
    ScriptedModel.script = list(script)
    thread = threading.Thread(target=session.handle, args=("Run the analysis",), daemon=True)
    thread.start()
    while thread.is_alive():
        if session.question:
            session.question = None
            session.answer(answers.pop(0))
        thread.join(0.02)
    return session.conversation[-1]["text"]


def start(step):
    return f"{step}_agent", {"task": "Do your task."}


def ask(decision):
    return "ask_user", {"question": "1. My plan. Shall I?", "decision": decision}


FINISH = ("final_answer", {"answer": "All done."})
FIRST_FOUR = [ask("start_workflow")] + [start(s) for s in STEPS[:4]]


def test_full_run_with_removal(scripted):
    script = FIRST_FOUR + [ask("remove_outliers"), start("outlier_detection"), start(STEPS[4]), start(STEPS[5]), FINISH]
    assert talk(scripted, script, ["Yes", "Yes"]) == "All done."
    assert set(scripted.ws.state["status"].values()) == {"done"}
    assert "remove_outliers" in scripted.ws.facts("outlier_detection")
    scores = scripted.ws.load_json("6_evaluation.json")["algorithms"]
    assert scores["random_forest"]["macro_f1"] > 0.9                # the artificial classes are easy to separate


def test_nothing_starts_without_approval(scripted):
    talk(scripted, [start(STEPS[0]), ask("start_workflow"), start(STEPS[0]), FINISH], ["No"])
    assert all(v == "pending" for v in scripted.ws.state["status"].values())
    assert sum(e["kind"] == "refused" for e in scripted.log.events) == 2


def test_order_and_outlier_decision_are_enforced(scripted):
    script = [ask("start_workflow"), start(STEPS[2])] + FIRST_FOUR[1:] + [start(STEPS[4]), ask("remove_outliers"),
                                                                        start(STEPS[4]), start(STEPS[5]), FINISH]
    talk(scripted, script, ["Yes", "No"])
    refused = [e["step"] for e in scripted.log.events if e["kind"] == "refused"]
    assert refused == [STEPS[2], STEPS[4]]                          # too early; outliers not decided yet
    assert scripted.ws.facts("algorithm_execution")["train_models"]["train_records"] == \
        scripted.ws.facts("outlier_detection")["detect_outliers"]["train_records"]           # rejected: all records kept


def test_failed_task_is_repeated_once_then_stopped(scripted, cfg):
    cfg["data"]["raw_file"] = "missing.csv"
    talk(scripted, [ask("start_workflow"), start(STEPS[0]), start(STEPS[0]), start(STEPS[0]), FINISH], ["Yes"])
    kinds = [e["kind"] for e in scripted.log.events if e["kind"] in ("report", "refused")]
    assert kinds == ["report", "report", "refused"] and scripted.ws.state["status"][STEPS[0]] == "failed"


def test_outlier_agent_can_be_switched_off(cfg, scripted):
    cfg["agents"]["outlier_detection"] = False
    session = Session(cfg)
    script = FIRST_FOUR[:4] + [start(STEPS[4]), start(STEPS[5]), FINISH]
    talk(session, script, ["Yes"])
    assert session.ws.facts("algorithm_execution")["train_models"]["train_file"] == "3_train.parquet"
    assert session.ws.state["status"]["evaluation"] == "done"


def test_invented_parameters_are_refused(scripted):
    invented = ("feature_extraction_agent", {"task": "Extract the features with use_scheme_features=True."})
    script = FIRST_FOUR[:3] + [invented] + FIRST_FOUR[3:] + [ask("remove_outliers"), start(STEPS[4]), start(STEPS[5]), FINISH]
    talk(scripted, script, ["Yes", "No"])
    assert [e["step"] for e in scripted.log.events if e["kind"] == "refused"] == ["feature_extraction"]
    assert "has_scheme" not in scripted.ws.load("3_train.parquet").columns
    assert scripted.ws.state["status"]["evaluation"] == "done"


def test_forgotten_report_fields_are_added(scripted):
    facts = {"train_models": {"algorithms": {"decision_tree": {"parameters": {"max_depth": 20}, "train_seconds": 0.182}}}}
    assert missing_fields("Depth 20, trained in 0.18 s.", facts, ["max_depth", "train_seconds"]) == []
    assert missing_fields("Trained in 0.18 s.", facts, ["max_depth"]) == ["decision_tree.max_depth = 20"]
    talk(scripted, FIRST_FOUR[:2] + [FINISH, FINISH], ["Yes"])
    report = next(e for e in scripted.log.events if e["kind"] == "report")
    assert "columns_before = 2" in report["text"] and "records_after" in report["text"]


def test_switching_an_agent_off_leaves_no_old_results(cfg, scripted):
    talk(scripted, FIRST_FOUR + [ask("remove_outliers"), start("outlier_detection"), start(STEPS[4]), start(STEPS[5]), FINISH],
         ["Yes", "Yes"])
    cfg["agents"]["outlier_detection"] = False
    session = Session(cfg)
    assert [session.ws.state["status"][s] for s in STEPS[3:]] == ["pending", "stale", "stale"]
    talk(session, [start(STEPS[4]), start(STEPS[5]), FINISH], [])             # follow-up with agents 5 and 6 only
    assert session.ws.facts("algorithm_execution")["train_models"]["train_file"] == "3_train.parquet"
    cfg["agents"].update(outlier_detection=True, data_filtering=False)         # agent 3 needs agent 2
    session = Session(cfg)
    talk(session, [ask("start_workflow"), start(STEPS[0]), start(STEPS[2]), FINISH, FINISH], ["Yes"])
    assert session.ws.state["status"]["feature_extraction"] == "failed"        # and not "ok" with old files


def test_no_quality_claims_without_evaluation(cfg, scripted):
    cfg["agents"]["evaluation"] = False
    claim = ("final_answer", {"answer": "Random Forest has the best accuracy."})
    text = talk(Session(cfg), FIRST_FOUR + [ask("remove_outliers"), start(STEPS[4]), claim, FINISH], ["Yes", "No"])
    assert text.startswith("All done.") and "have not been evaluated" in text


def test_plan_in_one_line_is_accepted(scripted):
    plan = "ask_user", {"question": "Onaylıyor musunuz? 1. Yükle 2. Kat sayısı 5. Tamam mı?", "decision": "start_workflow"}
    talk(scripted, [plan, FINISH], ["No"])
    assert scripted.conversation[1]["text"] == "Onaylıyor musunuz?\n1. Yükle\n2. Kat sayısı 5. Tamam mı?"


def test_no_invented_answer_at_the_step_limit(cfg, scripted):
    cfg["agent_limits"]["main_agent_max_steps"] = 2
    no_list = "ask_user", {"question": "Shall I?", "decision": "start_workflow"}
    assert "not completed" in talk(Session(cfg), [no_list] * 5, [])


def test_answer_says_that_no_agent_ran(scripted):
    script = FIRST_FOUR + [ask("remove_outliers"), start(STEPS[4]), start(STEPS[5]), FINISH]
    assert "no agent ran" not in talk(scripted, script, ["Yes", "No"])
    assert "no agent ran" in talk(scripted, [("final_answer", {"answer": "I trained again."})], [])
