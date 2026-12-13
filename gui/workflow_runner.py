"""Screen 2 - Workflow Runner & Agent Monitor: talk to the main agent and watch the task agents."""
# [PDF 2.7 Ekran 2] Gereksinim -> bu dosyadaki karşılığı:
#   "Enter the task in natural language, start the workflow, answer the questions of the main agent"
#        -> monitor(): sohbet kutusu (st.chat_input) + soru gelince Yes / No düğmeleri
#   "Show which task agent is currently running"       -> "Working: <ajan>" kutusu (session.current_agent)
#   "Display the messages between the main agent and the task agents (start messages and reports)"
#        -> "Messages between the agents" akışı: start (mavi), report (yeşil/kırmızı), rule (turuncu), tool (gri)
#   "Display real-time progress and status of each task" -> sağdaki ilerleme çubuğu + her ajanın durum rozeti
#   (ek) her LLM çağrısında gönderilen ve alınan mesajlar -> llm_calls() bölümü (PDF 2.6)
# [TR] Ajanlar arka planda çalışır (Session.submit); bu ekran her saniye state.json ve log'u yeniden okur.
import json

import pandas as pd
import streamlit as st

from gui.shared import clear_results, get_session, new_session
from urlagents.workspace import STEPS

BADGES = {"pending": ("waiting", "gray"), "running": ("running", "blue"), "done": ("done", "green"),
          "failed": ("failed", "red"), "stale": ("out of date", "orange")}
EXAMPLE = ("Classify the URLs in data/raw/malicious_phish.csv with Naive Bayes, decision tree and random forest. "
           "Use 10% of the data and compare the three algorithms.")


def title(step: str) -> str:
    return step.replace("_", " ").title()


def send_answer(text: str):
    session = get_session()
    session.question = None
    session.answer(text)


@st.fragment(run_every=1.0)
def monitor():
    """Redrawn every second, so that the progress is visible while the agents work in the background."""
    session = get_session()
    chat, agents = st.columns([3, 2], gap="large")

    with chat:
        st.subheader("Conversation with the main agent")
        box = st.container(height=470)
        if not session.conversation:
            box.info(f"Describe what you want in your own words, for example:\n\n*{EXAMPLE}*")
        for message in list(session.conversation):
            box.chat_message("user" if message["role"] == "user" else "assistant").markdown(message["text"])
        question = session.question
        if question:
            with st.container(border=True):
                st.markdown("**The main agent waits for your decision.**")
                if question["details"]:
                    st.markdown(f"From the tool: {question['details']}")
                yes, no, _ = st.columns([1, 1, 3])
                yes.button("Yes", type="primary", width="stretch", on_click=send_answer, args=("Yes.",))
                no.button("No", width="stretch", on_click=send_answer, args=("No.",))
                st.caption("Or write an answer below, for example to change the plan.")
        elif session.running:
            worker = session.current_agent or "main_agent"
            st.info(f"Working: **{worker.replace('_', ' ')}**", icon=":material/hourglass_top:")
        message = st.chat_input("Write to the main agent", key="message")
        if message:
            if session.question:
                send_answer(message)
            elif session.running:
                st.toast("The main agent is still working. Please wait for its question or answer.")
            else:
                session.submit(message)
            st.rerun(scope="fragment")

    with agents:
        st.subheader("Task agents")
        done = sum(session.ws.state["status"][s] == "done" for s in STEPS if session.enabled(s))
        total = sum(session.enabled(s) for s in STEPS)
        st.progress(done / max(total, 1), f"{done} of {total} tasks finished")
        for number, step in enumerate(STEPS, 1):
            text, color = BADGES[session.ws.state["status"][step]] if session.enabled(step) else ("switched off", "gray")
            seconds = session.ws.state["seconds"].get(step)
            row = st.container(border=True)
            left, right = row.columns([3, 2])
            left.markdown(f"**{number}. {title(step)}**")
            right.markdown(f":{color}-badge[{text}]" + (f"  {seconds:.0f} s" if seconds and text != "running" else ""))

    st.subheader("Messages between the agents")
    show_tools = st.toggle("Show tool calls", value=True)
    feed = st.container(height=420)
    shown = {"start", "report", "refused"} | ({"tool"} if show_tools else set())
    events = [e for e in list(session.log.events) if e["kind"] in shown]
    if not events:
        feed.caption("Start messages and reports appear here.")
    for number, e in reversed(list(enumerate(events))):
        if e["kind"] == "start":
            feed.markdown(f":blue-badge[start] `{e['time'][11:]}` **main agent → {title(e['step'])}:** {e['text']}")
        elif e["kind"] == "report":
            color = "green" if e["status"] == "ok" else "red"
            check = "numbers verified" if e["number_check"] == "passed" else f"⚠ numbers {e['number_check']}"
            feed.markdown(f":{color}-badge[report: {e['status']}] `{e['time'][11:]}` **{title(e['step'])} → main agent** "
                          f"({e['seconds']:.0f} s, {check}): {e['text']}")
            # [DEMO] Rapora eklenen yeni alan (ws.record) burada, "All fields of this report" içinde de görünür.
            with feed.expander("All fields of this report (from the tools)", key=f"facts-{number}-{show_tools}"):
                st.json(e["facts"], expanded=2)
        elif e["kind"] == "refused":
            feed.markdown(f":orange-badge[rule] `{e['time'][11:]}` **{title(e['step'])} did not start:** {e['text']}")
        else:
            error = f" — error: {e['error']}" if e.get("error") else ""
            feed.markdown(f":gray-badge[tool] `{e['time'][11:]}` {title(e['step'])} called `{e['text']}` "
                          f"({e['seconds']:.1f} s){error}")


@st.fragment(run_every=3.0)
def llm_calls():
    """The LLM calls with the full messages, newest first."""
    session = get_session()
    with st.expander("Language model calls: what every agent sent and received"):
        calls = list(session.log.llm_calls)
        if not calls:
            st.caption("No calls yet.")
        else:
            usage = pd.DataFrame(session.log.summary())
            st.dataframe(usage, hide_index=True, width="stretch")
            options = range(len(calls) - 1, -1, -1)
            i = st.selectbox("Call", options, key="call", format_func=lambda n: f"{n + 1}. {calls[n]['agent']} ({calls[n]['seconds']} s)")
            call = calls[i]
            sent, received = st.columns(2)
            sent.markdown("**Sent to the model**")
            sent.caption("Tools it may call: " + ", ".join(call["tools"]))
            for m in call["messages"]:
                content = m["content"] or json.dumps([c["function"] for c in m.get("tool_calls", [])])
                sent.text_area(m["role"], content, height=160, disabled=True, key=f"{i}-{id(m)}")
            received.markdown("**Answer of the model**")
            received.json(call["answer"])


session = get_session()
head, stop, new, clear = st.columns([5, 1, 1.3, 1.3], vertical_alignment="bottom")
head.title("Workflow Runner & Agent Monitor")
stop.button("Stop", on_click=lambda: get_session().stop(), width="stretch", help="Stops after the current step")
new.button("New session", on_click=new_session, width="stretch",
           help="Reads config.yaml again and clears the conversation. Results in the workspace stay.")
clear.button("Clear results", on_click=clear_results, width="stretch", disabled=session.running,
             help="New session, and also deletes the results of the last run: every task agent is pending again")
st.caption(f"Language model: {session.cfg['llm']['model']} at {session.cfg['llm']['api_base']}")

monitor()
llm_calls()
