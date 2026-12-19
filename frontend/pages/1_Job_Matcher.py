import os
import requests
import streamlit as st

API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Job Matcher", page_icon="🎯", layout="centered")
st.title("🎯 Job Matcher")
st.caption("Tell me what you want to do next, and what you would never take. I'll find roles and say why.")

msg = st.text_area("What do you want?", height=120,
                   placeholder="e.g. I want to build LLM agents and search systems in Python. Remote is fine. Never gambling, crypto or defense.")
if st.button("Find matches", type="primary") and msg.strip():
    with st.spinner("Reading postings..."):
        r = requests.post(f"{API}/api/v1/jobs/match", json={"message": msg, "session_id": st.session_state.get("sid")}, timeout=180)
    if r.ok:
        st.session_state["res"], st.session_state["sid"], st.session_state["msg"] = r.json(), r.json()["session_id"], msg
        st.session_state["rated"] = set()
    else:
        st.error(f"Something went wrong ({r.status_code}). Try again in a minute.")

res = st.session_state.get("res")
if res:
    p = res["profile"]
    with st.expander("What I understood about you", expanded=True):
        st.write("**Wants:**", ", ".join(p["wants"]) or "—")
        st.write("**Skills:**", ", ".join(p["skills"]) or "—")
        st.write("**Never take:**", ", ".join(p["never_take"]) or "—")
    if res["excluded"]:
        st.info("Hidden because you said never: " + "; ".join(f'{e["title"]} ({e["because"]})' for e in res["excluded"]))
    for rank, m in enumerate(res["matches"], 1):
        with st.container(border=True):
            st.subheader(f'{m["title"]} · {m["company"]}')
            st.caption(f'{m["location"]}  ·  fit {m["score"]}/10')
            st.write(m["reason"])
            if m.get("url"):
                st.link_button("View posting", m["url"])
            key = (m["job_id"])
            if key in st.session_state["rated"]:
                st.success("Thanks for the feedback!")
            else:
                c1, c2, _ = st.columns([1, 1, 6])
                for col, label, val in ((c1, "👍", True), (c2, "👎", False)):
                    if col.button(label, key=f'{m["job_id"]}-{val}'):
                        requests.post(f"{API}/api/v1/jobs/feedback", json={"session_id": res["session_id"], "job_id": m["job_id"],
                                      "helpful": val, "rank": rank, "message": st.session_state.get("msg")}, timeout=30)
                        st.session_state["rated"].add(key); st.rerun()
st.divider()
st.caption("Postings from Remotive and Arbeitnow public feeds. Your ratings help improve matching.")
