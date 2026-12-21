"""Streamlit page that asks the DocuMind API and shows the answer as it streams."""

import os
import json
import httpx2
import streamlit as st

API_URL = os.getenv("DOCUMIND_API_URL", "http://127.0.0.1:8000")


def read_events(question: str):
    """Call /ask/stream and yield (event, data) pairs as they arrive."""
    with httpx2.stream("POST", f"{API_URL}/ask/stream", json={"question": question}, timeout=60) as r:
        if r.status_code != 200:
            yield ("error", {"detail": f"API returned {r.status_code}"})
            return
        
        name = None
        data = None

        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
            elif line == "":
                yield (name, data)


st.title("DocuMind")
question = st.text_input("Ask a question about the documents")
if st.button("Ask"):
    if not question.strip():
        st.warning("Type a question first.")
    else:
        box = st.empty()
        answer_so_far = ""

        for name, data in read_events(question):
            if name == "token":
                answer_so_far += data
                box.markdown(answer_so_far)

            elif name == "sources":
                st.markdown("**Sources:**")
                for source in data:
                    st.markdown(f"- {source["document"]}, page {source["page"]}")

            elif name == "refused":
                box.info(data["answer"])

            elif name == "error":
                st.error(data["detail"])

            elif name == "done":
                break
