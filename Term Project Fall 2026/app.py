"""The frontend that accepts questions, calls the backend and displays results."""

import streamlit as st #creates webapps without html, css or javascript
from crew_prototype import run_research

st.set_page_config(page_title="Health Research Assistant", page_icon="🩺", layout="wide")

st.title("Health Research Assistant")
st.caption("COMP 248 Group 1. Prototype of the retrieval agent and the reflection agent.")

st.write(
    "Explore general health topics and find relevant information "
    "to support your research.\n\n"
    "Enter a health-related question below to receive a summary "
    "based on information retrieved from our health knowledge base.\n\n"
    "Each summary is reviewed before being presented, along with "
    "the supporting information used to generate it."
)

st.info(
    "Educational prototype developed for COMP 248 AI Systems Design."
)

st.warning(
    "This system does not provide medical diagnoses, prescriptions, "
    "personalized treatment or emergency medical services. "
    "Do not enter personal or identifiable medical information."
)

question = st.text_area(
    "Research question",
    placeholder="Example: How is a cold different from influenza, and when should someone seek care?",
    height=120,
)

if st.button("Run research", type="primary"):  # creates the button
    if (
        not question.strip()
    ):  # Check whether the question is empty or contains only whitespace
        st.warning("Enter a question first.")
    else:
        with st.spinner(
            "Searching health information and reviewing your results..."
        ):
            try:
                result = run_research(question)
            except (
                Exception
            ) as error:  # shown to the analyst; the crew can fail on a bad key
                st.error(f"The run stopped: {error}")
            else:
                route_labels = {
                    "retrieve_then_reflect": "Health information search and review",
                    "retrieval_only": "Health information search",
                    "emergency": "Urgent health concern detected",
                }
                st.subheader("Research Status")
                st.write(route_labels.get(result["route"], result["route"]))

                st.subheader("Research Findings")
                st.write(result["answer"])

                if result["passages"]:
                    st.subheader("Supporting information")

                    st.caption(
                        "Explore the information retrieved from our health "
                        "knowledge base to support your research."
                    )

                    for passage in result["passages"]:
                        with st.expander(passage["topic"]):
                            st.write(passage["text"])
                            st.caption(
                                f"Search distance: {passage['score']:.3f} "
                                "(lower values indicate a closer match)"
                            )
