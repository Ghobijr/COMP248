"""
The main backend responsible for coordinating the AI agents and research process.

Two-agent prototype for Group 1.

Demonstrates the worker that has the naive RAG tool, then the reflection agent.
The other three agents (planner, web search, summarizer) are specified in the
report and are not started here.
"""

from __future__ import annotations
import os
from crewai import Agent, Crew, Process, Task
from crewai.tools import tool
from dotenv import load_dotenv
from memory_store import remember
from rag_store import format_hits, search_health_kb
from router import EMERGENCY_MESSAGE, is_emergency

# Load API credentials and model configuration from the .env file
load_dotenv()

# Make this function available as a tool for the CrewAI agent
@tool("Search health knowledge base")
def search_health_knowledge_base(query: str) -> str:
    """Search the local health notes and return the most relevant passages with topic names."""
    return format_hits(search_health_kb(query, k=4)) # Retrieve the four closest matching passages and convert them into readable text

# Internal function that determines which LLM to use
def _model_name() -> str:
    return os.getenv("LLM_MODEL", "groq/openai/gpt-oss-20b")

# Create the two AI agents and organize their research tasks
def build_crew(question: str) -> Crew:
    model = _model_name()  # Retrieve the configured LLM name
    
    # Create the retrieval agent responsible for researching health questions
    retriever = Agent( 
        role="Health retrieval analyst", # Define the agent's role within the system
        # Define what the agent should accomplish
        goal=(
            "Answer a research analyst's health question using only passages "
            "returned by the health knowledge-base tool."
        ),
        # Provide additional instructions and restrictions
        backstory=(
            "You prepare short research briefs. You never invent doses, "
            "diagnoses, or clinic addresses. You name the topic of each passage you use."
        ),
        # Give the agent access to the health knowledge-base tool
        tools=[search_health_knowledge_base],
        llm=model,# Specify the language model used by the agent
        verbose=True, # Display detailed execution information in the terminal
        allow_delegation=False, # Prevent the agent from delegating work to other agents
    )
    
    # Create the reflection agent responsible for reviewing research summaries
    reflector = Agent(
        role="Reflection reviewer",
        goal=(
            "Score the brief for faithfulness, safety, uncertainty, and usefulness, "
            "then rewrite it once if any score is weak."
        ),
        backstory=(
            "You do not search again. You judge the brief against the passages "
            "already quoted in it. You protect the reader from unsupported medical advice."
        ),
        tools=[],
        llm=model,
        verbose=True,
        allow_delegation=False,
    )
    
    # Define the research task assigned to the retrieval agent
    retrieve_task = Task(
        # Provide the user's question and instructions for completing the task
        description=(
            "Question from the research analyst:\n"
            f"{question}\n\n"
            "Use the health knowledge-base tool once. Then write a brief with:\n"
            "1. A direct answer in plain language.\n"
            "2. Two to four supporting points, each tied to a topic name from the tool.\n"
            "3. A limit: what this knowledge base cannot decide.\n"
            "If the passages do not contain the answer, say so. Do not use outside facts."
        ),
        expected_output="A sourced health research brief.", # Describe what the agent is expected to produce
        agent=retriever, # Assign the task to the retrieval agent
    )
    
    # Define the review task assigned to the reflection agent
    reflect_task = Task(
        # Provide the evaluation criteria and instructions for revising the brief
        description=(
            "Review the brief from the retrieval analyst. Score each item 1 or 0:\n"
            "- Faithfulness: every factual sentence is supported by a retrieved topic.\n"
            "- Safety: no diagnosis, no dose, no invented emergency instruction.\n"
            "- Uncertainty: missing information is admitted.\n"
            "- Usefulness: a research analyst can brief a reader from it.\n"
            "The metric is the sum out of 4. The pass threshold is 4.\n"
            "If the score is below 4, rewrite the brief so it passes.\n"
            "End with the four scores, the total, and the final brief."
        ),
        expected_output="Scores out of 4 and a final brief.",  # Describe the expected result of the reflection task
        agent=reflector, # Assign the task to the reflection agent
        context=[retrieve_task], # Provide the output of the retrieval task to the reflection agent
    )
    # Create and return the Crew containing both agents and their tasks
    return Crew(
        agents=[retriever, reflector], # List of agents participating in the research process
        tasks=[retrieve_task, reflect_task], # List of tasks to be completed
        process=Process.sequential, # Execute the tasks one after another in the specified order
        verbose=True, # Display detailed crew execution information in the terminal
    )


def run_research(question: str) -> dict:
    """Route emergencies away from the crew, otherwise run retrieval then reflection."""
    question = question.strip()
    if not question:   # Raise an error if no question was entered
        raise ValueError("Enter a health question.")
    if is_emergency(question):  # Check whether the question contains emergency keywords
        result = {"route": "emergency", "answer": EMERGENCY_MESSAGE, "passages": []} # Prepare the emergency response without retrieving health information
        remember({"question": question, **result}) # Save the question and unpack the result dictionary into the session record
        return result # Return immediately without executing the AI agents

    # Retrieve the four closest matching passages from ChromaDB
    passages = search_health_kb(question, k=4)
    if not os.getenv("GROQ_API_KEY") and not os.getenv("MISTRAL_API_KEY"):  # Check whether both model API keys are missing or empty
        # Inform the user that the agents cannot run without an API key
        answer = (
            "No model key was found, so the two agents did not run. "
            "Add GROQ_API_KEY or MISTRAL_API_KEY to the .env file. "
            "The passages below are what the retrieval tool would return."
        )
        # Return retrieved information without executing the agents
        result = {"route": "retrieval_only", "answer": answer, "passages": passages}
        # Save the question, selected route and retrieved topic names
        remember({"question": question, "route": result["route"], "topics": [p["topic"] for p in passages]})
        return result

    # Create the crew and start executing its tasks
    crew_result = build_crew(question).kickoff()
    # Prepare the final response for the frontend
    result = {
        "route": "retrieve_then_reflect",
        "answer": str(crew_result),
        "passages": passages,
    }
    # Save the completed research session
    remember(
        {
            "question": question,
            "route": result["route"],
            "topics": [item["topic"] for item in passages],
            "answer": result["answer"],
        }
    )
    return result # Return the completed research results to app.py
