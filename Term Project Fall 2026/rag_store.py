"""Naive RAG store for the Group 1 health knowledge base."""

from __future__ import annotations
import shutil
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

BASE_DIR = Path(__file__).resolve().parent # Gets the absolute path of the directory containing the current Python file.
CORPUS_PATH = BASE_DIR / "data" / "health_reference.txt" # Defines the location of the health reference text file used for research.
PERSIST_DIRECTORY = str(BASE_DIR / "chroma_db") # Defines where ChromaDB stores its data so it remains available after the application closes.
COLLECTION_NAME = "health_rag_group1" # Name of the collection within ChromaDB.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"# Model that converts text into numerical vectors for semantic search.


def load_sections() -> list[Document]: #returns a list containing LangChain document objects
    """Turn each markdown heading into a document with a topic name."""
    text = CORPUS_PATH.read_text(encoding="utf-8") #Holds the entire contents of the health reference file.
    sections = [] #An empty list for storing completed sections.
    current_title = "Overview" #Initially set to the default title "Overview".
    current_lines: list[str] = [] #An empty list for collecting lines belonging to the current topic.
    for line in text.splitlines():
        if line.startswith("## "): # Check if the line is a new topic heading
            if current_lines:  # Save the previous topic and its collected text
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line.replace("## ", "", 1).strip() # Remove the heading symbols and set the new title
            current_lines = [] # Empty the list before collecting the next topic

        else:
            current_lines.append(line) # Add ordinary text to the current topic

    if current_lines: # Save the last section since there is no new heading after it
        sections.append((current_title, "\n".join(current_lines).strip()))

    documents = [] # Empty list to store LangChain Document objects
    
    for title, body in sections: # Loop through each section and extract its title and body
        if not body: # Skip the section if the body is empty
            continue
        # Create a LangChain Document and add it to the documents list
        documents.append( 
            Document(
                page_content=f"{title}\n{body}", # Combine the title and body, separated by a new line
                metadata={"source": "health_reference.txt", "topic": title}, # Store the original file name and topic as metadata
            )
        )
    return documents # Return the list of LangChain Document objects


def build_vector_store(rebuild: bool = False) -> Chroma:
    """Create or open the local Chroma collection."""
    embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL) # Initialize the model used to convert text into numerical vectors
    persist = Path(PERSIST_DIRECTORY)  # Convert the database directory into a Path object
    if rebuild and persist.exists(): # Delete the existing database if a rebuild is requested
        shutil.rmtree(persist)
        
    # Open and return the existing database if the directory exists
    if persist.exists():
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=PERSIST_DIRECTORY,
        )
    
    # Configure the chunk size and overlap in characters
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    chunks = splitter.split_documents(load_sections())  # Load the health documents and split them into smaller chunks
    # Generate embeddings, store the chunks and return the vector database
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY,
    )


def search_health_kb(query: str, k: int = 4) -> list[dict]:
    """Return the top passages for a health question."""
    store = build_vector_store() # Open or create the Chroma vector database
    hits = store.similarity_search_with_score(query, k=k)  # Search for the k closest matching documents and their distance scores
    results = [] # Empty list to store the search results
    for document, score in hits: # Unpack each search result into its Document object and distance score
        # Extract the document information and store it in a dictionary
        results.append(
            {
                "topic": document.metadata.get("topic", "Health note"),# Retrieve the topic, using a default if it is missing
                "source": document.metadata.get("source", "health_reference.txt"), # Retrieve the original source filename
                "score": float(score), # Convert the distance score into a Python float
                "text": document.page_content, # Retrieve the actual text from the document
            }
        )
    return results# Return the list of retrieved passages


def format_hits(hits: list[dict]) -> str:
    """Plain text the retrieval agent can hand to the reflection agent."""
    # Return a message if no passages were retrieved
    if not hits:
        return "No passages were retrieved."
    blocks = []  # Empty list to store the formatted passages
    for index, hit in enumerate(hits, start=1):  # Loop through the retrieved passages, numbering them from 1
        # Format each passage with its number, topic, source and text
        blocks.append( 
            f"[{index}] Topic: {hit['topic']} | Source: {hit['source']}\n{hit['text']}"
        )
    return "\n\n".join(blocks) # Combine all formatted passages with a blank line between them
