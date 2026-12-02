"""Session memory for research runs. This is the prototype's run log."""

from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path

MEMORY_PATH = Path(__file__).resolve().parent / "data" / "session_memory.json" # Define the location of the research session log

def remember(record: dict) -> None:
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)   # Create the data directory if it does not already exist
    records = []  # Create an empty list to store research session records
    if MEMORY_PATH.exists():  # If the memory file exists, load the previously saved records
        records = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))     
    record = {"saved_at": datetime.now().isoformat(timespec="seconds"), **record}  # Add the current date and time to the new research session
    records.append(record)  # Add the new session to the list of existing records
    MEMORY_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8") # Convert the updated list to JSON and save it to the memory file

