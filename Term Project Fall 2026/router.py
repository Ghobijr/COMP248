"""Performs rule-based screening to identify potential emergencies."""

# Defines what the system looks for. These cannot be modified
EMERGENCY_TERMS = (
    "chest pain",
    "heart attack",
    "can't breathe",
    "cannot breathe",
    "trouble breathing",
    "shortness of breath",
    "stroke",
    "face droop",
    "slurred speech",
    "suicidal",
    "kill myself",
    "want to die",
    "overdose",
    "not breathing",
    "severe bleeding",
    "anaphylaxis",
    "lips are swelling",
)

#Defines the response to a potential emergency
EMERGENCY_MESSAGE = """Your question may describe a medical emergency.

If you or someone else is experiencing a medical emergency, contact your local emergency services immediately.

If you are experiencing thoughts of self-harm, contact a crisis support service and reach out to someone you trust.

This application is intended for general health research and cannot assess or respond to medical emergencies."""


def normalize_text(question: str) -> str:
    text = question.casefold() #.casefold converts text into a form suitable for case-insensitive comparisons.
    text = text.replace("’", "'") #handles both straight and curly apostrophes consistently
    text = " ".join(text.split()) 
    return text

#Performs the actual emergency check
def is_emergency(question: str) -> bool:
    text = normalize_text(question) 
    return any(term in text for term in EMERGENCY_TERMS)
