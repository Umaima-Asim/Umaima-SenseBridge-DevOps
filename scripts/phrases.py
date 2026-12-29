"""Phrase library for Non-Speaking Mode.

Contains categorized daily phrases for communication.
Each phrase is a short sentence that can be spoken aloud via gTTS.
"""

# Category: basic needs
BASIC_NEEDS = [
    "I am hungry.",
    "I am thirsty.",
    "I need to use the bathroom.",
    "I am tired.",
    "I need help.",
    "Please give me water.",
    "I am cold.",
    "I am hot.",
]

# Category: emergency
EMERGENCY = [
    "Help me.",
    "Call 911.",
    "There is a fire.",
    "I have an emergency.",
    "Someone is hurt.",
    "I need a doctor.",
    "The situation is dangerous.",
    "Please contact my family.",
]

# Category: greetings
GREETINGS = [
    "Hello.",
    "Good morning.",
    "Good afternoon.",
    "Good evening.",
    "Goodbye.",
    "Nice to meet you.",
    "How are you?",
    "I am fine, thank you.",
]

# Category: medical
MEDICAL = [
    "I have a pain here.",
    "Where is the nearest pharmacy?",
    "I need my medication.",
    "I am allergic to.",
    "Please call my doctor.",
    "I cannot breathe well.",
    "My head hurts.",
    "I feel dizzy.",
]

# Category: travel
TRAVEL = [
    "Where is the bus stop?",
    "Where is the train station?",
    "How much does this cost?",
    "I need a taxi.",
    "Where am I?",
    "Take me to the hotel.",
    "I lost my way.",
    "Is this the right way?",
]

# All phrases grouped by category
PHRASES = {
    "Basic Needs": BASIC_NEEDS,
    "Emergency": EMERGENCY,
    "Greetings": GREETINGS,
    "Medical": MEDICAL,
    "Travel": TRAVEL,
}

# Flattened list of all phrases (for random selection)
ALL_PHRASES = []
for category, phrases in PHRASES.items():
    for p in phrases:
        ALL_PHRASES.append((category, p))

# Minimum number of phrases required (should be at least 12)
MIN_PHRASES = 12

# Verify we have enough phrases
assert len(ALL_PHRASES) >= MIN_PHRASES, (
    f"Expected at least {MIN_PHRASES} phrases, got {len(ALL_PHRASES)}"
)
