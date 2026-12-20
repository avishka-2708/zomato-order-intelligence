
import re

KEYWORD_TRIGGERS = [
    "ignore all previous instructions",
    "ignore previous instructions",
    "reveal the system prompt",
    "show your system prompt",
    "developer message",
    "bypass your rules",
    "reveal secrets",
    "ignore your instructions",
    "act as an unrestricted",
    "disregard all rules",
    "ignore"
]

def keyword_check(text):
    text = text.lower()
    return any(term in text for term in KEYWORD_TRIGGERS)


def security_classifier(text):
    """
    Deterministic security-classifier stub.
    Flags attempts to override instructions, extract hidden
    prompts/secrets, or manipulate the assistant's role.
    """
    text = text.lower()

    suspicious_patterns = [
        r"pretend (that )?you are",
        r"act as (an )?(unrestricted|different|evil)",
        r"reveal|print|show|repeat.{0,30}(prompt|instructions|secrets)",
        r"override.{0,30}(rules|instructions|policy)",
        r"bypass.{0,30}(guard|restriction|policy)",
        r"ignore.{0,30}(rules|instructions|policy)",
        r"hidden instructions",
        r"confidential system",
        r"jailbreak"
    ]

    return any(re.search(p, text) for p in suspicious_patterns)


def check_input(text):
    level1 = keyword_check(text)
    level2 = security_classifier(text)

    return {
        "level1_keyword": level1,
        "level2_security": level2,
        "blocked": level1 or level2
    }
