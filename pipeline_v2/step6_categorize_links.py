import json
import os
from shared import api_call_openai

SYSTEM_PROMPT = """You are an expert computational linguist classifying causal links in Dungeons & Dragons transcripts.
Your task is to categorize a causal relationship between a CAUSE and an EFFECT into exactly one of five categories:
1. "Physical": A physical action directly forces an environmental or physical change (Force Dynamics).
2. "Verbal": A speech act (request, threat, question) compels a reaction (Speech Act Theory).
3. "Psychological": An event triggers an emotional shift, realization, or cognitive decision.
4. "Mechanical Status": A rule-based, magical, or game-mechanic state transition (e.g., taking damage, condition changes, locks opening).
5. "Social Status": A shift in interpersonal power dynamics, authority, or social leverage.

Input will provide:
- Cause: The text of the triggering event.
- Effect: The text of the resulting event.
- Rationale: The original reason this was marked as causal.

You must respond with a JSON object containing exactly two keys:
{
  "category": "<Physical|Verbal|Psychological|Mechanical Status|Social Status>",
  "reason": "<A brief 1-sentence explanation of why it fits this category>"
}
"""

def categorize_link(cause_text, effect_text, rationale=""):
    user_prompt = f"Cause: {cause_text}\nEffect: {effect_text}\nRationale: {rationale}\n\nCategorize this link."
    try:
        res = api_call_openai(SYSTEM_PROMPT, user_prompt, max_tokens=150)
        return res
    except Exception as e:
        print(f"Error categorizing link: {e}")
        return {"category": "Unknown", "reason": str(e)}

if __name__ == "__main__":
    # Quick test
    res = categorize_link("Vax fails the constitution save.", "Vax takes 14 poison damage and is poisoned.")
    print(res)
