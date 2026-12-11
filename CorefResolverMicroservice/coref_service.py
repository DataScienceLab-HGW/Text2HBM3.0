from fastapi import FastAPI
from pydantic import BaseModel
from fastcoref import FCoref
import spacy

# Load models once (important for performance)
MODEL_PATH_ON_SYSTEM = "/home/username/anaconda3/envs/causal_rels_annotation/lib/python3.9/site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
nlp = spacy.load(MODEL_PATH_ON_SYSTEM)
coref_model = FCoref(device="cpu")

app = FastAPI()


class TextRequest(BaseModel):
    text: str


PRONOUNS = {
    "he", "she", "it", "they",
    "him", "her", "them",
    "his", "their", "its"
}


def resolve_pronouns(text: str) -> str:
    """
    Replace pronouns in `text` with their representative mentions from coref_model,
    preserving the original casing of each pronoun.
    """
    preds = coref_model.predict(texts=[text])[0]

    # Get coreference clusters (list of lists of character spans)
    clusters = preds.get_clusters(as_strings=False)

    # Convert text to list of characters for in-place replacement
    resolved = list(text)

    # Helper: match replacement case to original pronoun
    def match_case(replacement: str, original: str) -> str:
        if original.isupper():
            return replacement.upper()
        elif original[0].isupper():
            return replacement.capitalize()
        else:
            return replacement

    # Collect replacements as (start, end, replacement) tuples
    replacements = []

    for cluster in clusters:
        rep_start, rep_end = cluster[0]
        representative = text[rep_start:rep_end]

        for start, end in cluster[1:]:
            mention_text = text[start:end]
            if mention_text.lower() in PRONOUNS:
                adjusted_rep = match_case(representative, mention_text)
                replacements.append((start, end, adjusted_rep))

    # Apply replacements from back → avoids shifting indices
    for start, end, rep in sorted(replacements, reverse=True):
        resolved[start:end] = list(rep)

    return "".join(resolved)

@app.post("/resolve")
def resolve_text(req: TextRequest):
    resolved = resolve_pronouns(req.text)
    return {"resolved": resolved}
