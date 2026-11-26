import stanza
from stanza.models.common.doc import Document
from typing import List, Dict, Any, Tuple, Union


# ================================================================
# Build verb map (uses WORD indices, not token indices)
# ================================================================
def build_verb_map(doc):
    """
    Build: verb_map[(sent_idx, word_idx)] = word
    """
    verb_map = {}
    for s_idx, sent in enumerate(doc.sentences):
        for w_idx, word in enumerate(sent.words):
            if word.upos == "VERB":
                verb_map[(s_idx, w_idx)] = word
    return verb_map


# ================================================================
# Helper utilities
# ================================================================
def flatten_window(doc, w_start, w_end):
    """
    Flattens words from doc.sentences[w_start:w_end].
    Returns:
      flat_words: list[Word]
      flat_to_global: list[(global_sent_idx, global_word_idx)]
    """
    flat_words = []
    flat_to_global = []

    for global_sent_idx in range(w_start, w_end):
        sent = doc.sentences[global_sent_idx]
        for word_idx, word in enumerate(sent.words):
            flat_words.append(word)
            flat_to_global.append((global_sent_idx, word_idx))

    return flat_words, flat_to_global


def extract_verbs(flat_words):
    return [i for i, word in enumerate(flat_words) if word.upos == "VERB"]


# ================================================================
# Base Pattern
# ================================================================
class CausalPattern:
    def match(self, flat_words, flat_verbs, i, flat_to_global):
        """Return list of (cause_flat_idx, effect_flat_idx)"""
        raise NotImplementedError


# ================================================================
# PATTERNS
# ================================================================
class BecausePattern(CausalPattern):
    triggers = {"because", "since", "as"}

    def match(self, flat_words, flat_verbs, i, flat_to_global):
        lemma = flat_words[i].lemma.lower()
        if lemma not in self.triggers:
            return []

        # Determine if marker is at sentence-beginning by checking its global word index
        global_sent_idx, global_word_idx = flat_to_global[i]

        # Case 1: at beginning of sentence
        if global_word_idx == 0:
            verbs_after = [v for v in flat_verbs if v > i]
            if len(verbs_after) >= 2:
                return [(verbs_after[0], verbs_after[1])]
            return []

        # Case 2: default (cause before, effect after)
        causes = [v for v in flat_verbs if v > i]
        effects = [v for v in flat_verbs if v < i]
        return [(c, e) for c in causes for e in effects]


class ConditionalPattern(CausalPattern):
    triggers = {"if", "when", "whenever", "once", "until"}

    def match(self, flat_words, flat_verbs, i, flat_to_global):
        lemma = flat_words[i].lemma.lower()
        if lemma not in self.triggers:
            return []

        global_sent_idx, global_word_idx = flat_to_global[i]

        verbs_before = [v for v in flat_verbs if v < i]
        verbs_after = [v for v in flat_verbs if v > i]

        # Case 1: no verbs before but 2+ after
        if len(verbs_before) == 0 and len(verbs_after) >= 2:
            # effect = verbs_after[0], cause = verbs_after[1]
            return [(verbs_after[1], verbs_after[0])]

        # Case 2: at sentence beginning
        if global_word_idx == 0:
            if len(verbs_after) >= 2:
                cause = verbs_after[0]
                return [(cause, e) for e in verbs_after[1:]]
            return []

        # Case 3: default (before = effect, after = cause)
        return [(c, e) for c in verbs_after for e in verbs_before]


class LeadToPattern(CausalPattern):
    def match(self, flat_words, flat_verbs, i, flat_to_global):
        lemma = flat_words[i].lemma.lower()
        if lemma != "lead":
            return []
        follow = i + 1
        if follow < len(flat_words) and flat_words[follow].lemma.lower() == "to":
            causes = [v for v in flat_verbs if v < i]
            effects = [v for v in flat_verbs if v > follow]
            return [(c, e) for c in causes for e in effects]
        return []


class ResultInPattern(CausalPattern):
    def match(self, flat_words, flat_verbs, i, flat_to_global):
        lemma = flat_words[i].lemma.lower()
        if lemma != "result":
            return []
        follow = i + 1
        if follow < len(flat_words) and flat_words[follow].lemma.lower() == "in":
            causes = [v for v in flat_verbs if v < i]
            effects = [v for v in flat_verbs if v > follow]
            return [(c, e) for c in causes for e in effects]
        return []


class CauseVerbPattern(CausalPattern):
    def match(self, flat_words, flat_verbs, i, flat_to_global):
        if flat_words[i].lemma.lower() != "cause":
            return []
        causes = [v for v in flat_verbs if v < i]
        effects = [v for v in flat_verbs if v > i]
        return [(c, e) for c in causes for e in effects]


class CausedByPattern(CausalPattern):
    def match(self, flat_words, flat_verbs, i, flat_to_global):
        lemma = flat_words[i].lemma.lower()
        if lemma != "cause":
            return []
        follow = i + 1
        if follow < len(flat_words) and flat_words[follow].lemma.lower() == "by":
            effects = [v for v in flat_verbs if v < i]
            causes = [v for v in flat_verbs if v > follow]
            return [(c, e) for c in causes for e in effects]
        return []


class SoPattern(CausalPattern):
    def match(self, flat_words, flat_verbs, i, flat_to_global):
        if flat_words[i].lemma.lower() != "so":
            return []
        effects = [v for v in flat_verbs if v < i]
        causes = [v for v in flat_verbs if v > i]
        return [(c, e) for c in causes for e in effects]


class ThenPattern(CausalPattern):
    triggers = {"then"}

    def match(self, flat_words, flat_verbs, i, flat_to_global):
        lemma = flat_words[i].lemma.lower()
        if lemma not in self.triggers:
            return []

        verbs_before = [v for v in flat_verbs if v < i]
        verbs_after = [v for v in flat_verbs if v > i]

        if not verbs_before or not verbs_after:
            return []

        return [(c, e) for c in verbs_before for e in verbs_after]


# ================================================================
# EXTRACTOR
# ================================================================
class ExplicitCausalRelationsExtractor:
    def __init__(self, stanza_pipeline_object, window_size=2):
        self.nlp = stanza_pipeline_object
        self.window_size = window_size
        self.patterns = [
            BecausePattern(),
            ConditionalPattern(),
            LeadToPattern(),
            ResultInPattern(),
            CauseVerbPattern(),
            CausedByPattern(),
            SoPattern(),
            ThenPattern()
        ]

    def extract_explicit_causal_relations(
        self,
        sentences: Union[Document, List[str]],
        external_verb_map: Dict[Tuple[int, int], Any] = None
    ):
        if isinstance(sentences, Document):
            print("#### INFO #### Input is a stanza Document.")
            doc = sentences

        elif isinstance(sentences, list) and all(isinstance(s, str) for s in sentences):
            print("#### INFO #### Input is a list of strings.")
            text = " ".join(sentences)
            doc: Document = self.nlp(text)

        else:
            raise TypeError("sentences must be Document or list[str]")

        sentences = doc.sentences
        num_sents = len(sentences)
        results = []

        # iterate windows by sentence index
        for w_start in range(0, num_sents - self.window_size + 1):
            w_end = w_start + self.window_size  # exclusive
            # flatten using the explicit global-mapping flatten_window
            flat_words, flat_to_global = flatten_window(doc, w_start, w_end)

            # ---------------------------------------------
            # Use external verb map if provided (external map uses global (sent, word) pairs)
            # ---------------------------------------------
            if external_verb_map is None:
                flat_verbs = extract_verbs(flat_words)
            else:
                flat_verbs = []
                for flat_idx, (global_sent, global_word) in enumerate(flat_to_global):
                    if (global_sent, global_word) in external_verb_map:
                        flat_verbs.append(flat_idx)

            # ---------------------------------------------
            # Run patterns
            # ---------------------------------------------
            for i, word in enumerate(flat_words):
                for pattern in self.patterns:
                    pairs = pattern.match(flat_words, flat_verbs, i, flat_to_global)
                    for cause_idx, effect_idx in pairs:
                        # map flat indices back to global (sent, word)
                        global_cause_sent, global_cause_word = flat_to_global[cause_idx]
                        global_effect_sent, global_effect_word = flat_to_global[effect_idx]

                        results.append({
                            "pattern": pattern.__class__.__name__,
                            "cause": {
                                "sentence_id": global_cause_sent,
                                "token_id": global_cause_word,
                                "position_as_tuple": (global_cause_sent, global_cause_word),
                                "text": doc.sentences[global_cause_sent].words[global_cause_word].text
                            },
                            "effect": {
                                "sentence_id": global_effect_sent,
                                "token_id": global_effect_word,
                                "position_as_tuple": (global_effect_sent, global_effect_word),
                                "text": doc.sentences[global_effect_sent].words[global_effect_word].text
                            }
                        })

        return results


# ================================================================
# MAIN TEST
# ================================================================
def main():
    sentences = [
        "Until the water is boiling put the juice in the table.",
        "Because it rained, the streets flooded.",
        "It rained because the sun was not shining.",
        "If you heat water, it boils.",
        "Traffic jams cause delays.",
        "Delays are caused by accidents.",
        "I smoke and that leads to cancer.",
        "Stress results in insomnia.",
        "He worked until he collapsed.",
        "It was late, so he slept.",
        "The engine overheated.",
        "Because a valve broke."
    ]

    extractor = ExplicitCausalRelationsExtractor(
        stanza.Pipeline(lang="en", processors="tokenize,pos,lemma,depparse"),
        window_size=1
    )

    relations = extractor.extract_explicit_causal_relations(sentences)

    '''
    print("\n=== DETECTED CAUSAL RELATIONS ===")
    for r in relations:
        print(f"[{r['pattern']}] "
              f"{r['cause']['text']}({r['cause']['sentence_id']},{r['cause']['token_id']}) "
              f"→ "
              f"{r['effect']['text']}({r['effect']['sentence_id']},{r['effect']['token_id']})")
    '''

if __name__ == "__main__":
    main()
