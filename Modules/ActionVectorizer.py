import numpy as np
from collections import defaultdict, Counter
from typing import List, Tuple, Dict, Any, Type
from dataclasses import dataclass, field
from InitParserRefactored import ActionBase


# ------------------------------
# Immutable canonical key class
# ------------------------------
@dataclass(frozen=True)
class CanonicalActionKey:
    verb: str
    negated: bool
    subjects: Tuple[str, ...] = field(default_factory=lambda: ("",))
    direct: Tuple[Tuple[str, Tuple[str, ...]], ...] = field(default_factory=lambda: (("", ()),))
    conjoined_direct: Tuple[Tuple[str, Tuple[Tuple[str, Tuple[str, ...]], ...]], ...] = field(default_factory=tuple)
    indirect: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = field(default_factory=lambda: (("", "", ()),))
    conjoined_indirect: Tuple[Tuple[str, Tuple[Tuple[str, str, Tuple[str, ...]], ...]], ...] = field(default_factory=tuple)
    action_type: Type = None
    action_position_sent_idx: Tuple[int, int] = field(default_factory=lambda: (-1, -1))

# ------------------------------
# Action Vectorizer
# ------------------------------
class ActionVectorizer:
    """
    Combined vectorizer:
      - Global Bag-of-Actions (BoW)
      - Sentence-distribution matrix
    Canonical keys are immutable dataclass objects.
    """

    def __init__(self):
        self.vocab: List[CanonicalActionKey] = []
        self.key_to_index: Dict[CanonicalActionKey, int] = {}
        self.index_to_key: Dict[int, CanonicalActionKey] = {}
        self.key_to_actions: Dict[CanonicalActionKey, List[Any]] = {}
        self.num_sentences: int = None

    # ------------------------------
    # CANONICAL KEY
    # ------------------------------
    def canonical_action_key(self, action: ActionBase) -> CanonicalActionKey:
        """Deterministic, immutable canonical key for an action (using .text for direct objects)."""

        # ------------------------------------------------------------------
        # Helper functions
        # ------------------------------------------------------------------

        def safe_lemma(token):
            """Return token.head.lemma.lower() or '__NONE__'."""
            if token is None:
                return "__NONE__"
            head = getattr(token, "head", None)
            lemma = getattr(head, "lemma", None)
            return lemma.lower() if lemma else "__NONE__"

        def safe_text(obj):
            """Return object.text or object.head.text or '__NONE__'."""
            if obj is None:
                return "__NONE__"
            if getattr(obj, "text", None):
                return obj.text.lower()
            head = getattr(obj, "head", None)
            if getattr(head, "text", None):
                return head.text.lower()
            return "__NONE__"

        def extract_properties(obj):
            """Return a sorted tuple of property strings."""
            props = getattr(obj, "properties", []) or []
            cleaned = [
                (getattr(p, "text", None) or getattr(p, "lemma", "__NONE__") or "__NONE__").lower()
                for p in props
            ]
            return tuple(sorted(cleaned))

        # ------------------------------------------------------------------
        # VERB
        # ------------------------------------------------------------------
        if getattr(action, "full_verb_text_lemma", None):
            verb = action.full_verb_text_lemma
        else:
            lemma = getattr(action.verb, "lemma", None)
            verb = lemma.lower() if lemma else "__NONE__"

        negated = bool(getattr(action, "is_negated", False))

        # ------------------------------------------------------------------
        # SUBJECTS
        # ------------------------------------------------------------------
        subjects_raw = getattr(action, "subjects", []) or []
        subjects = tuple(sorted(safe_lemma(subj) for subj in subjects_raw))

        # ------------------------------------------------------------------
        # DIRECT OBJECTS (via .text)
        # ------------------------------------------------------------------
        direct_objs = getattr(action, "direct_objects", []) or []
        direct = tuple(
            (safe_text(obj), extract_properties(obj))
            for obj in direct_objs
        )

        # ------------------------------------------------------------------
        # CONJOINED DIRECT OBJECTS
        # ------------------------------------------------------------------
        conjoined_direct_raw = getattr(action, "conjoined_direct_objects", []) or []
        conjoined_direct = tuple(
            (
                group["connector"].upper(),
                tuple(safe_text(o) for o in group["objects"])
            )
            for group in conjoined_direct_raw
        )

        # ------------------------------------------------------------------
        # INDIRECT OBJECTS
        # ------------------------------------------------------------------
        indirect_raw = getattr(action, "indirect_objects_with_preps", []) or []
        indirect = []

        for prep, obj in indirect_raw:
            prep_key = safe_lemma(prep)
            obj_key = safe_text(obj)
            props = extract_properties(obj)
            indirect.append((prep_key, obj_key, props))

        indirect = tuple(indirect)

        # ------------------------------------------------------------------
        # CONJOINED INDIRECT OBJECTS
        # ------------------------------------------------------------------
        conjoined_indirect_raw = getattr(action, "conjoined_indirect_objects", []) or []
        conjoined_indirect = []

        for group in conjoined_indirect_raw:
            connector = group["connector"].upper()
            entries = []
            for prep, obj in group["objects"]:
                prep_key = safe_lemma(prep)
                obj_key = safe_text(obj)
                props = extract_properties(obj)
                entries.append((prep_key, obj_key, props))
            conjoined_indirect.append((connector, tuple(entries)))

        conjoined_indirect = tuple(conjoined_indirect)

        action_type = type(action)

        # ------------------------------------------------------------------
        # RETURN IMMUTABLE CANONICAL KEY
        # ------------------------------------------------------------------

        return CanonicalActionKey(
            verb=verb,
            negated=negated,
            subjects=subjects,
            direct=direct,
            conjoined_direct=conjoined_direct,
            indirect=indirect,
            conjoined_indirect=conjoined_indirect,
            action_type = action_type,
            action_position_sent_idx = (action.sentence_idx, action.position)
        )
    # ------------------------------
    # FIT VOCABULARY
    # ------------------------------
    def fit(self, actions: List[ActionBase], num_sentences: int, debug: bool = False):
        self.num_sentences = int(num_sentences)

        bucket = defaultdict(list)
        for a in actions:
            key = self.canonical_action_key(a)
            bucket[key].append(a)

        self.vocab = sorted(bucket.keys(), key=lambda x: x.verb)  # stable sorting
        self.key_to_index = {k: i for i, k in enumerate(self.vocab)}
        self.index_to_key = {i: k for k, i in self.key_to_index.items()}
        self.key_to_actions = bucket

        if debug:
            print("\n=== DEBUG: Canonical groups ===")
            for idx, key in enumerate(self.vocab):
                print(f"\n[{idx}] key = {key}")
                print("   actions:", [(a.sentence_idx, a.position, a.full_verb_text_lemma) for a in bucket[key]])

        return self

    # ------------------------------
    # GLOBAL BAG OF ACTIONS
    # ------------------------------
    def transform_bow_sparse(self, actions: List[ActionBase]) -> Dict[int, int]:
        counter = Counter()
        for a in actions:
            key = self.canonical_action_key(a)
            idx = self.key_to_index[key]
            counter[idx] += 1
        return dict(counter)

    # ------------------------------
    # SENTENCE-DISTRIBUTION MATRIX
    # ------------------------------
    def transform_sentence_sparse(self, actions: List[ActionBase]) -> Dict[int, Dict[int, int]]:
        if self.num_sentences is None:
            raise ValueError("num_sentences must be set by fit()")

        sparse = defaultdict(lambda: defaultdict(int))
        for a in actions:
            key = self.canonical_action_key(a)
            row = self.key_to_index[key]
            col = a.sentence_idx
            if 0 <= col < self.num_sentences:
                sparse[row][col] += 1

        return {r: dict(cols) for r, cols in sparse.items()}

    # ------------------------------
    # CANONICAL SENTENCE VECTOR
    # ------------------------------
    def canonical_action_sentence_vector(self, key: CanonicalActionKey) -> np.ndarray:
        if self.num_sentences is None:
            raise ValueError("num_sentences must be set via fit()")

        vec = np.zeros(self.num_sentences, dtype=int)
        actions = self.key_to_actions.get(key, [])
        for a in actions:
            idx = a.sentence_idx
            if 0 <= idx < self.num_sentences:
                vec[idx] += 1
        return vec

    # ------------------------------
    # ACCESSIBLE HELPERS
    # ------------------------------
    def get_actions_by_index(self, idx: int) -> List[ActionBase]:
        key = self.index_to_key[idx]
        return self.key_to_actions[key]

    def sentence_vectors_per_action(self, actions: List[ActionBase]) -> Dict[CanonicalActionKey, np.ndarray]:
        """
        Given a list of ActionBase objects (can include duplicates),
        returns a dict mapping each canonical action key to its sentence-occurrence vector.

        Each vector has length = num_sentences, where each element counts
        the number of times the action occurs in that sentence.
        """
        if self.num_sentences is None:
            raise ValueError("num_sentences must be set via fit()")

        counts = defaultdict(lambda: np.zeros(self.num_sentences, dtype=int))

        for action in actions:
            key = self.canonical_action_key(action)
            sent_idx = action.sentence_idx
            if 0 <= sent_idx < self.num_sentences:
                counts[key][sent_idx] += 1

        return dict(counts)
    
    def readable_key(self, key: CanonicalActionKey) -> dict:
        """
        Convert a CanonicalActionKey object into a human-readable dict.
        """
        return {
            "action_type":key.action_type,
            "verb": key.verb,
            "negated": key.negated,
            "subjects": list(key.subjects),
            "direct_objects": [(obj, list(props)) for obj, props in key.direct],
            "conjoined_direct": [(connector, list(objs)) for connector, objs in key.conjoined_direct],
            "indirect_objects": [(prep, obj, list(props)) for prep, obj, props in key.indirect],
            "conjoined_indirect": [
                (connector, [(prep, obj, list(props)) for prep, obj, props in group])
                for connector, group in key.conjoined_indirect
            ],
        }