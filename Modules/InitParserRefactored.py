'''
This Class is intended for the initial parsing of an input instructional text.
It considers the extraction of different types of actions 

Features:
- negated actions (e.g. "Do not wash");
- verb properties 
- 
- it considers also adjectives and numbers as properties


'''

from dataclasses import dataclass, field
from typing import Type,List, Optional, Tuple, Dict, Union
from enum import Enum
import stanza
#

# =========================================
# WRAPPER CLASSES
# =========================================

@dataclass
class StanzaObjectWrapper:
    """Wraps a stanza Word + its properties (amod, nummod) + compound reconstruction."""
    head: stanza.models.common.doc.Word
    properties: List[stanza.models.common.doc.Word]
    compounds: Dict[int, List[stanza.models.common.doc.Word]]

    @property
    def text(self) -> str: # provides the full name (such as sea salt)
        compound_list = self.compounds.get(self.head.id, [])
        if compound_list:
            head_token_splitted = self.head.text.split()
            compound_list_without_duplicates = [e for e in compound_list if e.text not in head_token_splitted]
            parts = sorted(compound_list_without_duplicates + [self.head], key=lambda w: w.id)
            # we need to remove duplicates if they exist
            # In Some cases we had: box 1 1 -> this is a fast way to fix it
            return " ".join(w.text for w in parts)
        
        return self.head.text

    @property
    def lemma(self) -> str:
        return self.head.lemma

    @property
    def upos(self) -> str:
        return self.head.upos

    @property
    def id(self) -> int:
        return self.head.id

    def __str__(self):
        if self.properties:
            props = ", ".join(w.text for w in self.properties)
            return f"{self.text} [{props}]"
        return self.text


@dataclass
class StanzaPrepositionWrapper:
    """Wrapper for ADP (preposition) words."""
    head: stanza.models.common.doc.Word

    @property
    def text(self) -> str:
        return self.head.text

    @property
    def lemma(self) -> str:
        return self.head.lemma

    @property
    def upos(self) -> str:
        return self.head.upos

    @property
    def id(self) -> int:
        return self.head.id

    def __str__(self):
        return self.head.text


# =========================================
# ENUM
# =========================================

class ActionRelationTypes(Enum):
    ACTIONS_W_DIRECT_OBJECT_ONLY = "actions_w_direct_object_only"
    ACTIONS_W_INDIRECT_OBJECT_ONLY = "actions_w_indirect_object_only"
    ACTIONS_NO_OBJECTS = "actions_no_objects"
    ACTIONS_BOTH_DIRECT_INDIRECT_OBJECTS = "actions_both_direct_indirect_objects"
    ACTIONS_W_MULTIPLE_INDIRECT_OBJECTS = "actions_w_multiple_indirect_objects"
    ACTION_W_STATE_CHANGE = "action_state_change"


# =========================================
# BASE ACTION CLASS
# =========================================

@dataclass
class ActionBase:
    verb: stanza.models.common.doc.Word
    position: int
    sentence_idx: int
    particle: Optional[stanza.models.common.doc.Word] = None
    subjects:List[StanzaObjectWrapper] = field(default_factory=list)
    direct_objects: List[StanzaObjectWrapper] = field(default_factory=list)
    indirect_objects_with_preps: List[
        Tuple[Optional[StanzaPrepositionWrapper], StanzaObjectWrapper]
    ] = field(default_factory=list)

    conjoined_direct_objects: List[Dict] = field(default_factory=list)
    conjoined_indirect_objects: List[Dict] = field(default_factory=list)
    properties: List[stanza.models.common.doc.Word] = field(default_factory=list)
    verb_properties: List[stanza.models.common.doc.Word] = field(default_factory=list)
    compounds: dict = field(default_factory=dict)
    is_negated: bool = False
    rel_type: ActionRelationTypes = None

    @property
    def full_verb_text(self) -> str:
        if self.particle:
            return f"{self.verb.text} {self.particle.text}"
        return self.verb.text
    
    @property
    def full_verb_text_lemma(self) -> str:
        if self.particle:
            return f"{self.verb.lemma} {self.particle.text}".lower()
        else:
            return self.verb.lemma.lower()

    def to_tuple(self):
        """
        Tuple representation that mirrors the information contained in print_action().
        Everything is stored in immutable tuples to ensure hashability.
        """

        # ---------------------------------------------------------
        # Verb block
        # ---------------------------------------------------------
        verb_block = (
            self.rel_type.value if self.rel_type else None,
            self.full_verb_text,
            tuple(w.text for w in self.verb_properties),
            self.is_negated,
        )


        # ---------------------------------------------------------
        # SUBJECTS OBJECTS
        # ---------------------------------------------------------
        subjects_block = tuple(
            (
                None,                           #
                subj.text,
            )
            for subj in self.subjects
        )

        # ---------------------------------------------------------
        # DIRECT OBJECTS
        # ---------------------------------------------------------
        direct_objs_block = tuple(
            (
                None,                           # prep=None in direct objects
                obj.text,
                tuple(p.text for p in obj.properties)
            )
            for obj in self.direct_objects
        )

        # ---------------------------------------------------------
        # CONJOINED DIRECT OBJECTS
        # ---------------------------------------------------------
        conjoined_direct_block = tuple(
            (
                group["connector"].upper(),
                tuple(o.text for o in group["objects"])
            )
            for group in self.conjoined_direct_objects
        )

        # ---------------------------------------------------------
        # INDIRECT OBJECTS
        # ---------------------------------------------------------
        indirect_objs_block = tuple(
            (
                prep.text if prep else None,
                obj.text,
                tuple(p.text for p in obj.properties)
            )
            for prep, obj in self.indirect_objects_with_preps
        )

        # ---------------------------------------------------------
        # CONJOINED INDIRECT OBJECTS
        # ---------------------------------------------------------
        conjoined_indirect_block = tuple(
            (
                group["connector"].upper(),
                tuple(
                    (
                        (prep.text if prep else None),
                        obj.text,
                        tuple(p.text for p in obj.properties)
                    )
                    for prep, obj in group["objects"]
                )
            )
            for group in self.conjoined_indirect_objects
        )

        # ---------------------------------------------------------
        # Final tuple
        # ---------------------------------------------------------
        return (
            verb_block,
            subjects_block,
            direct_objs_block,
            conjoined_direct_block,
            indirect_objs_block,
            conjoined_indirect_block,
        )

    def __str__(self):
        return str(self.to_tuple())
    
    def copy_with(self, **updates):
        """
        Return a shallow-copied action with some fields replaced.
        Works for all ActionBase subclasses.
        """
        # Convert dataclass fields → dictionary
        data = {f.name: getattr(self, f.name) for f in self.__dataclass_fields__.values()}

        # Apply updates (replacements)
        data.update(updates)

        # Recreate an instance of the SAME subclass
        return type(self)(**data)


# =========================================
# ACTION SUBCLASSES
# =========================================

@dataclass
class Action_W_Direct_Object_Only(ActionBase):
    rel_type: ActionRelationTypes = ActionRelationTypes.ACTIONS_W_DIRECT_OBJECT_ONLY


@dataclass
class Action_W_Indirect_Object_Only(ActionBase):
    rel_type: ActionRelationTypes = ActionRelationTypes.ACTIONS_W_INDIRECT_OBJECT_ONLY


@dataclass
class Action_No_Objects(ActionBase):
    rel_type: ActionRelationTypes = ActionRelationTypes.ACTIONS_NO_OBJECTS


@dataclass
class Action_Both_Direct_Indirect_Objects(ActionBase):
    rel_type: ActionRelationTypes = ActionRelationTypes.ACTIONS_BOTH_DIRECT_INDIRECT_OBJECTS


@dataclass
class Action_W_Multiple_Indirect_Objects(ActionBase):
    rel_type: ActionRelationTypes = ActionRelationTypes.ACTIONS_W_MULTIPLE_INDIRECT_OBJECTS

@dataclass
class Action_State_Change(ActionBase):
    rel_type: ActionRelationTypes = ActionRelationTypes.ACTION_W_STATE_CHANGE

class TextToModelElementExtractor:

    def __init__(self, nlp_pipeline=None):
        self.nlp = nlp_pipeline or stanza.Pipeline(
            "en", processors="tokenize,pos,lemma,depparse", download_method=None
        )
        self.count_all_accumulated_sentences : int = 0 # keep track of all the sentences which the extractor has processed
                                                       # this attribute is also needed to store the sentence idx in actions
        self.all_actions_without_splitting : List[ActionBase] = []
         # when the extractor is activatet it will extract action objects
                                                  # some actions might have multiple direct objects which later can be splitted
                                                  # Splitting might be needed to apply Granger 
        self.action_verb_head_sentence_map = {} # each key contains a tuple with first element being the sentence index, second element is the
                                                # position of the verb (head of the action)
                                                # we need this for easily finding verbs and for the explicit causal relatonships extraciton
        self.last_processed_input_type = Type # can be euther a list of strings or a single string (depending what we need to process)

        self.sentences_of_latest_run_as_stanza_objects = []# stores the sentences processed during the last run of the extract_action_relationships() method 

        self.map_sentence_action_verb_position = {} # stores mapping (sentence_index, action_verb_token_position)-> actionObject
    # =========================================================
    # BASIC UTILITIES
    # =========================================================

    def _get_words(self, sentence: str):
        doc = self.nlp(sentence)
        if self.last_processed_input_type==list and len(doc.sentences)>1:
           print(f'#### WARNING #### : You passed a list of sentences as an input, but the pipeline detected several sentences in the input:\n{sentence} and the sentence was split." \
           " (Check the _get_words method in the class TextToModelElementExtractor')
        self.sentences_of_latest_run_as_stanza_objects.extend(doc.sentences)

        return [w for s in doc.sentences for w in s.words]

    '''
    def _find_verbs(self, words):
        
        return [w for w in words if w.upos == "VERB" and w.deprel !="amod"]
    

    def _find_verbs(self, words):
        """
        Find main verbs in the sentence, skipping participial modifiers
        used as state-change actions.
        """
        return [
            w for w in words
            if w.upos == "VERB"
            and w.deprel != "amod"
            and (not w.feats or "VerbForm=Part" not in w.feats)  # skip participles
        ]
    '''
        
    def _find_verbs(self, words):
        """
        Find true verbal heads.
        Keep progressive participles (e.g. 'is cooking').
        Skip adjectival/nominal participles (e.g. 'boiled water').
        """

        verbs = []
        for w in words:
            if w.upos != "VERB":
                continue

            # Skip participial adjectives only
            if w.feats and "VerbForm=Part" in w.feats:
                # If it's an adjectival modifier → skip
                if w.deprel in ("amod", "acl", "acl:relcl"):
                    continue
                # If it's a clausal modifier without AUX → skip
                # Example: "When cooked, remove it."
                if w.deprel in ("advmod", "advcl") and not any(
                    x.head == w.id and x.upos == "AUX" for x in words
                ):
                    continue
                # A participle without auxiliary that heads the sentence is a state ("Finished.", "Fully cooked.")
                if w.deprel == "root" and not any(x.head == w.id and x.upos == "AUX" for x in words):
                    continue
                # Otherwise it's a real verb (e.g., 'is cooking')
                if self._is_instruction(w, words):
                    verbs.append(w)
                continue

            # Normal verbs
            if self._is_instruction(w, words):
                verbs.append(w)

        return verbs

    # subordinators of conditions and times: the clause states when to act, not what to do
    CONDITION_MARKERS = {"when", "whenever", "until", "till", "once", "if", "while", "as", "before", "after", "unless"}
    # modals that make a passive clause an obligation ("Gaps must be sealed off")
    OBLIGATION_MODALS = {"must", "should", "need", "needs", "have", "has", "ought"}
    # let/allow X (to) V -> V; use X to V -> V with X as the instrument
    LET_VERBS = {"let", "allow", "use"}
    # verbs that take an infinitive as their object ("Remember to stir"); after any other head
    # an infinitive states a purpose ("Whisk to blend", "things to see", "Ready to serve")
    INFINITIVE_HEADS = {"remember", "try", "need", "want", "forget", "start", "begin", "continue", "keep",
                        "make", "be", "have", "ought", "sure", "certain"} | LET_VERBS
    # aspectual verbs: the act is the complement ("Start to roll the nori" -> roll)
    ASPECTUAL_VERBS = {"start", "begin", "continue", "keep"}

    def _is_instruction(self, verb, words):
        """
        True if the verb instructs the reader to act. Not instructions: purpose
        infinitives ("Remove from the sheets to cool"), conditions and times
        ("until the cheese melts", "when the butter is melted"), statements and
        expectations with a subject other than the reader ("The cake will rise"),
        and let/allow when another verb names the act ("Let it rest" -> rest).
        Obligations in the passive stay instructions ("The chicken has to be roasted").
        """
        children = [x for x in words if x.head == verb.id]
        # a conjoined verb shares the clause of its first conjunct ("until it melts and bubbles")
        clause = verb
        while clause.deprel == "conj":
            head = next((x for x in words if x.id == clause.head), None)
            if head is None:
                break
            clause = head
        clause_children = [x for x in words if x.head == clause.id]
        marks = {x.lemma.lower() for x in clause_children if x.deprel == "mark"}

        # verbs that modify a noun ("the remaining flour", "a bag containing the mixture")
        if clause.deprel in ("amod", "acl", "acl:relcl"):
            return False
        if "to" in marks and clause.deprel != "root":
            head = next((x for x in words if x.id == clause.head), None)
            if head is None or head.lemma.lower() not in self.INFINITIVE_HEADS:
                return False
        if clause.deprel == "advcl" and marks & self.CONDITION_MARKERS:
            return False
        # the complement names the act; "use" takes its purpose infinitive as advcl ("Use a knife to peel")
        if verb.lemma.lower() in self.LET_VERBS | self.ASPECTUAL_VERBS and any(
                x.deprel in ("xcomp", "ccomp") or x.deprel == "advcl" and verb.lemma.lower() == "use"
                and any(m.head == x.id and m.deprel == "mark" and m.lemma.lower() == "to" for m in words)
                for x in children):
            return False

        # an imperative is an instruction even if the parser attaches a subject ("With the mixer add flour")
        if clause.feats and "Mood=Imp" in clause.feats:
            return True
        subjects = [x for x in clause_children if x.deprel in ("nsubj", "csubj")]
        if any(s.lemma.lower() != "you" for s in subjects):
            return False
        if any(x.deprel == "nsubj:pass" for x in clause_children):
            modals = {x.lemma.lower() for x in clause_children if x.deprel == "aux"}
            return bool(modals & self.OBLIGATION_MODALS)
        return True

    def _expand_conj(self, head, words):
        """Expand objects connected via conjunction (X and Y and Z)."""
        result = [head]
        for w in words:
            if w.head == head.id and w.deprel == "conj":
                result.extend(self._expand_conj(w, words))
        return result


    def _get_compounds(self, words):
        '''
        Build a map: head_id -> [compound tokens].
        Normal behavior:
            living → compound → room
            compounds[room.id] = [living]

        Extended behavior:
            Also treat immediately POST-nominal numeric tokens as compounds,
            e.g., 'box 1' → attach '1' to 'box'

            This handles parsing errors where the number is not attached as nummod.
        '''

        # (1) collect syntactic compounds
        compounds = {}
        for w in words:
            if w.deprel == "compound":
                head_id = w.head
                compounds.setdefault(head_id, []).append(w)

        # order tokens for adjacency detection
        ordered = sorted(words, key=lambda w: w.start_char)
        index_of = {w.id: i for i, w in enumerate(ordered)}

        # (2) add adjacent post-nominal numeric identifiers
        for i, head in enumerate(ordered):
            next_idx = i + 1
            if next_idx < len(ordered):
                nxt = ordered[next_idx]

                if self._is_numeric_token(nxt):
                    # Attach this identifier number to the head noun
                    compounds.setdefault(head.id, []).append(nxt)

        return compounds

    def _is_numeric_token(self, w):
        """
        Returns True if the token behaves like a numeric identifier,
        based on UD POS tagging or simple digit-checking.
        """
        if getattr(w, "upos", None) == "NUM":
            return True
        if w.text.isdigit():
            return True
        return False

    def _find_prep_for_object(self, obj, words):
        return next((w for w in words if w.head == obj.id and w.upos == "ADP"), None)

    def _find_connector(self, head_obj, words):
        # expand conj group
        expanded = self._expand_conj(head_obj, words)
        expanded_ids = {o.id for o in expanded}

        # find any cc belonging to any of the conjoined objects
        cc = next(
            (w for w in words if w.head in expanded_ids and w.deprel == "cc"),
            None
        )
        return cc.lemma if cc else "and"

    # =========================================================
    # VERB METADATA
    # =========================================================

    def _extract_verb_metadata(self, verb, words):
        particle = next(
            (w for w in words if w.head == verb.id and w.deprel == "compound:prt"),
            None
        )

        verb_props = [
            w for w in words
            if w.head == verb.id and w.deprel == "advmod" and w.lemma != "not"
        ]

        is_negated = any(
            w for w in words
            if w.head == verb.id and (w.deprel == "neg" or w.lemma == "not")
        )

        return particle, verb_props, is_negated

    # =========================================================
    # OBJECT EXTRACTION
    # =========================================================

    def _extract_direct_objects(self, verb, words):
        objs = [w for w in words if w.head == verb.id and w.deprel in ("obj", "dobj")]
        expanded = []
        for obj in objs:
            expanded.extend(self._expand_conj(obj, words))
        return expanded

    
    def _extract_indirect_objects(self, verb, words):
        """
        Extract indirect objects based on 'obl' or 'iobj' relations.
        Prepositions are found by searching for children with deprel='case'.
        """

        # Only nouns/objects attached to the verb
        objs = [w for w in words if w.head == verb.id and w.deprel in ("obl", "iobj")]

        already_found_ids = set()
        result = []

        for obj in objs:
            expanded = self._expand_conj(obj, words)

            for item in expanded:
                # find case-marking preposition
                prep = next(
                    (w for w in words if w.head == item.id and w.deprel == "case"),
                    None
                )

                prep_wrapper = StanzaPrepositionWrapper(prep) if prep else None
                result.append((prep_wrapper, item))

                if prep:
                    already_found_ids.add((prep.id, prep.head))

        # ---- Fallback rule ----
        # If only one verb exists in the sentence, check for case-marked nouns
        verbs = [w for w in words if w.pos == "VERB"]

        if len(verbs) == 1:

            for case_word in (w for w in words if w.deprel == "case"):

                # find its head noun safely
                head_word = next(
                    (w for w in words if w.id == case_word.head and w.pos == "NOUN"),
                    None
                )

                if not head_word:
                    continue

                key_ = (case_word.id, case_word.head)

                if key_ not in already_found_ids:
                    prep_wrap = StanzaPrepositionWrapper(case_word)
                    result.append((prep_wrap, head_word))
                    already_found_ids.add(key_)

        return result

    # =========================================================
    # PROPERTY MAPPING
    # =========================================================

    def _build_property_map(self, direct, indirect, words):
        # Collect all object tokens
        all_objs = direct + [obj for _, obj in indirect]

        props_map = {}
        for obj in all_objs:
            props = []
            for w in words:
                if w.head == obj.id and w.deprel in ("amod", "nummod"):
                    # Keep only modifiers that occur BEFORE the noun
                    if w.start_char < obj.start_char:
                        props.append(w)

            props_map[obj.id] = props

        return props_map
    
    def _build_property_and_participal_map(self, direct, indirect, words):
        """
        Extracts normal adjectival / numeric properties, but also detects
        verb-derived participles ('boiled', 'cooked', ...).
        """
        all_objs = direct + [obj for _, obj in indirect]
        props_map = {}
        participial_map = {} # a map to collect implicit-action candidates (using object ids as keys)
        participial_map_textkeys = {} # a map to collect implicit-action candidates (using object text as keys)
                                      # TODO: is it possible to have mutliple 
        for obj in all_objs:
            props = []
            part_mods = []
            part_mods_as_words = []

            for w in words:
                if w.head == obj.id and w.deprel == "amod":
                    # A participle ('melted butter', 'chopped onion') describes the state of the
                    # object, not an instructed act: it becomes a property like any other adjective
                    # instead of an implicit action (part_mods stays empty)

                    # keep only pre-nominal properties
                    if w.start_char < obj.start_char:
                        props.append(w)

                # Numeric identifiers (e.g., box 1)
                if (w.head == obj.id and 
                    w.deprel == "nummod" and 
                    w.start_char > obj.start_char):
                    # treat as part of object name, not property
                    obj.text = obj.text + " " + w.text
                    continue

                # Pre-nominal nummod as regular property
                if w.head == obj.id and w.deprel == "nummod":
                    if w.start_char < obj.start_char:
                        props.append(w)

            props_map[obj.id] = props
            participial_map[obj.id] = part_mods  # store participial modifiers in a map using the object id
            participial_map_textkeys[obj.text] = part_mods_as_words


        return props_map, participial_map


    def _is_participial_modifier(self, word):
        """
        Returns True if 'word' is a verb-form participle used as an adjectival modifier,
        e.g., 'boiled water', 'cooked meal', 'frozen berries'.
        We will use such modifiers to create implicit actions 
        """
        if word.upos == "VERB" and word.feats:
            # Stanza marks participles as VerbForm=Part
            if "VerbForm=Part" in word.feats:
                return True
        return False


    # =========================================================
    # WRAPPING
    # =========================================================

    def _wrap_direct_objects(self, direct, props_map, compounds):
        return [
            StanzaObjectWrapper(obj, props_map.get(obj.id, []), compounds)
            for obj in direct
        ]

    def _wrap_indirect_objects(self, indirect, props_map, compounds):
        return [
            (
                prep,
                StanzaObjectWrapper(obj, props_map.get(obj.id, []), compounds)
            )
            for prep, obj in indirect
        ]

    # =========================================================
    # CONJUNCTION GROUPING
    # =========================================================
    def _group_conjoined(self, base_objs, words, props_map, compounds, is_indirect=False):
        """
        Groups conjoined objects (direct or indirect) into conjunction groups.
        Returns a list of dicts with 'connector' and 'objects'.
        """
        groups = []
        seen = set()

        for obj in base_objs:
            # Safely get the head object
            head_obj = obj[1] if (is_indirect and isinstance(obj, (list, tuple)) and len(obj) > 1) else obj
            if head_obj.id in seen:
                continue

            # Expand conjunctions
            expanded = self._expand_conj(head_obj, words)
            for o in expanded:
                seen.add(o.id)

            if len(expanded) <= 1:
                continue  # skip single-object expansions

            # Find the connector for the group
            connector = self._find_connector(head_obj, words)

            # Build group list
            group_list = []
            for o in expanded:
                # Safely get properties
                props = props_map.get(o.id)
                if props is None:
                    # Optionally: skip or log missing props
                    continue

                if is_indirect:
                    prep = self._find_prep_for_object(o, words)
                    prepw = StanzaPrepositionWrapper(prep) if prep else None
                    group_list.append((prepw, StanzaObjectWrapper(o, props, compounds)))
                else:
                    group_list.append(StanzaObjectWrapper(o, props, compounds))

            if group_list:
                groups.append({"connector": connector, "objects": group_list})

        return groups
  
    # =========================================================
    # ACTION CLASS DECISION
    # =========================================================

    def _determine_class(self, wrapped_direct, wrapped_indirect, is_state_change = False):

        if is_state_change:
            return Action_State_Change
        if len(wrapped_indirect) > 1:
            return Action_W_Multiple_Indirect_Objects
        if wrapped_direct and wrapped_indirect:
            return Action_Both_Direct_Indirect_Objects
        if wrapped_direct:
            return Action_W_Direct_Object_Only
        if wrapped_indirect:
            return Action_W_Indirect_Object_Only
        return Action_No_Objects


    # =========================================================
    # MAIN ACTION BUILDER
    # =========================================================


    def _extract_subjects(self, verb, words):
        """
        Extract all subjects of the given verb.
        Supports: nsubj, nsubj:pass, csubj.
        Returns a list of StanzaObjectWrapper objects.
        """
        subjects = []
        for w in words:
            if w.head == verb.id and w.deprel in ("nsubj", "nsubj:pass", "csubj"):
                subjects.append(StanzaObjectWrapper(w, [], self._get_compounds(words)))
        return subjects


    def _extract_single_action_old(self, words, verb, compounds, sent_idx):

        # Skip participial verbs entirely; handled as state-change
        if verb.feats and "VerbForm=Part" in verb.feats:
            return None

        particle, verb_props, is_negated = self._extract_verb_metadata(verb, words)

        direct = self._extract_direct_objects(verb, words)
        indirect = self._extract_indirect_objects(verb, words)
        subjects = self._extract_subjects(verb, words)

        props_map, self.participle_map = self._build_property_and_participal_map(direct, indirect, words)

        wrapped_direct = self._wrap_direct_objects(direct, props_map, compounds)
        wrapped_indirect = self._wrap_indirect_objects(indirect, props_map, compounds)

        conjoined_direct = self._group_conjoined(direct, words, props_map, compounds)
        conjoined_indirect = self._group_conjoined(indirect, words, props_map, compounds, is_indirect=True)

        cls = self._determine_class(wrapped_direct, wrapped_indirect)

        # collect all object properties
        all_props = [p for obj in wrapped_direct for p in obj.properties] + \
                    [p for _, obj in wrapped_indirect for p in obj.properties]

        return cls(
            verb=verb,
            position=verb.id,
            sentence_idx=sent_idx,
            particle=particle,
            subjects = subjects,
            direct_objects=wrapped_direct,
            indirect_objects_with_preps=wrapped_indirect,
            conjoined_direct_objects=conjoined_direct,
            conjoined_indirect_objects=conjoined_indirect,
            properties=all_props,
            verb_properties=verb_props,
            compounds=compounds,
            is_negated=is_negated
        )
    
    def _extract_single_action(self, words, verb, compounds, sent_idx):
        # Only skip adjectival participles, not main verbs
        if verb.feats and "VerbForm=Part" in verb.feats and verb.deprel == "amod":
            return None

        particle, verb_props, is_negated = self._extract_verb_metadata(verb, words)

        direct = self._extract_direct_objects(verb, words)
        indirect = self._extract_indirect_objects(verb, words)
        subjects = self._extract_subjects(verb, words)  # <-- ensures 'water' is captured

        props_map, self.participle_map = self._build_property_and_participal_map(direct, indirect, words)

        wrapped_direct = self._wrap_direct_objects(direct, props_map, compounds)
        wrapped_indirect = self._wrap_indirect_objects(indirect, props_map, compounds)

        conjoined_direct = self._group_conjoined(direct, words, props_map, compounds)
        conjoined_indirect = self._group_conjoined(indirect, words, props_map, compounds, is_indirect=True)

        cls = self._determine_class(wrapped_direct, wrapped_indirect)

        # collect all object properties
        all_props = [p for obj in wrapped_direct for p in obj.properties] + \
                    [p for _, obj in wrapped_indirect for p in obj.properties]

        return cls(
            verb=verb,
            position=verb.id,
            sentence_idx=sent_idx,
            particle=particle,
            subjects=subjects,  # <-- assign subjects here
            direct_objects=wrapped_direct,
            indirect_objects_with_preps=wrapped_indirect,
            conjoined_direct_objects=conjoined_direct,
            conjoined_indirect_objects=conjoined_indirect,
            properties=all_props,
            verb_properties=verb_props,
            compounds=compounds,
            is_negated=is_negated
        )

    
    def _extract_state_change_actions(self, words, compounds, sent_idx):
        """
        Creates Action_State_Change objects from adjectival/participial modifiers.
        Example:
            'the water is boiled' → verb='boiled', particle='is', direct_object='water'
        """

        actions = []

        # participle_map created in _extract_single_action
        for obj_id, participles in getattr(self, "participle_map", {}).items():
            if not participles:
                continue

            obj = next((w for w in words if w.id == obj_id), None)
            if not obj:
                continue

            # Find copula: "is", "was", "seems", etc.
            cop = next((w for w in words if w.head == obj_id and w.deprel == "cop"), None)

            for part in participles:
                # Build wrapped object
                props_map = {obj_id: []}
                wrapped_obj = StanzaObjectWrapper(obj, [], compounds)

                # Build the state-change action
                action = Action_State_Change(
                    verb=part,                    # e.g., boiled
                    particle=cop,                 # e.g., is
                    position=part.id,             # verb position
                    sentence_idx=sent_idx,
                    direct_objects=[wrapped_obj], # subject becomes direct object
                    indirect_objects_with_preps=[],
                    conjoined_direct_objects=[],
                    conjoined_indirect_objects=[],
                    properties=[],                # state-change verbs don't take properties
                    verb_properties=[],
                    compounds=compounds,
                    is_negated=False
                )

                actions.append(action)

        return actions
    
    def _extract_free_participial_state_changes(self, words, compounds, sent_idx):
        """
        Detect free participial clauses (adverbial or adverbial modifiers):
        e.g., 'When boiled, take it out.'
        """

        actions = []

        for w in words:
            # Must be a participial verb
            if not w.feats or "VerbForm=Part" not in w.feats:
                continue

            # Only consider adverbial clauses/modifiers
            if w.deprel not in ("advcl", "advmod"):
                continue

            # The head of the participial clause
            head = next((x for x in words if x.id == w.head), None)
            if not head:
                continue

            # Try to infer a subject (direct object of head or head's nsubj)
            implicit_obj = None
            for child in words:
                if child.head == head.id and child.deprel in ("obj", "dobj"):
                    implicit_obj = StanzaObjectWrapper(child, [], compounds)
                    break
            if not implicit_obj:
                for child in words:
                    if child.head == head.id and child.deprel in ("nsubj", "nsubj:pass"):
                        implicit_obj = StanzaObjectWrapper(child, [], compounds)
                        break

            direct_objects = [implicit_obj] if implicit_obj else []

            # Build Action_State_Change
            cls = self._determine_class([], [], is_state_change=True)
            action = cls(
                verb=w,
                particle=None,
                position=w.id,
                sentence_idx=sent_idx,
                direct_objects=direct_objects,
                indirect_objects_with_preps=[],
                conjoined_direct_objects=[],
                conjoined_indirect_objects=[],
                properties=[],
                verb_properties=[],
                compounds=compounds,
                is_negated=False
            )

            actions.append(action)

        return actions

    # =========================================================
    # PUBLIC API
    # =========================================================
    def extract_action_relationships(
            self, 
            input_text: Union[str, List[str]], 
            accumulative_action_collection: bool = False,
        ):
        if not accumulative_action_collection:
            self.all_actions_without_splitting = []

        if isinstance(input_text, str):
            self.last_processed_input_type = str
            doc = self.nlp(input_text)
            sentences = [sent.text for sent in doc.sentences]
        elif isinstance(input_text, list):
            self.last_processed_input_type = list
            sentences = input_text
        else:
            raise TypeError("input_text must be str or list of sentences")

        self.sentences_of_latest_run_as_stanza_objects = []

        for sent_idx, sent_text in enumerate(sentences):
            self.count_all_accumulated_sentences += 1
            words = self._get_words(sent_text)
            compounds = self._get_compounds(words)
            verbs = self._find_verbs(words)

            for verb in verbs:
                action = self._extract_single_action(words, verb, compounds, sent_idx)
                if action is None:
                    continue  # skip participial verbs handled separately
                self.action_verb_head_sentence_map[(sent_idx, action.verb.id)] = action
                self.all_actions_without_splitting.append(action)
                self.map_sentence_action_verb_position[(sent_idx, verb.id)] = action

        return self.all_actions_without_splitting
        
        
    def print_action(self, action: "ActionBase"):
        print(f"Relation type: {action.rel_type.value}")
        print(f"Verb: {action.full_verb_text}")
        print(f"Verb properties: {[w.text for w in action.verb_properties]}")
        print(f"Verb negated: {action.is_negated}")
        print()

        print("Subjects:")
        if action.subjects:
           for subject in subjects:
               print(f" subjects = {action.subjects}")

        # ---------------------------------------------------------
        # DIRECT OBJECTS
        # ---------------------------------------------------------
        print("Direct objects:")
        if action.direct_objects:
            for obj in action.direct_objects:
                props = [p.text for p in obj.properties]
                print(f"  (prep=None, object='{obj.text}', properties={props})")
        else:
            print("  None")
        print()

        # ---------------------------------------------------------
        # CONJOINED DIRECT OBJECTS
        # ---------------------------------------------------------
        print("Conjoined direct objects:")
        if action.conjoined_direct_objects:
            for group in action.conjoined_direct_objects:
                objs = [o.text for o in group["objects"]]
                conn = group["connector"].upper()
                print(f"  ({conn}, {objs})")
        else:
            print("  None")
        print()

        # ---------------------------------------------------------
        # INDIRECT OBJECTS
        # ---------------------------------------------------------
        print("Indirect objects:")
        if action.indirect_objects_with_preps:
            for prep, obj in action.indirect_objects_with_preps:
                prep_text = prep.text if prep else None
                props = [p.text for p in obj.properties]
                print(f"  (prep='{prep_text}', object='{obj.text}', properties={props})")
        else:
            print("  None")
        print()

        # ---------------------------------------------------------
        # CONJOINED INDIRECT OBJECTS
        # ---------------------------------------------------------
        print("Conjoined indirect objects:")
        if action.conjoined_indirect_objects:
            for group in action.conjoined_indirect_objects:
                conn = group["connector"].upper()

                objs = []
                for prep, obj in group["objects"]:
                    prep_text = prep.text if prep else None
                    # Only include the text of properties, not full objects
                    props_text = [p.text for p in obj.properties]
                    objs.append((prep_text, obj.text, props_text))

                print(f"  ({conn}, {objs})")
        else:
            print("  None")

        print()

    def print_dependencies(self, text):
        doc = self.nlp(text)
        for i, sentence in enumerate(doc.sentences):
            print(f"\nSentence {i+1} dependencies:")
            for word in sentence.dependencies:
                print(word)

    
    def split_action_by_direct_objects(self, action):
        """
        Split an action into multiple actions if it contains multiple direct objects.
        Conjoined objects are already included in action.direct_objects,
        so we only check that list.
        """
        objs = action.direct_objects

        # Nothing to split
        if len(objs) <= 1:
            return [action]

        # Build one action per object
        new_actions = []
        for obj in objs:
            new_actions.append(
                action.copy_with(
                    direct_objects=[obj],
                    conjoined_direct_objects=[]  # optional
                )
            )

        return new_actions

    def get_all_actions_with_spitting(self):

        return [
            item
            for a in self.all_actions_without_splitting
            for item in self.split_action_by_direct_objects(a)
        ]



