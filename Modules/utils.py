import networkx as nx
from typing import List, Dict, Tuple
from InitialSituationModelBuilderWSD import HypernymGraphBuilder
from ActionVectorizer import CanonicalActionKey
from collections import defaultdict

from operator import and_
from operator import or_
from functools import reduce

from pddl.action import Action, Formula
from pddl.logic import Variable
from typing import Optional

from pddl.logic.functions import NumericFunction, Increase, NumericValue
from PDDLBuilder import SUFFIX_EXECUTED_ACTION

def create_object_type_map(words_or_nodes_names:List[str], g: nx.DiGraph, hypernym_graph_builder: HypernymGraphBuilder)->dict:
    
    return hypernym_graph_builder.get_last_hypernyms_before_hub_node(words_or_nodes_names, g)
    #return hypernym_graph_builder.get_direct_hypernym(g, object_name)  


def sanitize_multiword_objects(list_with_objects):
    '''
    replace a whitespace with "_" in each of the elements in the list which has a whitespace
    '''
    return [
        obj.replace(" ", "_") if " " in obj else obj
        for obj in list_with_objects
    ]

def extract_objects_and_properties_from_canonical_actions(actions: List[CanonicalActionKey])-> Tuple[List[str], List[str]]:

    all_objects = []
    all_properties = []

    subjects = []
    subjects_properties = [] 

    direct_objs = []
    direct_objs_properties = []

    indirect_objs = []
    indirect_objs_properties = []

    for canonical_action in actions:

        # SUBJECTS
        for s in canonical_action.subjects:
            if s:                      # skip empty tuples like ()
                subjects.append(s)
            # if s[1]: subjects_properties.extend(s[1])   # uncomment if needed


        # DIRECT OBJECTS
        for d in canonical_action.direct:
            if d and d[0]:             # skip empty direct objects
                direct_objs.append(d[0])
            if d and d[1]:             # skip empty property lists
                direct_objs_properties.extend(d[1])


        # INDIRECT OBJECTS
        for ind in canonical_action.indirect:
            # ind[0] = preposition, ind[1] = object, ind[2] = properties
            if ind and ind[1]:         # skip empty objects
                indirect_objs.append(ind[1])
            if ind and ind[2]:         # skip empty property lists
                indirect_objs_properties.extend(ind[2])

        all_objects = list(set(subjects + direct_objs + indirect_objs))
        all_properties = list(set(subjects_properties + direct_objs_properties + indirect_objs_properties))

    return all_objects, all_properties

def create_pairs_extracted_terms_and_sentence_cotext(words, sentence_list):
    '''
    Implements a very simple pattern-matching extraction of context.

    '''
    word_context_pairs = []

    for w in words:
        context = []
        for s in sentence_list:
            if w in s:
                context.append(s)

        whole_context_for_word = "".join(context) 
        word_context_pairs.append((w, whole_context_for_word))

    return word_context_pairs

def merge_explicit_and_implicit_causal_relationships(
    explicit_causal_rels: List[Dict[str, CanonicalActionKey]],
    implicit_causal_rels: List[Dict[str, CanonicalActionKey]],
    ) -> List[Dict[str, CanonicalActionKey]]:
    
    merged = []

    # Take only "cause" and "effect" from implicit relationships
    for rel in implicit_causal_rels:
        merged.append({
            "cause": rel.get("cause"),
            "effect": rel.get("effect")
        })

    # Explicit relationships already have the right structure
    for rel in explicit_causal_rels:
        merged.append({
            "cause": rel.get("cause"),
            "effect": rel.get("effect")
        })

    return merged


######################################
#       MERGING PDDL ACTIONS
#
######################################

def merge_action_group(group: List[Action]) -> Action:

    # Normalize all actions (?o1, ?o2, ...)
    renamed_actions = [rename_action(a) for a in group]

    # Parameters (identical after renaming)
    merged_parameters = renamed_actions[0].parameters

    all_preconditions = [a.precondition for a in renamed_actions]
    

    # OR across actions
    merged_precondition = reduce(
        lambda f1, f2: or_(f1, f2),
        all_preconditions
    )

    # Effect (they are identical in your case)
    merged_effect = renamed_actions[0].effect

    return Action(
        name=renamed_actions[0].name,
        parameters=merged_parameters,
        precondition=merged_precondition,
        effect=merged_effect,
    )

def rename_action(action: Action) -> Action:
    mapping = {}

    # create ?o1, ?o2, ...
    new_params = []
    for i, var in enumerate(action.parameters):
        new_var = Variable(f"o{i+1}")
        # add the type
        new_var._type_tags = new_var._type_tags.union(var._type_tags)
        mapping[var] = new_var
        new_params.append(new_var)

    # recursively substitute inside AST
    new_pre = substitute(action.precondition, mapping)
    new_eff = substitute(action.effect, mapping)

    return Action(
        name=action.name,
        parameters=tuple(new_params),
        precondition=new_pre,
        effect=new_eff,
    )


def substitute(expr, mapping):
    """Substitute variables in an expression."""
    
    # Base case: Variable → replace if in mapping
    if isinstance(expr, Variable):
        return mapping.get(expr, expr)
    
    # Base case: NumericValue → return as-is
    if isinstance(expr, NumericValue):
        return expr
    
    # Recursive case: NumericFunction → reconstruct properly
    if isinstance(expr, NumericFunction):
        new_terms = tuple(substitute(t, mapping) for t in expr.terms)
        # ✅ Use the correct constructor: (name, *terms)
        return NumericFunction(expr.name, *new_terms)
    
    # Recursive case: expressions with operands (And, Or, Greater, etc.)
    if hasattr(expr, "operands"):
        new_ops = tuple(substitute(op, mapping) for op in expr.operands)
        # ✅ Unpack the tuple!
        return type(expr)(*new_ops)
    
    # Recursive case: expressions with terms (Predicate, etc.)
    if hasattr(expr, "terms"):
        new_terms = tuple(substitute(t, mapping) for t in expr.terms)
        # ✅ Unpack the terms!
        return type(expr)(expr.name, *new_terms)
    
    # Default: return as-is
    return expr

def merge_pddl_actions(actions: List[Action]) -> List["Action"]:
    """
    Merge all actions that have the same name and parameter types.
    """
    groups = defaultdict(list)

    for action in actions:
        key = (
            action.name,
            tuple(param.type_tags for param in action.parameters)
        )
        groups[key].append(action)

    merged_actions = []
    for group in groups.values():
        if len(group) == 1:
            merged_actions.append(group[0])
        else:
            merged_actions.append(merge_action_group(group))

    return merged_actions


def save_string_to_file(string, output_path):
    """
    Saves a string to a file.

    Parameters:
        string (str): The text to write.
        output_path (str): Path to the output file.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(string)


def get_nouns_with_context(doc, sentences_list):
    """
    Given a Stanza doc and a precomputed list of sentence texts,
    return a list of tuples: (noun_word, concatenated_sentences_containing_the_noun)
    """
    noun_context = defaultdict(list)

    for i, sentence in enumerate(doc.sentences):
        sent_text = sentences_list[i]
        for word in sentence.words:
            if word.upos == "NOUN":
                noun_context[word.text.lower()].append(sent_text)

    return [(noun, " ".join(contexts)) for noun, contexts in noun_context.items()]
