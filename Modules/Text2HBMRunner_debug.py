from stanza import Document
import stanza
from stanza.pipeline.core import DownloadMethod
from InitParserRefactored import TextToModelElementExtractor
from ExplicitCausalRelationExtractor import ExplicitCausalRelationsExtractor
from ActionVectorizer import ActionVectorizer, CanonicalActionKey
from ImplicitCausalRelationExtractor import ImplicitCausalRelationExtractor
import utils
from PDDLBuilder import PDDLBuilder
from InitialSituationModelBuilderWSD import HypernymGraphBuilder
from CorefResolver import apply_coref_resolution

import argparse
import re

def sanitize_text(text: str) -> str:
    """
    Sanitizes text by:
    - Replacing currency and degree symbols with words
    - Removing unwanted special characters
    - Normalizing whitespace
    """

    # Step 1. Replace symbols with words
    replacements = {
        "$": " dollars ",
        "€": " euro ",
        "£": " pounds ",
        "¥": " yen ",
        "°": " degrees ",
        "º": " degrees ",
        "ª": " degrees "
    }

    for symbol, word in replacements.items():
        text = text.replace(symbol, word)

    # 2. Remove unwanted characters
    text = re.sub(r"[\'\*\+\~]", "", text)

    # 3. Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text

def main(path_textfile, domain_name, pddl_export_dir, export_stats_dir, ccbm, coref_resolution):

    print("Arguments:")
    print(path_textfile, domain_name, pddl_export_dir, export_stats_dir, ccbm, coref_resolution)

    pddl_domain_export_filepath = pddl_export_dir + domain_name + "-domain.pddl"
    pddl_problem_export_filepath = pddl_export_dir + domain_name + "-problem.pddl"
    export_stats_filepath = export_stats_dir + "-stats.json"


    nlp = stanza.Pipeline(lang='en', processors='tokenize,pos,lemma', use_gpu=False, download_method=DownloadMethod.REUSE_RESOURCES)

    # Step 2: Load the text file
    with open(path_textfile, "r", encoding="utf-8") as f:
        text = f.read()

    text = sanitize_text(text)


    ## APPLYING COREF RESOLUTION

    if coref_resolution:
       text = apply_coref_resolution(text)
       

    # Process the text
    doc = nlp(text)

    # Extract sentences into a list
    sentences_list = [sentence.text for sentence in doc.sentences]

    list_of_noun_context_pairs = utils.get_nouns_with_context(doc, sentences_list)

    # Now sentences_list is a Python list of sentences
    print(sentences_list[:5])  # Print first 5 sentences as a check
        
    
    file_sentence_list = sentences_list

    extractor = TextToModelElementExtractor()
    explicit_causal_relations_extractor = ExplicitCausalRelationsExtractor(extractor.nlp, window_size=1)


    actions = extractor.extract_action_relationships(file_sentence_list)
    sentences_as_document = Document([s.to_dict() for s in extractor.sentences_of_latest_run_as_stanza_objects])

    # I might need a map
    extractor.map_sentence_action_verb_position

    action_vectorizer =  ActionVectorizer()
    action_vectorizer.fit(actions, debug = False, num_sentences=len(file_sentence_list))

    # Get sentence vectors for each unique canonical action
    vectors = action_vectorizer.sentence_vectors_per_action(actions) # a dictionary containing the mapping canonical action -> sentences vector

    # Implicit causal relations extraction

    implicit_causal_relations_extractor = ImplicitCausalRelationExtractor(
    max_lag=1,
    base_p_value=0.05,
    stat_test_name="ssr_ftest",
    )

    
    implicit_causal_relations, candidates = implicit_causal_relations_extractor.calculate_granger_for_actions(vectors, apply_correction = True)

    # Extract the explicit causal relations applying several sentence-level patterns
    map_tuple_sentence_position_to_action = extractor.map_sentence_action_verb_position
    explicit_causal_relations = explicit_causal_relations_extractor.extract_explicit_causal_relations(sentences_as_document,map_tuple_sentence_position_to_action )#TODO: need to add the map! Or debug

    explicit_causes_effects_index_tuples = [ (explicit_cause["cause"]["position_as_tuple"], explicit_cause["effect"]["position_as_tuple"]) for explicit_cause in explicit_causal_relations ]
    explicit_causes_effects_as_canonicals = [
    {
        "cause": action_vectorizer.canonical_action_key(map_tuple_sentence_position_to_action[t[0]]),
        "effect": action_vectorizer.canonical_action_key(map_tuple_sentence_position_to_action[t[1]])
    }
    for t in explicit_causes_effects_index_tuples
    ]



    # APPLYING MERGING OF EXPLICIT AND IMPLICIT CAUSAL RELATIONS
    all_causal_relationships = utils.merge_explicit_and_implicit_causal_relationships(implicit_causal_relations, explicit_causes_effects_as_canonicals)

    #########################
    # PREPARE PDDL GENERATION + GRAPH
    #########################
    all_actions_as_canonicals  = action_vectorizer.vocab

    all_objects, all_properties = utils.extract_objects_and_properties_from_canonical_actions(all_actions_as_canonicals)

    # After extracting the actions, we need to create pairs of objects words - sentences (context) so that we can handle the PDDL type generation with WordNet and LM
    
    all_objects = utils.sanitize_multiword_objects(all_objects)
    word_and_context_pairs = utils.create_pairs_extracted_terms_and_sentence_cotext(all_objects, sentences_list)

    # KG generation
    graph_builder = HypernymGraphBuilder()
    # Step 1: Initial graph
    initial_graph = graph_builder.build_initial_graph(all_objects)
    graph_builder.export_dot(initial_graph, "debug_graph_initial.dot")

    # Step 2: Add hypernyms
    hypernym_graph = graph_builder.add_hypernyms(initial_graph, word_and_context_pairs)
    graph_builder.export_dot(hypernym_graph, "debug_graph_with_hypernyms.dot")

    # Step 3: Prune intermediate nodes
    pruned_graph = graph_builder.prune_graph(hypernym_graph, all_objects)
    graph_builder.export_dot(pruned_graph, "debug_graph_pruned.dot")

    # Step 4: Add causal relationships, properties + other relationships (dobj, indobj)
    
    knowledge_graph = graph_builder.add_knowledge_graph_elements(
        pruned_graph, 
        actions=actions, 
        causal_rels_list=all_causal_relationships
    )

    graph_builder.export_dot(knowledge_graph, "debug_graph_complete.dot")


    object_type_map = utils.create_object_type_map(all_objects, pruned_graph, graph_builder)

    #GENERATE PDDL
    pddl_builder = PDDLBuilder(
                              causal_relationships= all_causal_relationships,
                              actions = all_actions_as_canonicals,
                              object_wordname_type_map = object_type_map,
                              domain_name = domain_name,
                              pddl_domain_export_filepath= pddl_domain_export_filepath,
                              problem_name = domain_name,
                              pddl_problem_export_filepath = pddl_problem_export_filepath,
                              export_stats_path = export_stats_filepath,
                              implicit_causal_relations = implicit_causal_relations,
                              explicit_causal_relations = explicit_causal_relations,
                              ccbm = ccbm
                             )


    '''
    you can get the particular action by the map

    map_tuple_sentence_position_to_action = extractor.map_sentence_action_verb_position
    #get  the canonical key of action with head (0,1) (sentence 0, position 1)
    canon_key_particular_action = action_vectorizer.canonical_action_key(map_tuple_sentence_position_to_action[(0,1)])

    '''


if __name__ == "__main__":

    DOMAIN_NAME = "test"
    PDDL_EXPORT = "./test/pap"
    INPUT_TXT_FILEPATH = "test/pap/test_paper.txt" # "test/pap/test_paper2.txt"
    STATS_EXPORT_DIR = PDDL_EXPORT

    main(INPUT_TXT_FILEPATH, DOMAIN_NAME, PDDL_EXPORT, STATS_EXPORT_DIR, True, False)



'''
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PDDL processing pipeline")

    parser.add_argument("input_txt_filepath", type=str, help="Path to input txt file")
    parser.add_argument("domain_name", type=str, help="Name of the domain")
    parser.add_argument("pddl_export", type=str, help="Path to export PDDL")
    parser.add_argument("stats_export_path", type=str, help="Path to export statistics")
    parser.add_argument("ccbm", type=bool, help="Use CCBM syntax (removes requirements)")


    args = parser.parse_args()

    main(
        args.input_txt_filepath,
        args.domain_name,
        args.pddl_export,
        args.stats_export_path,
        args.ccbm
    )

'''