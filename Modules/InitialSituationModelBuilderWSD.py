import nltk
from nltk.corpus import wordnet as wn
import networkx as nx
from typing import List, Tuple
from sentence_transformers import SentenceTransformer, util
import math

# nltk.download('wordnet')
# nltk.download('omw-1.4')

# =========================================
# KNOWLEDGE GRAPH CONSTANTS & STYLING
# =========================================

# Relation name constants
REL_ISA = "isa"
REL_HAS_SUBJECT = "has_subject"
REL_HAS_DIRECT_OBJECT = "has_direct_object"
REL_HAS_INDIRECT_OBJECT = "has_indirect_object"
REL_HAS_PROPERTY = "has_property"
REL_HAS_VERB_PROPERTY = "has_verb_property"
REL_CAUSES = "causes"

# Node type color mapping (Graphviz hex or color names)
NODE_COLOR_MAP = {
    "word": "#A0C4FF",      # Soft blue for regular objects/words
    "syn": "#CAFFBF",       # Soft green for WordNet synsets/hypernyms
    "action": "#FFADAD",    # Soft red/coral for actions/verbs
    "property": "#FDFFB6",  # Soft yellow for properties/modifiers
    "default": "#E4C1F9"    # Default/fallback color
}


class HypernymGraphBuilder:
    def __init__(self):
        self.default_entity = "syn::entity.n.01"
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_cache = {}

    # -----------------------------
    # Embedding helper (with caching)
    # -----------------------------
    def encode(self, text: str):
        if text not in self.embedding_cache:
            self.embedding_cache[text] = self.model.encode(
                text, convert_to_tensor=True
            )
        return self.embedding_cache[text]

    # -----------------------------
    # Embedding-based WSD
    # -----------------------------
    def disambiguate_word(self, word: str, sentence: str):
        word_clean = word.replace("_", " ")
        synsets = wn.synsets(word_clean, pos=wn.NOUN)

        # Fallback: use head word (last token) - should be valid for most of the multi-word phases
        if not synsets and "_" in word:
            head = word.split("_")[-1]
            synsets = wn.synsets(head, pos=wn.NOUN)

        if not synsets:
            return None

        sentence_emb = self.encode(sentence)

        best_synset = None
        best_score = -1

        for syn in synsets:
            gloss = syn.definition() + " " + " ".join(syn.examples())
            gloss_emb = self.encode(gloss)
            score = util.cos_sim(sentence_emb, gloss_emb).item()
            if score > best_score:
                best_score = score
                best_synset = syn

        return best_synset

    # -----------------------------
    # Rank hypernyms via embeddings
    # -----------------------------
    def get_best_hypernym(self, synset, sentence):
        hypernyms = synset.hypernyms()
        if not hypernyms:
            return None

        sentence_emb = self.encode(sentence)
        best_hypernym = None
        best_score = -1

        for h in hypernyms:
            gloss = h.definition() + " " + " ".join(h.examples())
            gloss_emb = self.encode(gloss)
            score = util.cos_sim(sentence_emb, gloss_emb).item()
            if score > best_score:
                best_score = score
                best_hypernym = h

        return best_hypernym

    # -----------------------------
    # Context-aware hypernym chain
    # -----------------------------
    def create_hypernym_chain(self, word: str, sentence: str):
        synset = self.disambiguate_word(word, sentence)
        if not synset:
            return [self.default_entity]

        chain = [synset]
        current = synset

        while current:
            best_hypernym = self.get_best_hypernym(current, sentence)
            if not best_hypernym:
                # If no hypernym, attach WordNet entity
                entity_syn = wn.synsets("entity", pos=wn.NOUN)[0]
                if chain[-1] != entity_syn:
                    chain.append(entity_syn)
                break

            chain.append(best_hypernym)
            current = best_hypernym

            # Stop if we reached WordNet top-level entity
            if current.name() == "entity.n.01":
                break

        return chain

    # -----------------------------
    # Graph creation
    # -----------------------------
    def build_initial_graph(self, words: List[str]) -> nx.DiGraph:
        G = nx.DiGraph()
        for word in words:
            word_node = f"word::{word}"
            G.add_node(word_node, label=word)
        return G

    # -----------------------------
    # Add hypernyms to graph
    # -----------------------------
    def add_hypernyms(self, G: nx.DiGraph, word_sentence_pairs: List[Tuple[str, str]]) -> nx.DiGraph:
        H = G.copy()

        for word, sentence in word_sentence_pairs:
            word_node = f"word::{word}"
            chain = self.create_hypernym_chain(word, sentence)

            prev_node = word_node
            for syn in chain:
                if isinstance(syn, str):
                    syn_node = syn
                    label = "entity"
                else:
                    syn_node = f"syn::{syn.name()}"
                    label = f"{syn.lemmas()[0].name()} ({syn.name()})"

                H.add_node(syn_node, label=label)
                if not H.has_edge(prev_node, syn_node):
                    H.add_edge(prev_node, syn_node)
                prev_node = syn_node

        return H

    def add_causal_relations(self, G: nx.DiGraph, causal_rels_list:List):
        #TODO
        pass

    # -----------------------------
    # Graph utilities
    # -----------------------------
    def remove_node(self, g: nx.DiGraph, node: str) -> nx.DiGraph:
        if node not in g:
            return g
        sources = list(g.predecessors(node))
        targets = list(g.successors(node))
        new_edges = [(s, t) for s in sources for t in targets if s != t]
        g.add_edges_from(new_edges)
        g.remove_node(node)
        return g

    def prune_graph(self, G: nx.DiGraph, words, n: int = None) -> nx.DiGraph:
        """
        Adaptive pruning:
        - If n is None → compute average valid depth automatically
        - Otherwise → use provided n
        """

        word_nodes = [f"word::{w}" for w in words]

        # ----------------------------------
        # Step 1: Compute adaptive n if needed
        # ----------------------------------
        if n is None:
            depths = []

            for wn_node in word_nodes:
                if wn_node not in G:
                    continue

                current = wn_node
                depth = 0

                while True:
                    succs = list(G.successors(current))
                    if not succs:
                        break

                    next_node = succs[0]

                    in_edges = list(G.in_edges(next_node))
                    out_edges = list(G.out_edges(next_node))

                    # stop at first violation
                    if len(in_edges) > 1 or len(out_edges) > 1:
                        break

                    depth += 1
                    current = next_node

                depths.append(depth)

            # fallback if empty
            avg_depth = sum(depths) / len(depths) if depths else 1
            # we choose to take the logarithm which has the following effect:
            # Avoids retaining very long hypernym chains that may be too generic (“entity”, “physical_entity”, etc.)
            # Emphasizes local, more specific structure, which is usually more meaningful for tasks like PDDL type extraction
            n = max(1, int(round(math.log(avg_depth + 1, 2))))  # +1 to avoid log(0)

        # ----------------------------------
        # Step 2: Collect nodes to keep
        # ----------------------------------
        nodes_to_keep = set(word_nodes)

        for wn_node in word_nodes:
            if wn_node not in G:
                continue

            current = wn_node
            steps = 0

            while steps < n:
                succs = list(G.successors(current))
                if not succs:
                    break

                next_node = succs[0]

                in_edges = list(G.in_edges(next_node))
                out_edges = list(G.out_edges(next_node))

                if len(in_edges) <= 1 and len(out_edges) <= 1:
                    nodes_to_keep.add(next_node)
                    current = next_node
                    steps += 1
                else:
                    break

        # ----------------------------------
        # Step 3: Prune remaining nodes
        # ----------------------------------
        nodes_to_prune = [node for node in G.nodes if node not in nodes_to_keep]
        new_G = G.copy()

        for node in nodes_to_prune:
            in_edges = list(new_G.in_edges(node))
            out_edges = list(new_G.out_edges(node))

            if len(in_edges) <= 1 and len(out_edges) <= 1:
                new_G = self.remove_node(new_G, node)

        # ----------------------------------
        # Step 4: Label edges
        # ----------------------------------
        for u, v in new_G.edges:
            new_G.edges[u, v]["label"] = "isa"

        return new_G

    def get_last_hypernyms_before_hub_node(self, words, G: nx.DiGraph)-> dict:
        
        """
        As a hub node we define a node that has many "incoming" edges.
        For each word, follow successors until reaching a hub node.
        Return the last node before the hub.
        """

        result = {}

        def is_hub(node):
            return G.in_degree(node) > 1  # adjust threshold if needed

        for word in words:
            word =  "word::"+word
            if word not in G:
                continue

            current = word
            prev = None

            while True:
                successors = list(G.successors(current))

                # no successor → stop
                if not successors:
                    break

                # assume one successor (take first)
                next_node = successors[0]

                # if next node is a hub → current is last before hub
                if is_hub(next_node):
                    word_normalized = word[6:] # because "word::" contains 6 chars
                    current = current.split("::")[1]#current beginns with syn:: and ends with .n.<number>
                    current = current.split(".n.")[0]
                    result[word_normalized] = current 
                    break

                prev = current
                current = next_node

        return result
   
    #todo: remove, not needed
    def export_dot_old(self, G: nx.DiGraph, filename: str):
        with open(filename, "w") as f:
            f.write("digraph G {\n")
            for node, attrs in G.nodes(data=True):
                label = attrs.get("label", node)
                f.write(f'    "{node}" [label="{label}"];\n')
            for u, v, attrs in G.edges(data=True):
                label = attrs.get("label", "")
                if label:
                    f.write(f'    "{u}" -> "{v}" [label="{label}"];\n')
                else:
                    f.write(f'    "{u}" -> "{v}";\n')
            f.write("}\n")


    def export_dot(self, G: nx.DiGraph, filename: str):
        with open(filename, "w") as f:
            f.write("digraph G {\n")
            f.write('    node [style=filled, fontname="Arial"];\n')
            
            for node, attrs in G.nodes(data=True):
                label = attrs.get("label", node)
                
                color = attrs.get("color")
                if not color:
                    if node.startswith("action::"):
                        color = NODE_COLOR_MAP["action"]
                    elif node.startswith("syn::"):
                        color = NODE_COLOR_MAP["syn"]
                    elif node.startswith("word::"):
                        color = NODE_COLOR_MAP["word"]
                    elif node.startswith("property::"):
                        color = NODE_COLOR_MAP["property"]
                    else:
                        color = NODE_COLOR_MAP["default"]
                        
                f.write(f'    "{node}" [label="{label}", fillcolor="{color}"];\n')
                
            for u, v, attrs in G.edges(data=True):
                label = attrs.get("label", "")
                if label:
                    f.write(f'    "{u}" -> "{v}" [label="{label}"];\n')
                else:
                    f.write(f'    "{u}" -> "{v}";\n')
                    
            f.write("}\n")

            
    def _find_action_node_by_repr(self, G: nx.DiGraph, action_ref) -> Optional[str]:
            """
            Finds the unique action node corresponding to a CanonicalActionKey or reference string.
            """
            if action_ref is None:
                return None

            target_verb = None

            if isinstance(action_ref, dict):
                action_ref = action_ref.get("cause") or action_ref.get("effect") or action_ref

            if hasattr(action_ref, "verb"):
                target_verb = str(action_ref.verb).lower()
            else:
                target_verb = str(action_ref).lower()

            # Check for exact unique node match
            candidate_node = f"action::{target_verb}"
            if G.has_node(candidate_node):
                return candidate_node

            # Fallback substring scan
            for node in G.nodes:
                if node.startswith("action::") and target_verb in node.lower():
                    return node

            return None

    def add_knowledge_graph_elements(
        self, 
        G: nx.DiGraph, 
        actions: List, 
        causal_rels_list: List
    ) -> nx.DiGraph:
        """
        Extends the graph with unique action nodes (deduplicated by canonical name/verb), 
        their unique arguments, properties, and causal relationships.
        """
        H = G.copy()
        
        # Track created unique action nodes to avoid duplication
        created_actions = {}

        def get_word_node(text: str) -> str:
            clean_text = text.strip().lower().replace(" ", "_")
            node_id = f"word::{clean_text}"
            if not H.has_node(node_id):
                H.add_node(node_id, label=text, node_type="word", color=NODE_COLOR_MAP["word"])
            return node_id

        def get_property_node(text: str) -> str:
            clean_text = text.strip().lower().replace(" ", "_")
            node_id = f"property::{clean_text}"
            if not H.has_node(node_id):
                H.add_node(node_id, label=text, node_type="property", color=NODE_COLOR_MAP["property"])
            return node_id

        # 1. Add Unique Actions and their Arguments/Properties
        for action in actions:
            raw_verb = action.full_verb_text_lemma if hasattr(action, 'full_verb_text_lemma') else action.verb.text
            verb_text = raw_verb.strip().lower()
            
            # Use the verb text (or canonical signature) as a unique key for the node
            action_key = verb_text
            
            if action_key not in created_actions:
                action_node_id = f"action::{action_key}"
                H.add_node(
                    action_node_id, 
                    label=f"action: {verb_text}", 
                    node_type="action",
                    color=NODE_COLOR_MAP["action"]
                )
                created_actions[action_key] = action_node_id
            else:
                action_node_id = created_actions[action_key]

            # Connect Subjects
            for subj in getattr(action, 'subjects', []):
                subj_node = get_word_node(subj.text)
                if not H.has_edge(action_node_id, subj_node):
                    H.add_edge(action_node_id, subj_node, label=REL_HAS_SUBJECT)
                for prop in getattr(subj, 'properties', []):
                    prop_node = get_property_node(prop.text)
                    if not H.has_edge(subj_node, prop_node):
                        H.add_edge(subj_node, prop_node, label=REL_HAS_PROPERTY)

            # Connect Direct Objects
            for obj in getattr(action, 'direct_objects', []):
                obj_node = get_word_node(obj.text)
                if not H.has_edge(action_node_id, obj_node):
                    H.add_edge(action_node_id, obj_node, label=REL_HAS_DIRECT_OBJECT)
                for prop in getattr(obj, 'properties', []):
                    prop_node = get_property_node(prop.text)
                    if not H.has_edge(obj_node, prop_node):
                        H.add_edge(obj_node, prop_node, label=REL_HAS_PROPERTY)

            # Connect Indirect Objects with Prepositions
            for prep, obj in getattr(action, 'indirect_objects_with_preps', []):
                obj_node = get_word_node(obj.text)
                prep_label = f"{REL_HAS_INDIRECT_OBJECT} ({prep.text.lower()})" if prep else REL_HAS_INDIRECT_OBJECT
                if not H.has_edge(action_node_id, obj_node):
                    H.add_edge(action_node_id, obj_node, label=prep_label)
                for prop in getattr(obj, 'properties', []):
                    prop_node = get_property_node(prop.text)
                    if not H.has_edge(obj_node, prop_node):
                        H.add_edge(obj_node, prop_node, label=REL_HAS_PROPERTY)

            # Connect Verb Properties / Modifiers
            for v_prop in getattr(action, 'verb_properties', []):
                prop_node = get_property_node(v_prop.text)
                if not H.has_edge(action_node_id, prop_node):
                    H.add_edge(action_node_id, prop_node, label=REL_HAS_VERB_PROPERTY)

        # 2. Add Causal Relationships Between Unique Actions
        for rel in causal_rels_list:
            if isinstance(rel, dict):
                cause_action = rel.get("cause")
                effect_action = rel.get("effect")
            elif isinstance(rel, (list, tuple)) and len(rel) == 2:
                cause_action, effect_action = rel
            else:
                continue

            cause_node = self._find_action_node_by_repr(H, cause_action)
            effect_node = self._find_action_node_by_repr(H, effect_action)

            if cause_node and effect_node:
                # Avoid duplicate causal edges if they already exist
                if not H.has_edge(cause_node, effect_node):
                    H.add_edge(cause_node, effect_node, label=REL_CAUSES)

        return H


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":

    test_pairs = [
    ("bowl", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge."),
    ("cupboard", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge."),
    ("entity", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge."),
    ("none", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge."),
    ("counter", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge."),
    ("cereal_box", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge."),
    ("cereal", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge."),
    ("milk", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge."),
    ("fridge", "Take the bowl from the cupboard. Put it on the kitchen. Take the bowl from the cupboard. Take an entity. Take the bowl from the cupboard. Place the bowl on the counter. Take the cereal box. Pour cereal into the bowl. Take the milk out of the fridge. Take the milk out of the fridge.")
    ]

    words = [w for w, _ in test_pairs]

    builder = HypernymGraphBuilder()

    # Step 1: Initial graph
    initial_graph = builder.build_initial_graph(words)
    builder.export_dot(initial_graph, "graph_initial.dot")

    # Step 2: Add context-aware hypernyms
    hypernym_graph = builder.add_hypernyms(initial_graph, test_pairs)
    builder.export_dot(hypernym_graph, "graph_with_hypernyms.dot")

    # Step 3: Prune
    pruned_graph = builder.prune_graph(hypernym_graph, words)
    builder.export_dot(pruned_graph, "graph_pruned.dot")

    print("DOT files generated:")
    print(" - graph_initial.dot")
    print(" - graph_with_hypernyms.dot")
    print(" - graph_pruned.dot")