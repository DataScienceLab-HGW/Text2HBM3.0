import nltk
from nltk.corpus import wordnet as wn
import networkx as nx
from typing import List, Tuple

# Download WordNet if not already
#nltk.download('wordnet')

class HypernymGraphBuilder:
    def __init__(self):

        self.default_entity = "syn::entity"

    def create_hypernym_chain(self, word: str):
        """
        Get the most relevant synset for the word (first sense),
        then follow its hypernym chain.
        """
        synsets = wn.synsets(word, pos=wn.NOUN)
        if not synsets:
            # Return fallback chain with the default node
            return [self.default_entity]

        synset = synsets[0]  # first sense
        chain = [synset]
        while synset.hypernyms():
            synset = synset.hypernyms()[0]  # choose the closest hypernym
            chain.append(synset)
        return chain

    def build_initial_graph(self, words:list) -> nx.DiGraph:
        """
        Build a graph with original words as nodes
        """
        G = nx.DiGraph()
        for word in words:
            word_node = f"word::{word}"
            G.add_node(word_node, label=word)
        return G
    
    
    def add_hypernyms(self, G: nx.DiGraph, words: list) -> nx.DiGraph:
        """
        For each word, add its hypernym chain.
        Ensure the fallback Entity connects into the rest of the hypernym graph so it isn't disconnected.
        """
        H = G.copy()

        # --- Decide on a canonical fallback node ---
        # Prefer real WordNet 'entity' synset if available
        try:
            entity_synsets = wn.synsets("entity", pos=wn.NOUN)
        except Exception:
            entity_synsets = []

        if entity_synsets:
            # Use WordNet's entity synset as the canonical fallback node
            entity_syn = entity_synsets[0]
            entity_node = f"syn::{entity_syn.name()}"
            entity_label = f"{entity_syn.lemmas()[0].name()} ({entity_syn.name()})"
            # Also add the full hypernym chain for that synset (so it's integrated)
            entity_chain = [entity_syn]
            s = entity_syn
            while s.hypernyms():
                s = s.hypernyms()[0]
                entity_chain.append(s)
            # Add entity chain nodes to graph if absent
            for syn in entity_chain:
                syn_node = f"syn::{syn.name()}"
                label = f"{syn.lemmas()[0].name()} ({syn.name()})"
                H.add_node(syn_node, label=label)
                # connect successive synsets (if not already)
                # find predecessor: the previous synset in the chain
            # (We will create edges from falling words to this node below as needed.)
        else:
            # Fallback to a generic string node
            entity_node = "syn::entity"
            entity_label = "entity"
            H.add_node(entity_node, label=entity_label)

        # --- Add hypernym chains for input words ---
        for word in words:
            word_node = f"word::{word}"
            chain = self.create_hypernym_chain(word)
            prev_node = word_node

            for syn in chain:
                if isinstance(syn, str):
                    # it's the fallback string (like "syn::Entity")
                    syn_node = syn
                    label = "entity"
                else:
                    syn_node = f"syn::{syn.name()}"
                    label = f"{syn.lemmas()[0].name()} ({syn.name()})"

                # add node and edge
                H.add_node(syn_node, label=label)
                if not H.has_edge(prev_node, syn_node):
                    H.add_edge(prev_node, syn_node)

                prev_node = syn_node

            # If the chain did not end with the canonical entity node but we used WordNet's entity as canonical,
            # we might want to connect the chain's final node to the canonical entity so unknown words connect up.
            # We'll handle global integration below.

        # --- Ensure fallback is connected into the overall hypernym forest ---
        # If entity_node is a WordNet synset node (syn::entity.n.01), it's already part of synset chains,
        # but if it is the generic "syn::Entity" string we must attach it to the topmost synsets.
        if entity_node == "syn::entity":
            # Identify topmost syn nodes in H (syn:: nodes that have no outgoing hypernym edges)
            topmost_syn_nodes = [
                n for n in H.nodes
                if isinstance(n, str) and n.startswith("syn::") and H.out_degree(n) == 0 and n != entity_node
            ]
            # Attach our generic Entity node to each topmost syn node so that unknown words flow upward into the forest
            for top in topmost_syn_nodes:
                if not H.has_edge(entity_node, top):
                    H.add_edge(entity_node, top)
        else:
            # entity_node corresponds to a real WordNet synset like syn::entity.n.01.
            # If it's not connected to other syn nodes (rare), connect it to topmost nodes as well.
            if entity_node not in H:
                H.add_node(entity_node, label=entity_label)
            topmost_syn_nodes = [
                n for n in H.nodes
                if isinstance(n, str) and n.startswith("syn::") and H.out_degree(n) == 0 and n != entity_node
            ]
            for top in topmost_syn_nodes:
                # connect canonical entity above them if not present (direction: entity -> topmost)
                if not H.has_edge(entity_node, top):
                    H.add_edge(entity_node, top)

        return H

    def remove_node(self, g: nx.DiGraph, node: str) -> nx.DiGraph:
        """
        Remove node while reconnecting its neighbors
        """
        if node not in g:
            return g
        sources = list(g.predecessors(node))
        targets = list(g.successors(node))
        new_edges = [(s, t) for s in sources for t in targets if s != t]
        g.add_edges_from(new_edges)
        g.remove_node(node)
        return g
    
    def prune_graph(self, G: nx.DiGraph, words) -> nx.DiGraph:
        """
        Keep original words and their first *distinct* hypernyms.
        Remove intermediate nodes with <=1 parent and <=1 child.
        """


        word_nodes = [f"word::{w}" for w in words]

        # ---- select first distinct hypernym ----
        direct_hypernyms = []
        for wn_node in word_nodes:
            if wn_node in G:
                noun_lemma = self.extract_lemma(wn_node)

                # traverse successors until finding a different lemma
                succs = list(G.successors(wn_node))
                good_hypernym = None

                for s in succs:
                    s_lemma = self.extract_lemma(s)
                    if s_lemma != noun_lemma:
                        good_hypernym = s
                        break

                    # if syn::cupboard.n.01 → still same lemma → continue chain
                    # recursively search down the chain
                    queue = [s]
                    visited = set()
                    while queue:
                        node = queue.pop(0)
                        if node in visited:
                            continue
                        visited.add(node)

                        for nxt in G.successors(node):
                            nxt_lemma = self.extract_lemma(nxt)
                            if nxt_lemma != noun_lemma:
                                good_hypernym = nxt
                                queue.clear()
                                break
                            queue.append(nxt)

                        if good_hypernym:
                            break

                if good_hypernym:
                    direct_hypernyms.append(good_hypernym)

        # ---------------------------------------------------

        nodes_to_keep = set(word_nodes + direct_hypernyms)
        nodes_to_prune = [n for n in G.nodes if n not in nodes_to_keep]

        new_G = G.copy()
        edges = list(new_G.edges)

        for node in nodes_to_prune:
            in_edges = [e for e in edges if e[1] == node]
            out_edges = [e for e in edges if e[0] == node]
            if len(in_edges) <= 1 and len(out_edges) <= 1:
                new_G = self.remove_node(new_G, node)

        # Label edges
        for u, v in new_G.edges:
            new_G.edges[u, v]["label"] = "isa"

            # After pruning, make sure to fix the names of the remaining nodes (if necessary)
        for node in new_G.nodes:
            # You can add a check to see if a node starts with "word::" or "syn::" and apply extract_lemma
            if node.startswith("word::") or node.startswith("syn::"):
                lemma = self.extract_lemma(node)
                new_G = self.rename_node(new_G, node, lemma) 
        
        # with list(new_G.nodes) we can check the nodes
        # We still have the other syn:: attributes saved in the nodes (check the method export_dot below)
        return new_G
    
    def get_direct_hypernym(self, graph_obj, node_name):

        return self.get_child_nodes(graph_obj, node_name)[0]

    def extract_lemma(self, node_name):
            """
            Extract bare lemma from names like:
            - word::cupboard  -> cupboard
            - syn::cupboard.n.01 -> cupboard
            """
            if node_name.startswith("word::"):
                return node_name.split("::", 1)[1]

            if node_name.startswith("syn::"):
                lemma = node_name.split("::", 1)[1]  # cupboard.n.01
                return lemma.split('.', 1)[0]        # cupboard

            return node_name
    
    def rename_node(self, G: nx.DiGraph, old_name: str, new_name: str) -> nx.DiGraph:
        G = G.copy()  # Make a copy to avoid modifying the original graph
        if old_name in G:
            G = nx.relabel_nodes(G, {old_name: new_name})
        return G

    def export_dot(self, G: nx.DiGraph, filename: str):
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

    
    def get_child_nodes(self, G: nx.DiGraph, node: str) -> List[str]:
        """
        Given a node, return its child nodes (i.e., direct successors).
        
        Parameters:
        - G: The directed graph (nx.DiGraph).
        - node: The node whose child nodes are to be retrieved.
        
        Returns:
        - A list of child node(s) of the given node.
        """
        if node not in G:
            raise ValueError(f"Node '{node}' not found in the graph.")
        
        # Get the list of child nodes (successors)
        children = list(G.successors(node))
        
        return children

    def add_actions_and_cause_effect_relationships(graph_object,actions, cause_effect_relationships):
        pass
    


    #def get_object_type()
    


if __name__ == "__main__":
    # Test input: list of (noun, sentence)
    test_input = [
        ("bowl", "Take the bowl from the cupboard."),
        ("cupboard", "Take the bowl from the cupboard."),
        ("entity", "take an entiy"),
        ("cupboard", "Take the bowl from the cupboard."),
        ("counter", "Place the bowl on the counter."),
        ("cereal_box", "Take the cereal box."),
        ("cereal", "Pour cereal into the bowl."),
        ("milk", "Take the milk out of the fridge."),
        ("fridge", "Take the milk out of the fridge.")
    ]

    test_input = [ e[0] for e in test_input]

    builder = HypernymGraphBuilder()

    # Step 1: Initial graph
    initial_graph = builder.build_initial_graph(test_input)
    builder.export_dot(initial_graph, "graph_initial.dot")

    # Step 2: Add hypernyms
    hypernym_graph = builder.add_hypernyms(initial_graph, test_input)
    builder.export_dot(hypernym_graph, "graph_with_hypernyms.dot")

    # Step 3: Prune intermediate nodes
    pruned_graph = builder.prune_graph(hypernym_graph, test_input)
    builder.export_dot(pruned_graph, "graph_pruned.dot")

    print("DOT files generated:")
    print(" - graph_initial.dot")
    print(" - graph_with_hypernyms.dot")
    print(" - graph_pruned.dot")
