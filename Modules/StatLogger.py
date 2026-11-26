import json
import re

class StatLogger:
    def __init__(self, actions, functions, objects, properties,
                    explicit_causal_rels, implicit_causal_rels, all_causal_rels,
                    goal_predicates, init_predicates, log_filepath):
            """
            Initialize the planning / reasoning environment.

            :param actions: List or dict of available actions
            :param objects: List or dict of domain objects
            :param properties: Properties of objects or state predicates
            :param explicit_causal_rels: Explicit causal relationships
            :param implicit_causal_rels: Implicitly inferred causal relationships
            :param all_causal_rels: Combined set of all causal relationships
            :param goal_predicates: Goal conditions to be satisfied
            :param init: Initial state
            :param log_filepath: Path to log file
            """

            # Core domain elements
            self.actions = actions
            self.objects = objects
            self.properties = properties
            self.functions = functions

            # Causal relationships
            self.explicit_causal_rels = explicit_causal_rels
            self.implicit_causal_rels = implicit_causal_rels
            self.all_causal_rels = all_causal_rels

            # Planning state
            self.goal_predicates = goal_predicates
            self.init_state = init_predicates

            # Logging
            self.log_filepath = log_filepath

            


    def to_summary_dict(self):
        
        return {
            "actions": [a.name for a in self.actions],
            "action_classes": list(set([self.extract_until_upper(act.name) for act in self.actions])),
            "objects": [str(o) for o in list(self.objects)],
            "properties":  [str(prop) for prop in self.properties],
            "number_of_actions": len(self.actions),
            "number_of_objects": len(self.objects),
            "number_of_properties": len(self.properties),
            "number_of_causal_relations": len(self.all_causal_rels),
            "number_of_implicit_causal_relations": len(self.implicit_causal_rels),
            "number_of_explicit_causal_relations": len(self.explicit_causal_rels),
            "goal_predicates":[str(gp) for gp in self.goal_predicates],
            "goal_number_of_predicates": len(self.goal_predicates),
            "number_of_actions_without_parameters": len([a for a in self.actions if not a.parameters]),
            "actions_without_parameters":  [a.name for a in self.actions if not a.parameters],
            "number_of_functions":len(list(self.functions))
        }
    

    def extract_until_upper(self, s):
        #intended to be used for extracting action classes (currently from the tool we get camelCased action names which
        #include also object types)
        match = re.match(r'^(.*?)(?=[A-Z])', s)
        return match.group(1) if match else s

    def to_json(self):
        
        summary = self.to_summary_dict()

        # Optionally save to file
        try:
            with open(self.log_filepath, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            return f"##### Log file saved to {self.log_filepath}"
        except Exception as e:
            raise IOError(f"##### Failed to write a JSON log to '{self.log_filepath}': {e}")

