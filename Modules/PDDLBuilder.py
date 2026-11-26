from pddl.logic import Predicate, Constant, Variable
from pddl.core import Domain, Problem
from pddl.action import Action
from pddl.requirements import Requirements
from ActionVectorizer import CanonicalActionKey
from InitParserRefactored import Action_No_Objects, Action_State_Change, Action_W_Direct_Object_Only, Action_W_Indirect_Object_Only, Action_Both_Direct_Indirect_Objects, Action_W_Multiple_Indirect_Objects
import string

from operator import and_
from operator import or_
from functools import reduce

from typing import Dict, List, Tuple

import utils

# 
from pddl.action import Action
from pddl.core import Domain, Problem
from pddl.exceptions import PDDLValidationError
from pddl.logic import Constant, Variable
from pddl.logic.base import And, Not
from pddl.logic.functions import Decrease
from pddl.logic.functions import EqualTo as FunctionEqualTo
from pddl.logic.functions import (
    GreaterEqualThan,
    GreaterThan,
    Increase,
    LesserEqualThan,
    LesserThan,
    NumericFunction,
    NumericValue,
)
from pddl.logic.helpers import constants, variables
from pddl.logic.predicates import DerivedPredicate, Predicate
from pddl.parser.symbols import Symbols
from pddl.requirements import Requirements
import re

from collections import defaultdict
from itertools import accumulate, product

from PrettyPrinterPDDLFormatter import DomainPrettyPrint, ProblemPrettyPrint
from pddl import parse_domain, parse_problem

from StatLogger import StatLogger


from pddl.helpers.base import RegexConstrainedString
from PrefixEnums import Prefixes

# We need to change custom_types in the library pddl/custom_types
# in     REGEX = re.compile("[A-Za-z0-9][-_A-Za-z0-9]*") #re.compile("[A-Za-z][-_A-Za-z0-9]*")
# RegexConstrainedString.REGEX = re.compile("[A-Za-z0-9][-_A-Za-z0-9]*")
# was ("[A-Za-z][-_A-Za-z0-9]*")

PREDICATE_PREFIX = "is"
INIT_PREDICATE = Predicate("isInit")
NOT_INIT_PREDICATE = ~Predicate("isInit")
SUFFIX_EXECUTED_ACTION = "-executed"

ACTIONS_PREFIX = Prefixes.ACTIONS.value
OBJECTS_PREFIX = Prefixes.OBJECTS.value
TYPES_PREFIX = Prefixes.TYPES.value
NUMERIC_PREFIX = Prefixes.NUMERIC.value
                 # some objects might be values such as 400, 300, etc. In order to make the planner cope with such cases, we need to 
                # make them valid (otherwise the planner throws and error, especially a planner that works with durations)



class PDDLActionWrapper:

    # We need a wrapper, because the standard Action objects do not have setters 

    def __init__(
            self,
            action_name,
            parameters,
            constants_from_text, # the constants which occur in the action from the text
            functions,
            preconditions,
            effects,
            effects_with_constants,
            negated,
            action_executed_predicate_name,
            grounded_parameters,
            param_renaming_map
            ):
        
        self.action_name = action_name
        self.parameters = parameters
        self.constants_from_text = constants_from_text
        self.functions = functions
        self.preconditions = preconditions
        self.effects = effects
        self.effects_with_constants = effects_with_constants
        self.negated = negated
        self.action_executed_predicate_name = action_executed_predicate_name
        self.grounded_parameters = grounded_parameters
        self.param_renaming_map = param_renaming_map

    def create_PDDL_action(self):
        
        a = Action(
            self.action_name,
            parameters= self.parameters,
            precondition=self.preconditions,
            effect= self.effects
        )

        return a
    
    def add_action_as_precondition(self):
        pass


class PDDLBuilder:
    def __init__(
        self,
        causal_relationships: List[Dict[str, CanonicalActionKey]],
        actions: List[CanonicalActionKey],
        object_wordname_type_map:Dict[str, str],
        domain_name: str,
        pddl_domain_export_filepath: str,
        problem_name: str,
        pddl_problem_export_filepath: str,
        export_stats_path: str,
        implicit_causal_relations,
        explicit_causal_relations,
        ccbm:bool
         ):
        """
        Builder class that generates PDDL domain and problem files.

        Parameters:
        - causal_relationships: Dict mapping identifiers to CanonicalActionKey
        - actions: list of CanonicalActionKey definitions
        - domain_name: name of the PDDL domain
        - pddl_export_filepath: path where the domain .pddl file will be written
        - problem_name: name of the PDDL problem
        - problem_export_filepath: path where the problem .pddl file will be written
        """
        self.causal_relationships = causal_relationships
        self.actions = sorted(actions, key=lambda obj: obj.action_position_sent_idx)
        self.domain_name = domain_name
        self.pddl_export_filepath = pddl_domain_export_filepath
        self.problem_name = problem_name
        self.problem_export_filepath = pddl_problem_export_filepath
        self.export_stats_path = export_stats_path
        object_wordname_type_map = self.replace_dict_keys_underscores_with_whitespace(object_wordname_type_map)
        self.object_type_map = self._add_merged_object_names_to_typemap(object_wordname_type_map)
        self.object_type_map = add_prefix_to_dict(self.object_type_map, OBJECTS_PREFIX, TYPES_PREFIX)


        self.implicit_causal_relations = implicit_causal_relations
        self.explicit_causal_relations = explicit_causal_relations
        
        self.pddl_variables_types_tuples = []
        self.pddl_constants_types_tuples = []
        self.pddl_actions = []
        self.pddl_types = []
        self.action_first_position = self.actions[0]

        self.global_constants=set()
        self.global_predicates= [INIT_PREDICATE]
        self.global_init_predicates = set()
        self.global_functions = set()
        self.global_functions_list = []

        self.global_actions_with_parameters_types_list = set()# used to check if an action name already exists (action-scheme)

        self.global_action_counts = {}# key is the action and value is the number of time the action occurs
        self.global_action_effects_counts = {}
        self.global_goals_predicates = set()
        
        self.map_canonical_action_to_wrapped_pddl_action = {}
        self.map_canonical_actions_global_executed_functions_predicates = {}
        
        self.map_count_grounded_functions_for_initial_and_goal_state = {}

        for a in self.actions:
            self.create_templates_for_action(a)

        # attribute for complete action templates (all preconditions, all effects)
        self.complete_action_templates = self._add_causal_relations_to_all_templates_and_create_pddl_actions() 

        # we now have all the action but there might be actions with the same name and same parameters.
        # Some pddl parsers do not allow to have duplicate action names (CCBM does)
        # To fix this behaviour, we can merge the actions into one by applying the following algorithm:
        # 1) we check if the names and the parameters are the same 
        # 2) then, we connect the predicates with an OR (since in order to make the actopn executable either of the preconditions needs to be met)
        # 3) we merge the effects (removing the duplicates connected with the action execution counter, etc.)
        
        ### USE MERGING OR RENAMING ?
        self.complete_action_templates = utils.merge_pddl_actions(self.complete_action_templates)
        global_types_map = {}

        # we need to remove duplicates in functions (A duplicate of a function is a function which has the same name and the same type signature)
        # the names of the variables can be different, but if the signature is the same, it counts as a duplicate
        self.global_functions = self.remove_duplicates_in_functions(self.global_functions)


        domain = Domain(
                domain_name,
                requirements={Requirements.NUMERIC_FLUENTS, Requirements.TYPING},
                predicates=self.global_predicates,
                constants=list(self.global_constants),
                types= {const.type_tag:None for const in self.global_constants},
                functions={f:None for f in self.global_functions},
                actions={act for act in self.complete_action_templates},
            )

        
        '''
        When creating the problem file we need to have also the number of executions for each action
        which will be in the goal state.

        '''
        #initial_action_predicates = create_initial_action_predicates()
        goal_predicates_actions, global_init_predicates = create_goal_and_init_predicates_for_actions(self.map_count_grounded_functions_for_initial_and_goal_state)
        self.global_goals_predicates.update([~INIT_PREDICATE])
        self.global_goals_predicates.update(goal_predicates_actions)

        self.global_init_predicates.update([INIT_PREDICATE])
        self.global_init_predicates.update(global_init_predicates)
        # CCBM grounds every action with every object of the parameter types; when a type has
        # several objects (e.g. o-bag and o-bag_1), counters that never occur in the text would
        # have no value, and CCBM rejects comparing them. Initialize all of them with 0.
        self.global_init_predicates.update(self._zero_init_for_all_groundings())
        # create the initial predicates states


        problem = Problem(
                domain_name=domain_name,
                name=domain_name,
                objects = self.global_constants,
                init = self.global_init_predicates,
                goal = reduce(And,self.global_goals_predicates)
        )

        formatter_domain = DomainPrettyPrint(domain, use_metricff_requirements=True, ccbm = ccbm)
        pddl_formatted_domain = formatter_domain.pretty_print(return_str=True)

        formatter_problem = ProblemPrettyPrint(problem)
        pddl_formatted_problem = formatter_problem.pretty_print(return_str=True)


        ############### STATS
        properties_predicates = self.global_predicates
        actions = self.complete_action_templates
        explicit_causal_relations = self.explicit_causal_relations
        implicit_causal_relations = self.implicit_causal_relations
        causal_relationships_overall = self.causal_relationships
        functions = domain.functions
        objects_constants = self.global_constants
        init_predicates = self.global_init_predicates
        goal_predicates = self.global_goals_predicates


        sl = StatLogger(actions=actions, functions= functions, objects=objects_constants,properties=properties_predicates,explicit_causal_rels=explicit_causal_relations, implicit_causal_rels=implicit_causal_relations,all_causal_rels=causal_relationships_overall,goal_predicates=goal_predicates, init_predicates=init_predicates, log_filepath=export_stats_path)
        sl.to_json()


        utils.save_string_to_file(pddl_formatted_domain, pddl_domain_export_filepath)
        utils.save_string_to_file(pddl_formatted_problem, pddl_problem_export_filepath)

    def replace_dict_keys_underscores_with_whitespace(self, d):
        return {k.replace("_", " ") if isinstance(k, str) else k: v
                for k, v in d.items()}

    def _add_merged_object_names_to_typemap(self, object_wordname_type_map):
        new_items = {}

        for key, value in object_wordname_type_map.items():
            merged_key = self._merge_with_capitals(key)

            # Only add if it has changed AND does not already exist
            if merged_key != key and merged_key not in object_wordname_type_map:
                new_items[merged_key] = value

        # Update the dictionary outside the loop to avoid modifying while iterating
        object_wordname_type_map.update(new_items)
        
        return object_wordname_type_map


    def create_executed_predicate_name(self, predicate_name):
        return predicate_name+"-executed"
        
    def create_templates_for_action(self, action):
       

        verb = self._merge_with_capitals(action.verb)
    
        is_negated = action.negated
        
        # For each of the subjects, dobjs and indobjs we need to make sure that they do not start with
        # a letter


        subjects = self._merge_with_capitals(action.subjects)
        subjects = add_prefix_to_elements_in_list(subjects, OBJECTS_PREFIX)
        
        subjects_types = list(map(self._merge_with_capitals, [self.object_type_map.get(s) for s in subjects]))
        
        direct_objs_tuples_with_properties = action.direct
        direct_objs_tuples_with_properties = [( add_prefix(OBJECTS_PREFIX, a[0]), a[1]) for a in direct_objs_tuples_with_properties ]
        
        indirect_objs_tuples_with_properties = action.indirect
        indirect_objs_tuples_with_properties = [( a[0],add_prefix(OBJECTS_PREFIX, a[1]), a[2]) for a in indirect_objs_tuples_with_properties ]

        obj_direct_objects = list(map(self._merge_with_capitals,[t[0] for t in direct_objs_tuples_with_properties]))
        obj_direct_objects_properties = [t[1] if t else None for t in direct_objs_tuples_with_properties]

    
        prepositions = list(map(self._merge_with_capitals,[t[0] for t in indirect_objs_tuples_with_properties]))
        obj_indirect_objects = list(map(self._merge_with_capitals,[t[1] for t in indirect_objs_tuples_with_properties]))
        obj_indirect_objects_properties = [t[2] if t else None for t in indirect_objs_tuples_with_properties]
        

        direct_objects_types = list(map(self._merge_with_capitals,[self.object_type_map.get(t) for t in obj_direct_objects ]))
        indobj_types = list(map(self._merge_with_capitals,[self.object_type_map.get(t) for t in obj_indirect_objects]))

        
        renamed_subjects, renamed_obj_direct_objects, renamed_obj_indirect_objects, param_renaming_map =self._rename_variable_names_preserving_order(subjects, obj_direct_objects, obj_indirect_objects)

        # a renamed duplicate (e.g. o-bag_1) has the type of the original object (o-bag);
        # without this, its constant is typed as object and no action can take it
        for original, renamed_names in param_renaming_map.items():
            for renamed in renamed_names:
                if renamed not in self.object_type_map and original in self.object_type_map:
                    self.object_type_map[renamed] = self.object_type_map[original]

        

        pddl_variables_subjects =  [Variable(subj, [type_word])  for subj, type_word in zip(renamed_subjects, subjects_types)]
        pddl_variables_dirobjs = [Variable(diro, [type_word])  for diro, type_word in zip(renamed_obj_direct_objects, direct_objects_types)]
        pddl_variables_indirobj = [Variable(indiro, [type_word])  for indiro, type_word in zip(renamed_obj_indirect_objects, indobj_types)]        
      
        
        predicates_names_direct_objects = self._make_predicates_name(obj_direct_objects_properties, renamed_obj_direct_objects)
        predicates_names_indirect_objects = self._make_predicates_name(obj_indirect_objects_properties, renamed_obj_indirect_objects)
        # these describe the different objects

        # also, we need the predicates from the properties:
        # (grounded with the renamed objects, so that a property of a renamed duplicate,
        # e.g. (isWet o-ingredients_1), is not attached to the original object)
        predicates_propertires_dirobj  = [
                    Predicate(predicate, Constant(obj, self.object_type_map.get(obj)))
                    for predicates, obj in zip(predicates_names_direct_objects, renamed_obj_direct_objects)
                    for predicate in predicates
                    ]

        predicates_propertires_indirobj = [
                    Predicate(predicate, Constant(obj, self.object_type_map.get(obj)))
                    for predicates, obj in zip(predicates_names_indirect_objects, renamed_obj_indirect_objects)
                    for predicate in predicates
                    ]

       

        pddl_properties_predicates_dirobj = self._create_property_predicates_for_objects(predicates_names_direct_objects, pddl_variables_dirobjs) 
        pddl_properties_predicates_indirobj = self._create_property_predicates_for_objects(predicates_names_indirect_objects, pddl_variables_indirobj) 

        pddl_parameters = pddl_variables_subjects + pddl_variables_dirobjs + pddl_variables_indirobj
        
        action_preconditions = pddl_properties_predicates_dirobj + pddl_properties_predicates_indirobj
        # if this is the first action, then we just put an isInit() as a precondition
        action_is_init = False
        if self.actions.index(action) == 0:
           action_preconditions.append(INIT_PREDICATE)
           action_is_init = True
        else:
           action_preconditions.append(~INIT_PREDICATE)

        preconds = reduce(and_, action_preconditions)

        action_name = "".join(
            [verb]
            + [remove_prefix_from_str(TYPES_PREFIX, s).capitalize()
            for s in subjects_types
            if isinstance(s, str)]
            + [remove_prefix_from_str(TYPES_PREFIX, x).capitalize()
            for x in direct_objects_types
            if isinstance(x, str)]
            + [remove_prefix_from_str(TYPES_PREFIX, x).capitalize()
            + remove_prefix_from_str(TYPES_PREFIX, y).capitalize()
            for x, y in zip(prepositions, indobj_types)
            if isinstance(x, str) and isinstance(y, str)]
        )


        action_name = add_prefix(ACTIONS_PREFIX, action_name)


        self.global_actions_with_parameters_types_list


        pddl_grounded_parameters = [Constant(p.name, self.object_type_map.get(p.name)) for p in  pddl_parameters] #currently we are taking the not renamed ones
        
        action_executed_predicate_name = action_name + SUFFIX_EXECUTED_ACTION

        effect_predicate = Predicate(action_executed_predicate_name,*pddl_parameters)
        action_executed_grounded_predicate = Predicate(action_executed_predicate_name, *pddl_grounded_parameters)
        
        
        action_function_counter_name = NumericFunction(action_executed_predicate_name, *pddl_parameters)
        
        action_executed_grounded_predicate = GreaterEqualThan(action_function_counter_name, NumericValue(1))
        
        counter_function = self.map_canonical_actions_global_executed_functions_predicates.setdefault(action, action_function_counter_name)
        
        #increase the number of actions and increase the fluent which counts the actions occurences (for this particular action)
        # we need the final number of action executions for the goal state
        self.global_action_counts[action_name] = self.global_action_counts.get(action_name, 0) + 1
        self.global_action_effects_counts[action_executed_predicate_name] =  self.global_action_effects_counts.get(action_executed_grounded_predicate, 0) + 1
        self.global_predicates.extend(pddl_properties_predicates_dirobj + pddl_properties_predicates_indirobj)
        
        self.global_functions_list.append(counter_function)
        self.global_functions.add(counter_function)

        #self.map_canonical_action_to_wrapped_pddl_action = {}
        #self.map_canonical_actions_global_executed_functions_predicates = {}

        #self.global_action_counts = {}# key is the action and value is the number of time the action occurs

        effect_increase_counter = Increase(counter_function, NumericValue(1)) # in the effect we need to increase the countng predicate by 1 since the action has been executed
        effect_with_constants = None


        if action_is_init:
           effect_predicate = NOT_INIT_PREDICATE & effect_increase_counter
        else:
           effect_predicate = effect_increase_counter   


        ### Add initial state predicates
        self.global_init_predicates.update(predicates_propertires_dirobj+predicates_propertires_indirobj)

        self.global_constants.update(pddl_grounded_parameters)


        ### We need to set the counts for initial and goal states later
        action_executed_grounded_predicate_for_init_and_goal = Predicate(action_executed_predicate_name, *pddl_grounded_parameters)
        self.map_count_grounded_functions_for_initial_and_goal_state[action_executed_grounded_predicate_for_init_and_goal]=self.map_count_grounded_functions_for_initial_and_goal_state.get(action_executed_grounded_predicate_for_init_and_goal, 0) + 1



        a1 = PDDLActionWrapper(
                action_name,
                parameters= pddl_parameters, #ordered
                constants_from_text = pddl_grounded_parameters,#pddl_grounded_parameters
                functions = [],
                preconditions=preconds,
                effects=effect_predicate,
                effects_with_constants= None,
                negated = is_negated,
                action_executed_predicate_name = action_executed_predicate_name,
                grounded_parameters = pddl_grounded_parameters,
                param_renaming_map = param_renaming_map
                )
        
        self.map_canonical_action_to_wrapped_pddl_action[action] = a1


    def _merge_with_capitals(self, s):
        # Case 1: None
        if s is None:
            return None

        # Case 2: Empty tuple
        if s == ():
            return s

        # Case 3: Tuple of strings → apply recursively to each element
        if isinstance(s, tuple):
            return tuple(self._merge_with_capitals(elem) for elem in s)

        # Case 4: Normal string
        if isinstance(s, str):
            parts = s.split()
            if not parts:
                return ""

            first = parts[0].lower()
            rest = [p.capitalize() for p in parts[1:]]
            return first + "".join(rest)

        # Case 5: Fallback for unknown types
        return s
        
    def _make_predicates_name(self, objects_properties, renamed_obj_direct_objects)->List[List[str]]:

        predicates_names = []
        for i, p in enumerate(objects_properties):
            if p is not None:
                predicate_name = [PREDICATE_PREFIX+prop.capitalize() for prop in objects_properties[i]]
                predicates_names.append(predicate_name)
            else:
                predicates_names.append(None)

        return predicates_names

    def _rename_variable_names_preserving_order(self, *lists):
        
        """
        Renames duplicated items across all lists while preserving order.
        Returns:
            renamed_lists: tuple of renamed lists (same structure as input)
            mapping: dict original_name -> list of renamed occurrences
        """
        counts = defaultdict(int)
        renamed_flat = []
        mapping = {}

        # Flatten with renaming
        for item in (x for lst in lists for x in lst):
            if counts[item] == 0:
                new_name = item
            else:
                new_name = f"{item}_{counts[item]}"

            counts[item] += 1
            renamed_flat.append(new_name)
            mapping.setdefault(item, []).append(new_name)

        # Split 
        

        lengths = [len(lst) for lst in lists]
        splits = list(accumulate(lengths))

        renamed_lists = []
        start = 0
        for end in splits:
            renamed_lists.append(renamed_flat[start:end])
            start = end

        return *renamed_lists, mapping


    def _rename_variable_name_if_duplicated(self, obj_direct_objects:List[str])->Tuple[List[str], Dict[str, str]]:

        counts = {}
        result = []

        # we might want to keep track of the mapping original objects and renamed ones 
        map_original_obj_renamed_obj = {}

        for item in obj_direct_objects:
            if item not in counts:
                counts[item] = 0
                result.append(item)        # first occurrence unchanged
            else:
                counts[item] += 1
                letter_index = counts[item] - 1  # 0 → A, 1 → B, ...
                suffix = string.ascii_uppercase[letter_index]
                renamed_item = f"{item}{suffix}"
                result.append(renamed_item)
                map_original_obj_renamed_obj[item] = renamed_item


        return result, map_original_obj_renamed_obj

    def _create_property_predicates_for_objects(self, predicates_names:List[List[str]], pddl_variables: List[Variable]):
        # imprtant: the length must be the same (let*s check that)
        property_predicates = [] 
        if len(predicates_names) == len(pddl_variables):
           for i, pddl_var in enumerate(pddl_variables):
               if predicates_names[i] is not None:
                   for pr in predicates_names[i]:
                       p = Predicate(pr,pddl_var)
                       property_predicates.append(p)
        else:
            raise Exception("Object and Renamed properties List not equal length!!!")

        return property_predicates

    def get_unique_causes_for_actions_canonical(self, action):
        unique_causes = []
        for cause_rel in self.causal_relationships:
            if cause_rel["effect"] == action:
               unique_causes.append(cause_rel["cause"])
        
        return list(set(unique_causes))
    

    def _add_causal_relations_to_all_templates_and_create_pddl_actions(self):
        """
        This method adds causal relations as precondition predicates 
        to all action templates
        
        :param self: Description
        """

        canonical_actions = self.actions
        canonical_actions_to_pddl_wrapper = self.map_canonical_action_to_wrapped_pddl_action
        
        complete_actions_as_pddl = []

        for action in canonical_actions:
            wrapped_pddl_action = self.map_canonical_action_to_wrapped_pddl_action[action]
            preconditions = self.get_unique_causes_for_actions_canonical(action)
            # before appending the causes to the preconditions of the wrapped action,
            # we need to do a check regarding the arguments
            precond_predicates = [wrapped_pddl_action.preconditions]
            for precond in preconditions:
                # we need the wrapped precondition because it contains the 
                wrapped_precondition = self.map_canonical_action_to_wrapped_pddl_action[precond]
                precond_parameters_grounded = wrapped_precondition.grounded_parameters
                precond_parameters = wrapped_precondition.parameters
                executed_precondition_name = wrapped_precondition.action_executed_predicate_name
                current_wrapped_action_params = wrapped_pddl_action.parameters
                # now we might need to rename the parameters in the precondition so that the variables
                # have the same names 
                renaming_map = wrapped_pddl_action.param_renaming_map
                #renamed_precond_parameters = 
                matched_precond_params = []
                parameters_with_renamed_variables_and_constants = []
                for p in precond_parameters_grounded:
                    pname = p.name
                    matched_param = renaming_map.get(pname, Constant(pname, self.object_type_map.get(pname) ))
                    if isinstance(matched_param, Constant):
                       # if it is a constant, that means it was not a param in the current action
                       parameters_with_renamed_variables_and_constants.append(matched_param)

                    if isinstance (matched_param, list):
                       normalized = matched_param[0]
                       norm = Variable(normalized, [self.object_type_map[pname]])
                       parameters_with_renamed_variables_and_constants.append(norm)
                     
                #precondition_predicate =  Predicate(executed_precondition_name, *parameters_with_renamed_variables_and_constants)
                
                precondition_predicate = GreaterEqualThan(NumericFunction(executed_precondition_name, *parameters_with_renamed_variables_and_constants), NumericValue(1))
                precond_predicates.append(precondition_predicate)
                #now add all constants as constants
                #add all new variables 
                #add all new preconditions

            precond_predicates.append(LesserThan(NumericFunction(wrapped_pddl_action.action_executed_predicate_name, *wrapped_pddl_action.parameters), NumericValue(2)))
            expr = reduce(and_, precond_predicates)
            wrapped_pddl_action.preconditions = expr
            complete_action_as_pddl = wrapped_pddl_action.create_PDDL_action()
            complete_actions_as_pddl.append(complete_action_as_pddl)

        return complete_actions_as_pddl
    

    def _zero_init_for_all_groundings(self):
        objects_by_type = defaultdict(list)
        for c in sorted(self.global_constants, key=lambda c: c.name):
            objects_by_type[str(c.type_tag).lower()].append(c)
        init = []
        for f in self.global_functions:
            domains = [objects_by_type.get(str(next(iter(v.type_tags), "")).lower(), []) for v in f.terms]
            for combo in product(*domains):
                init.append(FunctionEqualTo(NumericFunction(f.name, *combo), NumericValue(0)))
        return init

    def remove_duplicates_in_functions(self, functions):

        seen = set()
        result = []

        for f in functions:
            sig = (f.name, tuple(v.type_tags for v in f.terms))
            if sig not in seen:
                seen.add(sig)
                result.append(f)

        return result

def create_goal_and_init_predicates_for_actions(map_count_grounded_functions_for_initial_and_goal_state):
    map_grounded = map_count_grounded_functions_for_initial_and_goal_state

    
    goal_predicates = []
    init_predicates = []

    for k, v in map_grounded.items():

        init_pred = k # type Predicate
        count = v

        f = NumericFunction(init_pred.name, *[term for term in init_pred.terms])

        funct_executed_goal_predicate = GreaterEqualThan(f, NumericValue(count))
        funct_init_predicate = FunctionEqualTo(f,  NumericValue(0))
        
        goal_predicates.append(funct_executed_goal_predicate)
        init_predicates.append(funct_init_predicate)

    return goal_predicates, init_predicates

def add_prefix(prefix, text):
    return prefix+text

def add_prefix_to_dict(data: dict, key_prefix: str, value_prefix: str) -> dict:
    return {
        (add_prefix(key_prefix, k) if isinstance(k, str) else k):
        (add_prefix(value_prefix,v) if isinstance(v, str) else v)
        for k, v in data.items()
    }


def add_prefix_to_elements_in_list(data:list, prefix:str):

    return [add_prefix(prefix, s) for s in data or [] if isinstance(s, str)]

def remove_prefix_from_str(prefix, str):
    shifr_char = len(prefix)
    return str[shifr_char:]

