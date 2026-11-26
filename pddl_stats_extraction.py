import re


def extract_pddl_statistics(domain_file: str, problem_file: str):
    with open(domain_file, "r") as f:
        domain_text = f.read().lower()

    with open(problem_file, "r") as f:
        problem_text = f.read().lower()

    stats = {}

    # -------------------------------------------------
    # Number of actions
    # -------------------------------------------------
    actions = re.findall(r"\(:action\s+([^\s]+)", domain_text)
    stats["number_of_actions"] = len(actions)

    # -------------------------------------------------
    # Number of types
    # -------------------------------------------------
    types_match = re.search(r"\(:types(.*?)\)", domain_text, re.DOTALL)
    if types_match:
        types = re.findall(r"[a-zA-Z0-9_-]+", types_match.group(1))
        stats["number_of_types"] = len(types)
    else:
        stats["number_of_types"] = 0

    # -------------------------------------------------
    # Number of predicates
    # -------------------------------------------------
    predicates_match = re.search(r"\(:predicates(.*?)\)\s*\)", domain_text, re.DOTALL)
    if predicates_match:
        predicates = re.findall(r"\(\s*([a-zA-Z0-9_-]+)", predicates_match.group(1))
        stats["number_of_predicates"] = len(predicates)
    else:
        stats["number_of_predicates"] = 0

    # -------------------------------------------------
    # Number of functions  ✅ NEW
    # -------------------------------------------------
    functions_match = re.search(r"\(:functions(.*?)\)\s*\)", domain_text, re.DOTALL)
    if functions_match:
        functions = re.findall(r"\(\s*([a-zA-Z0-9_-]+)", functions_match.group(1))
        stats["number_of_functions"] = len(functions)
    else:
        stats["number_of_functions"] = 0

    # -------------------------------------------------
    # Actions with zero preconditions, effects, parameters
    # -------------------------------------------------
    zero_preconditions = 0
    zero_effects = 0
    zero_parameters = 0

    action_blocks = re.findall(r"\(:action.*?\)\s*\)", domain_text, re.DOTALL)

    for block in action_blocks:
        # Parameters
        params_match = re.search(r":parameters\s*\((.*?)\)", block, re.DOTALL)
        if not params_match or params_match.group(1).strip() == "":
            zero_parameters += 1

        # Preconditions
        pre_match = re.search(r":precondition\s*(\(.+?\))", block, re.DOTALL)
        if not pre_match or re.match(r"\(\s*\)", pre_match.group(1)):
            zero_preconditions += 1

        # Effects
        eff_match = re.search(r":effect\s*(\(.+?\))", block, re.DOTALL)
        if not eff_match or re.match(r"\(\s*\)", eff_match.group(1)):
            zero_effects += 1

    stats["number_of_actions_with_zero_preconditions"] = zero_preconditions
    stats["number_of_actions_with_zero_effects"] = zero_effects
    stats["number_of_actions_with_zero_parameters"] = zero_parameters

    # -------------------------------------------------
    # Number of objects/constants (problem file)
    # -------------------------------------------------
    objects_match = re.search(r"\(:objects(.*?)\)", problem_text, re.DOTALL)
    if objects_match:
        objects = re.findall(r"[a-zA-Z0-9_-]+", objects_match.group(1))
        stats["number_of_constants_or_objects"] = len(objects)
    else:
        stats["number_of_constants_or_objects"] = 0

    return stats