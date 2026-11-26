from pddl.core import Domain
from pddl.logic import Predicate
from pddl.core import Domain, Problem, NumericFunction
from pddl.helpers.base import _typed_parameters


DOUBLE_IDENT = "  "

class DomainPrettyPrint:
    def __init__(self, domain: Domain, use_metricff_requirements: bool, ccbm:bool):
        """Initialize with a pddl.core.Domain object.
        param: 
            use_metricff_requirements: True or False - when true then we change the requirements so that
            the metricff can use fluents
        """

        self.domain = domain
        self.use_metricff_requirements = use_metricff_requirements
        self.ccbm = ccbm
        '''
        self._name = parse_name(name)
        self._requirements = ensure_set(requirements)
        self._types = Types(types, self._requirements)
        self._constants = ensure_set(constants)
        self._predicates = ensure_set(predicates)
        self._derived_predicates = ensure_set(derived_predicates)
        self._actions = ensure_set(actions)
        self._functions = Functions(functions, self._requirements)
        '''
    def pretty_print(self, return_str):
        """Pretty-print the Domain object in readable PDDL format."""
        lines = []

        # Domain name
        lines.append(f"(define (domain {self.domain._name})")
        # Requirements
        if not self.ccbm:
           lines.append(self._format_requirements())
        # Types

        lines.append(self._format_types())

        # constants

        lines.append(self._format_constants())

        lines.append(self._format_predicates())

        lines.append(self._format_functions(ccbm_syntax=self.ccbm))

        lines.append(self._format_actions())
        
        lines.append(")")

        formatted = str("\n".join(lines))

        if not return_str:
            print(formatted)
        
        else:
            return formatted

    def _format_requirements(self) -> str:
        """Pretty-print the domain requirements."""
        if not self.domain._requirements:
            return ""
        
        # Sort and convert each requirement to string
        reqs_list = sorted(str(r) for r in self.domain._requirements)

        if self.use_metricff_requirements:
            if ':numeric-fluents' in reqs_list:
                 reqs_list[reqs_list.index(':numeric-fluents')] = ':fluents'
    
        reqs_str = " ".join(reqs_list)

        return f"(:requirements {reqs_str})"
    

    def _format_types(self) -> str:
        """Return lines for :types section."""
        lines = []
        types_dict = {t: parent for t, parent in self.domain._types.raw.items()}
        for t, parent in sorted(self.domain._types.raw.items()):
            parent_str = parent if parent else "object"
            lines.append(f"    {t} - {parent_str}")
        
        lines.sort()
        lines.insert(0, "(:types")
        lines.append(f')')
        return "\n".join(lines)

    def _format_constants(self) -> str:
        """Pretty-print constants, grouped by type."""

        if not self.domain._constants:
            return ""

        # Group constants by their type
        constants_by_type = {}
        for c in self.domain._constants:
            t = str(c.type_tag) if c.type_tag else "object"
            constants_by_type.setdefault(t, []).append(c.name)

        lines = ["(:constants"]
        # Print each type on its own line
        for type_tag in sorted(constants_by_type):
            names = sorted(constants_by_type[type_tag])
            lines.append(f"    {' '.join(names)} - {type_tag}")
        lines.append(")")
        return "\n".join(lines)
    
    def _format_predicates(self)-> str:

        """Pretty-print predicates"""

        if not self.domain.predicates:
            return ""

        # print the 

        lines = [f"(:predicates"]

        for p in sorted(list(self.domain.predicates), key=str):
            lines.append(DOUBLE_IDENT + DOUBLE_IDENT + self.print_predicate_with_types(p))

        lines.append(f")")

        return "\n".join(lines)
    
    def _format_functions(self, ccbm_syntax:bool)-> str:

        """Pretty-print functions"""

        if not self.domain.functions:
            return ""

        lines = [f"(:functions"]

        for p in sorted(list(self.domain.functions)):
            lines.append(DOUBLE_IDENT + DOUBLE_IDENT + self.print_function_skeleton(p))

        lines.append(f")")

        return "\n".join(lines)
    
    def _format_actions(self)-> str:

        """Pretty-print functions"""

        if not self.domain.actions:
            return ""

        lines = []

        for a in sorted(self.domain.actions, key=str):
            action_str = "(:action {0}\n".format(a.name)
            action_str+= f"{DOUBLE_IDENT*2}:parameters ({_typed_parameters(a.parameters)})\n"
            action_str+= f"{DOUBLE_IDENT*2}:precondition\n{self._pretty_print_expr(a.precondition, indent_level=3)}"
            action_str+="\n"
            action_str+= f"{DOUBLE_IDENT*2}:effect\n{self._pretty_print_expr(a.effect, indent_level=3)}"
            action_str+= f"{DOUBLE_IDENT*2}\n)"
            lines.append(action_str)

        lines.sort()

        return "\n".join(lines)

    def _pretty_print_expr(self, expr, indent_level=2):
        """Recursively pretty-print And/Or/Predicate expressions with indentation."""
        indent = DOUBLE_IDENT * indent_level

        if isinstance(expr, (Predicate, NumericFunction)):
            return f"{indent}{expr}"

        elif expr.__class__.__name__.lower() == "and":
            lines = [f"{indent}(and"]
            for op in expr.operands:
                lines.append(self._pretty_print_expr(op, indent_level + 1))
            lines.append(f"{indent})")
            return "\n".join(lines)

        elif expr.__class__.__name__.lower() == "or":
            lines = [f"{indent}(or"]
            for op in expr.operands:
                lines.append(self._pretty_print_expr(op, indent_level + 1))
            lines.append(f"{indent})")
            return "\n".join(lines)

        else:
            # fallback
            return f"{indent}{expr}"

    def print_predicate_with_types(self, p):
        """Generate a string for a single predicate with type tags."""
        if p.arity == 0:
            return f"({p.name})"

        result = f"({p.name}"
        for t in p.terms:
            if len(t.type_tags) > 1:
                result += f" ?{t.name} - (either {' '.join(sorted(t.type_tags))})"
            else:
                result += (
                    f" ?{t.name} - {sorted(t.type_tags)[0]}"
                    if t.type_tags
                    else f" ?{t.name}"
                )
        result += ")"
        return result
    
    def print_function_skeleton(self, function: NumericFunction) -> str:
        """Callable to print a function skeleton with type tags."""
        result = ""
        if function.arity == 0:
            result += f"({function.name})"
        else:
            result += f"({function.name}"
            for t in function.terms:
                result += (
                    f" ?{t.name} - {sorted(t.type_tags)[0]}"
                    if t.type_tags
                    else f" ?{t.name}"
                )
            result += ")"

        if self.ccbm:
            result += " - number"
        
        return result



class ProblemPrettyPrint:
    def __init__(self, problem: Problem):
        """Initialize with a pddl.core.Domain object."""

        self.problem = problem
        '''
        self._name = parse_name(name)
        self._requirements = ensure_set(requirements)
        self._types = Types(types, self._requirements)
        self._constants = ensure_set(constants)
        self._predicates = ensure_set(predicates)
        self._derived_predicates = ensure_set(derived_predicates)
        self._actions = ensure_set(actions)
        self._functions = Functions(functions, self._requirements)
        '''
    def pretty_print(self, return_str):
        """Pretty-print the Problem object in readable PDDL format."""
        lines = []

        # Problem name
        lines.append(f"(define (problem {self.problem._name})")
        # problem body
        lines.append(f"(:domain {self.problem.domain_name})")
        # Types

        #lines.append(self._format_types())

        # constants

        lines.append(self._format_constants())

        lines.append(self._format_init_predicates())

        lines.append(self._format_goal_predicates())
        
        lines.append(")")


        formatted = str("\n".join(lines))

        if not return_str:
            print(formatted)
        
        else:
            return formatted


    def _format_constants(self) -> str:
        """Pretty-print constants/objects, grouped by type."""

        if not self.problem.objects:
            return ""

        # Group constants by their type
        constants_by_type = {}
        for c in self.problem.objects:
            t = str(c.type_tag) if c.type_tag else "object"
            constants_by_type.setdefault(t, []).append(c.name)

        lines=[]
        # Print each type on its own line
        for type_tag in sorted(constants_by_type):
            names = sorted(constants_by_type[type_tag])
            lines.append(f"    {' '.join(names)} - {type_tag}")

        lines.sort()
        lines.insert(0,"(:objects")
        lines.append(")")
        return "\n".join(lines)
    
    def _format_init_predicates(self)-> str:

        """Pretty-print predicates"""

        if not self.problem.init:
            return ""

        # print the 

        lines = []

        for p in list(self.problem.init):
            lines.append(DOUBLE_IDENT*2 + str(p))
        
        lines.sort(key=lambda s: (not s.startswith(f'{DOUBLE_IDENT*2}(is'), s))


        lines.insert(0,"(:init")
        lines.append(f")")

        return "\n".join(lines)
    
    def _format_goal_predicates(self)-> str:
        pass

        if not self.problem.goal:
            return ""

        # print the 

        lines = [f"(:goal"]
        
        lines.append(self._pretty_print_expr(self.problem.goal))

        lines.append(f")")

        return "\n".join(lines)

    def _pretty_print_expr(self, expr, indent_level=2):
        """Recursively pretty-print And/Or/Predicate expressions with indentation."""
        indent = DOUBLE_IDENT * indent_level

        if isinstance(expr, (Predicate, NumericFunction)):
            return f"{indent}{expr}"

        elif expr.__class__.__name__.lower() == "and":
            lines = [f"{indent}(and"]
            for op in expr.operands:
                lines.append(self._pretty_print_expr(op, indent_level + 1))
            lines.append(f"{indent})")
            return "\n".join(lines)

        elif expr.__class__.__name__.lower() == "or":
            lines = [f"{indent}(or"]
            for op in expr.operands:
                lines.append(self._pretty_print_expr(op, indent_level + 1))
            lines.append(f"{indent})")
            return "\n".join(lines)

        else:
            # fallback
            return f"{indent}{expr}"
