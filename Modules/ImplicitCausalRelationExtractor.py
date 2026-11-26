from ThirdPartyModified import grangercausality_stattools as causality_test
import numpy as np
import pandas as pd
import warnings


class ImplicitCausalRelationExtractor:
    """
    Extracts implicit causal relations between canonical actions (verbs)
    using Granger causality analysis over their vector time-series.
    """

    def __init__(self, max_lag=1, base_p_value=0.05, stat_test_name="ssr_ftest"):
        self.max_lag = max_lag
        self.base_p_value = base_p_value
        self.stat_test_name = stat_test_name

    # ----------------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------------

    def calculate_granger_for_actions(self, dict_action_vectors, apply_correction=False):
        # Bonferroni correction by number of unique actions
        corrected_p = (
            self.base_p_value / len(dict_action_vectors)
            if apply_correction
            else self.base_p_value
        )

        causal_relations, candidates = self._calculate_causality_matrix(
            dict_action_vectors,
            self._calc_granger_causality,
            max_lag=self.max_lag,
            p_value=corrected_p,
            return_all_relations=True,
        )
        return causal_relations, candidates

    # ----------------------------------------------------------------------
    # Internal methods
    # ----------------------------------------------------------------------

    def _calculate_causality_matrix(
        self,
        dict_vectors,
        causality_test_fn,
        max_lag,
        p_value=0.05,
        return_all_relations=False,
    ):
        causal_candidates = []

        for x1_key, x1_vec in dict_vectors.items():
            for x2_key, x2_vec in dict_vectors.items():
                if x1_key == x2_key:
                    continue

                granger_output = causality_test_fn(x1_vec, x2_vec, max_lag)

                causal_candidates.append({
                    "x1": x1_key,
                    "x1_seq": x1_vec,
                    "x2": x2_key,
                    "x2_seq": x2_vec,
                    "granger_out": granger_output
                })

        causal_relations = self._filter_causal_relations(causal_candidates, p_value)

        if return_all_relations:
            return causal_relations, causal_candidates
        return causal_relations

    def _calc_granger_causality(self, x1, x2, max_lag):
        """
        Performs Granger causality test: does x2 → x1?
        """
        df = pd.DataFrame({"x1": x1, "x2": x2})

        # -----------------------------
        # 🔇 SUPPRESS WARNINGS HERE
        # -----------------------------
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning)

            raw_result = causality_test.grangercausalitytests(df, max_lag)
        # -----------------------------

        parsed = self._parse_test_output(raw_result, max_lag)
        return parsed

    def _parse_test_output(self, causality_output, max_lag):
        result_list = []

        for lag in range(1, max_lag + 1):
            lag_result = causality_output[lag][0]
            stat_values = lag_result[self.stat_test_name]
            p_val = stat_values[1]

            result_list.append({
                "stat_test_name": self.stat_test_name,
                "lag": lag,
                "p-val": p_val
            })

        return result_list

    def _filter_causal_relations(self, candidates, p_value):
        results = []

        for candidate in candidates:
            granger_list = candidate["granger_out"]

            for entry in granger_list:
                if entry["p-val"] <= p_value:
                    results.append({
                        "cause": candidate["x2"],
                        "effect": candidate["x1"],
                        "lag": entry["lag"],
                        "p_val": entry["p-val"],
                    })

        return results
