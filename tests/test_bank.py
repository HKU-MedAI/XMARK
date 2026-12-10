from xmark.workflows.bank import BankPolicy, Candidate, candidate_feedback, top_by_single_development

POLICY = BankPolicy(min_non_missing_rate=0.8, min_value_std=1e-8, min_single_c_index=0.52)


def _candidate(name, single, decision="active"):
    return Candidate(candidate_uid=name, spec_name=name, spec_hash="h", semantic_biomarker_id="bm", introduced_round=0,
                     regions=["whole_slide"], hypothesis="h", axis_tags=[], decision=decision, reason="",
                     fidelity={"eligible": True, "patch_spearman": 0.5}, coverage={"non_missing_rate": 1.0},
                     development={"single": single, "bank_plus_candidate": None, "delta_vs_bank": None})


def test_gates_in_order():
    ok = {"non_missing_rate": 1.0, "value_std": 1.0}
    assert POLICY.decide(eligible=False, coverage=ok, single_c=0.9)[0] == "dropped_fidelity"
    assert POLICY.decide(eligible=True, coverage={"non_missing_rate": 0.5, "value_std": 1.0}, single_c=0.9)[0] == "dropped_coverage"
    assert POLICY.decide(eligible=True, coverage={"non_missing_rate": 1.0, "value_std": 0.0}, single_c=0.9)[0] == "dropped_coverage"
    assert POLICY.decide(eligible=True, coverage=ok, single_c=0.51)[0] == "dropped_development"
    assert POLICY.decide(eligible=True, coverage=ok, single_c=0.60)[0] == "active"


def test_cap_keeps_strongest_and_none_keeps_all():
    pool = [_candidate("a", 0.55), _candidate("b", 0.70), _candidate("c", 0.60)]
    assert [c.spec_name for c in top_by_single_development(pool, None)] == ["a", "b", "c"]
    assert [c.spec_name for c in top_by_single_development(pool, 2)] == ["b", "c"]


def test_feedback_carries_no_outcome_beyond_development_c():
    row = candidate_feedback(_candidate("a", 0.61234))
    assert row["development"] == {"singleton": {"c_index": 0.6123}}
    assert "time" not in str(row) and "event" not in str(row)
