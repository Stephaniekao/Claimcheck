"""Only artificial unit fixtures; never exported as real acceptance/user-study results."""
import copy
import unittest
import grade_showcase as G
import person_with_ai as S
import check_financebench_ready as F


def acceptance_fixture():
    kinds=["numbers","reporting_periods","company_names","business_segments","unsupported_conclusions"]*2
    examples=[];records={};count=0
    for i,n in enumerate([4,3,3],1):
        gold=[];pred=[];sources=[]
        for j in range(n):
            k=count;count+=1
            text=f"Artificial unit-test claim {k}."
            quote=f"Artificial source fact {k}."
            gold.append({"n":j+1,"text":text,"label":"Unsupported","error_type":kinds[k],"relevant_evidence_quotes":[quote]})
            pred.append({"n":j+1,"text":text,"label":("Unsupported" if k%2==0 else "Uncertain") if k<9 else "Supported","evidence":[quote]})
            sources.append(quote)
        ex={"example_id":f"FIXTURE-blind-{i}","group":"blind_errors","answer":" ".join(g["text"] for g in gold),
            "source":" ".join(sources)+" Unrelated fact.","gold_claims":gold}
        examples.append(ex);records[ex["example_id"]]={"answer":ex["answer"],"claims":pred}
    for i in [1,2]:
        gold=[{"n":j+1,"text":f"Artificial correct {i}-{j}.","label":"Supported"} for j in range(3)]
        ex={"example_id":f"FIXTURE-correct-{i}","group":"correct_answers","answer":" ".join(g["text"] for g in gold),
            "source":"Exact correct source.","gold_claims":gold}
        examples.append(ex)
        labels=["Unsupported","Uncertain","Supported"] if i==1 else ["Uncertain","Supported","Supported"]
        records[ex["example_id"]]={"answer":ex["answer"],"claims":[{"n":g["n"],"text":g["text"],"label":label,"evidence":["Exact correct source."]} for g,label in zip(gold,labels)]}
    return {"human_confirmed_not_used_for_development":True,"examples":examples},records


class Acceptance(unittest.TestCase):
    def test_nine_lenient_flags_pass_even_with_five_strict(self):
        m,r=acceptance_fixture();v=G.grade(m,r)
        self.assertEqual(v["status"],"PASS")
        self.assertEqual(v["AC1"]["strict_flagged"],5)
        self.assertEqual(v["AC1"]["lenient_flagged"],9)

    def test_eight_flags_fail(self):
        m,r=acceptance_fixture()
        r["FIXTURE-blind-3"]["claims"][1]["label"]="Supported"
        self.assertEqual(G.grade(m,r)["AC1"]["status"],"FAIL")

    def test_fabricated_quote_fails(self):
        m,r=acceptance_fixture();r["FIXTURE-blind-1"]["claims"][0]["evidence"]=["Made up evidence."]
        self.assertEqual(G.grade(m,r)["AC3"]["status"],"FAIL")

    def test_exact_but_irrelevant_quote_does_not_count(self):
        m,r=acceptance_fixture();r["FIXTURE-blind-1"]["claims"][0]["evidence"]=["Unrelated fact."]
        v=G.grade(m,r)
        self.assertEqual(v["AC3"]["status"],"PASS")
        self.assertEqual(v["AC1"]["status"],"FAIL")

    def test_missing_prediction_is_incomplete(self):
        m,r=acceptance_fixture();r["FIXTURE-blind-1"]["claims"].pop()
        self.assertEqual(G.grade(m,r)["status"],"INCOMPLETE")

    def test_all_error_types_must_have_two(self):
        m,r=acceptance_fixture();m["examples"][0]["gold_claims"][0]["error_type"]="numbers2"
        self.assertEqual(G.grade(m,r)["status"],"INCOMPLETE")

    def test_two_false_alarms_fail_ac2(self):
        m,r=acceptance_fixture();r["FIXTURE-correct-2"]["claims"][1]["label"]="Unsupported"
        self.assertEqual(G.grade(m,r)["AC2"]["status"],"FAIL")

    def test_uncertain_above_one_third_fails_ac2(self):
        m,r=acceptance_fixture();r["FIXTURE-correct-2"]["claims"][1]["label"]="Uncertain"
        self.assertEqual(G.grade(m,r)["AC2"]["status"],"FAIL")

    def test_empty_materials_do_not_pass(self):
        self.assertEqual(G.grade({"examples":[]},{})["status"],"INCOMPLETE")

    def test_unannotated_answer_text_does_not_pass(self):
        m,r=acceptance_fixture();m["examples"][0]["answer"]+=" Hidden unannotated sentence."
        self.assertEqual(G.grade(m,r)["status"],"INCOMPLETE")


def study_fixture():
    config={"cases":[{"case_id":f"{group}{i}","set":group,"claim":f"Artificial claim {group}{i}.",
                     "source":"Artificial source.","gold":"Supported" if i<2 else "Unsupported",
                     "human_verified_gold":True,"reserved_blind":False} for group in ["A","B"] for i in range(4)]}
    plan=S.assignments(config,["P01","P02"])
    consent=[{"participant_id":x,"consent":"yes","withdrawn":"no"} for x in ["P01","P02"]]
    gold={c["case_id"]:c["gold"] for c in config["cases"]}
    seen={};obs=[]
    for row in plan:
        key=(row["participant_id"],row["condition"]);index=seen.get(key,0);seen[key]=index+1
        correct=index<(3 if row["condition"]=="with_ai" else 2)
        judgment=gold[row["case_id"]] if correct else ("Unsupported" if gold[row["case_id"]]=="Supported" else "Supported")
        obs.append({**row,"judgment":judgment,"elapsed_seconds":"5" if row["condition"]=="with_ai" else "10"})
    return config,plan,consent,obs


class FinanceBenchReadiness(unittest.TestCase):
    def test_empty_manifest_does_not_enable_evaluation(self):
        result=F.check({"examples":[],"reserved_blind_ids":[]})
        self.assertEqual(result["status"],"NOT_READY")
        self.assertFalse(result["model_run"])

    def test_all_supported_claims_do_not_produce_auroc(self):
        cases=[{"example_id":str(i),"answer":"A true claim.","source":"A true claim.","human_verified_source":True,
                "gold_claims":[{"n":1,"text":"A true claim.","label":"Supported","human_verified_gold":True}]} for i in range(147)]
        result=F.check({"examples":cases,"reserved_blind_ids":["b1","b2","b3"]})
        self.assertEqual(result["status"],"READY_FOR_REVIEW")
        self.assertFalse(result["auroc_defined"])

    def test_blind_id_overlap_is_rejected(self):
        result=F.check({"examples":[{"example_id":"b1"}],"reserved_blind_ids":["b1","b2","b3"]})
        self.assertEqual(result["status"],"NOT_READY")


class PersonWithAI(unittest.TestCase):
    def test_no_real_data_is_not_run(self):
        c,p,consent,o=study_fixture()
        self.assertEqual(S.analyze(c,p,consent,[])["status"],"NOT_RUN")

    def test_assignments_counterbalance_cases_and_mode(self):
        c,p,consent,o=study_fixture()
        for case in c["cases"]:
            self.assertEqual({r["condition"] for r in p if r["case_id"]==case["case_id"]},{"source_only","with_ai"})

    def test_formula_and_descriptive_limit(self):
        c,p,consent,o=study_fixture();v=S.analyze(c,p,consent,o)
        self.assertEqual(v["status"],"COMPLETE")
        self.assertTrue(v["descriptive_only"])
        for per in v["per_participant"].values():
            self.assertEqual(per["with_ai_minus_source_only"]["accuracy"],.25)
            self.assertEqual(per["with_ai_minus_source_only"]["median_seconds"],-5)

    def test_missing_trials_do_not_become_complete(self):
        c,p,consent,o=study_fixture()
        v=S.analyze(c,p,consent,o[:-1]);self.assertEqual(v["status"],"INCOMPLETE");self.assertEqual(len(v["missing_trials"]),1)

    def test_duplicates_rejected(self):
        c,p,consent,o=study_fixture()
        self.assertEqual(S.analyze(c,p,consent,o+[o[0]])["status"],"INVALID")

    def test_no_consent_rejected(self):
        c,p,consent,o=study_fixture();consent[0]["consent"]="no"
        self.assertEqual(S.analyze(c,p,consent,o)["status"],"INVALID")

    def test_missing_time_not_imputed(self):
        c,p,consent,o=study_fixture();o[0]["elapsed_seconds"]="0"
        self.assertEqual(S.analyze(c,p,consent,o)["status"],"INVALID")

    def test_reserved_blind_data_not_used_for_walkthrough(self):
        c,p,consent,o=study_fixture();c["cases"][0]["reserved_blind"]=True
        self.assertEqual(S.analyze(c,p,consent,o)["status"],"INVALID")


if __name__=="__main__":unittest.main()
