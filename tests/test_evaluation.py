"""Les mesures exactes de l'évaluation, sur des résultats fabriqués à la main."""

from puls_events_rag.evaluation import (
    charger_jeu_test,
    mesurer,
    precision_moyenne,
    synthese,
)


def resultat(uids_lus, uids_cites):
    return {"uids": uids_lus, "sources": [{"uid": u} for u in uids_cites], "jetons": {"entree": 100, "sortie": None}}


def test_trouve_et_cite_un_evenement_attendu():
    q = {"type": "recommandation", "uids": ["a", "b"]}
    assert mesurer(q, resultat(["x", "b"], ["x"]))["cite"] is False  # lu, mais le LLM en a cité un autre
    assert mesurer(q, resultat(["x", "b", "y"], ["b"])) == {"refus": False, "refus_attendu": False,
                                                          "trouve": True, "cite": True, "precision": 0.5}


def test_un_refus_est_une_reponse_sans_source():
    q = {"type": "sans_reponse", "uids": []}
    assert mesurer(q, resultat(["x", "y"], [])) == {"refus": True, "refus_attendu": True}


def test_synthese_separe_les_refus_corrects_des_refus_a_tort():
    lignes = [
        {"type": "factuelle", "mesures": mesurer({"type": "factuelle", "uids": ["a"]}, r), "resultat": r}
        for r in (resultat(["a"], ["a"]), resultat(["z"], []))
    ] + [{"type": "sans_reponse", "mesures": mesurer({"type": "sans_reponse", "uids": []}, r), "resultat": r}
         for r in (resultat(["z"], []),)]
    s = synthese(lignes)
    assert s["refus_corrects"] == 1.0 and s["refus_a_tort"] == 0.5
    assert s["jetons"] == {"entree": 300, "sortie": 0}
    assert s["par_type"]["factuelle"] == {"n": 2, "trouve": 0.5, "cite": 0.5, "precision": 0.5, "refus": 0.5}


def test_precision_moyenne_recompense_les_bons_extraits_en_tete():
    assert precision_moyenne([True, False, False, False, False]) == 1.0
    assert precision_moyenne([True, False, False, True, False]) == 0.75  # (1/1 + 2/4) / 2
    assert precision_moyenne([False, False, False, False, True]) == 0.2  # le même extrait, en dernier
    assert precision_moyenne([False, False]) == 0.0


def test_le_jeu_de_test_est_bien_forme():
    questions = charger_jeu_test()
    assert len({q["id"] for q in questions}) == len(questions) >= 15
    for q in questions:
        assert q["question"].strip() and q["reference"].strip()
        assert bool(q["uids"]) == (q["type"] not in {"sans_reponse", "hors_sujet"})