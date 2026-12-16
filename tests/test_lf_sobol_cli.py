def test_lf_sobol_cli_row_count_and_csv_header(tmp_path, monkeypatch):
    from scripts import lf_at_hf_designs

    fake_evaluator = type(
        "FakeEvaluator",
        (),
        {
            "evaluate": lambda self, wing, v_inf: type(
                "FakeResult",
                (),
                {"CL_CD": 12.0, "CL": 0.8, "CD": 0.08},
            )()
        },
    )()

    monkeypatch.setattr(lf_at_hf_designs, "ROOT", tmp_path)
    monkeypatch.setattr(
        lf_at_hf_designs,
        "resolve_avl_path",
        lambda path: str(tmp_path / "avl.exe"),
    )
    monkeypatch.setattr(
        lf_at_hf_designs,
        "resolve_xfoil_path",
        lambda path: str(tmp_path / "xfoil.exe"),
    )
    monkeypatch.setattr(
        lf_at_hf_designs,
        "LowFidelityEvaluator",
        lambda runner, config: fake_evaluator,
    )
    monkeypatch.setattr(
        lf_at_hf_designs,
        "build_wing_from_vector",
        lambda design, target_area: object(),
    )

    assert lf_at_hf_designs.main(["--sobol", "3"]) == 0

    output_path = tmp_path / "results" / "lf_sobol_3.csv"
    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "P1,P2,P3,P4,LF_LD,CL,CD"
    assert len(lines) == 4


def test_lf_csv_cli_writes_rows_and_spearman(tmp_path, monkeypatch, capsys):
    import csv

    from scripts import lf_at_hf_designs

    input_path = tmp_path / "hf_subset.csv"
    with input_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["P1", "P2", "P3", "P4", "Actual_HF"],
        )
        writer.writeheader()
        writer.writerow(
            {"P1": 1.0, "P2": 0.6, "P3": -4.0, "P4": 20.0, "Actual_HF": 2.0}
        )
        writer.writerow(
            {"P1": 1.2, "P2": 0.5, "P3": -6.0, "P4": 25.0, "Actual_HF": 4.0}
        )

    fake_evaluator = type(
        "FakeEvaluator",
        (),
        {
            "evaluate": lambda self, wing, v_inf: type(
                "FakeResult",
                (),
                {
                    "CL_CD": float(wing[0]),
                    "CL": 0.8,
                    "CD": 0.08,
                },
            )()
        },
    )()

    monkeypatch.setattr(
        lf_at_hf_designs,
        "resolve_avl_path",
        lambda path: str(tmp_path / "avl.exe"),
    )
    monkeypatch.setattr(
        lf_at_hf_designs,
        "resolve_xfoil_path",
        lambda path: str(tmp_path / "xfoil.exe"),
    )
    monkeypatch.setattr(
        lf_at_hf_designs,
        "LowFidelityEvaluator",
        lambda runner, config: fake_evaluator,
    )
    monkeypatch.setattr(
        lf_at_hf_designs,
        "build_wing_from_vector",
        lambda design, target_area: design,
    )

    assert lf_at_hf_designs.main(["--csv", str(input_path)]) == 0

    output_path = tmp_path / "hf_subset_lf.csv"
    with output_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert set(rows[0].keys()) == {
        "P1",
        "P2",
        "P3",
        "P4",
        "LF_LD",
        "CL",
        "CD",
        "Actual_HF",
        "Spearman_rho",
        "Spearman_p",
    }
    assert float(rows[0]["Spearman_rho"]) == 1.0

    output = capsys.readouterr().out
    assert "Spearman rho=1" in output
    assert " p=" in output
